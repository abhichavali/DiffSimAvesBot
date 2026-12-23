"""Turn the grounded bench rig into a free-flying airframe (+ demo obstacles).

The compiled scene is a *test stand*: the fixed struts and the motor pillars are
welded to the world, and only the mobile struts (wings) float on freejoints,
held by the tendon net. To "fly", everything that was world-welded is collected
under ONE new root body carrying a single freejoint. The mobile struts stay
where they are and remain coupled to the airframe only through the tendons — the
tensegrity shoulder joint — so the whole robot becomes one self-contained free
body with the flapping mechanism onboard.

Positions are absolute in `<worldbody>`; the airframe root sits at the origin
with identity orientation, so reparenting is a pure move — no geometry shifts.

The helpers are string->string XML surgery (ElementTree). Only `add_visual_bird`
(it renders the feather texture once) and the __main__ self-check import MuJoCo.
"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

AIRFRAME_BODY = "airframe"
AIRFRAME_FREEJOINT = "airframe_freejoint"

# Free-flight mass budget: the free-standing bird weighs 200-250 mN.
# The pillars are the bench rig's ground posts, not part of the bird, so they fly
# massless. Each crank disk stands in for its motor + disk; only its mass changes
# (its COM is on the crank axis and its inertia is kept), so the flapping itself
# is identical to the bench. 4 x 2.5 g + 12.8 g struts + 0.27 g wings = 23.1 g = 226 mN.
DISK_MASS = 0.0025
FLIGHT_WEIGHT_RANGE_N = (0.200, 0.250)
# Extra airframe rotational inertia [kg m^2] about every axis, with NO extra mass: the airframe's
# mass carried further out (motors/battery spread fore-aft and sideways), ~10 g at ~15 cm. As
# compiled, the body's own ~4e-5 is comparable to the flapping struts', so each wingbeat rocks it
# 25-50 deg, the stroke plane rocks with it, and free-flight lift collapses to ~0 (held: 239 mN).
# +1.6e-4 keeps the wobble to 4-10 deg and free lift at ~271 mN (control-policy, 2026-09-24).
BODY_INERTIA = 1.6e-4


PAYLOAD_BODY = "payload"


def cradle_inertia(model) -> float:
    """The rotational inertia [kg m^2] the launch cradle's gains are sized for: the legacy 4e-5 + BODY_INERTIA, or,
    for a design with a payload, the mean principal inertia of the whole bird about its COM at qpos0."""
    import mujoco

    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PAYLOAD_BODY) < 0:
        return 4e-5 + BODY_INERTIA
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    com = (model.body_mass[:, None] * data.xipos).sum(0) / model.body_mass.sum()
    trace = 0.0
    for b in range(1, model.nbody):
        r = data.xipos[b] - com
        trace += model.body_inertia[b].sum() + 2.0 * model.body_mass[b] * float(r @ r)
    return trace / 3.0


def to_airframe(xml: str) -> str:
    """Wrap all world-welded bodies into one free `airframe` body."""
    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("scene has no <worldbody>")

    # A direct child <body> with no top-level joint is welded to the world.
    welded = [
        b
        for b in worldbody.findall("body")
        if b.find("freejoint") is None and b.find("joint") is None
    ]
    if not welded:
        raise ValueError("no world-welded bodies found to build an airframe")

    airframe = ET.Element("body", name=AIRFRAME_BODY, pos="0 0 0", quat="1 0 0 0")
    ET.SubElement(airframe, "freejoint", name=AIRFRAME_FREEJOINT)
    # Massless, so where it sits does not matter (no gravity moment, no parallel-axis term). A design with a
    # payload (battery + electronics box, `placement.payload_mass`) carries real mass instead and gets none.
    inertia = 1e-12 if any(b.get("name") == PAYLOAD_BODY for b in welded) else BODY_INERTIA
    ET.SubElement(airframe, "inertial", pos="0 0 0", mass="0", diaginertia=f"{inertia} {inertia} {inertia}")
    for body in welded:
        worldbody.remove(body)
        airframe.append(body)
    for body in airframe.iter("body"):
        inertial = body.find("inertial")
        if inertial is None:
            continue
        if body.get("name", "").endswith("_pillar"):
            inertial.attrib.pop("fullinertia", None)  # MuJoCo rejects an all-zero fullinertia
            inertial.set("mass", "0")
            inertial.set("diaginertia", "0 0 0")
        elif body.get("name", "").endswith("_disk"):
            inertial.set("mass", str(DISK_MASS))
    worldbody.append(airframe)
    return _tostr(root)


def shrink_pillar_visual(xml: str, *, stub: float = 0.05) -> str:
    """Trim the motor-pillar geoms to a short stub just below the disk.

    In the bench rig the pillars are 0.22 m posts down to the floor; free-flying
    they dangle like stilts. The disk body sits at the pillar top and the pillar
    MASS lives in a separate <inertial>, so shortening only the geom is purely
    cosmetic — it keeps the crank standoff (and every tendon length) intact.
    """
    root = ET.fromstring(xml)
    for body in root.iter("body"):
        if not body.get("name", "").endswith("_pillar"):
            continue
        geom = body.find("geom")
        if geom is None or geom.get("type") != "cylinder":
            continue
        radius, halfh = (float(v) for v in geom.get("size").split())
        top = 2.0 * halfh  # disk height (geom is centered at halfh, spans 0..2*halfh)
        geom.set("size", f"{radius} {stub / 2.0}")
        geom.set("pos", f"0 0 {top - stub / 2.0}")
    return _tostr(root)


def restyle_small(model, joint_scale: float, payload_rgba=(0.55, 0.57, 0.62, 0.15)) -> None:
    """Drawing only, in place on a compiled MjModel: the wing mount, crank arms and disk thickness are emitted at fixed
    sizes that fit the 0.70 m birds (strut ``scale = 0.4``), so on a smaller joint they look oversized. Scale them
    by joint_scale = the design's strut scale / 0.4 and draw the battery box see-through. Sizes are changed after
    compilation, so masses and inertias cannot move; call it on models that are rendered, never on one that is flown
    (contacts read geom sizes)."""
    import mujoco

    for g in range(model.ngeom):
        n = model.geom(g).name
        if n.endswith(("_wing_pitch_rod", "_wing_pitch_mount", "_wing_mount_hub", "_crank_arm")):
            model.geom_size[g, 0] *= joint_scale
        elif n.endswith("_disk_geom"):
            model.geom_size[g, 1] *= joint_scale
        elif n.startswith("payload_box"):
            model.geom_rgba[g] = payload_rgba


CEILING_THICKNESS = 0.012


def add_ceiling(
    xml: str,
    *,
    half_x: float = 6.0,
    half_y: float = 3.0,      # wide enough that its edge isn't cutting across the shot
    thickness: float = CEILING_THICKNESS,
    rgba: str = "1 1 1 1",
    rgb1: str = "0.50 0.53 0.59",
    rgb2: str = "0.36 0.39 0.45",
    markrgb: str = "0.85 0.86 0.9",
    shadows: bool = True,
    park=(0.0, 0.0, 5.0),
) -> str:
    """A movable overhead slab the wingtip can strike at the top of the upstroke.

    Mocap (kinematic, infinite mass) rather than welded so the renderer can flap
    once, measure where the tip actually peaks, and drop the ceiling into that
    arc — a hardcoded height quietly stops being a collision the moment the
    design, the flap amplitude or ``--lift`` changes. Semi-transparent so it
    never hides the bird. Starts parked well overhead.

    ``half_y`` and ``thickness`` are what make it READ as a ceiling rather than
    as a horizon line. A slab wide enough to run off both sides of the frame has
    no visible edges, so from a camera that is only a little below it there is
    nothing to say it is overhead — which is exactly how the first ceiling clip
    failed. Narrow it to a soffit (both long edges in shot, converging with
    perspective) and give it enough thickness that those edges are a visible
    band, and the same camera reads it instantly.

    contype 4 / conaffinity 0 keys off conaffinity 4, the ONE bit unique to the
    wing plates. The obvious mirror of ``add_mocap_obstacle`` (contype 4 /
    conaffinity 2) would also catch every tensegrity strut — they carry contype 2
    as well — and the bird would hang off the ceiling by its shoulder instead of
    clipping a wingtip.
    """
    root = ET.fromstring(xml)
    # Checkered like the floor, at the same texture scale. A flat untextured slab
    # is featureless from below, so the wing meeting it reads as nothing at all —
    # you cannot see where the surface is, let alone that something hit it.
    #
    # The DEFAULT greys are a trap for anything seen from below. The only
    # directional light in the scene points straight down, so a ceiling's
    # underside is lit by the headlight and the ambient term alone — call it 0.9
    # of albedo — and a mid-grey texture lands somewhere around 0.4, which
    # renders as a murky brown ceiling. Pass bright rgb1/rgb2 for a slab that is
    # meant to be looked UP at.
    asset = root.find("asset")
    ET.SubElement(asset, "texture", type="2d", name="ceiling_tex", builtin="checker",
                  mark="edge", rgb1=rgb1, rgb2=rgb2,
                  markrgb=markrgb, width="300", height="300")
    ET.SubElement(asset, "material", name="ceiling_mat", texture="ceiling_tex",
                  texuniform="true", texrepeat="5 5", rgba=rgba, reflectance="0.05")
    worldbody = root.find("worldbody")
    px, py, pz = park
    body = ET.SubElement(worldbody, "body", name="ceiling", mocap="true",
                         pos=f"{px} {py} {pz}")
    ET.SubElement(
        body, "geom", name="ceiling_slab", type="box",
        size=f"{half_x} {half_y} {thickness / 2.0}",
        material="ceiling_mat", contype="4", conaffinity="0",
        solref=RIGID_SOLREF, solimp=RIGID_SOLIMP,
    )
    if not shadows:
        # ponytail: shadow casting is a LIGHT attribute in MuJoCo, not a geom
        # one, so this is all-or-nothing for the scene rather than just for the
        # ceiling. Worth it for a slab this size: it runs 12 m down the corridor,
        # far past the extent of the shadow map, and what lands on the floor is
        # not a ceiling's shadow but a hard-edged dark quadrilateral that reads as
        # a rendering glitch. Nothing else in this scene casts a shadow worth
        # keeping — the bird flies a metre up. Upgrade path if a shadow is ever
        # wanted (it would be a strong overhead cue): widen the scene's shadow map
        # with <visual><map shadowclip/shadowscale> and turn this back on.
        for light in root.iter("light"):
            light.set("castshadow", "false")
    return _tostr(root)


# Wing planform in the wing body frame, measured from the wing mesh bounds
# (y = chord, z = span; the plate is only ~3.4 mm thick in x), plus a small margin.
# The self-check below asserts these still cover the mesh.
WING_PLATE_HALF = (0.004, 0.039, 0.118)
WING_PLATE_CENTRE = (0.0, 0.0198, 0.1224)   # y is mirrored on the R wing

# Contact stiffness for the wing plate and anything it strikes. MuJoCo's default
# solref (0.02 s) is soft enough that a wing driven up into a ceiling sinks
# visibly into it before the constraint bites. 0.002 s is still ~15x the 0.13 ms
# timestep, which is well inside the stable range.
RIGID_SOLREF = "0.002 1"
RIGID_SOLIMP = "0.95 0.99 0.001 0.5 2"


def enable_wing_collision(xml: str) -> str:
    """Give each wing a collision box covering its PLANFORM so it can hit things.

    This used to be a thin capsule down the span — 6 mm of radius about the span
    axis, while the wing mesh reaches 57 mm aft of it. So the entire chord had no
    collision geometry at all: the rod on the axis would stop against a ceiling
    while the visible wing swept straight through it. The box is sized from the
    mesh bounds instead. Still not a mesh collider (those force MJX onto its slow
    convex path) — a flat plate IS a box to within a millimetre.

    Asymmetric collision masks so the wing hits ONLY the obstacle/ceiling: wing =
    contype 2 / conaffinity 4. That makes wing<->obstacle collide, but NOT
    wing<->body (bit 1, the struts/pillars sit right by the wing root), NOT
    wing<->floor, and crucially NOT wing<->wing (both wings share the same masks,
    so a symmetric bit would make the two plates collide with each other at the
    top of the stroke and blow up the sim).
    """
    root = ET.fromstring(xml)
    added = 0
    for body in root.iter("body"):
        name = body.get("name", "")
        if not name.endswith("_wing"):
            continue
        cx, cy, cz = WING_PLATE_CENTRE
        cy = cy if name.startswith("L") else -cy   # R shoulder is the Y-mirror of L
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_collision",
            type="box",
            pos=f"{cx} {cy} {cz}",
            size=" ".join(str(h) for h in WING_PLATE_HALF),
            density="0",     # collision-only: must not add mass (a solid box at
                             # default density would sink the 73 g bird)
            rgba="0 0 0 0",  # invisible; collision only
            contype="2",
            conaffinity="4",
            group="3",
            solref=RIGID_SOLREF,
            solimp=RIGID_SOLIMP,
        )
        added += 1
    if added == 0:
        raise ValueError("no *_wing bodies found to add collision to")
    return _tostr(root)


def add_poles(
    xml: str,
    names,
    *,
    radius: float = 0.025,
    z_lo: float = 0.0,
    z_hi: float = 2.4,
    rgba: str = "0.86 0.30 0.14 1",
    park=(30.0, 0.0, 0.0),
) -> str:
    """Vertical collidable poles the wings strike in level forward flight.

    Mocap (kinematic, infinite mass) for exactly the reason ``add_ceiling`` is:
    the renderer flaps once, MEASURES how far the wing plate actually reaches
    sideways, and only then plants the poles at a lateral offset the wing cannot
    miss. A hardcoded y stops being a collision the moment the design, the flap
    amplitude or the stroke-plane tilt changes.

    contype 4 / conaffinity 0, the same pairing as the ceiling and for the same
    reason: conaffinity 4 is the ONE bit unique to the wing plates, so a pole
    catches a wing and nothing else — not the tensegrity struts (they carry
    contype 2 as well, and the bird would hang off a pole by its shoulder), not
    the floor. The bird's BODY is therefore a ghost to the poles; the render
    keeps it clear of them geometrically instead (see ``pole_axis_gap``).

    Capsule, not cylinder: capsule<->box is a native MuJoCo primitive pair, and
    the rounded ends of a 2.4 m pole are not visible anyway.
    """
    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")
    px, py, pz = park
    for name in names:
        body = ET.SubElement(worldbody, "body", name=name, mocap="true",
                             pos=f"{px} {py} {pz}")
        ET.SubElement(
            body, "geom", name=f"{name}_geom", type="capsule",
            fromto=f"0 0 {z_lo} 0 0 {z_hi}", size=str(radius), rgba=rgba,
            contype="4", conaffinity="0",
            solref=RIGID_SOLREF, solimp=RIGID_SOLIMP,
        )
    return _tostr(root)


def add_mocap_obstacle(
    xml: str,
    *,
    radius: float = 0.018,
    half_height: float = 0.16,
    rgba: str = "0.85 0.2 0.2 1",
    park=(5.0, 0.0, 0.3),
) -> str:
    """A MOVABLE collidable pole (a mocap body) that can be teleported in/out of the
    wing's arc at runtime via ``data.mocap_pos``. A mocap body stays kinematic —
    infinite mass, driven by mocap_pos — yet still collides, so the collision demo
    can bring an obstacle in front of the wing and then remove it. Spans
    ``±half_height`` in its own z about the mocap origin; contype 4 / conaffinity 2
    pairs it with the wing collision boxes (and the struts, which also carry
    contype 2). Starts parked at ``park`` (well out of the way)."""
    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")
    px, py, pz = park
    body = ET.SubElement(worldbody, "body", name="obstacle", mocap="true", pos=f"{px} {py} {pz}")
    ET.SubElement(
        body, "geom", name="obstacle_pole", type="capsule",
        fromto=f"0 0 {-half_height} 0 0 {half_height}", size=str(radius),
        rgba=rgba, contype="4", conaffinity="2",
    )
    return _tostr(root)


# --------------------------------------------------------------------------- #
# Visual hummingbird skin
# --------------------------------------------------------------------------- #
# The rufous-hummingbird meshes (~29 MB: rufous_*.obj + rufous_diffuse.png) are
# not in this repo. They default to the sibling Tensegrity-Playground checkout;
# point BIRD_ASSETS_DIR, or a CLI's --bird-assets, elsewhere.
_SIBLING_BIRD = (Path(__file__).resolve().parents[2]
                 / "Tensegrity-Playground/templates/generated-joint/assets/bird")
BIRD_ASSETS_DIR = os.environ.get("BIRD_ASSETS_DIR") or (
    str(_SIBLING_BIRD) if _SIBLING_BIRD.is_dir() else None)

# ── skin TUNABLES (start = the TP values; retune for this rig from stills) ──
BODY_SCALE = 0.0058          # body/head/tail base mesh scale
BODY_WIDEN = 1.55            # extra lateral scale on the BODY so it wraps the struts; fades to 1 at the neck (_widened_body)
BODY_ALPHA = 0.20            # torso opacity (lower = more see-through to the joint)
TORSO_POS = (0.05, 0.0, 0.255)
TORSO_QUAT = (0.69412, 0.69412, 0.13492, -0.13492)
WING_QUAT_L = (0.5, 0.5, -0.5, 0.5)   # rufous L wing -> wing body axes (z span, y chord, x normal)
SKIN_CACHE = Path(tempfile.gettempdir()) / "avesbot_bird_skin"


def _feather_texture(assets_dir: str) -> Path:
    """A top view of the rufous L wing, cropped to its planform box (root at the bottom, leading edge left)
    and filled out to the box corners with the nearest feather colour. Rendered once per assets folder."""
    src = Path(assets_dir) / "rufous_lw_fd.obj"
    png = SKIN_CACHE / f"wing_feather_{src.stat().st_mtime_ns}.png"
    if png.exists():
        return png
    import mujoco
    from PIL import Image
    from scipy import ndimage

    m = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <visual><headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/><global offwidth="1200" offheight="4000"/></visual>
      <asset><texture name="t" type="2d" file="{assets_dir}/rufous_diffuse.png"/><material name="m" texture="t"/>
        <mesh name="w" file="{src}"/></asset>
      <worldbody><geom type="mesh" mesh="w" material="m" quat="{' '.join(map(str, WING_QUAT_L))}"/></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mid = m.geom_dataid[0]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ d.geom_xmat[0].reshape(3, 3).T + d.geom_xpos[0]
    lo, hi = v.min(0), v.max(0)
    width = 600
    height = round(width * (hi[2] - lo[2]) / (hi[1] - lo[1]))
    m.vis.global_.orthographic, m.vis.global_.fovy = 1, hi[2] - lo[2]    # orthographic: fovy is the image height
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]
    cam.distance, cam.azimuth, cam.elevation, cam.orthographic = 10 * (hi[2] - lo[2]), 180, 0, 1
    with mujoco.Renderer(m, height, width) as r:
        r.update_scene(d, cam)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(d, cam)
        wing = r.render()[:, :, 0] >= 0
    # Outside the silhouette: the nearest feather colour, blurred so the fill has no streaks.
    near = ndimage.distance_transform_edt(~wing, return_distances=False, return_indices=True)
    fill = ndimage.gaussian_filter(rgb[near[0], near[1]].astype(float), sigma=(25, 25, 0))
    SKIN_CACHE.mkdir(exist_ok=True)
    Image.fromarray(np.where(wing[..., None], rgb, fill).astype(np.uint8)).save(png)
    return png


def _feathered_wing(root: ET.Element, wing_geom: ET.Element, assets_dir: str) -> tuple[Path, Path]:
    """(obj, png): the simulated wing mesh of ``wing_geom`` with texture coordinates that stretch the feather
    image over its planform box, so the drawn wing has the simulated wing's outline exactly."""
    from morphology.geometry import quat_rotate
    from morphology.wing_geometry import _read_stl_triangles

    mesh = next(e for e in root.find("asset").findall("mesh") if e.get("name", Path(e.get("file")).stem) == wing_geom.get("mesh"))
    stl = Path(root.find("compiler").get("meshdir", "")) / mesh.get("file")
    tri = _read_stl_triangles(stl).reshape(-1, 3)
    quat = np.array([float(x) for x in wing_geom.get("quat").split()])
    body = quat_rotate(quat, tri.T).T + [float(x) for x in wing_geom.get("pos").split()]   # L wing body: z span, y chord
    lo, hi = body.min(0), body.max(0)
    uv = (body[:, 1:] - lo[1:]) / (hi[1:] - lo[1:])
    SKIN_CACHE.mkdir(exist_ok=True)
    key = zlib.crc32(f"{stl} {stl.stat().st_mtime_ns} {wing_geom.get('pos')} {wing_geom.get('quat')}".encode())
    obj = SKIN_CACHE / f"wing_{key:08x}.obj"
    with obj.open("w") as f:
        f.writelines(f"v {x} {y} {z}\n" for x, y, z in tri)
        f.writelines(f"vt {u} {w}\n" for u, w in uv)
        f.writelines(f"f {i}/{i} {i + 1}/{i + 1} {i + 2}/{i + 2}\n" for i in range(1, len(tri) + 1, 3))
    return obj, _feather_texture(assets_dir)


def _widened_body(assets_dir: str) -> Path:
    """The rufous body mesh, BODY_WIDEN times wider (its z axis) away from the head and unchanged where it meets the head, so the neck has no gap."""
    from scipy.spatial import cKDTree

    src, head = Path(assets_dir) / "rufous_body.obj", Path(assets_dir) / "rufous_head.obj"
    obj = SKIN_CACHE / f"body_{zlib.crc32(f'{src} {src.stat().st_mtime_ns} {BODY_WIDEN}'.encode()):08x}.obj"
    if obj.exists():
        return obj
    lines = src.read_text().splitlines()
    verts = lambda ls: np.array([ln.split()[1:4] for ln in ls if ln.startswith("v ")], float)
    v = verts(lines)
    far = np.clip(cKDTree(verts(head.read_text().splitlines())).query(v)[0] / (0.35 * np.ptp(v[:, 2])), 0, 1)
    v[:, 2] *= 1 + (BODY_WIDEN - 1) * far ** 2 * (3 - 2 * far)
    new = iter(v)
    SKIN_CACHE.mkdir(exist_ok=True)
    obj.write_text("\n".join("v {:.6g} {:.6g} {:.6g}".format(*next(new)) if ln.startswith("v ") else ln for ln in lines) + "\n")
    return obj


def add_visual_bird(xml: str, *, assets_dir: str | None = BIRD_ASSETS_DIR, body_scale: float = 1.0,
                    torso_pos=None) -> str:
    """Layer the rufous-hummingbird skin over the flying rig.

    A static, semi-transparent torso (body/head/tail) is parented to the
    ``airframe`` body so it flies with the mechanism while the joint shows
    through. Each wing keeps the simulated mesh and gets the rufous feathers as a
    texture, so the drawn wing has the simulated span and chord (the rufous wing
    mesh itself is 363 x 118 mm at its old scale; the simulated wings are
    231-280 mm long). The skin adds no mass: the wing's own geom stays, hidden,
    and carries the inertia. Must run AFTER to_airframe. Meshes are referenced by
    absolute path.
    """
    if assets_dir is None:
        raise ValueError("no bird skin meshes: set BIRD_ASSETS_DIR or pass --bird-assets")
    root = ET.fromstring(xml)
    asset = root.find("asset")
    k = BODY_SCALE * body_scale                        # body_scale / torso_pos: fit the torso to a smaller bird
    scale = f"{k} {k} {k}"
    ET.SubElement(asset, "texture", name="rufous_tex", type="2d",
                  file=f"{assets_dir}/rufous_diffuse.png")
    for name, file in (
        ("bird_body", _widened_body(assets_dir)),
        ("bird_head", f"{assets_dir}/rufous_head.obj"),
        ("bird_tail", f"{assets_dir}/rufous_tail.obj"),
    ):
        ET.SubElement(asset, "mesh", name=name, file=str(file), scale=scale)
    ET.SubElement(asset, "material", name="bird_body_mat", texture="rufous_tex",
                  rgba=f"1 1 1 {BODY_ALPHA}", specular="0.2", shininess="0.3")
    ET.SubElement(asset, "material", name="bird_mat", texture="rufous_tex",
                  rgba="1 1 1 1", specular="0.2", shininess="0.3")

    airframe = next((b for b in root.iter("body") if b.get("name") == AIRFRAME_BODY), None)
    if airframe is None:
        raise ValueError("add_visual_bird must run after to_airframe (no airframe body)")
    torso = ET.SubElement(airframe, "body", name="visual_torso",
                          pos=" ".join(map(str, TORSO_POS if torso_pos is None else torso_pos)),
                          quat=" ".join(map(str, TORSO_QUAT)))
    # The skin is COSMETIC: an explicit tiny inertial makes MuJoCo ignore the
    # mesh-derived mass (the body/head/tail meshes at default density weigh ~2.3 kg,
    # which would sink the 73 g bird). Without this the skinned rig is dead weight.
    ET.SubElement(torso, "inertial", pos="0 0 0", mass="1e-6", diaginertia="1e-9 1e-9 1e-9")
    for gname, mesh, mat in (
        ("bird_body_geom", "bird_body", "bird_body_mat"),
        ("bird_head_geom", "bird_head", "bird_mat"),
        ("bird_tail_geom", "bird_tail", "bird_mat"),
    ):
        ET.SubElement(torso, "geom", name=gname, type="mesh", mesh=mesh, material=mat,
                      contype="0", conaffinity="0", group="2")

    # Feather the two wing.stl geoms (L then R in document order; R is the same mesh, turned over).
    wings = [(b, g) for b in root.iter("body") for g in b.findall("geom") if g.get("mesh") == "wing"]
    if len(wings) != 2:
        raise ValueError(f"expected 2 wing.stl geoms, found {len(wings)}")
    obj, png = _feathered_wing(root, wings[0][1], assets_dir)
    ET.SubElement(asset, "texture", name="bird_wing_tex", type="2d", file=str(png))
    ET.SubElement(asset, "material", name="bird_wing_mat", texture="bird_wing_tex",
                  rgba="1 1 1 1", specular="0.2", shininess="0.3")
    ET.SubElement(asset, "mesh", name="bird_wing", file=str(obj))
    for body, g in wings:
        ET.SubElement(body, "geom", name=f"{body.get('name')}_feathers", type="mesh", mesh="bird_wing", material="bird_wing_mat", pos=g.get("pos"), quat=g.get("quat"),
                      mass="0", contype="0", conaffinity="0", group="2")
        g.attrib.pop("material", None)
        g.set("rgba", "0 0 0 0")
    return _tostr(root)


def _tostr(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


if __name__ == "__main__":
    # Self-check: the transforms produce a scene MuJoCo can load, with a single
    # airframe freejoint that swallowed the welded bodies (mobile struts stay free).
    import tempfile
    from pathlib import Path

    import mujoco
    import numpy as np

    from compile_tg import compile_tg
    from design_paths import DEFAULT_HUMMER_TG

    with tempfile.TemporaryDirectory() as tmp:
        xml = compile_tg(DEFAULT_HUMMER_TG, Path(tmp) / "scene.xml").read_text()

    flying = to_airframe(xml)
    m = mujoco.MjModel.from_xml_string(flying)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, AIRFRAME_BODY)
    assert bid > 0, "airframe body missing"
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, AIRFRAME_FREEJOINT)
    assert jid >= 0 and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
    # The whole bird (airframe + the tendon-held mobile struts) fits the flight budget.
    weight = float(m.body_mass.sum()) * 9.81
    lo, hi = FLIGHT_WEIGHT_RANGE_N
    assert lo <= weight <= hi, f"free-flight weight {weight * 1e3:.0f} mN outside {lo * 1e3:.0f}-{hi * 1e3:.0f}"
    # Mobile struts still float independently: 3 freejoints total (airframe + L,R).
    n_free = int((m.jnt_type == mujoco.mjtJoint.mjJNT_FREE).sum())
    assert n_free == 3, n_free

    full = enable_wing_collision(add_mocap_obstacle(flying))
    m2 = mujoco.MjModel.from_xml_string(full)
    assert mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_pole") >= 0
    assert mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "L_wing_collision") >= 0
    print("flying.py self-check OK: airframe + obstacle + wing collision load")

    # Ceiling: mocap (so it can be positioned at runtime) and it must pair with
    # the wing plates ONLY -- if the masks let the body through, the bird would
    # belly-flop into it instead of clipping a wingtip.
    ceil = enable_wing_collision(add_ceiling(flying))
    m4 = mujoco.MjModel.from_xml_string(ceil)
    cg = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, "ceiling_slab")
    assert cg >= 0 and m4.body_mocapid[m4.geom_bodyid[cg]] >= 0, "ceiling must be mocap"
    hits = sorted(
        mujoco.mj_id2name(m4, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in range(m4.ngeom)
        if (m4.geom_contype[g] & m4.geom_conaffinity[cg])
        or (m4.geom_contype[cg] & m4.geom_conaffinity[g])
    )
    assert hits == ["L_wing_collision", "R_wing_collision"], hits
    print("  + ceiling loads, collides with the wing plates only")

    # Poles: same mask contract as the ceiling, checked the same way. A pole that
    # quietly stopped pairing with the wing plates would render as the wing
    # sailing straight through it, which is the one failure this demo cannot have.
    m5 = mujoco.MjModel.from_xml_string(enable_wing_collision(add_poles(flying, ("p1", "p2"))))
    for name in ("p1", "p2"):
        pg = mujoco.mj_name2id(m5, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom")
        assert pg >= 0 and m5.body_mocapid[m5.geom_bodyid[pg]] >= 0, "poles must be mocap"
        assert sorted(
            mujoco.mj_id2name(m5, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in range(m5.ngeom)
            if (m5.geom_contype[g] & m5.geom_conaffinity[pg])
            or (m5.geom_contype[pg] & m5.geom_conaffinity[g])
        ) == ["L_wing_collision", "R_wing_collision"], f"{name} pairs with the wrong geoms"
    print("  + poles load, collide with the wing plates only")

    # The collision box must COVER the visual wing. When it didn't, the wing mesh
    # sailed straight through the ceiling while the collision geom stopped short.
    for side in "LR":
        wb = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wing")
        cg2 = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_wing_collision")
        lo = m4.geom_pos[cg2] - m4.geom_size[cg2]
        hi = m4.geom_pos[cg2] + m4.geom_size[cg2]
        meshes = [g for g in range(m4.ngeom)
                  if m4.geom_bodyid[g] == wb and m4.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        assert meshes, f"no {side} wing mesh to check against"
        for g in meshes:
            mid = m4.geom_dataid[g]
            v = m4.mesh_vert[m4.mesh_vertadr[mid]: m4.mesh_vertadr[mid] + m4.mesh_vertnum[mid]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, m4.geom_quat[g])
            pts = v @ rot.reshape(3, 3).T + m4.geom_pos[g]
            assert (pts.min(axis=0) >= lo - 1e-6).all() and (pts.max(axis=0) <= hi + 1e-6).all(), (
                f"{side} wing mesh sticks out of its collision box: "
                f"mesh {np.round(pts.min(axis=0), 4)}..{np.round(pts.max(axis=0), 4)} "
                f"vs box {np.round(lo, 4)}..{np.round(hi, 4)}")
    print("  + wing collision boxes cover the wing meshes")

    if BIRD_ASSETS_DIR and Path(BIRD_ASSETS_DIR).is_dir():
        m3 = mujoco.MjModel.from_xml_string(add_visual_bird(flying))
        assert mujoco.mj_name2id(m3, mujoco.mjtObj.mjOBJ_BODY, "visual_torso") >= 0
        assert mujoco.mj_name2id(m3, mujoco.mjtObj.mjOBJ_MATERIAL, "bird_body_mat") >= 0
        # The skin must not change the wing: same mass and inertia, and feathers with the simulated outline.
        def planform(model, g):
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            pts = v @ rot.reshape(3, 3).T + model.geom_pos[g]
            return np.r_[pts.min(axis=0), pts.max(axis=0)]
        for side in "LR":
            wb = m.body(f"{side}_wing").id
            assert m3.body_mass[wb] == m.body_mass[wb] and (m3.body_inertia[wb] == m.body_inertia[wb]).all()
            sim_wing = next(g for g in range(m.ngeom)
                            if m.geom_bodyid[g] == wb and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
            feathers = m3.geom(f"{side}_wing_feathers").id
            assert np.abs(planform(m3, feathers) - planform(m, sim_wing)).max() < 1e-9, f"{side} feathers off the wing"
        print("  + visual bird skin loads; feathered wings keep the simulated outline, mass and inertia")
    else:
        print(f"  (skin skipped: BIRD_ASSETS_DIR={BIRD_ASSETS_DIR!r} is not a folder)")
