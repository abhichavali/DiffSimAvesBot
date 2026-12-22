"""Emit the MuJoCo MJCF scene from a compiled morphology.

Scene, defaults, the two shoulders (strut bodies, the hummer's plate wing, the
crank disks), structural and motor tendons, and the crank velocity motors. For
an eagle (a `bones:` wing) the bone wing, cable pins, wrist net, cables and bone
servos come from emit_eagle, called where they sit in the element order.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict

import numpy as np

from morphology import emit_eagle
from morphology.compiled import CompiledDisk, CompiledMorphology, CompiledShoulder
from morphology.geometry import quat_from_euler_xyz, world_node
from morphology.mjcf_parts import (
    STRUCTURAL_TENDON_COLORS,
    color_to_rgba,
    hex_to_rgba,
    springlength,
    strut_body,
    structural_tendon,
    vec2,
    vec3,
)
from morphology.motor_tendons import MotorTendonRange
from morphology.tendon_net import anchor_node_name, resolve_material_props
from morphology.wing_geometry import load_wing_geometry, wing_mesh_pose

MATPLOTLIB_BLUE_RGBA = "0.12156862745098039 0.4666666666666667 0.7058823529411765 1"
MATPLOTLIB_ORANGE_RGBA = "1.0 0.4980392156862745 0.054901960784313725 1"


def emit_mjcf(
    compiled: CompiledMorphology,
    motor_tendon_ranges: Dict[str, MotorTendonRange] | None = None,
    color_structural_tendons: bool = False,
) -> str:
    morph = compiled.morph
    root = ET.Element("mujoco", model=morph.name)

    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        meshdir=morph.world.meshdir,
        autolimits="true",
    )
    ET.SubElement(
        root,
        "option",
        gravity=vec3(morph.world.gravity),
        timestep=str(morph.world.timestep),
        integrator=morph.world.integrator,
    )
    _add_visual(root)
    _add_assets(root, morph)
    _add_defaults(root, morph)
    worldbody = ET.SubElement(root, "worldbody")
    _emit_scene_environment(worldbody)

    for shoulder in compiled.shoulders:
        _emit_shoulder(worldbody, shoulder, morph)
    place = morph.placement
    if place.payload_mass > 0:   # welded to the world on the bench; flying.to_airframe carries it in the airframe
        payload = ET.SubElement(worldbody, "body", name="payload",
                                pos=vec3([place.payload_x, 0.0, place.mount_height - place.payload_drop]))
        ET.SubElement(payload, "geom", name="payload_box", type="box", mass=str(place.payload_mass),
                      size=vec3([place.payload_lx / 2, place.payload_ly / 2, place.payload_lz / 2]),
                      rgba="0.2 0.2 0.22 1", contype="0", conaffinity="0", group="2")
        if place.board_mass > 0:
            ET.SubElement(payload, "geom", name="payload_box_top", type="box", mass=str(place.board_mass),
                          pos=vec3([place.board_x - place.payload_x, 0.0, place.payload_drop - place.board_drop]),
                          size=vec3([place.board_lx / 2, place.board_ly / 2, place.board_lz / 2]),
                          rgba="0.1 0.35 0.2 1", contype="0", conaffinity="0", group="2")

    _add_tendons(root, compiled, motor_tendon_ranges, color_structural_tendons)
    _add_actuators(root, compiled)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _add_visual(parent: ET.Element) -> None:
    visual = ET.SubElement(parent, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3", specular="0 0 0")
    ET.SubElement(visual, "rgba", haze="0.15 0.25 0.35 1")
    # offwidth/offheight raise the offscreen framebuffer above MuJoCo's 640x480
    # default so the headless Renderer (src/demos/render_*.py, view_eagle --gif) can render
    # up to 1080p without "Image width > framebuffer width" errors.
    ET.SubElement(
        visual, "global", azimuth="160", elevation="-20", offwidth="1920", offheight="1080"
    )


def _add_assets(root: ET.Element, morph) -> None:
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.3 0.5 0.7",
        rgb2="0 0 0",
        width="512",
        height="3072",
    )
    ET.SubElement(
        asset,
        "texture",
        type="2d",
        name="groundplane",
        builtin="checker",
        mark="edge",
        rgb1="0.2 0.3 0.4",
        rgb2="0.1 0.2 0.3",
        markrgb="0.8 0.8 0.8",
        width="300",
        height="300",
    )
    ET.SubElement(
        asset,
        "material",
        name="groundplane",
        texture="groundplane",
        texuniform="true",
        texrepeat="5 5",
        reflectance="0.2",
    )
    if morph.wing.bones is None:
        ET.SubElement(asset, "mesh", file=morph.wing.mesh_file)
        ET.SubElement(asset, "material", name="wing_material", rgba="0.615686 0.811765 0.929412 1")


def _emit_scene_environment(worldbody: ET.Element) -> None:
    """Floor + directional light (matches legacy autogenerated_scene wrapper)."""
    ET.SubElement(worldbody, "light", pos="0 0 3.5", dir="0 0 -1", directional="true")
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.05",
        pos="0 0 0",
        material="groundplane",
    )


def _add_defaults(root: ET.Element, morph) -> None:
    default_el = ET.SubElement(root, "default")
    sj = ET.SubElement(default_el, "default", {"class": "shoulder-joint"})
    ET.SubElement(sj, "joint", frictionloss="0.1", armature="0.005")
    vis = ET.SubElement(sj, "default", {"class": "visual"})
    ET.SubElement(vis, "geom", type="mesh", contype="0", conaffinity="0", group="2")
    col = ET.SubElement(sj, "default", {"class": "collision"})
    ET.SubElement(col, "geom", group="3")
    td = morph.tendons.defaults
    string_def = ET.SubElement(default_el, "default", {"class": "string"})
    ET.SubElement(string_def, "tendon", width=str(td.width), rgba="0.8 0.2 0.2 1",
                  limited="true" if morph.tendons.limited else "false")


def _emit_shoulder(worldbody: ET.Element, shoulder: CompiledShoulder, morph) -> None:
    mobile_el = strut_body(worldbody, shoulder.mobile_body, shoulder.mobile_geom,
                           shoulder.mobile_pos, shoulder.mobile_quat, free=True)
    strut_body(worldbody, shoulder.fixed_body, shoulder.fixed_geom,
               shoulder.fixed_pos, shoulder.fixed_quat, free=False)
    if morph.wing.bones is None:
        _emit_wing(mobile_el, shoulder, morph)
    else:
        emit_eagle.emit_bone_wing(mobile_el, shoulder, morph, worldbody)
    for disk_name, disk in shoulder.disks.items():
        _emit_crank_disk(worldbody, disk_name, disk, morph)


def _emit_wing(parent: ET.Element, shoulder: CompiledShoulder, morph) -> None:
    """The hummer's flat plate wing on its pitch hinge, with the aero blade sites."""
    scale = morph.world.scale
    rod = morph.wing.rod_length * scale
    arm = morph.wing.mount_arm * scale
    pitch = morph.wing.pitch
    prefix = shoulder.side
    # The pitch-mount arms (T-pose) hook the wing at (±arm, mount_z); the mesh pose
    # (and so the aero strips measured from it) is wing_geometry's.
    mesh_pos, mesh_quat = wing_mesh_pose(morph, prefix)
    mount_z = mesh_pos[2]

    wing = ET.SubElement(
        parent,
        "body",
        name=f"{prefix}_wing",
        pos=vec3(shoulder.mobile_geom.midpoint),
        childclass="shoulder-joint",
        quat="1.0 0.0 0.0 0.0",
    )
    # Wing-body frame (verified numerically): +z = span, laterally outboard for
    # both sides (the mesh long axis); ±y = world down (+y on L, -y on R); the
    # stroke sweeps about world-vertical. Pitch must rotate about the SPAN, so
    # the hinge is body z (mirror-signed so +q is the same world sense L/R).
    pitch_axis = "0.0 0.0 1.0" if prefix == "L" else "0.0 0.0 -1.0"
    ET.SubElement(
        wing,
        "joint",
        name=f"{prefix}_wing_pitch",
        type="hinge",
        axis=pitch_axis,
        limited="true",
        range=vec2(pitch.range_rad),
        springref=str(pitch.rest_rad),
        # Passively free: one-sided pitch deadbands are applied at runtime.
        stiffness="0",
        damping="0",
        # Override the shoulder-joint class default (frictionloss=0.1): 0.1 N m
        # of dry friction is ~100x the aero pitch torque of the 0.135 g wing and
        # stiction-locks the hinge (wings park at arbitrary leans).
        frictionloss="0",
        armature=str(pitch.armature),
        ref=str(pitch.initial_rad),
    )
    # The blade-element model (runtime/aero.py) is expressed in the root-SITE frame
    # with span along -y (strips at y<0... lever=[0,-r,0]), chord along z, and
    # the pitching moment about y. The site quat maps that convention onto the
    # body: y_site = -z_body (span), x_site/z_site in the chord/normal plane.
    # Without it the model's pitching moment lands perpendicular to the hinge
    # and the pitch DOF receives identically zero. BOTH sides use the same
    # body-frame quat: the aerodynamics() _SIDE_SIGNS tables (cof etc.)
    # carry the full mirror, so giving R a mirrored frame double-mirrors and
    # produces exactly anti-symmetric pitch torque (tau_qR = -tau_qL, wings
    # lock into opposite leans) — verified against hand-computed flat-plate
    # weathervane signs for translation and rotation stroke kinematics.
    root_quat = "0.70710678 -0.70710678 0.0 0.0"
    ET.SubElement(
        wing,
        "site",
        name=f"{prefix}_wing_Root_Site",
        type="sphere",
        pos="0 0 0",
        quat=root_quat,
        size="0.006",
        rgba="1.0 1.0 0.0 1",
        group="3",
    )
    ET.SubElement(
        wing,
        "geom",
        name=f"{prefix}_wing_pitch_rod",
        type="cylinder",
        fromto=f"0 0 0 0 0 {rod}",
        size="0.0025",
        mass="6e-06",
        rgba="0.95 0.45 0.1 1",
        **{"class": "visual", "contype": "0", "conaffinity": "0", "group": "2"},
    )
    y_sign = 1.0 if prefix == "L" else -1.0
    ET.SubElement(
        wing,
        "geom",
        name=f"{prefix}_wing_pitch_mount",
        type="capsule",
        fromto=f"0 0 {rod} 0 {y_sign * arm} {mount_z}",
        size="0.0016",
        mass="5e-06",
        rgba="0.95 0.45 0.1 1",
        **{"class": "visual", "contype": "0", "conaffinity": "0", "group": "2"},
    )
    ET.SubElement(
        wing,
        "geom",
        name=f"{prefix}_wing_mount_hub",
        type="sphere",
        pos=f"0 {y_sign * arm} {mount_z}",
        size="0.0026",
        mass="4e-06",
        rgba="0.95 0.45 0.1 1",
        contype="0",
        conaffinity="0",
        group="2",
    )
    mesh_attrs = {
        "type": "mesh",
        "mesh": "wing",
        "material": "wing_material",
        "pos": " ".join(str(x) for x in mesh_pos),
        "quat": " ".join(str(x) for x in mesh_quat),
        # Explicit mass: without it the STL takes MuJoCo's default density
        # (1000 kg/m^3 -> ~17.7 g) and the wing is ~140x over its real
        # 0.13-0.14 g, burying aero pitch torques under inertia.
        "mass": str(morph.wing.mass),
    }
    # Visual-only: the wing carries no collision geom. The flapper never contacts
    # anything, and a mesh collider forces MJX onto its slow/inaccurate convex-mesh
    # path (and gives the worst contact gradients for autodiff).
    ET.SubElement(wing, "geom", **{**mesh_attrs, "class": "visual", "group": "2"})

    # Blade strip sites sit on the span (= hinge) axis at the strip centres the
    # blade-element model uses for its levers: the mesh root plus (i+0.5)/N of the
    # mesh span, measured from the root site (on the hinge), unscaled.
    num_blades = morph.wing.aero.blades
    geometry = load_wing_geometry(morph)
    blade_span = geometry.length / num_blades
    for blade_index in range(num_blades):
        pos_z = geometry.root_offset + (blade_index + 0.5) * blade_span
        t = 0.5 if num_blades == 1 else blade_index / (num_blades - 1)
        red = 1.0 - t
        green = 0.25 + 0.5 * (1.0 - abs(2.0 * t - 1.0))
        blue = t
        ET.SubElement(
            wing,
            "site",
            name=f"{prefix}_wing_aero_blade_{blade_index + 1:02d}",
            type="sphere",
            pos=f"0 0 {pos_z}",
            size="0.006",
            rgba=f"{red:.3f} {green:.3f} {blue:.3f} 1",
            group="3",
        )


def _emit_crank_disk(parent: ET.Element, disk_name: str, disk: CompiledDisk, morph) -> None:
    spec = morph.motors.disk
    disk_rgba = MATPLOTLIB_BLUE_RGBA if disk_name.endswith("_t1") else MATPLOTLIB_ORANGE_RGBA
    pillar = ET.SubElement(
        parent,
        "body",
        name=f"{disk_name}_pillar",
        pos=vec3(disk.pillar_pos),
    )
    ET.SubElement(
        pillar,
        "inertial",
        pos="0 0 0.11",
        mass="0.1",
        fullinertia="1e-4 1e-4 1e-4 0 0 0",
    )
    ET.SubElement(
        pillar,
        "geom",
        name=f"{disk_name}_pillar_geom",
        type="cylinder",
        size=f"{spec.pillar_radius} {spec.pillar_height / 2}",
        pos=f"0 0 {spec.pillar_height / 2}",
        rgba="0.4 0.4 0.4 0.8",
        contype="0",
        conaffinity="0",
        group="2",
    )
    euler = disk.euler
    disk_body = ET.SubElement(
        pillar,
        "body",
        name=f"{disk_name}_disk",
        pos=f"0 0 {spec.pillar_height}",
        euler=vec3(euler),
    )
    ET.SubElement(
        disk_body,
        "joint",
        name=f"{disk_name}_disk_hinge",
        type="hinge",
        axis="0 0 1",
        damping=str(spec.damping),
        armature=str(spec.armature),
    )
    ET.SubElement(
        disk_body,
        "inertial",
        pos=f"0 0 {-spec.drop}" if spec.drop else "0 0 0",
        mass="0.005",
        fullinertia="1e-6 2e-6 1e-6 0 0 0" if spec.inertia is None else f"{spec.inertia / 2} {spec.inertia / 2} {spec.inertia} 0 0 0",
    )
    ET.SubElement(
        disk_body,
        "geom",
        name=f"{disk_name}_disk_geom",
        type="cylinder",
        size=f"{spec.radius} {spec.disk_half_height}",
        **({"pos": f"0 0 {-spec.drop}"} if spec.drop else {}),
        rgba=disk_rgba,
        contype="0",
        conaffinity="0",
        group="2",
    )
    rim = disk.rim_pos
    # If the tendon pin sits past the disk rim (crank_throw > radius), draw a rigid
    # crank arm from the hinge axis out to the pin so the lever is physical.
    pin_r = float(np.linalg.norm(rim[:2]))
    if pin_r > spec.radius + 1e-6:
        ET.SubElement(
            disk_body,
            "geom",
            name=f"{disk_name}_crank_arm",
            type="capsule",
            fromto=f"0 0 0 {rim[0]} {rim[1]} {rim[2]}",
            size="0.0025",
            rgba=disk_rgba,
            contype="0",
            conaffinity="0",
            group="2",
        )
    ET.SubElement(
        disk_body,
        "site",
        name=f"crank_disks_{disk_name}",
        pos=vec3(rim),
        size="0.002",
        rgba=disk.rim_rgba,
        group="3",
    )
    if morph.wing.bones is not None and morph.wing.bones.cables is not None:
        emit_eagle.add_cable_pin(disk_body, disk_name, morph.wing.bones.cables)


def _add_tendons(
    root: ET.Element,
    compiled: CompiledMorphology,
    motor_tendon_ranges: Dict[str, MotorTendonRange] | None,
    color_structural_tendons: bool,
) -> None:
    morph = compiled.morph
    tendon_el = ET.SubElement(root, "tendon")

    for shoulder in compiled.shoulders:
        prefix = shoulder.side
        for index, (edge, length) in enumerate(zip(shoulder.structural_edges, shoulder.tendon_lengths)):
            m_node = anchor_node_name(edge.mobile)
            f_node = anchor_node_name(edge.fixed)
            name = f"{prefix}_{m_node}_to_{f_node}"
            stiff, damp, pret, color = resolve_material_props(morph.tendons, edge)
            if name in morph.tendons.individual_overrides:
                mat = morph.tendons.individual_overrides[name]
                stiff = mat.stiffness if mat.stiffness is not None else stiff
                damp = mat.damping if mat.damping is not None else damp
                pret = mat.pretension if mat.pretension is not None else pret
                color = mat.color if mat.color is not None else color
            # Debug palette overrides the per-tendon color when requested.
            rgba = hex_to_rgba(STRUCTURAL_TENDON_COLORS[index]) if color_structural_tendons else color_to_rgba(color)
            structural_tendon(tendon_el, name, length, stiff, damp, pret, rgba,
                              f"{shoulder.mobile_body}_{m_node}", f"{shoulder.fixed_body}_{f_node}",
                              pull_only=morph.tendons.pull_only)

        if morph.wing.bones is not None:
            emit_eagle.add_tendons(tendon_el, shoulder, morph, color_structural_tendons)

        for foot in morph.motors.feet:
            st = foot.station
            # Disk t{st} keeps its own rim/hinge but its tendon attaches to the
            # opposite foot anchor (t1<->t4 within the wing).
            anchor = 4 if st == 1 else 1
            name = f"{prefix}_motor_t{st}"
            if motor_tendon_ranges is None:  # the probe: a park-length limit, no spring
                attrs = {
                    "name": name,
                    "class": "string",
                    "range": f"0.0 {_park_length(shoulder, st, anchor, morph)}",
                    "solreflimit": vec2(morph.motors.disk.solreflimit),
                }
            else:
                r = motor_tendon_ranges[name]
                attrs = {
                    "name": name,
                    "class": "string",
                    "range": f"{r.l_min} {r.l_max}",
                    "stiffness": str(morph.motors.tendon_stiffness),
                    "damping": str(morph.motors.tendon_damping),
                    "springlength": springlength(r.springlength, morph.tendons.pull_only),
                }
            spatial = ET.SubElement(tendon_el, "spatial", **attrs)
            ET.SubElement(spatial, "site", site=f"{shoulder.mobile_body}_motor_t{anchor}")
            ET.SubElement(spatial, "site", site=f"crank_disks_{prefix}_t{st}")


def _park_length(shoulder: CompiledShoulder, station: int, anchor: int, morph) -> float:
    """Motor-tendon length with the crank parked, from the anchor to the disk's pin."""
    foot_world = world_node(shoulder.mobile_geom.nodes[f"motor_t{anchor}"], shoulder.mobile_pos, shoulder.mobile_quat)
    disk = shoulder.disks[f"{shoulder.side}_t{station}"]
    hub = np.asarray(disk.pillar_pos, dtype=float) + [0.0, 0.0, morph.motors.disk.pillar_height]
    rim_world = world_node(np.asarray(disk.rim_pos, dtype=float), hub, quat_from_euler_xyz(disk.euler))
    return float(np.linalg.norm(foot_world - rim_world))


def _add_actuators(root: ET.Element, compiled: CompiledMorphology) -> None:
    spec = compiled.morph.motors.disk
    feet = compiled.morph.motors.feet
    ref_station = feet[0].station
    act = ET.SubElement(root, "actuator")
    for shoulder in compiled.shoulders:
        prefix = shoulder.side
        for foot in feet:
            st = foot.station
            attrs = {
                "name": f"{prefix}_motor_t{st}",
                "joint": f"{prefix}_t{st}_disk_hinge",
                "kv": str(spec.kv),
                "ctrlrange": vec2(spec.ctrlrange),
            }
            # Crank phasing is baked into the actuator transmission so every drive
            # site (viewer, optimizer, validation) is consistent under one uniform
            # velocity command:
            #   - R shoulder is the Y-mirror of L -> gear -1 (+ctrl = L world motion).
            #   - the non-reference foot ALWAYS counter-rotates (gear -1) so the two
            #     cranks oppose and give the full reciprocating stroke.
            # crank_phase_lag is a crank-angle phase
            # lag applied to the t4 cranks at init (see runtime.crank).
            gear = -1.0 if prefix == "R" else 1.0
            if st != ref_station:
                gear *= -1.0
            if gear != 1.0:
                attrs["gear"] = f"{gear:.6g}"
            ET.SubElement(act, "velocity", **attrs)
    if compiled.morph.wing.bones is not None:
        emit_eagle.add_bone_servos(act, compiled)
