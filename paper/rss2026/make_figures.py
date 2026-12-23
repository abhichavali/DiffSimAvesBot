#!/usr/bin/env python3
"""Draw the RSS 2026 abstract's figures into paper/rss2026/figs/.

    PYTHONPATH=src uv run python paper/rss2026/make_data.py       # once: simulate wingbeat.npz / joint.npz / tendons.npz / loads.npz / flight.npz
    PYTHONPATH=src uv run python paper/rss2026/make_figures.py [model] [wingbeat] [tendons] [loads] [results]

``results`` also reads search.npz (every candidate of the opt/mini/vec_search.py runs that led to free-mini4) and learning.npz
(validation of the opt/mini/vec_learn.py runs from zero), packed from run logs that are not committed.
"""
import math
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
FIGS = Path(__file__).resolve().parent / "figs"
DATA = FIGS / "data"
DESIGN = ROOT / os.environ.get("DESIGN", "designs/hummer/free-mini4")

BLUE, ORANGE, GREEN, RED, PURPLE, SKY, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#555555"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "lines.linewidth": 1.0, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 400})
COL, FULL = 3.45, 7.1          # IEEEtran column / text width [in]


def tag(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------------------------------------- Fig. 1: the model
def feathered(outdoors=False):
    """(model, joint scale, wing geometry, wing tips at a qpos) of the free bird in its hummingbird skin, flying.add_visual_bird, on white: the wings have the
    simulated outline. Needs the rufous meshes (flying.BIRD_ASSETS_DIR). Each motor is drawn as a can under its crank disk. ``outdoors``: a sky and a checkered floor (for videos)."""
    import flying
    from morphology.compile import compile_file
    from morphology.tg_parser import load_morphology
    from morphology.wing_geometry import load_wing_geometry

    tg = DESIGN / "shoulder.tg"
    # The skin constants in flying.py fit free-fast (hinges 132.5 mm apart, hinge midpoint (47.2, 0, 261.8) mm in the
    # airframe): scale the torso by the hinge separation and keep it at the same place relative to the hinges.
    plain = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(tg)))
    pd_ = mujoco.MjData(plain); mujoco.mj_forward(plain, pd_)
    hinge = [pd_.xpos[plain.body(f"{s}_wing").id] - pd_.xpos[plain.body("airframe").id] for s in "LR"]
    # Two scales against free-fast: kj for the joint (the design's strut scale / 0.4) and k for the skin (the geometric
    # mean of the wing span ratio and kj, so the torso still wraps the joint and fits the wings).
    wg = load_wing_geometry(load_morphology(tg))
    rest = [pd_.xpos[plain.body(f"{s}_wing").id] + pd_.xmat[plain.body(f"{s}_wing").id].reshape(3, 3)[:, 2]
            * (wg.root_offset + wg.length) for s in "LR"]
    kj = float(re.search(r"^\s*scale\s*=\s*([0-9.]+)", tg.read_text(), re.M).group(1)) / 0.4
    k = math.sqrt(float(np.linalg.norm(rest[0] - rest[1])) / 0.7061 * kj)
    small = kj < 1                 # the small bird: a larger skin set lower and forward, so the wings sit at its shoulders
    k *= 1.15 if small else 1.0
    torso = (hinge[0] + hinge[1]) / 2 + k * (np.array(flying.TORSO_POS) - np.array([0.0472, 0.0, 0.2618]))
    torso = torso + (np.array([0.008, 0.0, -0.013]) if small else 0.0)
    root = flying.ET.fromstring(flying.add_visual_bird(flying.shrink_pillar_visual(
        flying.to_airframe(compile_file(tg)), stub=0.022 * kj), body_scale=k, torso_pos=tuple(torso)))
    world = root.find("worldbody")
    floor = next(g for g in world.findall("geom") if g.get("name") == "floor")
    if outdoors:
        E = flying.ET.SubElement; a = root.find("asset")
        E(a, "texture", name="turf", type="2d", builtin="checker", rgb1="0.62 0.70 0.60", rgb2="0.55 0.63 0.54", width="512", height="512")
        E(a, "material", name="turf", texture="turf", texrepeat="4 4", texuniform="true", specular="0", shininess="0")
        floor.attrib.pop("rgba", None); floor.set("material", "turf"); floor.set("size", "60 60 0.1"); floor.set("pos", "0 0 -0.35")
    else:
        world.remove(floor)
    for t in root.find("asset").findall("texture"):
        if t.get("type") == "skybox":
            t.set("builtin", "gradient" if outdoors else "flat"); t.set("rgb1", "0.93 0.96 1" if outdoors else "1 1 1"); t.set("rgb2", "0.60 0.76 0.93" if outdoors else "1 1 1")
    m = mujoco.MjModel.from_xml_string(flying.ET.tostring(root, encoding="unicode"))
    W, H = 2400, 1800
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    for g in range(m.ngeom):
        if m.geom(g).name.endswith("_pillar_geom"):                 # the motor: a 12 mm can
            m.geom_size[g, 0] = 0.006 * kj
            m.geom_rgba[g] = (0.22, 0.22, 0.25, 1)
    flying.restyle_small(m, kj, payload_rgba=(0, 0, 0, 0))                                    # wing mount, crank arms, disk thickness, battery box
    d = mujoco.MjData(m)

    def tips(q):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        return [d.xpos[m.body(f"{s}_wing").id] + d.xmat[m.body(f"{s}_wing").id].reshape(3, 3)[:, 2]
                * (wg.root_offset + wg.length) for s in "LR"]

    def shot(lookat, dist, az, el, alpha):
        """The bird as posed in d: the image, and the pixel of a point."""
        mujoco.mj_forward(m, d)
        m.mat_rgba[m.material("bird_body_mat").id, 3] = alpha
        with mujoco.Renderer(m, H, W) as r:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            r.update_scene(d, cam)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            rgb = r.render().copy()
        a, e = math.radians(az), math.radians(el)
        fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        pos, f = np.asarray(lookat) - dist * fwd, H / 2 / math.tan(math.radians(m.vis.global_.fovy) / 2)

        def px(p):
            q = np.asarray(p) - pos
            return W / 2 + f * (q @ right) / (q @ fwd), H / 2 - f * (q @ up) / (q @ fwd)
        return rgb, px
    return m, d, kj, wg, tips, shot


def bird_row(ax, poses, az, el, labels, gap=0.02):
    """The feathered bird at each qpos in ``poses``, side by side at one scale and height (aligned at the center of mass), each above its label."""
    m, d, *_, tips, shot = feathered(); cuts, x = [], 0
    for q in poses:
        tips(q); mujoco.mj_forward(m, d)
        rgb, _ = shot(d.subtree_com[0].copy(), 0.36, az, el, 1.0); xs = np.nonzero((rgb < 250).any((0, 2)))[0]; cuts.append(rgb[:, xs.min():xs.max() + 1])
    ys = np.nonzero(np.any([(c < 250).any((1, 2)) for c in cuts], 0))[0]; h = np.ptp(ys) + 1
    pad = np.full((h, int(gap * sum(c.shape[1] for c in cuts)), 3), 255, np.uint8); row = []
    for c, s in zip(cuts, labels):
        ax.text(x + c.shape[1] / 2, h * 1.03, s, ha="center", va="top", fontsize=6.2); x += c.shape[1] + pad.shape[1]; row += [c[ys.min():ys.max() + 1], pad]
    ax.imshow(np.concatenate(row[:-1], 1), interpolation="antialiased"); ax.set_ylim(h * 1.03, 0); ax.axis("off")


def model():
    """The feathered bird at the widest pose of its hover wingbeat, and the left shoulder seen through the body."""
    m, d, kj, wg, tips, shot = feathered()
    span = lambda q: np.linalg.norm(np.subtract(*tips(q)))
    tips = tips(max(np.load(DATA / "wingbeat.npz")["poses0"], key=span)); mujoco.mj_forward(m, d)

    def crop(ax, rgb, pad=40):
        ys, xs = np.nonzero((rgb < 250).any(2))
        ax.imshow(rgb)
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(ys.max() + pad, ys.min() - pad)
        ax.axis("off")

    site = lambda n: d.site_xpos[m.site(n).id]
    body = lambda n: d.xpos[m.body(n).id]
    geom = lambda n: d.geom_xpos[m.geom(n).id]
    axis = lambda n, k: d.xmat[m.body(n).id].reshape(3, 3)[:, k]
    com = d.subtree_com[0]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(COL, 1.45), gridspec_kw={"width_ratios": [1, 0.92]})
    rgb, px = shot(com, 0.95 * np.linalg.norm(tips[0] - tips[1]) / 0.70, 152, -15, 1.0)
    crop(a0, rgb)
    (x0, y0), (x1, y1) = px(tips[0]), px(tips[1])
    lift = 190 if kj == 1 else 330                       # the small bird: its head is taller relative to the span
    a0.annotate("", (x0, y0 - lift), (x1, y1 - lift), arrowprops=dict(arrowstyle="<->", lw=0.5, color="k", shrinkA=0, shrinkB=0))
    a0.text((x0 + x1) / 2, (y0 + y1) / 2 - lift - 25, f"{np.linalg.norm(tips[0] - tips[1]):.2f} m", ha="center", va="bottom", fontsize=6.5)
    a0.set_ylim(a0.get_ylim()[0], min(y0, y1) - lift - 170)
    tag(a0, "a", 0.08, 0.9)

    # (b) the left shoulder through the body; the right side is hidden
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name.startswith("R_"):
            m.geom_matid[g] = -1
            m.geom_rgba[g, 3] = 0
    for t in range(m.ntendon):
        if m.tendon(t).name.startswith("R_"):
            m.tendon_rgba[t, 3] = 0
    for g in range(m.ngeom):
        if m.geom(g).name.startswith("payload_box"):                # the battery and board would hide the shoulder
            m.geom_rgba[g, 3] = 0
    rgb, px = shot((body("L_part_1") + body("L_t4_disk")) / 2, 0.27 * kj * 0.85, 236, -16, 0.14)
    a1.imshow(rgb)
    a1.axis("off")
    left = [("coracoid", geom("L_part_2_rod_6")), ("humerus", geom("L_part_1_rod_4")),
            ("2 motor\ntendons", (site("L_part_1_motor_t4") + site("crank_disks_L_t4")) / 2),
            ("crank disk", geom("L_t1_disk_geom")), ("motor", geom("L_t1_pillar_geom"))]
    right = [("12 structural\ntendons", (site("L_part_2_t3") + site("L_part_1_t4")) / 2),
             ("pitch hinge", body("L_wing") + axis("L_wing", 2) * 0.004 * kj)]
    pts = np.array([px(pt) for _, pt in left + right])
    x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    a1.set_xlim(x0 - 560, x1 + 800)
    a1.set_ylim(y1 + 260, y0 - 200)
    for col, x, ys in ((left, x0 - 330, np.linspace(y0 - 60, y1 + 120, len(left))),
                       (right, x1 + 420, np.linspace(y0 - 60, y0 + 190, len(right)))):
        for (text, pt), y in zip(sorted(col, key=lambda c: px(c[1])[1]), ys):
            a1.annotate(text, px(pt), (x, y), fontsize=6.2, ha="center", va="center", linespacing=0.9,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="k", shrinkA=1, shrinkB=0))
    a1.text(*np.add(px(body("L_wing") + axis("L_wing", 2) * 0.045 * kj), (330, 190)), "wing", fontsize=6.2, ha="center", va="top", color="w")
    tag(a1, "b", 0.02, 0.9)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)
    fig.savefig(FIGS / "fig_model.pdf")
    fig.savefig(FIGS / "fig_model.png", dpi=200)
    print(f"model: wing {wg.length * 1e3:.0f} mm long (tip {1e3 * (wg.root_offset + wg.length):.0f} mm from the hinge), chords "
          f"{np.round(wg.chords * 1e3)} mm, tip to tip {np.linalg.norm(tips[0] - tips[1]):.3f} m in this pose")


# --------------------------------------------------------------------- Fig. 2: the wingbeat in free hovering flight
def wingbeat():
    z = np.load(DATA / "wingbeat.npz")
    x, deg = z["t"] / z["period"], np.degrees
    fig = plt.figure(figsize=(COL, 4.05)); gs = fig.add_gridspec(5, 1, height_ratios=[0.8, 1.15, 0.85, 0.95, 0.85])
    top = fig.add_subplot(gs[0]); ax = [fig.add_subplot(gs[1])]; ax += [fig.add_subplot(gs[i], sharex=ax[0]) for i in (2, 3, 4)]
    for a in ax[:3]:
        a.tick_params(labelbottom=False)
    q, at = z["poses0"], np.arange(5) / 5
    bird_row(top, [q[int(i * len(q))] for i in at], 152, -10, [f"{i:.1f}" for i in at])
    ax[0].plot(x, deg(z["stroke"][:, 0]), color=BLUE, label=r"stroke $\phi$")
    ax[0].plot(x, deg(z["pitch"][:, 0]), color=RED, label=r"pitch $\psi$ (passive)")
    ax[0].plot(x, deg(z["deviation"][:, 0]), color=GREEN, label=r"deviation $\theta$")
    ax[0].axhline(0, color="k", lw=0.3)
    ax[0].set_ylabel("left wing (deg)")
    ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.33), columnspacing=1.0, handlelength=1.4)
    ax[1].plot(x, z["lift"] * 1e3, color=BLUE)
    ax[1].axhline(z["weight"] * 1e3, color="k", lw=0.5, ls="--")
    ax[1].text(0.02, 0.9, f"weight {z['weight'] * 1e3:.0f} mN (dashed), mean lift {z['lift'].mean() * 1e3:.0f} mN",
               transform=ax[1].transAxes, ha="left", va="top", fontsize=6.2)
    ax[1].set_ylabel("lift (mN)"); ax[1].set_ylim(top=1.45e3 * z["lift"].max())
    for i, (name, c, ls) in enumerate((("SUPRA left", BLUE, "-"), ("PECT left", ORANGE, "-"), ("right", SKY, "--"), ("right", RED, "--"))):
        ax[2].plot(x, np.abs(z["torque"][:, i]) * 1e3, color=c, ls=ls, lw=0.8, label=name)
    ax[2].set_ylabel("crank torque (mNm)")
    ax[2].set_ylim(0, 25 * math.ceil(np.abs(z["torque"]).max() * 1e3 * 1.3 / 25))
    ax[2].legend(ncol=4, loc="upper left", columnspacing=1.0, handlelength=1.6, borderaxespad=0.1)
    k = np.load(DATA / "joint.npz")["stiffness"]; k = np.tile(k, (3, 1))                 # the last wingbeat, repeated
    for i, (name, c) in enumerate((("stroke", BLUE), ("deviation", GREEN), ("span", RED))):
        ax[3].plot(np.arange(len(k)) * 3 / len(k), k[:, i], color=c, lw=0.8, label=name)
    ax[3].axhline(0, color="k", lw=0.3); ax[3].set_ylim(-0.05, 0.52); ax[3].set_ylabel("stiffness\n(Nm/rad)"); ax[3].set_xlabel("time (wingbeats)")
    ax[3].legend(ncol=3, loc="upper left", columnspacing=1.0, handlelength=1.6, borderaxespad=0.1)
    ax[3].set_xlim(0, x[-1])
    tag(top, "a", 0.0, 0.8)
    for a, s in zip(ax, "bcde"):
        a.text(0.985, 0.93, s, transform=a.transAxes, fontsize=7.5, fontweight="bold", va="top", ha="right")
    fig.align_ylabels(ax)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.08, top=0.995, hspace=0.16)
    b = ax[0].get_position()
    top.set_position([0.04, b.y1 + 0.075, 0.95, 0.995 - b.y1 - 0.075])                       # room for the legend under the pictures
    fig.savefig(FIGS / "fig_wingbeat.pdf")
    fig.savefig(FIGS / "fig_wingbeat.png", dpi=200)


# ------------------------------------------------------------- Fig. 4: a softer and a stiffer tendon net in the launch cradle
def tendons():
    z = np.load(DATA / "tendons.npz"); fig, ax = plt.subplots(1, 2, figsize=(COL, 1.65)); shade = plt.cm.viridis_r(np.linspace(0.12, 1, len(z["scale"])))
    for i, k in enumerate(z["scale"]):
        for a, y in zip(ax, (z["lift"][i], z["stroke"][i])):
            a.plot(z["f"][i], y, "o-", color=shade[i], ms=1.8, lw=1.3 if k == 1 else 0.8, label=rf"${k:g}\times$")
    ax[0].axhline(1, color="k", lw=0.5, ls="--"); ax[0].text(z["f"].min(), 0.97, "weight", fontsize=6.2, va="top")
    ax[0].set_ylabel("mean lift / weight"); ax[1].set_ylabel("stroke angle (deg)"); ax[0].set_ylim(0, 2); ax[1].set_ylim(0, 120)
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=6, loc="upper center", columnspacing=1.2, handlelength=1.6, borderaxespad=0.1)
    for a, s in zip(ax, "ab"):
        a.set_xlabel("flapping rate (Hz)"); tag(a, s, -0.2, 0.98)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.2, top=0.86, wspace=0.36)
    fig.savefig(FIGS / "fig_tendons.pdf"); fig.savefig(FIGS / "fig_tendons.png", dpi=200)


# -------------------------------------------------------------------- Fig. 3: crank power and torque over the flight envelope
def loads():
    z = np.load(DATA / "loads.npz"); fig, ax = plt.subplots(1, 4, figsize=(FULL, 1.75)); v = z["v"]; supra, pect = BLUE, ORANGE
    _, motoring, air, joints, rest = z["P"].T
    ax[0].stackplot(v, air, joints, rest, colors=[SKY, "#BBBBBB", GREEN], lw=0); ax[0].plot(v, motoring, "k--", lw=0.8)
    for y, s in ((air / 2, "air"), (air + joints / 2, "crank and hinge friction"), (air + joints + rest / 2, "tendons")):
        ax[0].text(2.5 if s != "tendons" else 0.7, np.interp(2.5 if s != "tendons" else 0.7, v, y), s, ha="center", va="center", fontsize=6.2)
    ax[0].text(5, motoring[-1] + 0.35, "motoring power", ha="right", va="bottom", fontsize=6.2)
    ax[0].set_ylim(0, 10); ax[0].set_ylabel("crank power (W)")
    for i, (name, c) in enumerate((("SUPRA", supra), ("PECT", pect))):
        ax[1].plot(v, z["peak"][:, i], "o-", color=c, ms=2, label=f"{name} peak"); ax[1].plot(v, z["rms"][:, i], "s--", color=c, ms=1.8, lw=0.8, label=f"{name} rms")
    ax[1].axhline(17.3, color="k", lw=0.5, ls=":"); ax[1].text(5, 12, "continuous torque (estimate)", fontsize=6.2, ha="right", va="top")      # opt/mini/realism.py's motor, geared for the fastest crank in hover
    ax[1].set_ylim(0, 85); ax[1].set_ylabel("crank torque (mNm)"); ax[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.54, 1.02), columnspacing=0.8, handlelength=1.5, borderaxespad=0.1, labelspacing=0.2)
    x = np.linspace(0, 1, z["wave"].shape[2])
    for n, ls in ((0, "-"), (5, "--")):
        for i, (name, c) in enumerate((("SUPRA", supra), ("PECT", pect))):
            ax[2].plot(x, z["wave"][n, i], color=c, ls=ls, lw=0.9, label=f"{name}, " + ("hover" if n == 0 else "5 m/s"))
    ax[2].set_ylim(0, 85); ax[2].set_ylabel("crank torque (mNm)"); ax[2].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.54, 1.02), columnspacing=0.6, handlelength=1.3, fontsize=5.8, borderaxespad=0.1, labelspacing=0.2)
    for k, name, c in (("push", "pushes", GREEN), ("move", "side, up, down, turn", PURPLE), ("speed", "speed changes", SKY)):
        ax[3].scatter(z[f"{k}_P"], z[f"{k}_peak"], s=1.6, color=c, linewidths=0, alpha=0.6, label=name, rasterized=True)
    top = z["peak"].max(1); ax[3].plot(motoring, top, "k.-", ms=4, lw=0.7, label="steady, 0 to 5 m/s")
    for i, (dx, dy) in ((0, (4, -7)), (5, (-6, 5))):
        ax[3].annotate(f"{v[i]:g}", (motoring[i], top[i]), (dx, dy), textcoords="offset points", fontsize=6.2)
    ax[3].set_xlabel("crank power (W)"); ax[3].set_ylabel("peak crank torque (mNm)"); ax[3].set_ylim(40, 85); ax[3].legend(loc="upper right", markerscale=2, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
    for a, s in zip(ax, "abcd"):
        tag(a, s, -0.2, 0.98)
    for a in ax[:2]:
        a.set_xlabel("forward speed (m/s)")
    ax[2].set_xlabel("time (wingbeats)"); ax[0].set_xlim(0, 5); ax[2].set_xlim(0, 1)
    fig.subplots_adjust(left=0.05, right=0.995, bottom=0.19, top=0.95, wspace=0.34)
    fig.savefig(FIGS / "fig_loads.pdf"); fig.savefig(FIGS / "fig_loads.png", dpi=200)


# ------------------------------------------------------------------- Fig. 5: shape search, gain learning and flight
def results():
    fig = plt.figure(figsize=(FULL, 2.75)); gs = fig.add_gridspec(2, 4, height_ratios=[0.95, 1.4]); ax = [fig.add_subplot(gs[1, i]) for i in range(4)]
    z, top, v = np.load(DATA / "wingbeat.npz"), fig.add_subplot(gs[0, :]), range(6)          # the flying bird at each speed, wings a fifth into the wingbeat
    bird_row(top, [z[f"poses{i}"][len(z[f"poses{i}"]) // 5] for i in v], 110, -8, [f"{i} m/s" for i in v])

    # (b) the shape search: every candidate that trims in hover, at 2.5 and at 5 m/s
    z = np.load(DATA / "search.npz"); ok = z["ok"]; g, wn = z["gen"][ok], (z["P0"] / z["W"])[ok]
    sc = ax[0].scatter(g, wn, c=z["peak5"][ok] * 1.0, s=1.2, cmap="viridis_r", vmin=40, vmax=80, linewidths=0, rasterized=True)
    first = np.flatnonzero(np.diff(z["stage"], prepend=-1))
    for i in (1, 3):                                    # slack tendons lose their damper; tipping over by itself is charged
        ax[0].axvline(z["gen"][first[i]], color="k", lw=0.4, ls=":")
    ax[0].set_ylim(18, 48); ax[0].set_xlim(0, z["gen"].max() + 1)
    cax = ax[0].inset_axes([0.3, 0.87, 0.5, 0.04]); cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[40, 60, 80])
    cax.set_title("peak torque, 5 m/s (mNm)", fontsize=6.2, pad=2); cb.outline.set_linewidth(0.4); cax.tick_params(width=0.4, length=1.5, labelsize=6, pad=1)
    ax[0].set_xlabel("generation"); ax[0].set_ylabel("hover power / weight (W/N)")

    # (c) the gain learned from zero through the simulated flight
    z = np.load(DATA / "learning.npz")
    for v, c, name in ((0, BLUE, "hover"), (5, RED, "5 m/s")):
        ax[1].semilogy(z[f"it{v}"], z[f"cost{v}"], "o-", color=c, ms=1.8, lw=0.8, label=name)
        ax[1].axhline(z[f"lqr{v}"], color=c, lw=0.6, ls="--")
    ax[1].text(2, z["lqr5"] * 0.8, "LQR (dashed)", va="top", fontsize=6.2)
    ax[1].set_xlabel("Adam step"); ax[1].set_ylabel("validation cost (32 flights)"); ax[1].legend(loc="upper right", bbox_to_anchor=(1.05, 1))

    # (d) hover with pushes of three times the usual size
    z = np.load(DATA / "flight.npz")
    for name, c, label in (("open", GREY, "open loop"), ("lqr", BLUE, "tuned LQR"), ("learned", RED, "learned gain")):
        ax[2].semilogy(z[f"{name}_t"] - z[f"{name}_t"][0], np.maximum(z[f"{name}_tilt"], 1e-3), color=c, lw=0.9, label=label)
    t = z["lqr_t"] - z["lqr_t"][0]
    for k in (30, 60, 90):
        ax[2].axvline(t[k], color="k", lw=0.4, ls=":")
    ax[2].set_ylim(0.05, 100); ax[2].set_xlim(0, t[-1]); ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("attitude error (deg)")
    ax[2].legend(loc="upper right", handlelength=1.3, borderaxespad=0.1, labelspacing=0.25, frameon=True, facecolor="w", framealpha=0.9, edgecolor="none")

    # (e) hover -> 5 m/s -> hover
    t = z["fly5_t"] - z["fly5_t"][0]
    ax[3].plot(t, z["fly5_cmd"][:, 0], color="k", lw=0.5, ls="--", label="commanded"); ax[3].plot(t, z["fly5_vel"][:, 0], color=BLUE, label="flown")
    ax[3].set_xlabel("time (s)"); ax[3].set_ylabel("forward speed (m/s)"); ax[3].set_ylim(-0.1, 8.4); ax[3].set_xlim(0, t[-1])
    ax2 = ax[3].twinx(); ax2.spines["right"].set_visible(True); ax2.plot(t, z["fly5_P"], color=RED, lw=0.8, label="crank power")
    ax2.set_ylabel("crank power (W)", color=RED); ax2.tick_params(axis="y", colors=RED); ax2.set_ylim(0, 12.6); ax2.set_yticks([0, 4, 8])
    h, h2 = ax[3].get_legend_handles_labels(), ax2.get_legend_handles_labels()
    ax[3].legend(h[0] + h2[0], h[1] + h2[1], loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4, borderaxespad=0.1, labelspacing=0.2)
    for a, s in zip(ax, "bcde"):
        tag(a, s, -0.2, 1.0)
    fig.subplots_adjust(left=0.05, right=0.955, bottom=0.125, top=0.99, wspace=0.4, hspace=0.3)
    tag(top, "a", 0.0, 0.85)
    fig.savefig(FIGS / "fig_results.pdf")
    fig.savefig(FIGS / "fig_results.png", dpi=200)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("model", "wingbeat", "tendons", "loads", "results"):
        {"model": model, "wingbeat": wingbeat, "tendons": tendons, "loads": loads, "results": results}[name]()
