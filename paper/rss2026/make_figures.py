#!/usr/bin/env python3
"""Draw the RSS 2026 abstract's figures into paper/rss2026/figs/.

    PYTHONPATH=src uv run python paper/rss2026/make_data.py       # once: simulate bench.npz / flight.npz
    PYTHONPATH=src uv run python paper/rss2026/make_figures.py [model] [wingbeat] [results]

``results`` also reads run artifacts that are not committed: opt/runs_cf/r1/archive.jsonl (co-design),
opt/runs_harm/{zero,tune}/val.jsonl (gain learning) and opt/runs_cf/sched/fly5.npy (hover -> 5 m/s -> hover).
"""
import json
import math
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
FIGS = Path(__file__).resolve().parent / "figs"
DATA = FIGS / "data"
DESIGN = ROOT / os.environ.get("DESIGN", "designs/hummer/free-mini2")   # DESIGN=designs/hummer/free-fast: the 0.70 m bird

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
def model():
    """Offscreen MuJoCo render of the free bird at the widest pose of its tethered hover wingbeat (bench.npz
    ``poses``), on white: the whole bird, and the left shoulder seen through the body. The hummingbird skin is
    flying.add_visual_bird (torso see-through, the simulated wing outline feathered); it needs the rufous meshes
    (flying.BIRD_ASSETS_DIR). Each bench post is drawn as a short motor can under its crank disk."""
    import mujoco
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
    k *= 1.45 if small else 1.0
    torso = (hinge[0] + hinge[1]) / 2 + k * (np.array(flying.TORSO_POS) - np.array([0.0472, 0.0, 0.2618]))
    torso = torso + (np.array([0.012, 0.0, -0.03]) if small else 0.0)
    root = flying.ET.fromstring(flying.add_visual_bird(flying.shrink_pillar_visual(
        flying.to_airframe(compile_file(tg)), stub=0.022 * kj), body_scale=k, torso_pos=tuple(torso)))
    world = root.find("worldbody")
    world.remove(next(g for g in world.findall("geom") if g.get("name") == "floor"))
    next(t for t in root.find("asset").findall("texture") if t.get("type") == "skybox").set("builtin", "flat")
    for t in root.find("asset").findall("texture"):
        if t.get("type") == "skybox":
            t.set("rgb1", "1 1 1"); t.set("rgb2", "1 1 1")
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

    span = lambda q: np.linalg.norm(np.subtract(*tips(q)))
    tips = tips(max(np.load(DATA / "bench.npz")["poses"], key=span))   # the widest pose of the wingbeat
    mujoco.mj_forward(m, d)
    body_mat = m.material("bird_body_mat").id

    def shot(lookat, dist, az, el, alpha):
        m.mat_rgba[body_mat, 3] = alpha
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
    rgb, px = shot(com, 0.95 * np.linalg.norm(tips[0] - tips[1]) / 0.70, *((162, -30) if small else (152, -20)), 0.30)   # the small bird from higher: its broad wing reads as spread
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
        if m.geom(g).name == "payload_box":                         # the battery box would hide the shoulder
            m.geom_rgba[g, 3] = 0
    rgb, px = shot((body("L_part_1") + body("L_t4_disk")) / 2, 0.27 * kj * 0.85, 236, -16, 0.14)
    a1.imshow(rgb)
    a1.axis("off")
    left = [("fixed strut", geom("L_part_2_rod_6")), ("mobile strut", geom("L_part_1_rod_4")),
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
    a1.text(x1 + 430, y1 + 60, "wing", fontsize=6.2, ha="center", va="center", color="w")
    tag(a1, "b", 0.08, 0.9)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)
    fig.savefig(FIGS / "fig_model.pdf")
    fig.savefig(FIGS / "fig_model.png", dpi=200)
    print(f"model: wing {wg.length * 1e3:.0f} mm long (tip {1e3 * (wg.root_offset + wg.length):.0f} mm from the hinge), chords "
          f"{np.round(wg.chords * 1e3)} mm, tip to tip {np.linalg.norm(tips[0] - tips[1]):.3f} m in this pose")


# ----------------------------------------------------------------------------- Fig. 2: the tethered wingbeat at trim
def wingbeat():
    z = np.load(DATA / "bench.npz")
    x, deg = z["t"] / z["period"], np.degrees
    fig, ax = plt.subplots(3, 1, figsize=(COL, 2.75), sharex=True, gridspec_kw={"height_ratios": [1.15, 0.9, 1]})
    ax[0].plot(x, deg(z["stroke"][:, 0]), color=BLUE, label=r"stroke $\phi$")
    ax[0].plot(x, deg(z["pitch"][:, 0]), color=RED, label=r"pitch $\psi$ (passive)")
    ax[0].plot(x, deg(z["deviation"][:, 0]), color=GREEN, label=r"deviation $\theta$")
    ax[0].axhline(0, color="k", lw=0.3)
    ax[0].set_ylabel("left wing (deg)")
    ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.3), columnspacing=1.0, handlelength=1.4)
    ax[1].plot(x, z["lift"] * 1e3, color=BLUE)
    ax[1].axhline(z["weight"] * 1e3, color="k", lw=0.5, ls="--")
    ax[1].text(0.02, 0.9, f"weight {z['weight'] * 1e3:.0f} mN (dashed), mean lift {z['lift'].mean() * 1e3:.0f} mN",
               transform=ax[1].transAxes, ha="left", va="top", fontsize=6.2)
    ax[1].set_ylabel("lift (mN)")
    for i, (name, c, ls) in enumerate((("left 1", BLUE, "-"), ("left 2", ORANGE, "-"), ("right 1", SKY, "--"), ("right 2", RED, "--"))):
        ax[2].plot(x, np.abs(z["torque"][:, i]) * 1e3, color=c, ls=ls, lw=0.8, label=name)
    ax[2].set_ylabel("crank torque (mNm)")
    ax[2].set_xlabel("time (wingbeats)")
    ax[2].set_ylim(0, 25 * math.ceil(np.abs(z["torque"]).max() * 1e3 * 1.3 / 25))
    ax[2].legend(ncol=4, loc="upper left", columnspacing=1.0, handlelength=1.6, borderaxespad=0.1)
    ax[2].set_xlim(0, x[-1])
    for a, s in zip(ax, "abc"):
        a.text(0.985, 0.93, s, transform=a.transAxes, fontsize=7.5, fontweight="bold", va="top", ha="right")
    fig.align_ylabels(ax)
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.115, top=0.93, hspace=0.16)
    fig.savefig(FIGS / "fig_wingbeat.pdf")
    fig.savefig(FIGS / "fig_wingbeat.png", dpi=200)


# -------------------------------------------------------------------- Fig. 3: co-design, gain learning and flight
def results():
    fig, ax = plt.subplots(1, 4, figsize=(FULL, 1.75), gridspec_kw={"width_ratios": [1, 1, 1, 1]})

    # (a) the joint morphology + flight co-design run r1: every evaluated candidate
    cm = DATA / "codesign_mini.jsonl"                   # the target-scale run (opt/runs_mini cf6), else the 0.70 m run r1
    rows = [json.loads(line) for line in (cm if cm.exists() else ROOT / "opt/runs_cf/r1/archive.jsonl").open()]
    rows = [r for r in rows if r["ok"] and math.isfinite(r["hover_W_per_N"])]
    gen = np.array([r["gen"] for r in rows]); wn = np.array([r["hover_W_per_N"] for r in rows])
    vm = np.array([r["v_max"] for r in rows])
    sc = ax[0].scatter(gen + np.random.default_rng(0).uniform(-0.3, 0.3, len(gen)), wn, c=vm, s=7 if cm.exists() else 3, cmap="viridis",
                       vmin=0, vmax=2.5 if cm.exists() else 1.4, linewidths=0, rasterized=True)
    base = next(r for r in rows if r["id"] == 0)
    ax[0].axhline(base["hover_W_per_N"], color="k", lw=0.5, ls="--")
    ax[0].text(*((-0.35, base["hover_W_per_N"] - 1.5) if cm.exists() else (44, base["hover_W_per_N"] - 1)), "baseline",
               ha="left" if cm.exists() else "right", va="top", fontsize=6.2)
    cax = ax[0].inset_axes([0.4, 0.87, 0.56, 0.04])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 1.25, 2.5] if cm.exists() else [0, 0.7, 1.4])
    cax.set_title("top trim speed (m/s)", fontsize=6.2, pad=2)
    cb.outline.set_linewidth(0.4); cax.tick_params(width=0.4, length=1.5, labelsize=6, pad=1)
    ax[0].set_xlabel("generation"); ax[0].set_ylabel("hover power / weight (W/N)")
    ax[0].set_ylim(*((40, 135) if cm.exists() else (30, 92)))
    if cm.exists():
        ax[0].set_xticks(range(int(gen.max()) + 1))

    # (b) the hover gain learned through the differentiable flight
    mini = (DATA / "gain_mini2_zero_val.jsonl").exists()      # the target-scale run (zero, then a polish stage), else free-fast's
    files = ({"zero": DATA / "gain_mini2_zero_val.jsonl", "tune": DATA / "gain_mini2_polish_val.jsonl"} if mini else
             {k: ROOT / f"opt/runs_harm/{k}/val.jsonl" for k in ("zero", "tune")})
    val = {k: [json.loads(line) for line in f.open()] for k, f in files.items()}
    it = lambda v: [max(r["it"], 0) for r in v]
    cost = lambda v: [r["cost_mean"] for r in v]
    lqr = val["tune"][0]["cost_mean"]
    if mini:                                            # the polish continues the zero run from its step 90
        val["zero"] = [r for r in val["zero"] if r.get("tag") != "lqr_ref"]
        val["tune"] = [dict(r, it=90 + r["it"]) for r in val["tune"] if r.get("tag") != "lqr_ref"]
    ax[1].semilogy(it(val["zero"]), cost(val["zero"]), "o-", color=BLUE, ms=2, label="from zero gain")
    ax[1].semilogy(it(val["tune"]), cost(val["tune"]), "s-", color=RED, ms=2, label="step / 5, 16 flights" if mini else "from the LQR")
    ax[1].axhline(lqr, color="k", lw=0.5, ls="--")
    ax[1].text(4 if mini else 190, lqr * (0.85 if mini else 1.15), f"LQR {lqr:.0f}" if mini else f"LQR {lqr:.2f}",
               ha="left" if mini else "right", va="top" if mini else "bottom", fontsize=6.2)
    ax[1].set_xlabel("Adam step"); ax[1].set_ylabel("validation cost (32 flights)")
    ax[1].legend(loc="lower left" if mini else "upper right")

    # (c) free hover on CPU: open loop, and closed loop with pushes
    z = np.load(DATA / "flight.npz")
    tilt = lambda tr: np.degrees(np.linalg.norm(tr[:, 3:5], axis=1))
    t = lambda tr: np.arange(len(tr)) * float(z["beat_s"])
    ax[2].semilogy(t(z["open"]), tilt(z["open"]), color=GREY, label="open loop")
    if "arx" in z:                                      # free-mini: the memoryless LQR fails, the one with memory holds
        if "lqr" in z:
            ax[2].semilogy(t(z["lqr"]), tilt(z["lqr"]), color=ORANGE, lw=0.8, label="LQR, no memory")
        ax[2].semilogy(t(z["arx"]), tilt(z["arx"]), color=BLUE, label="LQR, 1-beat memory")
        if "learned" in z:
            ax[2].semilogy(t(z["learned"]), tilt(z["learned"]), color=RED, lw=0.8, label="learned gain")
    else:
        ax[2].semilogy(t(z["lqr"]), tilt(z["lqr"]), color=BLUE, label="LQR")
        ax[2].semilogy(t(z["diffsim"]), tilt(z["diffsim"]), color=RED, lw=0.8, label="learned gain")
    best = z["arx"] if "arx" in z else z["lqr"]
    for wb in (30, 60, 90):
        ax[2].axvline(wb * float(z["beat_s"]), color="k", lw=0.4, ls=":")
    ax[2].text(60 * float(z["beat_s"]), 75, "pushes", ha="center", va="top", fontsize=6.2,
               bbox=dict(fc="w", ec="none", pad=0.6))
    ax[2].set_ylim(0.01, 100); ax[2].set_xlim(0, t(best)[-1])
    ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("body tilt (deg)")
    ax[2].legend(loc="lower right", ncol=1, handlelength=1.3, borderaxespad=0.1, labelspacing=0.25, frameon=True,
                 facecolor="w", framealpha=0.9, edgecolor="none")

    # (d) hover -> 5 m/s -> hover under the speed-scheduled gain
    mini = (DATA / "fly_fwd.npy").exists()               # the target-scale flight (opt/mini/msched.py fly --log), else the 0.70 m one
    g = np.load(DATA / "fly_fwd.npy" if mini else ROOT / "opt/runs_cf/sched/fly5.npy")
    tt = np.cumsum(g[:, 8]) - g[:, 8]
    ax[3].plot(tt, g[:, 2], color="k", lw=0.5, ls="--", label="commanded")
    ax[3].plot(tt, g[:, 3], color=BLUE, label="flown")
    ax[3].set_xlabel("time (s)"); ax[3].set_ylabel("forward speed (m/s)")
    ax[3].set_ylim(-0.1, 3.6 if mini else 8.6); ax[3].set_xlim(0, tt[-1])
    ax2 = ax[3].twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(tt, g[:, 9], color=RED, lw=0.8, label="crank power")
    ax2.set_ylabel("crank power (W)", color=RED); ax2.tick_params(axis="y", colors=RED)
    ax2.set_ylim(0, 75 if mini else 32.2); ax2.set_yticks([0, 20, 40] if mini else [0, 10, 20])
    h = ax[3].get_legend_handles_labels(); h2 = ax2.get_legend_handles_labels()
    ax[3].legend(h[0] + h2[0], h[1] + h2[1], loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4,
                 borderaxespad=0.1, labelspacing=0.2)
    for a, s in zip(ax, "abcd"):
        tag(a, s, -0.2, 1.0)
    fig.subplots_adjust(left=0.05, right=0.955, bottom=0.2, top=0.93, wspace=0.4)
    fig.savefig(FIGS / "fig_results.pdf")
    fig.savefig(FIGS / "fig_results.png", dpi=200)
    print(f"co-design r1: {len(rows)} feasible candidates, generations 0..{gen.max()}, baseline "
          f"{base['hover_W_per_N']:.1f} W/N at {base['v_max']} m/s, best {wn.min():.1f} W/N")
    print(f"gain learning: zero {cost(val['zero'])[0]:.0f} -> {cost(val['zero'])[-1]:.2f}, tune {lqr:.2f} -> {cost(val['tune'])[-1]:.2f}")
    print(f"flight: open loop lost at wingbeat {len(z['open']) - 1}; LQR lost at {len(z['lqr']) - 1 if 'lqr' in z else 'n/a'}; pushed tilt max "
          f"{tilt(best).max():.1f} deg, final {tilt(best)[-1]:.2f} deg; cruise {tt[-1] + g[-1, 8]:.1f} s, P max {g[:, 9].max():.1f} W")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("model", "wingbeat", "results"):
        {"model": model, "wingbeat": wingbeat, "results": results}[name]()
