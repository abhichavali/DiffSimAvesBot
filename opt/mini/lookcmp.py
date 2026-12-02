"""lookcmp.py <out.png> <shoulder.tg> [<shoulder.tg> ...]: the paper's model view (make_figures.model: whole bird + left
shoulder) of each design at its rest pose, one row per design, every camera scaled by the bird's hinge separation, so
proportions can be compared across sizes. RESTYLE=0 skips flying.restyle_small and the skin rule; SKIN="k1 k2" forces skin scales. Needs the rufous meshes (flying.BIRD_ASSETS_DIR)."""
import math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
import mujoco, flying
from morphology.compile import compile_file
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def views(tg, W=1600, H=1200, skin=None, restyle=False):
    plain = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(tg)))
    pd_ = mujoco.MjData(plain); mujoco.mj_forward(plain, pd_)
    hinge = [pd_.xpos[plain.body(f"{s}_wing").id] - pd_.xpos[plain.body("airframe").id] for s in "LR"]
    from morphology.tg_parser import load_morphology
    from morphology.wing_geometry import load_wing_geometry
    wg = load_wing_geometry(load_morphology(tg))
    tip = [pd_.xpos[plain.body(f"{s}_wing").id] + pd_.xmat[plain.body(f"{s}_wing").id].reshape(3, 3)[:, 2] * (wg.root_offset + wg.length) for s in "LR"]
    span = float(np.linalg.norm(tip[0] - tip[1]))
    import re
    mech = float(re.search(r"^\s*scale\s*=\s*([0-9.]+)", Path(tg).read_text(), re.M).group(1)) / 0.4     # joint scale against free-fast
    k = skin or (math.sqrt(span / 0.7061 * mech) if restyle else float(np.linalg.norm(hinge[0] - hinge[1])) / 0.1325)
    print(tg, f"span {span:.4f} hinge sep {np.linalg.norm(hinge[0] - hinge[1]):.4f} joint scale x{mech:.3f} skin k {k:.3f}")
    torso = (hinge[0] + hinge[1]) / 2 + k * (np.array(flying.TORSO_POS) - np.array([0.0472, 0.0, 0.2618]))
    root = flying.ET.fromstring(flying.add_visual_bird(flying.shrink_pillar_visual(
        flying.to_airframe(compile_file(tg)), stub=0.022 * mech), body_scale=k, torso_pos=tuple(torso)))
    world = root.find("worldbody")
    world.remove(next(g for g in world.findall("geom") if g.get("name") == "floor"))
    for t in root.find("asset").findall("texture"):
        if t.get("type") == "skybox":
            t.set("builtin", "flat"); t.set("rgb1", "1 1 1"); t.set("rgb2", "1 1 1")
    m = mujoco.MjModel.from_xml_string(flying.ET.tostring(root, encoding="unicode"))
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    for g in range(m.ngeom):
        if m.geom(g).name.endswith("_pillar_geom"):
            m.geom_size[g, 0] = 0.006 * mech; m.geom_rgba[g] = (0.22, 0.22, 0.25, 1)
    if restyle:
        flying.restyle_small(m, mech)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    body_mat = m.material("bird_body_mat").id

    def shot(lookat, dist, az, el, alpha):
        m.mat_rgba[body_mat, 3] = alpha
        with mujoco.Renderer(m, H, W) as r:
            cam = mujoco.MjvCamera(); cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            r.update_scene(d, cam)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            return r.render().copy()
    hs = float(np.linalg.norm(hinge[0] - hinge[1]))
    a = shot(d.subtree_com[0], 0.95 * span / 0.70, 152, -20, 0.30)
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name.startswith("R_") or m.geom(g).name == "payload_box":
            m.geom_matid[g] = -1; m.geom_rgba[g, 3] = 0
    for t in range(m.ntendon):
        if m.tendon(t).name.startswith("R_"):
            m.tendon_rgba[t, 3] = 0
    b = shot((d.xpos[m.body("L_part_1").id] + d.xpos[m.body("L_t4_disk").id]) / 2, 0.2295 * mech, 236, -16, 0.14)
    return a, b, k


if __name__ == "__main__":
    import os
    tgs = [Path(p) for p in sys.argv[2:]]; SK = [float(x) for x in os.environ.get("SKIN", "").split()]
    fig, ax = plt.subplots(len(tgs), 2, figsize=(12, 4.6 * len(tgs)), squeeze=False)
    for i, (row, tg) in enumerate(zip(ax, tgs)):
        a, b, k = views(tg, skin=SK[i] if i < len(SK) and SK[i] > 0 else None, restyle=os.environ.get("RESTYLE", "1") == "1")
        for x, im in zip(row, (a, b)):
            x.imshow(im); x.axis("off")
        row[0].set_title(f"{tg.parent}  (skin x{k:.3f})", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=110)
    print(sys.argv[1])
