#!/usr/bin/env python3
"""Simulate the data behind the RSS 2026 abstract's figures (CPU MuJoCo, about 2 minutes).

    PYTHONPATH=src uv run python paper/rss2026/make_data.py [wingbeat] [flight]

Writes paper/rss2026/figs/data/{wingbeat,flight}.npz; make_figures.py plots them. The design is designs/hummer/free-mini4 (env DESIGN: another one
with a vector_schedule). learned_gain.npz there holds the gains learned from zero (opt/mini/vec_learn.py, then `vec.py tune`), for the same trims.
"""
import copy
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/mini")]
OUT = Path(__file__).resolve().parent / "figs" / "data"
DESIGN = ROOT / os.environ.get("DESIGN", "designs/hummer/free-mini4")

import vec                                              # first: it sets the step loop up
import mujoco
import numpy as np


def wingbeat(keep=3, speeds=(0., 1., 2., 3., 4., 5.), beats=25):
    """Free flight under the controller, held at each speed: the last ``keep`` of ``beats`` wingbeats after release, step by step. wingbeat.npz gets the
    hover: both wings' stroke / deviation / passive pitch in the body frame, the lift on the bird, the crank torques; and the poses (qpos) of one
    wingbeat at every speed, for the pictures."""
    L, S, step, out = vec.L, dict(np.load(DESIGN / "vec_sched.npz")), vec.L.Drive.step, {}
    for v in speeds:
        law = vec.Vectored(S); law.vel = law.target = v * vec.FWD; bird, rel = vec.release(DESIGN, v, S["u"][list(S["v"]).index(v)])
        sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy(); m, d, ids = sim.model, sim.data, sim.crank_ids
        rows, poses, starts, tilt = [], [], [], 0.0

        def rec_step(self):
            lift = step(self)
            Ra, row = d.xmat[m.body("airframe").id].reshape(3, 3), [lift, *d.actuator_force[ids], *d.actuator_velocity[ids]]
            for sgn, s in zip((1, -1), "LR"):
                span = Ra.T @ d.xmat[m.body(f"{s}_wing").id].reshape(3, 3)[:, 2] * sgn        # span axis (wing local z) in the body frame
                row += [math.atan2(span[0], span[1]), math.asin(np.clip(span[2], -1, 1)), d.qpos[m.joint(f"{s}_wing_pitch").qposadr[0]]]
            rows.append(row); poses.append(d.qpos.copy())
            return lift

        for k in range(beats):
            if k == beats - keep:
                L.Drive.step, L.FAST = rec_step, False                        # the Python loop: every step can be seen
            mujoco.mj_forward(m, d); th, x = law(bird, d, rel.com_ref); t0 = d.time; starts.append(len(rows)); tilt = max(tilt, np.degrees(np.linalg.norm(x[3:6])))
            drive.set_theta(th); drive.beat(); law.advance(d.time - t0)
        L.Drive.step, L.FAST = step, True
        dt, W, deg, r, cut = m.opt.timestep, m.body_mass.sum() * 9.81, np.degrees, np.array(rows), [*starts[-keep:], len(rows)]
        one = r[cut[-2]:]; lift, up, tq = one[:, 0], np.gradient(np.unwrap(one[:, 9])) > 0, np.abs(r[:, 1:5]); mean = [r[a:b, 0].mean() * 1e3 for a, b in zip(cut, cut[1:])]
        print(f"free flight at {v:g} m/s: attitude error up to {tilt:.2f} deg, f {1 / len(one) / dt:.1f} Hz | stroke {deg(np.ptp(one[:, 9])):.0f} deg p-p, deviation {deg(one[:, 10].min()):.0f}..{deg(one[:, 10].max()):.0f}, "
              f"pitch {deg(one[:, 11].min()):.0f}..{deg(one[:, 11].max()):.0f} deg | weight {W * 1e3:.0f} mN, lift per beat {np.round(mean, 1)} mN; "
              f"{lift[up].sum() / lift.sum():.0%} of it while the stroke angle grows ({up.mean():.0%} of the beat), peaks {lift[up].max():.2f} / {lift[~up].max():.2f} N | "
              f"motoring power {np.maximum(r[:, 1:5] * r[:, 5:9], 0).sum(1).mean():.2f} W | peak torque per crank {np.round(tq.max(0) * 1e3)} mNm, rms {np.round(np.sqrt((tq ** 2).mean(0)) * 1e3)}", flush=True)
        if not v:
            out = dict(t=np.arange(len(r)) * dt, period=len(one) * dt, weight=W, lift=r[:, 0], torque=r[:, 1:5], stroke=r[:, [9, 12]], deviation=r[:, [10, 13]], pitch=r[:, [11, 14]])
        out[f"poses{v:g}"] = np.array(poses[cut[-2]::20])
    np.savez_compressed(OUT / "wingbeat.npz", **{k: x if k.startswith("poses") else np.asarray(x, np.float32) for k, x in out.items()})


def flight(beats=130):
    """Released flights in C. Hover with verify_hover's pushes, three times their size, at wingbeats 30 / 60 / 90: no feedback, the tuned LQR and the
    learned gain. Then hover -> 5 m/s -> hover under the LQR."""
    S = dict(np.load(DESIGN / "vec_sched.npz")); T = dict(S, **np.load(OUT / "learned_gain.npz")); assert T["K"].shape == S["K"].shape, "learned_gain.npz is free-mini4's"; hover = [((0, 0, 0), beats)]
    none = dict(S, K=0 * S["K"], keep=0.0, kv=0.0)
    runs = {"open": (none, hover, dict(pushes={5: vec.pushes(.1)[30]})), "lqr": (S, hover, dict(pushes=vec.pushes(3))), "learned": (T, hover, dict(pushes=vec.pushes(3))),
            "fly5": (S, [((5, 0, 0), 60), ((0, 0, 0), 20)], {})}
    out = {}
    for name, (sched, route, kw) in runs.items():
        ok, g = vec.fly(DESIGN, sched, route, **kw); print(f"{name}: {vec.summary(ok, g)}\n    {g['cmd'][:, 0] @ g['T']:.1f} m, tilt at the end {g['tilt'][-1]:.2f} deg, flap {1 / g['T'].max():.1f}..{1 / g['T'].min():.1f} Hz")
        out.update({f"{name}_{k}": g[k] for k in ("t", "tilt", "err", "cmd", "vel", "P", "peak", "T")})
    np.savez_compressed(OUT / "flight.npz", **{k: np.asarray(x, np.float32) for k, x in out.items()})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ("wingbeat", "flight"):
        {"wingbeat": wingbeat, "flight": flight}[name]()
