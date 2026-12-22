#!/usr/bin/env python3
"""Simulate the data behind the RSS 2026 abstract's figures (CPU MuJoCo, about 2 minutes).

    PYTHONPATH=src uv run python paper/rss2026/make_data.py [bench] [flight]

Writes paper/rss2026/figs/data/{bench,flight}.npz; make_figures.py plots them. The design is designs/hummer/free-mini4 (env DESIGN: another one
with a vector_schedule). learned_gain.npz there holds the gains learned from zero (opt/mini/vec_learn.py, then `vec.py tune`), for the same trims.
"""
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/mini")]
OUT = Path(__file__).resolve().parent / "figs" / "data"
DESIGN = ROOT / os.environ.get("DESIGN", "designs/hummer/free-mini4")

import vec                                              # first: it sets the step loop up
import numpy as np


def bench(keep=3, speeds=(0.0, 5.0)):
    """The tethered bird at trim: the launch cradle holds the mean pose while the phase-locked drive flaps the wings. Per step over the last
    ``keep`` wingbeats in hover: both wings' stroke / deviation / passive pitch in the body frame, the summed lift, the four crank torques and
    speeds; ``poses`` is qpos over the last wingbeat. At the other speeds: only the summary, printed."""
    L, S, step, out = vec.L, dict(np.load(DESIGN / "vec_sched.npz")), vec.L.Drive.step, {}
    for v in speeds:
        rows, poses = [], []

        def rec_step(self):
            lift = step(self)
            m, d, ids = self.sim.model, self.sim.data, self.sim.crank_ids
            Ra, row = d.xmat[m.body("airframe").id].reshape(3, 3), [lift, *d.actuator_force[ids], *d.actuator_velocity[ids]]
            for sgn, s in zip((1, -1), "LR"):
                span = Ra.T @ d.xmat[m.body(f"{s}_wing").id].reshape(3, 3)[:, 2] * sgn        # span axis (wing local z) in the body frame
                row += [math.atan2(span[0], span[1]), math.asin(np.clip(span[2], -1, 1)), d.qpos[m.joint(f"{s}_wing_pitch").qposadr[0]]]
            rows.append(row); poses.append(d.qpos.copy())
            return lift

        L.Drive.step, L.FAST = rec_step, False                                # the Python loop: every step can be seen
        try:
            u = S["u"][list(S["v"]).index(v)]; bird, rel = vec.release(DESIGN, v, u)
        finally:
            L.Drive.step, L.FAST = step, True
        dt, T = bird.model.opt.timestep, 2 * math.pi / bird.omega / math.exp(u[0]); n, W = round(T / dt), bird.model.body_mass.sum() * 9.81
        r = np.array(rows)[-keep * n:]; az = np.unwrap(r[:, 9]); beats = np.array(rows)[-6 * n:, 0].reshape(6, n).mean(1)
        lift = r[:n, 0]; up = np.gradient(az[:n]) > 0; tq = np.abs(r[:, 1:5]); deg = np.degrees
        print(f"tethered at {v:g} m/s: weight {W * 1e3:.0f} mN, f {1 / T:.1f} Hz | stroke {deg(np.ptp(az)):.0f} deg p-p, deviation {deg(r[:, 10].min()):.0f}..{deg(r[:, 10].max()):.0f}, "
              f"pitch {deg(r[:, 11].min()):.0f}..{deg(r[:, 11].max()):.0f} deg | lift mean {r[:, 0].mean() * 1e3:.0f} mN, max {r[:, 0].max():.2f} N, beat means {beats.min() * 1e3:.1f}..{beats.max() * 1e3:.1f}; "
              f"{lift[up].sum() / lift.sum():.0%} of it while the stroke angle grows ({up.mean():.0%} of the beat), peaks {lift[up].max():.2f} / {lift[~up].max():.2f} N | "
              f"motoring power {np.maximum(r[:, 1:5] * r[:, 5:9], 0).sum(1).mean():.2f} W | peak torque per crank {np.round(tq.max(0) * 1e3)} mNm, rms {np.round(np.sqrt((tq ** 2).mean(0)) * 1e3)}")
        if not out:
            out = dict(t=np.arange(len(r)) * dt, period=T, weight=W, lift=r[:, 0], torque=r[:, 1:5], stroke=r[:, [9, 12]], deviation=r[:, [10, 13]],
                       pitch=r[:, [11, 14]], poses=np.array(poses[-n::8]))
    np.savez_compressed(OUT / "bench.npz", **{k: np.asarray(x, np.float32) if k not in ("poses",) else x for k, x in out.items()})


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
    for name in sys.argv[1:] or ("bench", "flight"):
        {"bench": bench, "flight": flight}[name]()
