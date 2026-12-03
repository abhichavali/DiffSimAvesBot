#!/usr/bin/env python3
"""Simulate the data behind the RSS 2026 abstract's figures (CPU MuJoCo, a few minutes).

    PYTHONPATH=src uv run python paper/rss2026/make_data.py [bench] [flight]

Writes paper/rss2026/figs/data/{bench,flight}.npz; make_figures.py plots them. The design is designs/hummer/free-mini2
(env DESIGN=designs/hummer/free-fast re-makes the 0.70 m bird's data), stepped at its own world.timestep.
"""
import math
import os
import sys
from argparse import Namespace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
OUT = Path(__file__).resolve().parent / "figs" / "data"
DESIGN = ROOT / os.environ.get("DESIGN", "designs/hummer/free-mini2")
TG, CONTROL = DESIGN / "shoulder.tg", DESIGN / "control.tg"


def dt_ms():
    from morphology.tg_parser import load_morphology

    return load_morphology(TG).world.timestep * 1e3


def bench(n_cradle=30, keep=3):
    """The tethered bird at trim: the launch cradle holds the mean pose while the phase-locked hover drive
    flaps the wings (hover.launch.release, Drive.step hooked as opt/cruise/evalw.py does). Per step over the
    last ``keep`` wingbeats: both wings' emergent stroke / deviation / passive pitch in the body frame, the
    summed lift, the four crank torques and speeds. ``poses`` is qpos over the last wingbeat."""
    from hover import launch as L
    from hover.policy import load_flight_policy

    fp = load_flight_policy(CONTROL)
    bird = L.load_bird(TG, control=CONTROL, dt_ms=dt_ms())
    m = bird.model
    wings = [m.body(f"{s}_wing").id for s in "LR"]
    pitch = [m.joint(f"{s}_wing_pitch").qposadr[0] for s in "LR"]
    rows, poses, step = [], [], L.Drive.step

    def rec_step(self):
        lift = step(self)
        d, ids = self.sim.data, self.sim.crank_ids
        poses.append(d.qpos.copy())
        del poses[:-n]                                               # the last wingbeat's poses
        Ra = d.xmat[bird.af].reshape(3, 3)
        row = [lift, *d.actuator_force[ids], *d.actuator_velocity[ids]]
        for sgn, w, p in zip((1, -1), wings, pitch):
            span = Ra.T @ d.xmat[w].reshape(3, 3)[:, 2] * sgn        # span axis (wing local z) in the body frame
            row += [math.atan2(span[0], span[1]), math.asin(np.clip(span[2], -1, 1)), d.qpos[p]]
        rows.append(row)
        return lift

    T, dt = 2 * math.pi / bird.omega, m.opt.timestep
    n = round(T / dt)
    L.Drive.step = rec_step
    try:
        rel = L.release(bird, fp.theta, fp.attitude, fp.K, n_cradle=n_cradle, n_avg=keep, k_phi=fp.phase_lock,
                        cradle_hz=fp.cradle_hz)
    finally:
        L.Drive.step = step
    full = np.array(rows)
    beat_lift = full[:, 0].reshape(n_cradle, n).mean(1)
    r = full[-keep * n:]
    W = m.body_mass.sum() * 9.81
    power = (full[:, 1:5] * full[:, 5:9]).sum(1).reshape(n_cradle, n).mean(1)
    np.savez(OUT / "bench.npz", t=np.arange(len(r)) * dt, period=T, weight=W, lift=r[:, 0], torque=r[:, 1:5],
             crank_vel=r[:, 5:9], stroke=r[:, [9, 12]], deviation=r[:, [10, 13]], pitch=r[:, [11, 14]],
             beat_lift=beat_lift, beat_power=power, cradle_wrench=rel.cradle_wrench,
             poses=np.array(poses[::8]))                               # the last wingbeat, for the model figure
    tq = np.abs(r[:, 1:5])
    print(f"tethered: weight {W * 1e3:.0f} mN, f {1 / T:.2f} Hz, {n} steps per beat | stroke L "
          f"{np.degrees(np.ptp(r[:, 9])):.0f} deg p-p, mean {np.degrees(r[:, 9].mean()):.0f}, deviation "
          f"{np.degrees(r[:, 10].min()):.0f}..{np.degrees(r[:, 10].max()):.0f}, pitch {np.degrees(r[:, 11].min()):.0f}.."
          f"{np.degrees(r[:, 11].max()):.0f} deg | lift mean {r[:, 0].mean() * 1e3:.0f} mN (last 10 beats "
          f"{beat_lift[-10:].min() * 1e3:.0f}..{beat_lift[-10:].max() * 1e3:.0f}) | power {power[-10:].mean():.2f} W | "
          f"peak torque {tq.max() * 1e3:.0f} mNm | residual cradle force {np.round(rel.cradle_wrench[:3] * 1e3, 1)} mN")


def flight(beats=120):
    """Free flight of the released bird: open loop, the per-wingbeat LQR and the gain tuned through the
    differentiable simulator (when the design dir has them), the last two with verify_hover's pushes at wingbeats
    30 / 60 / 90. Also prints each flight's peak crank torque and mean motoring power (every step, Drive.step hooked)."""
    from hover import evaluate as E
    from hover import launch as L

    DT, crank, step = dt_ms(), [], L.Drive.step

    def rec_step(self):
        out = step(self)
        d, ids = self.sim.data, self.sim.crank_ids
        crank.append((np.abs(d.actuator_force[ids]).max(), np.maximum(d.actuator_force[ids] * d.actuator_velocity[ids], 0).sum()))
        return out

    def spec(**kw):
        a = Namespace(open_loop=False, lqr=None, ctrl=None, obs=None, mode="lqg", process_scale=1.0, noise_scale=None,
                      pos_noise_scale=1.0, pos_latency_ms=0.0, att_mode=None, seed=0)
        a.__dict__.update(kw)
        return E.spec_from_args(a, CONTROL)

    runs = {"open": (spec(open_loop=True), None)}
    if (DESIGN / "lqr.npz").exists():
        runs["lqr"] = (spec(lqr=DESIGN / "lqr.npz"), E.VERIFY_PUSHES)
    if (DESIGN / "hover_arx.npz").exists():              # free-mini: the controller on the model with memory
        runs["arx"] = (spec(ctrl=DESIGN / "hover_arx.npz"), E.VERIFY_PUSHES)
    if (DESIGN / "hover_learned.npz").exists():          # free-mini2: the gain learned from zero (learn_memory_gain.py)
        runs["learned"] = (spec(ctrl=DESIGN / "hover_learned.npz"), E.VERIFY_PUSHES)
    runs.update({name: (spec(lqr=DESIGN / f), E.VERIFY_PUSHES) for name, f in
                 (("diffsim", "diffsim_gain_tune.npz"), ("diffsim_zero", "diffsim_gain_zero.npz")) if (DESIGN / f).exists()})
    out = {}
    L.Drive.step = rec_step
    try:
        for name, (sp, kicks) in runs.items():
            crank.clear()
            tr, _, _ = E.fly(sp, TG, CONTROL, DT, beats, kicks=kicks)
            out[name] = tr
            tilt, c = np.degrees(np.linalg.norm(tr[:, 3:5], axis=1)), np.array(crank)
            print(f"flight {name}: {len(tr) - 1} wingbeats, tilt max {tilt.max():.1f} deg, pos max "
                  f"{np.linalg.norm(tr[:, :3], axis=1).max() * 1e3:.0f} mm | crank torque peak {c[:, 0].max() * 1e3:.0f} mNm "
                  f"(99.9th percentile {np.percentile(c[:, 0], 99.9) * 1e3:.0f}), motoring power {c[:, 1].mean():.1f} W", flush=True)
    finally:
        L.Drive.step = step
    _, _, fp = E.load(TG, CONTROL, DT)
    np.savez(OUT / "flight.npz", beat_s=2 * math.pi / fp.control.omega, **out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ("bench", "flight"):
        {"bench": bench, "flight": flight}[name]()
