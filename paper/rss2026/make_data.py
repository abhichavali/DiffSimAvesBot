#!/usr/bin/env python3
"""Simulate the data behind the RSS 2026 abstract's figures (CPU MuJoCo, about 4 minutes).

    PYTHONPATH=src uv run python paper/rss2026/make_data.py [wingbeat] [joint] [tendons] [loads] [flight]

Writes paper/rss2026/figs/data/{wingbeat,joint,tendons,loads,flight}.npz; make_figures.py plots them. The design is designs/hummer/free-mini4 (env DESIGN: another one
with a vector_schedule). learned_gain.npz there holds the gains learned from zero (opt/mini/vec_learn.py, then `vec.py tune`), for the same trims.
"""
import copy
import math
import os
import re
import shutil
import sys
import tempfile
from multiprocessing import Pool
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


def joint(speeds=(0, 5)):
    """The left shoulder over the free wingbeats of wingbeat.npz, cranks locked at each pose: the rotational stiffness of the tendon net about the stroke
    axis (body z), the deviation axis and the span, with the strut free to shift (static condensation of the 6 x 6 tangent stiffness), and the energy
    in the tendons. joint.npz gets the hover."""
    bird, _ = vec.release(DESIGN, 0.0, np.load(DESIGN / "vec_sched.npz")["u"][0]); m = bird.model; d = mujoco.MjData(m)
    strut, a, h = m.body("L_part_1").id, m.joint("L_part_1_freejoint").qposadr[0], 1e-5
    tendons = [t for t in range(m.ntendon) if m.tendon(t).name.startswith("L_")]; k, rest = m.tendon_stiffness[tendons], m.tendon_lengthspring[tendons, 1]
    ends = np.array([sorted(m.wrap_objid[m.tendon_adr[t]:][:2], key=lambda s: m.site_bodyid[s] != strut) for t in tendons])        # the strut's site first

    def pull(q, p):
        """(force and moment about p of the tendons on the strut, tensions)"""
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); x, e = d.site_xpos[ends[:, 0]], np.diff(d.site_xpos[ends], axis=1)[:, 0]
        n = np.linalg.norm(e, axis=1); T = k * np.maximum(0, n - rest); f = (T / n)[:, None] * e
        return np.r_[f.sum(0), np.cross(x - p, f).sum(0)], T

    def moved(q, step):
        """q with the strut shifted by step[:3] and turned by step[3:] rad about its own origin (world axes)"""
        q, r = q.copy(), np.zeros(4); n = np.linalg.norm(step[3:]); q[a:a + 3] += step[:3]
        mujoco.mju_axisAngle2Quat(r, step[3:] / n if n else [1.0, 0, 0], n); mujoco.mju_mulQuat(q[a + 3:a + 7], r, q[a + 3:a + 7].copy())
        return q

    for v in speeds:
        K, E, tension = [], [], []
        for q in np.load(OUT / "wingbeat.npz")[f"poses{v}"]:
            _, T = pull(q, np.zeros(3)); E.append((T ** 2 / k).sum() / 2); tension.append(T)
            p, up, span = d.xpos[strut].copy(), *(d.xmat[m.body(b).id].reshape(3, 3)[:, 2].copy() for b in ("airframe", "L_wing"))
            dev = np.cross(up, span); axes = np.array([up, dev / np.linalg.norm(dev), span]); step = np.diag([h] * 3 + [100 * h] * 3)
            J = np.transpose([(pull(moved(q, -s), p)[0] - pull(moved(q, s), p)[0]) / (2 * s.max()) for s in step])
            turn = J[3:, 3:] - J[3:, :3] @ np.linalg.solve(J[:3, :3], J[:3, 3:]); K.append([x @ turn @ x for x in axes])
        K, E, tension = np.array(K), np.array(E), np.array(tension); arc = [m.tendon(t).name for t in tendons].index("L_motor_t1")
        print(f"shoulder at {v:g} m/s, stiffness about stroke / deviation / span axis [N m/rad]: mean {K.mean(0).round(3)}, from {K.min(0).round(3)} to {K.max(0).round(3)} | tendon energy per side "
              f"{E.min() * 1e3:.1f}..{E.max() * 1e3:.1f} mJ, given back per beat {np.maximum(0, -np.diff(np.r_[E, E[0]])).sum() * 1e3:.1f} mJ | tension up to {tension[:, :arc].max():.1f} N structural, {tension[:, arc:].max():.1f} N motor | "
              f"taut structural tendons {(tension[:, :arc] > 0).sum(1).min()} to {(tension[:, :arc] > 0).sum(1).max()} of {arc}")
        if not v:
            np.savez_compressed(OUT / "joint.npz", stiffness=K.astype(np.float32), energy=E.astype(np.float32), tension=tension.astype(np.float32))


def _hover(a):
    d, u, k = a
    return vec.measure(d, 0.0, u + np.r_[math.log(k), np.zeros(6)])


def _trim(a):
    return vec.trim(*a)[:3]


def tendons(scales=(.4, .6, .8, 1, 1.25, 1.5), rates=np.arange(.5, 1.55, .1)):
    """The shoulder's 24 structural tendons made softer and stiffer by one factor (rest lengths kept), in hover on the launch cradle: the hover command at
    several flapping rates -> tendons.npz, and new hover trims. Then the design's strings against tendons that push when slack."""
    u, text = np.load(DESIGN / "vec_sched.npz")["u"][0], (DESIGN / "shoulder.tg").read_text(); i, j = text.index("    overrides:"), text.index("motors:")
    slack, cable = "    slack_damping = false\n", "    pull_only = true\n"; assert text.count(slack) == text.count(cable) == 1
    stiffer = lambda k: text[:i] + re.sub(r"stiffness: ([0-9.]+)", lambda x: f"stiffness: {float(x[1]) * k:.6f}", text[i:j]) + text[j:]
    kinds = {"a slack tendon's damper pushes": text.replace(slack, ""), "two-way springs": text.replace(slack, "").replace(cable, "")}
    with tempfile.TemporaryDirectory() as tmp, Pool(4) as pool:
        def design(name, t):
            d = shutil.copytree(DESIGN, Path(tmp) / name); (d / "shoulder.tg").write_text(t); return d
        nets, kind = [design(f"net{k}", stiffer(k)) for k in scales], [design(f"kind{n}", t) for n, t in enumerate(kinds.values())]
        o = pool.map(_hover, [(d, u, r) for d in nets for r in rates] + [(d, u, 1.0) for d in kind], chunksize=1)
        new = pool.map(_trim, [(d, 0.0, u) for d in nets + kind], chunksize=1)
    say = lambda x: "blew up" if x is None else f"{x['f']:.1f} Hz, stroke {x['stroke']:.0f} deg, lift {1 + x['F'][2]:.2f} W, {x['P']:.1f} W, peak {x['peak']:.0f} mNm"
    out = {k: np.array([np.nan if x is None else f(x) for x in o[:len(nets) * len(rates)]]).reshape(len(nets), -1)
           for k, f in dict(f=lambda x: x["f"], stroke=lambda x: x["stroke"], lift=lambda x: 1 + x["F"][2], P=lambda x: x["P"], spread=lambda x: x["cvd"]).items()}
    for n, k in enumerate(scales):
        b = np.nanargmax(out["lift"][n]); print(f"net x{k}: most lift {out['lift'][n, b]:.2f} W at {out['f'][n, b]:.1f} Hz | new hover trim {'found' if new[n][0] else 'NOT FOUND'}: {say(new[n][2])}")
    for name, x, (ok, _, y) in zip(kinds, o[-2:], new[-2:]):
        print(f"{name}: same command {say(x)} | new hover trim {'found' if ok else 'NOT FOUND'}: {say(y)}")
    np.savez_compressed(OUT / "tendons.npz", scale=np.array(scales), **{k: x.astype(np.float32) for k, x in out.items()})


def _steady(v, beats=6):
    """The last wingbeat of a free flight held at v: torque and speed of the left cranks at every step, and where the crank power goes [W]: net crank
    power, motoring power, air, joint friction, and the rest (tendons, and the stops of the pitch hinge)."""
    S, L = dict(np.load(DESIGN / "vec_sched.npz")), vec.L; law = vec.Vectored(S); law.vel = law.target = v * vec.FWD; bird, rel = vec.release(DESIGN, v, S["u"][list(S["v"]).index(v)])
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy(); m, d, ids = sim.model, sim.data, sim.crank_ids
    apply, step, rows, air = sim.aero.apply, mujoco.mj_step, [], [0]

    def spy(*a, **k):
        before = d.qfrc_applied.copy(); r = apply(*a, **k); air[0] = d.qfrc_applied - before; return r

    def watched(mm, dd, *a):
        v0 = dd.qvel.copy(); step(mm, dd, *a); mid, T, w = (v0 + dd.qvel) / 2, dd.actuator_force[ids], dd.actuator_velocity[ids]
        rows.append([(T * w).sum(), np.maximum(T * w, 0).sum(), -(air[0] @ mid), (mm.dof_damping * mid ** 2).sum(), *T[:2], *w[:2]])
    sim.aero.apply, mujoco.mj_step, L.FAST = spy, watched, False
    try:
        for _ in range(beats):
            mujoco.mj_forward(m, d); th, _x = law(bird, d, rel.com_ref); t0, rows[:] = d.time, []; drive.set_theta(th); drive.beat(); law.advance(d.time - t0)
    finally:
        mujoco.mj_step, L.FAST = step, True
    r = np.array(rows); net, motor, aero, joints = r[:, :4].mean(0)
    return np.array([net, motor, aero, joints, net - aero - joints]), np.abs(r[:, 4:6]) * 1e3


def _move(kw):
    return vec.fly(DESIGN, dict(np.load(DESIGN / "vec_sched.npz")), **kw)


def loads(speeds=(0., 1., 2., 3., 4., 5.)):
    """Crank power and torque: in steady free flight at each speed, and in every wingbeat of the 16 flight tests of Table II."""
    up = [((5, 0, 0), 60), ((0, 0, 0), 60)]
    tests = {"speed": [dict(route=up), dict(route=up, accel=2.5), dict(route=[((0, 0, 0), 200)])],
             "move": [dict(route=[(c, 30) for c in ((0, .7, 0), (0, -.7, 0), (0, 0, .6), (0, 0, -.6), (0, 0, 0))]),
                      dict(route=[(c, 30) for c in ((3, 0, 0), (3, .5, 0), (3, -.5, 0), (3, 0, .5), (3, 0, -.5), (0, 0, 0))]),
                      dict(route=[((5, 0, 0), 20), ((5, .5, 0), 30), ((5, 0, .5), 30), ((5, 0, -.5), 30), ((2, 0, 0), 20)]), dict(route=[((2, .5, .3), 40), ((4, -.5, -.3), 40), ((1, 0, 0), 20)])],
             "push": [dict(route=[((v, 0, 0), 130)], v0=float(v), pushes=vec.pushes(k)) for v in (0, 3, 5) for k in (1, 2, 3)]}
    kinds = [k for k, x in tests.items() for _ in x]
    with Pool(4) as pool:
        steady, flown = pool.map_async(_steady, speeds, chunksize=1), pool.map(_move, [kw for x in tests.values() for kw in x], chunksize=1); steady = steady.get()
    assert all(ok for ok, _ in flown), "a flight test was lost"
    P = np.array([p for p, _ in steady]); peak, rms = (np.array([f(T) for _, T in steady]) for f in (lambda T: T.max(0), lambda T: np.sqrt((T ** 2).mean(0))))
    for v, p, a, b in zip(speeds, P, peak, rms):
        print(f"{v:g} m/s: net {p[0]:.2f} W (motoring {p[1]:.2f}) = air {p[2]:.2f} + joint friction {p[3]:.2f} + tendons and stops {p[4]:.2f} | SUPRA / PECT peak {a.round(1)} rms {b.round(1)} mNm")
    out = {}
    for k in tests:
        g = [x for n, (_, x) in zip(kinds, flown) if n == k]; out[f"{k}_P"], out[f"{k}_peak"] = (np.concatenate([x[c] for x in g]) for c in ("P", "peak"))
        print(f"{k}: {len(out[k + '_P'])} wingbeats, power {out[k + '_P'].min():.1f}..{out[k + '_P'].max():.1f} W (mean {out[k + '_P'].mean():.1f}), peak torque {out[k + '_peak'].min():.0f}..{out[k + '_peak'].max():.0f} mNm")
    held = {}
    for n, (_, g) in zip(kinds, flown):
        for i in range(12, len(g["P"])) if n == "move" else ():                            # wingbeats that come at least 12 after the last change of the command
            if (g["cmd"][i - 12:i + 1] == g["cmd"][i]).all():
                held.setdefault(tuple(float(c) for c in g["cmd"][i].round(2)), []).append((g["P"][i], g["peak"][i]))
    print("held velocities (forward, left, up): " + ", ".join(f"{c} {np.mean(x, 0)[0]:.1f} W {np.max(x, 0)[1]:.0f} mNm" for c, x in held.items()))
    x = np.linspace(0, 1, 400); wave = np.array([[np.interp(x, np.linspace(0, 1, len(T)), T[:, i]) for i in (0, 1)] for _, T in steady])
    np.savez_compressed(OUT / "loads.npz", v=np.array(speeds), **{k: np.asarray(y, np.float32) for k, y in dict(out, P=P, peak=peak, rms=rms, wave=wave).items()})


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
    for name in sys.argv[1:] or ("wingbeat", "joint", "tendons", "loads", "flight"):
        {"wingbeat": wingbeat, "joint": joint, "tendons": tendons, "loads": loads, "flight": flight}[name]()
