"""Force-vectored flight of the mini bird (hover.vector): trim it up the speeds, identify it, build its schedule and fly it.

A design dir needs shoulder.tg and a control.tg with hover_attitude; only its crank speed and attitude are used. Runs in
C (HOVER_FAST is set here).

    python opt/mini/vec.py ladder <dir> 0,1,2,3 [--u0 g,pitch]                   # trims -> <dir>/vec_ladder.json
    python opt/mini/vec.py build  <dir> [--trials 0]                             # + finite differences (240: random flights) + LQR -> <dir>/vec_sched.npz
    python opt/mini/vec.py tune   <dir> [--gens 25]                              # its feedback weights, on flights (~40 s a generation)
    python opt/mini/vec.py tune   <dir> --random 32 --out f.npz                  # ... and on random flights of birds with weight errors
    python opt/mini/vec.py fly    <dir> --route "2,0,0:60 0,0,0:40" [--accel 1.5] [--limit 0.15] [--pushes 1] [--log f.npz]
    python opt/mini/vec.py random <dir> [--n 40]                                 # survivors of random routes with pushes, with and without weight errors
Route legs: forward,left,up velocity [m/s] : wingbeats held after the ramp. Speeds above the ladder's end are refused.
"""
import argparse
import copy
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["HOVER_FAST"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/mini")]
import mujoco
import numpy as np

from hover import launch as L
from hover import lqr as Q
from hover.fast import COLS
from hover.policy import load_flight_policy
from hover.trim import attitude as rot_att
from hover.vector import FLIGHT, SYM, Vectored, theta

DT = float(os.environ.get("DT_MS", 0.02))
NP = int(os.environ.get("NP", max(1, (os.cpu_count() or 2) - 2)))
C = {k: i for i, k in enumerate(COLS)}
FWD, LAT = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])                  # the bird is symmetric about x-z
# Excitation for the identification and LQR tolerance per input (hover.vector's 13)
U_STD, U_TOL = 0.3 * np.r_[.01, np.full(8, .012), .015, .01, .015, .01], np.r_[.03, np.full(8, .05), .1, .05, .1, .05]
# Identification flights stay this small on purpose: 10x larger ones leave the linear range (15-21% model error, not 2-4%) and give gains that lose the bird.
KICK = 0.03 * np.r_[np.zeros(3), [.02] * 3, [.03] * 3, [.3] * 3]


def release(d, v, u, n_cradle=22, n_avg=6, rows=None):
    """Settle on trim u (hover.vector.theta) in the cradle moving at v (vector or forward speed)."""
    d, v = Path(d), np.asarray(v if np.ndim(v) else v * FWD, float)
    fp = load_flight_policy(d / "control.tg")
    bird = L.load_bird(d / "shoulder.tg", control=d / "control.tg", theta_g=u[0], dt_ms=DT)
    bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    if rows is not None:
        L.SINKS.append(rows.append)
    try:
        return bird, L.release(bird, theta(u), rot_att(fp.attitude, (0.0, float(u[1]))), 1, n_cradle=n_cradle, n_avg=n_avg,
                               k_phi=fp.phase_lock, v=v, cradle_hz=bird.omega * math.exp(u[0]) / 2 / math.pi / 5.5)
    finally:
        if rows is not None:
            L.SINKS.pop()


def segments(a, b, c, e):
    """Distance between the segments a-b and c-e (arrays (..., 3)), and on which side a-b passes c-e (0: beyond an end)."""
    u, v, w = b - a, e - c, a - c
    uu, uv, vv, uw, vw = ((x * y).sum(-1) for x, y in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    s = np.clip((uv * vw - vv * uw) / np.maximum(uu * vv - uv ** 2, 1e-18), 0, 1); t = np.clip((uv * s + vw) / vv, 0, 1); s = np.clip((uv * t - uw) / uu, 0, 1)
    return np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1), np.sign((np.cross(u, v) * w).sum(-1)) * ((s > 0) & (s < 1) & (t > 0) & (t < 1))


def _joint_gaps(rel, n, k=24):
    """Smallest gap [mm] over one more wingbeat of n steps, seen at k phases, between the left joint's rigid parts that move against
    each other: wing strut - fixed strut, struts - crank disks and arms, crank arm - the other disk and the right cranks, all of them - the payload's boxes
    Crank arms count as 2 mm wide (drawn 5), the disk as the motor and gear can. Then the smallest gap [mm] from a left motor tendon, past
    the first 2 mm from its pin, to its own disk, and how deep [mm, summed] the left tendons pass through other tendons."""
    m, d = rel.sim.model, rel.sim.data
    name = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    M, F = ([i for i, x in enumerate(name) if x.startswith(p) and "rod" in x] for p in ("L_part_1", "L_part_2"))
    disk, arm = ([name.index(f"L_{c}_{x}") for c in ("t1", "t4")] for x in ("disk_geom", "crank_arm"))
    pairs = [(a, b) for a in M for b in F] + [(a, b) for a in M + F for b in disk + arm] + [(arm[0], disk[1]), (arm[1], disk[0])]
    pairs += [(a, name.index(f"R_{c}_{x}")) for a in arm for c in ("t1", "t4") for x in ("disk_geom", "crank_arm")]
    pairs += [(a, i) for a in M + F + disk + arm for i, x in enumerate(name) if x.startswith("payload_box")]
    m.geom_size[[i for i, x in enumerate(name) if x.endswith("_crank_arm")], 0] = 0.001          # nothing collides: only the gaps see it
    gap = own = 0.02; X = []
    ends = m.wrap_objid[m.tendon_adr[:, None] + [0, 1]]; pen = name.index("L_t1_pillar_geom"); m.geom_type[pen] = mujoco.mjtGeom.mjGEOM_CAPSULE    # an unused geom, laid along a tendon
    motor = [(*ends[m.tendon(f"L_motor_{c}").id], g) for c, g in zip(("t1", "t4"), disk)]
    for _ in range(k):
        rel.drive.advance(n // k); mujoco.mj_kinematics(m, d)
        gap = min([gap] + [mujoco.mj_geomDistance(m, d, a, b, 0.02, None) for a, b in pairs])
        X.append(d.site_xpos.copy())
        for i, pin, g in motor:
            line = X[-1][i] - X[-1][pin]; h = np.linalg.norm(line); q, R = np.zeros(4), np.zeros(9)
            mujoco.mju_quatZ2Vec(q, line / h); mujoco.mju_quat2Mat(R, q)
            d.geom_xpos[pen], d.geom_xmat[pen], m.geom_size[pen, :2] = X[-1][pin] + line * (h + 2e-3) / 2 / h, R, (3e-4, h / 2 - 1e-3)
            own = min(own, mujoco.mj_geomDistance(m, d, pen, g, 0.02, None))
    X, deep = np.array(X), 0.0
    for i in range(m.ntendon):
        for j in range(m.ntendon):
            L, R = (m.tendon(t).name.startswith("L") for t in (i, j))
            if L and (not R or j < i) and len({*ends[i], *ends[j]}) == 4:
                x, side = segments(*(X[:, e] for e in (*ends[i], *ends[j])))
                if (side * np.roll(side, 1) < 0).any():
                    deep += min((x * side).max(), (-x * side).max())
    return gap * 1e3, own * 1e3, deep * 1e3


def measure(d, v, u, n_cradle=22, n_avg=6):
    """Mean aero minus weight at a trim (F in weights, M in mN m, on the bird) and the wingbeat's loads; None if it blows up."""
    rows = []
    try:
        bird, rel = release(d, v, u, n_cradle, n_avg, rows)
    except (FloatingPointError, ValueError):
        return None
    W, x_orbit = bird.model.body_mass.sum() * 9.81, rel.x_orbit.tolist()
    n = round(2 * math.pi / (bird.omega * math.exp(u[0])) / bird.model.opt.timestep)
    r = rows[0][-n_avg * n:]; b = r.reshape(n_avg, n, -1); az = np.unwrap(r[:, C["stroke"]])
    tq, om = np.abs(r[:, C["T_L1"]:C["T_R4"] + 1]), np.abs(r[:, C["w_L1"]:C["w_R4"] + 1])
    lift = b[:, :, C["lift"]].mean(1); (strut, own, deep) = _joint_gaps(rel, n)
    return dict(x=x_orbit, F=(-rel.cradle_wrench[:3] / W).tolist(), M=(-rel.cradle_wrench[3:] * 1e3).tolist(), W=W, f=1 / (n * bird.model.opt.timestep),
                peak=float(tq.max() * 1e3), P=float(r[:, C["P_mot"]].mean()), P_aero=-float(r[:, C["P_applied"]].mean()),
                P_motor=float((r[:, C["T_L1"]:C["T_R4"] + 1] * r[:, C["w_L1"]:C["w_R4"] + 1]).clip(0).mean(0).max()), w_max=float(om.max()),
                stroke=float(np.degrees(np.ptp(az[-n:]))), net=float(np.degrees(abs(az[-1] - az[0])) / n_avg),
                mid=float(np.degrees(az[-n:].max() + az[-n:].min()) / 2),
                wp=np.degrees([r[:, C["pitch_L"]].min(), r[:, C["pitch_L"]].max()]).tolist(), tension=float(r[:, C["tension"]].max()),
                cvd=float(np.std(lift) / W), rms=(np.sqrt((tq ** 2).mean(0)) * 1e3).round(1).tolist(),
                clear_mid=float(r[:, C["clear_mid"]].min() * 1e3), clear_box=float(r[:, C["clear_box"]].min() * 1e3), clear_strut=strut, clear_own=own, cross=float(deep))


def resid(o):
    return np.array([o["F"][0], o["F"][2], o["M"][1] / 3])                      # tolerance 0.015: 1.5% of the weight, 0.045 mN m


# Trim unknowns u = [g, body pitch, delta_t4, a_t1, b_t1, a_t4, b_t4]: finite-difference step, largest step, and the size at
# which each costs the same (flap rate and body pitch are free; of the others the solver takes the smallest set that balances).
STEP, CAP = np.r_[.02, .03, .05, np.full(4, .03)], np.r_[.12, .3, .3, np.full(4, .15)]
SIZE = np.r_[3., 10., .2, np.full(4, .1)]


def _measure(a):
    return measure(*a[:3], **a[3])


def trim(d, v, u, J=None, tol=0.015, iters=10, pool=None, **kw):
    """Newton (Broyden between refreshed Jacobians) on the force and pitching moment. Returns (ok, u, measurement, J (3, 7))."""
    u = np.r_[u, np.zeros(7 - len(u))]; o = measure(d, v, u, **kw); best = None; run = pool.map if pool else lambda f, x: list(map(f, x))
    for it in range(iters):
        if o is None:
            if best is None:
                break
            u = 0.5 * (u + best[0]); o = measure(d, v, u, **kw); continue
        r = resid(o)
        if best is None or np.abs(r).max() < 0.7 * np.abs(resid(best[1])).max():
            best, stall = (u.copy(), o), 0
        else:
            stall += 1
        if np.abs(r).max() < tol:
            return True, u, o, J
        if J is None or stall > 1:
            q = run(_measure, [(d, v, u + STEP * np.eye(7)[j], kw) for j in range(7)]); stall = 0
            if None in q:
                break
            J = np.stack([(resid(q[j]) - r) / STEP[j] for j in range(7)], 1)
        s = SIZE * (np.linalg.pinv(J * SIZE, rcond=1e-3) @ (J @ u - r)) - u; s *= min(1.0, *(CAP / np.maximum(1e-9, np.abs(s))))
        u = u + s; o = measure(d, v, u, **kw)
        if o is not None:
            J = J + np.outer(resid(o) - r - J @ s, s / SIZE ** 2) / (s @ (s / SIZE ** 2))
    if best is None:
        return False, u, None, None
    return bool(np.abs(resid(best[1])).max() < tol), best[0], best[1], J


def ladder(d, speeds, u0=(0, 0, 0), J=None, **kw):
    """Trims up the speeds, each warm-started by extrapolating the last two. Stops at the first failure."""
    out = []
    for v in speeds:
        u = np.r_[u0, np.zeros(7 - len(u0))]
        if len(out) >= 2 and v != out[-1]["v"]:
            a, b = out[-2], out[-1]
            u = np.array(b["u"]) + (np.array(b["u"]) - a["u"]) * (v - b["v"]) / (b["v"] - a["v"])
        elif out:
            u = np.array(out[-1]["u"])
        ok, u, o, _ = trim(d, v, u, J, **kw)           # J is measured afresh at each speed: a carried one drifts into large ripples
        out.append(dict(v=v, ok=ok, u=[float(x) for x in u], **(o or {})))
        if not ok:
            break
    return out


def show(e):
    if "F" not in e:
        return f"v {e['v']:+.2f} blew up"
    return (f"v {e['v']:+.2f} {'ok ' if e['ok'] else 'BAD'} f {e['f']:.1f} Hz pitch {math.degrees(e['u'][1]):+5.1f} deg phase {e['u'][2]:+.2f} ripple {np.round(e['u'][3:], 2).tolist()} | peak {e['peak']:.0f} mNm "
            f"P {e['P']:.1f} W (aero {e['P_aero']:.1f}, max motor {e['P_motor']:.1f}) stroke {e['stroke']:.0f} wing pitch {e['wp'][0]:.0f}..{e['wp'][1]:.0f} deg "
            f"tension {e['tension']:.0f} N cvd {e['cvd']:.4f} clear {e['clear_mid']:.0f}/{e['clear_box']:.0f}/{e.get('clear_strut', 0):.1f} mm | res {np.round(resid(e), 3).tolist()}")


# ---- closed loop ----------------------------------------------------------------------------------------------------
def _init(d, v, u):
    bird, rel = release(d, v, u)
    Q._W.update(bird=bird, rel=rel, theta=theta(u), v=np.asarray(v if np.ndim(v) else v * FWD, float))


def _trial(a):
    """One open-loop flight from the trim: a small rigid kick, a random input every wingbeat -> strobed states, inputs. ``a`` = (seed,
    beats), or for a finite difference (kick (12), input (13) of the second wingbeat alone, beats)."""
    *how, beats = a; rng = None if len(how) == 2 else np.random.default_rng(how[0])
    bird, th, rel, v = (Q._W[k] for k in ("bird", "theta", "rel", "v"))
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy()
    m, d = sim.model, sim.data
    k = KICK * rng.normal(size=12) if rng else how[0]; ang = max(np.linalg.norm(k[3:6]), 1e-12)
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, k[3:6] / ang, ang)
    L.rotate_bird(m, d, q, rotate_vel=True); L.kick(m, d, k); mujoco.mj_forward(m, d)
    X, U, t = [L.strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit], [], 0.0
    try:
        for i in range(beats):
            u = U_STD * rng.normal(size=13) if rng else how[1] * (i == 1); t0 = d.time
            drive.set_theta(th + u); drive.beat(); mujoco.mj_forward(m, d); t += d.time - t0
            x = L.strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit; x[:3] -= v * t
            X.append(x); U.append(u)
    except FloatingPointError:
        return None
    return np.array(X), np.array(U)


MIRROR_X = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.])          # the state and the inputs of the mirrored flight (left <-> right)
MIRROR_U = [0, 3, 4, 1, 2, 7, 8, 5, 6, 11, 12, 9, 10]


CUT = 3e-3      # singular values of the fit below this share of the largest are dropped. At 1e-8 the finite differences of a 36 g bird at 5 m/s gave a second
                # runaway motion that the forces do not show; the LQR fought it with gains of 3.7 and tipped the bird over after a 0.1 m/s nudge


def fit(data):
    """Least squares over flights: [x[3:], x_prev[3:], u, u_prev, 1] -> [change of position, x_next[3:]] (translation-free). Every
    flight also counts mirrored: the bird is symmetric, and a small coupling of climb to yaw would be a fitting error."""
    data = [*data, *((X * MIRROR_X, U[:, MIRROR_U]) for X, U in data)]
    P = np.concatenate([np.c_[X[1:-1, 3:], X[:-2, 3:], U[1:], U[:-1], np.ones(len(U) - 1)] for X, U in data])
    Y = np.concatenate([np.c_[X[2:, :3] - X[1:-1, :3], X[2:, 3:]] for X, _ in data])
    sc = P.std(0); sc[sc == 0] = 1.0
    return np.linalg.lstsq(P / sc, Y, rcond=CUT)[0].T / sc, P, Y


WEIGHTS = dict(q=np.repeat([.15, .1, .2, 5.], 3), r=0.5)                  # LQR tolerances: position [m], attitude [rad], velocity, rate; r scales U_TOL


def model(data):
    """(A (34, 34), B (34, 13)) of [x, x_prev[3:], u_prev] over a wingbeat, from ``fit``."""
    W, _, _ = fit(data); nx, nu, n = 12, 13, 34
    A, B = np.zeros((n, n)), np.zeros((n, nu))
    A[:nx, 3:nx], A[:nx, nx:], B[:nx] = W[:, :9], np.c_[W[:, 9:18], W[:, 31:44]], W[:, 18:31]
    A[:3, :3] = np.eye(3)
    A[nx:21, 3:nx], B[21:] = np.eye(9), np.eye(nu)
    return A, B


def gain(data, q, r):
    """The LQR on [x, x_prev[3:], u_prev]: (K (13, 34), worst held-out one-step error / output std, closed and open |eig|)."""
    cut = int(0.8 * len(data)); W, _, _ = fit(data[:cut]); _, P, Y = fit(data[cut:])
    err = ((Y - P @ W.T).std(0) / Y.std(0))[3:].max()
    A, B = model(data)
    Qz = 1e-6 * np.eye(len(A)); Qz[:12, :12] = np.diag(1 / q ** 2)
    K = Q.lqr(A, B, Q=Qz, R=np.diag(1 / (r * U_TOL) ** 2))
    return K, float(err), float(np.abs(np.linalg.eigvals(A - B @ K)).max()), float(np.abs(np.linalg.eigvals(A)).max())


CLIMB = 0.5                            # m/s: the climb and the descent the schedule is balanced at


def _climb(a):
    d, v, u, J = a; half = np.array([v[0], 0, v[2] / 2])                  # in two steps: the solver stalls on one
    _, w, _, _ = trim(d, half, u, J, tol=.004, iters=8)
    return trim(d, v, 2 * w - u, None, tol=.006, iters=10)


def climb_and_push(d, rows, run):
    """(speeds, 22, 4): the steady deviation [x[3:], u] from the forward trim for [climb speed, descent speed, forward, up acceleration]
    (SI), from forces and strobed states measured in the cradle: climb and descent are trims of their own, the accelerations a
    linear solve. (The identified model does not do here: its small excitation misjudges lift per flap rate.)"""
    base = [np.r_[e["u"], np.zeros(7 - len(e["u"]))] for e in rows]
    o = run(_measure, [(d, e["v"], u + du, {}) for e, u in zip(rows, base) for du in np.r_[np.zeros((1, 7)), np.diag(STEP)]])
    if None in o:
        raise SystemExit(f"the cradle flight near the trim at {rows[o.index(None) // 8]['v']:g} m/s blew up: leave that speed out of the ladder")
    r, x = (np.array(a).reshape(len(rows), 8, -1) for a in ([resid(e) for e in o], [e["x"][3:] for e in o]))
    J, tol, soft = np.swapaxes((r[:, 1:] - r[:, :1]) / STEP[:, None], 1, 2), .02, .3
    slow = run(_climb, [(d, np.array([e["v"], 0, z]), u, j) for e, u, j in zip(rows, base, J) for z in (CLIMB, -CLIMB)])
    if bad := [f"{rows[i // 2]['v']:g} m/s {('climb', 'descent')[i % 2]}" for i, e in enumerate(slow) if e[2] is None]:
        raise SystemExit(f"no trim for the {', '.join(bad)}: leave that speed out of the ladder")
    out = []
    for i, (e, u) in enumerate(zip(rows, base)):
        need = np.c_[[1 / 9.81, 0, 0], [0, 1 / 9.81, 0]]
        du = SIZE[:, None] * np.linalg.lstsq(np.r_[J[i] * SIZE / tol, soft * np.eye(7)], np.r_[need / tol, np.zeros((7, 2))], rcond=None)[0]
        state = ((x[i, 1:] - x[i, 0]) / STEP[:, None]).T @ du             # a new command also changes the body's bobbing within the beat
        for name, (ok, w, m, _) in zip(("climb", "descent"), slow[2 * i:2 * i + 2]):
            print(f"v {e['v']:+.2f} {name}: {'ok ' if ok else 'BAD'} residual {np.round(resid(m), 3).tolist()} P {m['P']:.1f} W peak {m['peak']:.0f} mNm", flush=True)
        du = np.c_[np.transpose([(w - u) / CLIMB for _, w, _, _ in slow[2 * i:2 * i + 2]]), du]
        state = np.c_[np.transpose([(np.array(m["x"][3:]) - x[i, 0]) / CLIMB for _, _, m, _ in slow[2 * i:2 * i + 2]]), state]
        state[:3] = 0; state[1] = du[1]
        out.append(np.r_[state, SYM @ du])
    return np.array(out)


def from_model(S, soft=0.1):
    """(speeds, 22, 3): the same for [left velocity, left acceleration, the turn of the reference attitude per m/s^2 of forward
    acceleration], solved from the identified models. S needs T, the wingbeat [s]."""
    pitch = np.unwrap([2 * math.atan2(q[2], q[0]) for q in S["q_ref"]]); turn = np.gradient(pitch, S["v"]) if len(pitch) > 1 else np.zeros(1)
    tol, size, out = np.r_[np.full(3, .003), np.full(3, .01), np.full(3, .1)], np.r_[np.full(3, .3), np.full(3, 5.), U_TOL], []
    for X, U, T, w in zip(S["X"], S["U"], S["T"], turn):
        W = fit(list(zip(X, U)))[0][3:]; now, was = W[:, :9], W[:, 9:18]
        M, free, col = np.c_[now + was - np.eye(9), W[:, 18:31] + W[:, 31:44]], np.r_[0:3, 6:22], []
        for vy, ay, tilt in np.eye(3):
            z, step = np.zeros(22), np.zeros(9); z[4], step[4], step[1] = vy, ay * T, tilt * w * T
            b = step + was @ step - M @ z
            z[free] = size * np.linalg.lstsq(np.r_[M[:, free] / tol[:, None] * size, soft * np.eye(19)], np.r_[b / tol, np.zeros(19)], rcond=None)[0]
            col.append(z)
        out.append(np.array(col).T)
    return np.array(out)


def feedforward(sym, S):
    """(speeds, 22, 6) for hover.vector: columns left velocity, climb, descent speed, forward, left, up acceleration."""
    m = from_model(S)                                                # sym: climb_and_push's
    return np.stack([m[..., 0], sym[..., 0], sym[..., 1], sym[..., 2] + m[..., 2], m[..., 1], sym[..., 3]], -1)


def build(d, rows, trials=0, beats=6, weights=WEIGHTS):                 # trials 0: finite differences instead of random flights
    out = []
    with Pool(NP) as pool:
        sym = climb_and_push(d, rows, pool.map)                       # first: it is what can fail
    for e in rows:
        with Pool(NP, initializer=_init, initargs=(d, e["v"], e["u"])) as pool:
            data = [x for x in pool.map(_trial, [(s, beats) for s in range(trials)]) if x is not None] if trials else differences(pool.map, beats)
            q_ref, x_orbit = pool.apply(_orbit)
        K, err, rho, rho0 = gain(data, **weights)
        print(f"v {e['v']:+.2f}: {len(data)} flights, {f'worst one-step error {err:.3f}, ' if trials else ''}|eig| open {rho0:.3f} closed {rho:.3f}, |K| {np.abs(K).max():.2f}", flush=True)
        out.append(dict(v=e["v"], T=1 / e["f"], u=e["u"], q_ref=q_ref, x_orbit=x_orbit, K=K, X=np.array([x for x, _ in data]), U=np.array([u for _, u in data])))
    n = min(len(r["X"]) for r in out)                                 # the flights are kept: other weights need no new ones
    S = {k: np.array([r[k][:n] if k in "XU" else r[k] for r in out]) for k in out[0]}
    return dict(S, ff=feedforward(sym, S))


def reweight(S, **weights):
    return dict(S, K=np.array([gain(list(zip(X, U)), **{**WEIGHTS, **weights})[0] for X, U in zip(S["X"], S["U"])]))


NUDGE_X, NUDGE_U = np.r_[np.zeros(3), np.full(3, .004), np.full(3, .02), np.full(3, .15)], np.r_[.002, np.full(8, .003), .004, .003, .004, .003]


def differences(run, beats=6):
    """Finite differences of the flight about the trim: central ones for each rigid kick and each input. 22 flights for ``fit``, which
    keeps a wingbeat of memory (without it the gain loses the bird in every test flight)."""
    e = [(np.diag(NUDGE_X)[3 + k], np.zeros(13)) for k in range(9)] + [(np.zeros(12), u) for u in np.diag(NUDGE_U)]
    o = run(_trial, [(s * k, s * u, beats) for k, u in e for s in (1, -1)])
    if any(x is None for x in o):
        raise SystemExit("an identification flight blew up: is the trim right?")
    return [((p[0] - m[0]) / 2, (p[1] - m[1]) / 2) for p, m in zip(o[::2], o[1::2])]


def growth(d, v, u, beats=8, nudge=.004):
    """How fast the bird tips over by itself on trim u: the farthest that two flights with no feedback, nudged nose up and nose down, drift
    apart, as a factor per wingbeat. The farthest and not the last: a swing that is just passing through zero looks calm."""
    _init(d, v, u); k = np.zeros(12); k[4] = nudge; up, down = (_trial((s * k, np.zeros(13), beats)) for s in (1, -1))
    if up is None or down is None:
        return 9.
    size = np.linalg.norm((up[0] - down[0])[:, 3:] / WEIGHTS["q"][3:], axis=1)
    return float((size.max() / size[0]) ** (1 / beats))


def _orbit():
    return Q._W["rel"].q_ref, Q._W["rel"].x_orbit


def fly(d, S, route, accel=1.5, limit=0.15, pushes=None, n_max=2000, v0=0.0, mass=()):
    """Release at forward speed v0 (a schedule speed), then the route [(forward, left, up [m/s]), beats held]. Returns (survived, per-beat log dict).
    mass = [(body name, factor)]: a bird that is not the modelled one, released on the modelled one's trim."""
    fl = Vectored(S, accel); i0 = int(np.flatnonzero(fl.v == v0)[0]); rows = []
    fl.vel = v0 * FWD
    bird, rel = release(d, v0, fl.t["u"][i0])
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy()
    m, dd = sim.model, sim.data
    for b, k in mass:
        m.body(b).mass *= k; m.body(b).inertia *= k
    m.body_subtreemass[:] = m.body_mass                    # MuJoCo keeps the old sums, and its center of mass would be wrong by 4% of the distance flown
    for i in range(m.nbody - 1, 0, -1):
        m.body_subtreemass[m.body_parentid[i]] += m.body_subtreemass[i]
    if limit:
        m.actuator_forcelimited[sim.crank_ids] = 1; m.actuator_forcerange[sim.crank_ids] = [-limit, limit]
    legs = [(np.array(v, float), n) for v, n in route]; leg, held, log, lost = 0, 0, [], False
    assert all(fl.v[0] <= v[0] <= fl.v[-1] for v, _ in legs), f"forward speeds must lie in the schedule's {fl.v[0]}..{fl.v[-1]}"
    L.SINKS.append(rows.append)
    try:
        for k in range(n_max):
            if pushes and k in pushes:
                L.kick(m, dd, pushes[k])
            mujoco.mj_forward(m, dd)
            th, x = fl(bird, dd, rel.com_ref)
            tilt = np.degrees(np.linalg.norm(x[3:6]))
            if not np.isfinite(x).all() or tilt > 70 or np.linalg.norm(x[:3]) > 3:
                lost = True; break
            t0, c0 = dd.time, dd.subtree_com[0].copy()
            drive.set_theta(th); rows.clear(); drive.beat(); T = dd.time - t0; r = rows[0]
            tq = r[:, C["T_L1"]:C["T_R4"] + 1]; pw = (tq * r[:, C["w_L1"]:C["w_R4"] + 1]).clip(0)
            log.append(dict(t=t0, cmd=fl.vel.copy(), vel=(dd.subtree_com[0] - c0) / T, err=float(np.linalg.norm(x[:3])), tilt=float(tilt), u=fl.up, T=T,
                            peak=float(np.abs(tq).max() * 1e3), P=float(pw.sum(1).mean()), P_motor=float(pw.mean(0).max()), tension=float(r[:, C["tension"]].max()),
                            stroke=float(np.degrees(np.ptp(np.unwrap(r[:, C["stroke"]])))), clear=float(r[:, C["clear_mid"]:].min() * 1e3)))
            fl.target = legs[leg][0]; arrived = np.array_equal(fl.vel, fl.target); fl.advance(T)
            held = held + 1 if arrived else 0
            if held > legs[leg][1]:
                leg += 1; held = 0
                if leg == len(legs):
                    break
    except FloatingPointError:
        lost = True
    finally:
        L.SINKS.pop()
    return not lost, {k: np.array([e[k] for e in log]) for k in log[0]} if log else {}          # {}: lost before the first wingbeat was over


def summary(ok, g):
    if not g:
        return "LOST in the first wingbeat"
    return (f"{'FLEW' if ok else 'LOST'} {len(g['t'])} beats, {g['T'].sum():.1f} s | mean speed per beat: fwd {g['vel'][:, 0].min():+.2f}..{g['vel'][:, 0].max():+.2f} "
            f"left {g['vel'][:, 1].min():+.2f}..{g['vel'][:, 1].max():+.2f} up {g['vel'][:, 2].min():+.2f}..{g['vel'][:, 2].max():+.2f} m/s | track err max {g['err'].max() * 1e3:.0f} mm "
            f"end {g['err'][-1] * 1e3:.0f} | att err max {g['tilt'].max():.1f} deg | torque max {g['peak'].max():.0f} median {np.median(g['peak']):.0f} mNm | P mean {g['P'].mean():.1f} "
            f"max {g['P'].max():.1f} W (one motor {g['P_motor'].max():.1f}) | stroke max {g['stroke'].max():.0f} deg | clearance min {g['clear'].min():.0f} mm | tension {g['tension'].max():.0f} N")


def pushes(k):
    from hover.evaluate import VERIFY_PUSHES
    return {b: k * x for b, x in VERIFY_PUSHES.items()} if k else None


# tune: a gene vector is log factors on the LQR tolerances of the state (12) and of the inputs (flap rate, ripples a and b, offsets t1
# and t4), on the position caps (level, up) and on v_max, then steps on `lead` (3) and `kv`, and `keep` (2).
KEEP, KEEP_RATE = .03, .08                        # share of a correction that stays in the trim: ripples and offsets (x z[24]), flap rate (x e^z[25])
TUNE_START = np.r_[np.zeros(9), np.full(3, -1.1), 0, .7, .7, np.zeros(9), .67, 0]
TUNE_LOW, TUNE_HIGH = np.r_[np.full(19, -2.5), -2, -1.6, -2, -.6, 0, 0, -3], np.r_[np.full(19, 2.5), 3.5, 1.4, 1, 2.4, 2, 2, 1.2]
TUNE_FLIGHTS = [                       # (route, weight, wingbeats it takes): speed up and slow down; side, up and down at 3, 5 m/s and in hover;
                                       # a push at 5 m/s; and a bird with 2.8 g more payload and 10% heavier wings
    (dict(route=[((5, 0, 0), 15), ((2, 0, 0), 5)]), 1.5, 165),
    (dict(route=[((3, .5, 0), 18), ((3, 0, .5), 18), ((3, 0, -.5), 18)], v0=3.), 1., 95),
    (dict(route=[((5, .5, 0), 18), ((5, 0, .5), 18), ((5, 0, -.5), 18)], v0=5.), 1., 95),
    (dict(route=[((0, .5, 0), 15), ((0, 0, .5), 15), ((0, 0, -.4), 15)], push=2), 1., 88),
    (dict(route=[((5, 0, 0), 60)], v0=5., push=2), 1., 61),
    (dict(route=[((3, 0, .3), 25), ((0, 0, 0), 10)], mass=[("payload", 1.115), ("L_wing", 1.1), ("R_wing", 1.1)]), 1., 140)]


def tuned(S, z):
    """The schedule with the weights z. A learned gain, K0 in the file, has no weights to solve again: z scales its columns and rows, and `keep`."""
    r = WEIGHTS["r"] * np.exp(np.r_[z[12], [z[13]] * 4, [z[14]] * 4, np.tile(z[15:17], 2)])
    how = dict(p_max=FLIGHT["p_max"] * np.exp(z[[17, 17, 18]]), v_max=FLIGHT["v_max"] * math.exp(z[19]),
               lead=np.clip(FLIGHT["lead"] + .5 * z[20:23], 0, 1.5), kv=max(0., z[23]), keep=np.r_[KEEP_RATE * math.exp(z[25]), np.full(12, KEEP * z[24])])
    if "K0" in S:
        how["keep"] = S["keep0"] * z[24] * np.r_[math.exp(z[25]), np.ones(12)]; return dict(S, K=(WEIGHTS["r"] / r)[:, None] * S["K0"] * np.exp(np.r_[z[:12], z[3:12], np.zeros(13)]), **how, tune=z)
    return dict(reweight(S, q=WEIGHTS["q"] * np.exp(z[:12]), r=r), **how, tune=z)


def tune_start(S):
    z = np.array(S.get("tune", TUNE_START)); z = np.r_[z, TUNE_START[len(z):]]              # older files hold 24 (no `keep`) or 25
    if len(S.get("tune", z)) == 25 and "K0" not in S:
        z[25] = math.log(np.ravel(S["keep"])[0] / KEEP_RATE)                                # their flap-rate share was set by hand
    return z


def _tune_flight(a):
    d, S, z, (kw, weight, beats) = a; kw = {"pushes": pushes(kw.get("push", 0)), **{k: x for k, x in kw.items() if k != "push"}}
    try:
        ok, g = fly(d, tuned(S, z), **kw)
    except (np.linalg.LinAlgError, ValueError):                              # no stabilizing LQR
        return 30.
    if not g:
        return 30.
    dv = np.linalg.norm(g["vel"] - g["cmd"], axis=1).mean()
    cost = 5 * dv + g["tilt"].max() / 20 + .3 * g["err"].max() + max(0, g["peak"].max() - 60) / 20
    return weight * (cost if ok else 14 + 2 * dv - 8 * min(1, len(g["t"]) / beats))


def tune(d, S, gens, pop=14, seed=3, n=0, save=None):
    """The weights that fly TUNE_FLIGHTS best (mean velocity error, tilt, path error, torque above 60 mN m), by CMA-ES. With ``n`` > 0 also n
    random_flights, new ones every generation: a candidate's cost is then partly luck, so the search's mean is the result. ``save`` gets it after
    every generation, and the search's state goes next to it (.pkl): the same command goes on from there."""
    from vec_search import CMAES
    es, best = CMAES(tune_start(S), TUNE_LOW, TUNE_HIGH, .35, pop, np.random.default_rng(seed)), (math.inf, None)
    state = Path(save).with_suffix(".pkl") if n and save else None
    if state and state.exists():
        es = pickle.loads(state.read_bytes())
    with Pool(NP) as pool:
        for gen in range(es.gen, gens):
            flights = TUNE_FLIGHTS + random_flights(n, gen)
            Z = es.ask(); f = np.array(pool.map(_tune_flight, [(d, S, z, t) for z in Z for t in flights], chunksize=1)).reshape(pop, -1).sum(1)
            es.tell(f + es.penalty); best = min(best, (f.min(), Z[f.argmin()]), key=lambda b: b[0])
            print(f"generation {gen}: best {best[0]:.2f}, this one {f.min():.2f}, median {np.median(f):.2f}, step {es.sigma:.2f}", flush=True)
            if state:
                np.savez(save, **tuned(S, es.mean)); tmp = state.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(es)); tmp.replace(state)
    return tuned(S, es.mean if n else best[1])


BIRDS = {"as modelled": lambda s: [], "wings 10% off": lambda s: [("L_wing", 1 + .1 * s), ("R_wing", 1 + .1 * s)], "payload 6% off": lambda s: [("payload", 1 + .06 * s)]}


def random_route(r):
    """vec.fly's route (4 legs, from hover) and pushes (three, up to 3x verify_hover's), drawn from the generator r."""
    v0 = r.uniform(0, 5)
    route = [((np.clip(v0 + r.uniform(-1.5, 1.5), 0, 5), r.uniform(-.5, .5), r.uniform(-.4, .4)), 30)]
    route += [((r.uniform(0, 5), r.uniform(-.5, .5), r.uniform(-.4, .4)), 35) for _ in range(3)]
    at, kicks = np.sort(r.choice(np.arange(5, 130), 3, replace=False)), r.permutation(np.array(list(pushes(1).values())))
    hit = {int(b): r.uniform(0, 3) * x * r.choice([-1, 1]) for b, x in zip(at, kicks)}
    return dict(route=route, pushes=hit)


def random_flights(n, seed):
    """n entries for TUNE_FLIGHTS: random routes and pushes on birds whose wings (+-15%) and payload (+-7%) are off. Never _random_flight's."""
    out = []
    for i in range(n):
        r = np.random.default_rng([7, seed, i]); wing, load = r.uniform(.85, 1.15), r.uniform(.93, 1.07); kw = random_route(r)
        v = np.array([(0, 0, 0), *(leg for leg, _ in kw["route"])]); beats = sum(k + 1 for _, k in kw["route"]) + np.linalg.norm(np.diff(v, axis=0), axis=1).sum() / .054
        out.append((dict(kw, mass=[("L_wing", wing), ("R_wing", wing), ("payload", load)]), 1., int(beats)))      # 0.054 m/s: a wingbeat at 1.5 m/s^2
    return out


def _random_flight(a):
    """Held-out flight i, the same for every design. Survived?"""
    d, S, kind, i = a; r = np.random.default_rng([2024, i]); kw = random_route(r)
    return fly(d, S, **kw, mass=BIRDS[kind](r.choice([-1, 1])))[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("ladder", "build", "tune", "fly", "random")); ap.add_argument("dir", type=Path); ap.add_argument("speeds", nargs="?", default="0")
    ap.add_argument("--u0", default="0,0"); ap.add_argument("--trials", type=int, default=0); ap.add_argument("--gens", type=int, default=25); ap.add_argument("--pop", type=int, default=14); ap.add_argument("--n", type=int, default=40, help="random: flights per kind of bird"); ap.add_argument("--random", type=int, default=0, help="tune: also fly this many random flights of birds with weight errors, new ones every generation"); ap.add_argument("--out", type=Path, help="tune: write here, not over D/vec_sched.npz"); ap.add_argument("--route", default="0,0,0:120")
    ap.add_argument("--accel", type=float, default=1.5); ap.add_argument("--limit", type=float, default=0.15); ap.add_argument("--pushes", type=float, default=0.0)
    ap.add_argument("--log", type=Path); ap.add_argument("--v0", type=float, default=0.0, help="release at this forward speed")
    a = ap.parse_args()
    if a.cmd == "ladder":
        with Pool(NP) as pool:
            rows = ladder(a.dir, [float(x) for x in a.speeds.split(",")], [float(x) for x in a.u0.split(",")], pool=pool)
        print("\n".join(show(e) for e in rows)); (a.dir / "vec_ladder.json").write_text(json.dumps(rows, indent=1))
    elif a.cmd == "build":
        rows = [e for e in json.loads((a.dir / "vec_ladder.json").read_text()) if e["ok"]]
        np.savez(a.dir / "vec_sched.npz", dt_ms=DT, **build(a.dir, rows, a.trials))
    elif a.cmd == "tune":
        out = a.out or a.dir / "vec_sched.npz"
        np.savez(out, **tune(a.dir, dict(np.load(a.dir / "vec_sched.npz")), a.gens, a.pop, n=a.random, save=out))
    elif a.cmd == "random":
        S = dict(np.load(a.dir / "vec_sched.npz"))
        with Pool(NP) as pool:
            for kind in BIRDS:
                print(f"{kind}: {sum(pool.map(_random_flight, [(a.dir, S, kind, i) for i in range(a.n)], chunksize=1))} of {a.n} random flights survived", flush=True)
    else:
        route = [([float(x) for x in s.split(":")[0].split(",")], int(s.split(":")[1])) for s in a.route.split()]
        ok, g = fly(a.dir, dict(np.load(a.dir / "vec_sched.npz")), route, a.accel, a.limit, pushes(a.pushes), v0=a.v0)
        print(summary(ok, g))
        if a.log:
            np.savez(a.log, ok=ok, **g)
