"""CPU cruise trim on the moving launch cradle (hover.launch.release(v=...)): unknowns u = [crank speed g, body pitch
(rad, about the lateral axis), alpha = scale of the flight control's harmonic depths]; residual = forward force,
vertical force (weights), pitching moment (5 mNm units). Newton with forward differences, warm-started up a ladder.
Env: DT_MS, N_CRADLE (24), N_AVG (8), PITCH_STEP (0.25 rad), ITERS (5), FIX_ALPHA (only g, pitch), AXIS (f: v along the
forward axis, negative = reverse; z: v vertical, positive = climb).

    python cruise.py <shoulder.tg> <flight control.tg> v1 v2 ... [--u0 g,pitch_deg,alpha] [--out ladder.json]
"""
import json, math, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalw
from evalw import L
from hover.policy import load_flight_policy
from hover.trim import attitude as rot_att
from hover.command import forward_axis

N_CRADLE, N_AVG = int(os.environ.get("N_CRADLE", 24)), int(os.environ.get("N_AVG", 8))
AXIS = os.environ.get("AXIS", "f")


def axes(tg, ctl):
    fp = load_flight_policy(Path(ctl))
    bird = L.load_bird(Path(tg), control=Path(ctl))
    rel = L.release(bird, fp.theta, fp.attitude, fp.K, n_cradle=2, n_avg=1, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz)
    e_f = forward_axis(rel.q_ref)
    return e_f, np.cross([0, 0, 1.0], e_f)


def direction(axis, e_f):
    return np.array([0, 0, 1.0]) if axis == "z" else e_f


def run(args):
    tg, ctl, v, u, e_f, lat = args
    fp = load_flight_policy(Path(ctl))
    g, pitch, alpha = u
    theta = fp.theta * alpha; theta[0] = g
    bird = L.load_bird(Path(tg), control=Path(ctl), theta_g=g, dt_ms=float(os.environ.get("DT_MS", 0.13)))
    if AXIS == "z":                                                # a descending cradle reaches the floor
        bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    evalw.REC.clear()
    att = rot_att(fp.attitude, tuple((pitch * lat)[:2]))
    f = bird.omega * math.exp(g) / 2 / math.pi
    try:
        rel = L.release(bird, theta, att, fp.K, n_cradle=N_CRADLE, n_avg=N_AVG, k_phi=fp.phase_lock, v=v * direction(AXIS, e_f), cradle_hz=f / 5.5)
    except FloatingPointError:
        return None
    n = round(2 * math.pi / (bird.omega * math.exp(g)) / bird.model.opt.timestep)
    F, M = rel.cradle_wrench[:3], rel.cradle_wrench[3:]
    o = evalw.stats(np.array(evalw.REC[-N_AVG * n:]), n, N_AVG, bird.model.body_mass.sum() * 9.81, F, M)
    return dict(o, F_f=float(F @ e_f), F_z=float(F[2]), F_lat=float(F @ lat), M_lat=float(M @ lat) * 1e3, f=f)


def resid(o):
    return np.array([o["F_f"] / o["W"], o["F_z"] / o["W"], o["M_lat"] / 5.0])


def trim(pool, tg, ctl, v, u0, e_f, lat, tol=0.01):
    u, steps, fix = np.array(u0, float), np.array([0.02, 0.02, 0.1]), bool(os.environ.get("FIX_ALPHA"))
    for it in range(int(os.environ.get("ITERS", 5))):
        out = pool.map(run, [(tg, ctl, v, u, e_f, lat)] + [(tg, ctl, v, u + steps[j] * np.eye(3)[j], e_f, lat) for j in range(3)])
        if out[0] is None or not out[0]["sane"]:
            return u, out[0], False
        r0 = resid(out[0])
        print(f"   v {v:.2f} it{it}: u {np.round(u, 4)} resid {np.round(r0, 4)} P {out[0]['P_mot']:.2f} W f {out[0]['f']:.2f} Hz", flush=True)
        if np.abs(r0[:2] if fix else r0).max() < tol:
            return u, out[0], True
        if any(o is None or not o["sane"] for o in out[1:]):
            return u, out[0], False
        J = np.stack([(resid(out[1 + j]) - r0) / steps[j] for j in range(3)], 1)
        du = np.r_[-np.linalg.lstsq(J[:2, :2], r0[:2], rcond=None)[0], 0.0] if fix else -np.linalg.lstsq(J, r0, rcond=None)[0]
        du = du * min(1.0, 0.15 / max(1e-9, abs(du[0])), float(os.environ.get("PITCH_STEP", 0.25)) / max(1e-9, abs(du[1])),
                      0.5 / max(1e-9, abs(du[2])))
        u = u + du
    o = run((tg, ctl, v, u, e_f, lat))
    return u, o, o is not None and o["sane"] and np.abs(resid(o)[:2] if fix else resid(o)).max() < 3 * tol


def main():
    argv, u0, out = sys.argv[1:], [0.0, 0.0, 1.0], None
    if "--u0" in argv:
        i = argv.index("--u0"); g_, p_, a_ = (float(x) for x in argv[i + 1].split(",")); u0 = [g_, math.radians(p_), a_]; argv = argv[:i] + argv[i + 2:]
    if "--out" in argv:
        i = argv.index("--out"); out = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    tg, ctl, speeds = argv[0], argv[1], [float(x) for x in argv[2:]]
    e_f, lat = axes(tg, ctl)
    u, res = np.array(u0), []
    with Pool(4) as pool:
        for v in speeds:
            u, o, ok = trim(pool, tg, ctl, v, u, e_f, lat)
            res.append(dict(v=v, axis=AXIS, ok=ok, g=float(u[0]), pitch_deg=math.degrees(u[1]), alpha=float(u[2]), **(o or {})))
            if o:
                print(f"v {v:4.2f} m/s {'OK ' if ok else 'BAD'} f {o['f']:.2f} Hz pitch {math.degrees(u[1]):+6.1f} deg alpha {u[2]:.2f} "
                      f"P {o['P_mot']:6.2f} W ({o['P_mot'] / o['W']:5.1f} W/N; damp {o['P_damp']:.2f} aero {o['P_aero']:.2f}) "
                      f"peak {o['peak']*1e3:5.0f} mNm cvd {o['lift_cvd']*100:.2f}% w_std {o['w_std']:.2f} | lat {o['F_lat']*1e3:+.1f} mN "
                      f"M {np.round(o['M_mNm'], 2)}", flush=True)
            if out:
                out.write_text(json.dumps(res, indent=1, default=float))
            if not ok:
                print(f"v {v:4.2f} m/s: trim failed", flush=True); break


if __name__ == "__main__":
    main()
