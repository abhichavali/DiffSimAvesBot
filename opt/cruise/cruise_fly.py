"""Closed-loop CRUISE on CPU: a cruise trim (cruise.py ladder entry) -> flight control at speed -> per-wingbeat LQR
identified around the moving-cradle release (hover.lqr's perturbations, rigid rotation) -> fly with the reference
moving at v (position error = strobe - v t), with and without pushes. Env DT_MS.

    python cruise_fly.py <shoulder.tg> <flight control.tg> <ladder.json> v [beats] [--write <dir>]
"""
import json, math, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalw, cruise
from evalw import L
from hover import lqr as Q
from hover.policy import load_flight_policy, write_flight_control
from hover.trim import attitude as rot_att

PUSHES = {30: np.r_[0, 0, 0, 0, 0, 0, 0.3, 0.3, 0, 0, 0, 0], 60: np.r_[0, 0, 0, 0, 0, 0, 0, 0, 0, 2.0, 2.0, 0]}
DT = float(os.environ.get("DT_MS", 0.13))


def init(tg, ctl, v_vec, cradle_hz):
    fp = load_flight_policy(Path(ctl))
    bird = L.load_bird(Path(tg), control=Path(ctl), dt_ms=DT)
    bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)        # a descending cradle reaches the floor
    Q._W.update(bird=bird, theta=fp.theta, rotate_vel=True,
                rel=L.release(bird, fp.theta, fp.attitude, fp.K, k_phi=fp.phase_lock, v=v_vec, cradle_hz=cradle_hz))


def write_trim(tg, ctl0, e, out, axes=None):
    """Ladder entry ``e`` as a flight control at its speed (``out``); returns (v_vec, flap Hz)."""
    e_f, lat = axes or cruise.axes(tg, ctl0)
    fp0 = load_flight_policy(Path(ctl0)); K = fp0.K
    th = fp0.theta * e["alpha"]
    att = rot_att(fp0.attitude, tuple((math.radians(e["pitch_deg"]) * lat)[:2]))
    a0 = fp0.control.a0 * math.exp(e["g"]); f = a0 / 2 / math.pi
    out.parent.mkdir(parents=True, exist_ok=True)
    write_flight_control(out, a0=a0, depth_a=th[1:1 + 4 * K].reshape(4, K), depth_b=th[1 + 4 * K:].reshape(4, K), attitude=att,
                         phase_lock=fp0.phase_lock, bird=fp0.control.bird, cradle_hz=round(f / 5.5, 3),
                         header=f"Cruise trim at {e['v']} m/s along {e.get('axis', 'f')} (e_f {np.round(e_f, 3).tolist()}; moving launch cradle; cruise.py).")
    return e["v"] * cruise.direction(e.get("axis", "f"), e_f), f


def _orbit(_):
    rel = Q._W["rel"]
    return rel.q_ref, rel.x_orbit


def linearize(tg, ctl, v_vec, f):
    """Per-wingbeat (A, B, one-beat drift) around the moving-cradle release of flight control ``ctl``, and its orbit
    (release attitude q_ref, strobed release state x_orbit)."""
    K = load_flight_policy(Path(ctl)).K
    with Pool(8, initializer=init, initargs=(tg, ctl, v_vec, f / 5.5)) as pool:
        return Q.linearize(pool, K), pool.apply(_orbit, (None,))


def main():
    argv, wdir = sys.argv[1:], None
    if "--write" in argv:
        i = argv.index("--write"); wdir = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    tg, ctl0, ladder, v = argv[0], argv[1], json.loads(Path(argv[2]).read_text()), float(argv[3])
    nb = int(argv[4]) if len(argv) > 4 else 120
    e = [x for x in ladder if abs(x["v"] - v) < 1e-9][0]
    out = (wdir or Path(os.path.dirname(os.path.abspath(__file__)))) / f"cruise_{v:.2f}.tg"
    v_vec, f = write_trim(tg, ctl0, e, out)
    (A, B, drift), _ = linearize(tg, out, v_vec, f)
    Kg = Q.lqr(A, B)
    print(f"cruise {v} m/s, f {f:.2f} Hz: open-loop |eig| max {np.abs(np.linalg.eigvals(A)).max():.3f}, closed-loop "
          f"{np.abs(np.linalg.eigvals(A - B @ Kg)).max():.3f}, one-beat drift |att| {np.linalg.norm(drift[3:6]):.3f} |w| {np.linalg.norm(drift[9:12]):.3f}", flush=True)
    if wdir:
        np.savez(wdir / f"cruise_{v:.2f}_lqr.npz", A=A, B=B, K=Kg, drift=drift, v=v_vec)
    fp = load_flight_policy(out)
    bird = L.load_bird(Path(tg), control=out, dt_ms=DT)
    rel = L.release(bird, fp.theta, fp.attitude, fp.K, k_phi=fp.phase_lock, v=v_vec, cradle_hz=fp.cradle_hz)
    T = 2 * math.pi / fp.control.omega
    for name, kicks in (("no pushes", None), ("pushes (0.3 m/s side+fwd @30, 2 rad/s roll+pitch @60)", PUSHES)):
        k = [0]

        def pol(s):
            x = s.copy(); x[:3] -= v_vec * T * k[0]; k[0] += 1
            return np.r_[0.0, np.clip(-Kg @ x, -0.3, 0.3)]
        evalw.REC.clear()
        tr = L.fly(bird, rel, fp.theta, nb, policy=pol, kicks=kicks)
        n_ = len(tr) - 1
        pos_err = np.linalg.norm(tr[:, :3] - np.outer(np.arange(len(tr)) * T, v_vec), axis=1)
        tilt = np.degrees(np.linalg.norm(tr[:, 3:5], axis=1)); verr = np.linalg.norm(tr[:, 6:9], axis=1)
        r = np.array(evalw.REC); W = bird.model.body_mass.sum() * 9.81
        ns = round(T / bird.model.opt.timestep); ph = np.arange(len(r)) % ns
        smooth = r[(ph >= 10) & (ph < ns - 2), 2]
        print(f"  {name}: {'flew all %d' % nb if n_ == nb else 'LOST at %d' % n_} wingbeats ({n_ * T:.1f} s, {v * n_ * T:.1f} m) | "
              f"tilt max {tilt.max():.1f} last-20 {tilt[-20:].mean():.1f} deg | speed err last-20 {verr[-20:].mean()*1e3:.0f} mm/s | "
              f"track err max {pos_err.max()*1e3:.0f} final {pos_err[-1]*1e3:.0f} mm | P {r[:, 1].mean():.2f} W ({r[:, 1].mean()/W:.1f} W/N) "
              f"smooth peak {smooth.max()*1e3:.0f} mNm", flush=True)


if __name__ == "__main__":
    main()
