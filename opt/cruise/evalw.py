"""CPU launch-cradle scorer (hover.launch.release, hooked): crank power, peak torque, power split, per-wingbeat
spreads of lift and strobed body rate. Env: CRADLE_HZ (else the control's), DT_MS (0.13)."""
import math, os, sys
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hover import launch as L
from hover.policy import load_flight_policy

_step = L.Drive.step
REC = []


def _rec_step(self):
    lift = _step(self)
    d, ids = self.sim.data, self.sim.crank_ids
    f, v = d.actuator_force[ids], d.actuator_velocity[ids]
    Ra = d.xmat[self.bird.af].reshape(3, 3)
    REC.append((float((f * v).sum()), float(np.maximum(f * v, 0).sum()), float(np.abs(f).max()),
                float(d.qfrc_damper @ d.qvel), float(d.qfrc_applied @ d.qvel), float(lift),
                *(Ra @ d.qvel[self.bird.vadr + 3:self.bird.vadr + 6])))
    return lift


L.Drive.step = _rec_step
if L.FAST:                                        # the C loop never calls step: its records have the same first 9 columns
    L.SINKS.append(lambda r: REC.extend(r[:, :9]))


def stats(r, n, n_avg, W, F, M):
    pb = r[:, 5].reshape(n_avg, n).mean(1); t = np.arange(n_avg)
    lift = float(np.linalg.norm(np.array([0, 0, W]) - F))
    return dict(W=W, lift=lift, F=F.tolist(), M_mNm=[float(x) * 1e3 for x in M], P_net=float(r[:, 0].mean()),
                P_mot=float(r[:, 1].mean()), P_damp=-float(r[:, 3].mean()), P_aero=-float(r[:, 4].mean()), peak=float(r[:, 2].max()),
                lift_cvd=float(np.std(pb - np.polyval(np.polyfit(t, pb, 1), t)) / max(1e-9, abs(pb.mean()))),
                w_std=float(np.linalg.norm(r[::n, 6:9].std(0))), sane=bool(np.isfinite(r).all() and r[:, 2].max() < 1.0))


def measure(tg, control, g, harm=True, n_cradle=24, n_avg=8):
    tg, control = Path(tg), Path(control)
    fp = load_flight_policy(control)
    theta = np.array(fp.theta, float).copy()
    if not harm:
        theta[1:] = 0
    theta[0] = g
    bird = L.load_bird(tg, control=control, theta_g=g, dt_ms=float(os.environ.get("DT_MS", 0.13)))
    REC.clear()
    rel = L.release(bird, theta, fp.attitude, fp.K, n_cradle=n_cradle, n_avg=n_avg, k_phi=fp.phase_lock,
                    cradle_hz=float(os.environ.get("CRADLE_HZ", fp.cradle_hz)))
    n = round(2 * math.pi / (bird.omega * math.exp(g)) / bird.model.opt.timestep)
    out = stats(np.array(REC[-n_avg * n:]), n, n_avg, bird.model.body_mass.sum() * 9.81, rel.cradle_wrench[:3], rel.cradle_wrench[3:])
    return dict(g=g, f_hz=bird.omega * math.exp(g) / 2 / math.pi, **out)
