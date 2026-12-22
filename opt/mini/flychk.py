"""flychk.py <dir> <controller npz> [beats] [limit N m]: one closed-loop flight with verify_hover's pushes, recording every
step: crank torque and motoring power, and the left wing's stroke angle (is it still a flapping stroke in free flight?).
With a limit, the cranks are torque-limited after release (as opt/cruise/schedule.py --limit). Env DT_MS (0.02): the time step."""
import math, os, sys
from argparse import Namespace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hover import evaluate as E
from hover import launch as L

d, name = Path(sys.argv[1]), sys.argv[2]
beats = int(sys.argv[3]) if len(sys.argv) > 3 else 120
limit = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
push = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0          # x verify_hover's pushes; 0 = none
tg, ctl = d / "shoulder.tg", d / "control.tg"
DT = float(os.environ.get("DT_MS", 0.02))
bird, rel, fp = E.load(tg, ctl, DT)
m = bird.model
if limit:
    ids = rel.sim.crank_ids
    m.actuator_forcelimited[ids] = 1; m.actuator_forcerange[ids] = [-limit, limit]
af, wing = m.body("airframe").id, m.body("L_wing").id
rows, step = [], L.Drive.step


def rec(self):
    out = step(self)
    dd, ids = self.sim.data, self.sim.crank_ids
    span = dd.xmat[af].reshape(3, 3).T @ dd.xmat[wing].reshape(3, 3)[:, 2]
    rows.append((np.abs(dd.actuator_force[ids]).max(), np.maximum(dd.actuator_force[ids] * dd.actuator_velocity[ids], 0).sum(), math.atan2(span[0], span[1])))
    return out


L.Drive.step = rec
if L.FAST:
    L.SINKS.append(lambda r: rows.extend(r[:, [2, 1, 9]]))
a = Namespace(open_loop=False, lqr=None, ctrl=d / name, obs=None, mode="lqg", process_scale=1.0, noise_scale=None,
              pos_noise_scale=1.0, pos_latency_ms=0.0, att_mode=None, seed=0)
tr, _, _ = E.fly(E.spec_from_args(a, ctl), tg, ctl, DT, beats, kicks={k: v * push for k, v in E.VERIFY_PUSHES.items()} if push else None)
r = np.array(rows); n = len(r) // (len(tr) - 1); r = r[:n * (len(tr) - 1)].reshape(-1, n, 3)
az = np.unwrap(r[:, :, 2].ravel()).reshape(-1, n)
tilt = np.degrees(np.linalg.norm(tr[:, 3:5], axis=1))
pk = r[:, :, 0].max(1) * 1e3
print(f"{name} limit {limit * 1e3:.0f} mNm pushes x{push:g}: {len(tr) - 1} wingbeats, tilt max {tilt.max():.1f} deg, last-20 mean {tilt[-20:].mean():.2f}, pos max "
      f"{np.linalg.norm(tr[:, :3], axis=1).max() * 1e3:.0f} mm, final {np.linalg.norm(tr[-1, :3]) * 1e3:.0f} mm")
print(f"   crank torque: peak per wingbeat median {np.median(pk):.0f} mNm, before the first push max {pk[:29].max():.0f}, whole flight max {pk.max():.0f}; "
      f"wingbeats above 200 mNm: {(pk > 200).sum()} of {len(pk)}; steps above 200 mNm: {(r[:, :, 0] > 0.2).mean() * 100:.2f}%")
print(f"   motoring power mean {r[:, :, 1].mean():.1f} W (first 29 wingbeats {r[:29, :, 1].mean():.1f} W)")
print(f"   stroke p-p per wingbeat: median {np.degrees(np.median(np.ptp(az, axis=1))):.0f} deg, max {np.degrees(np.ptp(az, axis=1).max()):.0f}; net rotation over the flight {np.degrees(az[-1, -1] - az[0, 0]):.0f} deg")
np.save(d / f"flychk_{Path(name).stem}_{int(limit * 1e3)}_{push:g}.npy", tr)
