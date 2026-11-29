"""Hover-cradle wingtip speed (outermost aero blade site, world frame) -> advance ratio J = U / mean tip speed."""
import math, sys
import numpy as np, mujoco
import evalw  # noqa: E402 (same dir)
from evalw import L
TIP = []
_s = L.Drive.step
def st(self):
    m, d = self.sim.model, self.sim.data
    if not hasattr(self, "_tip"):
        nb = self.sim.aero.num_blades
        self._tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"L_wing_aero_blade_{nb:02d}")
        self._v = np.zeros(6)
    out = _s(self)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self._tip, self._v, 0)
    TIP.append(np.linalg.norm(self._v[3:]))
    return out
L.Drive.step = st
tg, ctl = sys.argv[1:3]
o = evalw.measure(tg, ctl, 0.0, n_cradle=12, n_avg=4)
n = round(1 / o["f_hz"] / 0.13e-3)
t = np.array(TIP[-4 * n:])
print(f"f {o['f_hz']:.2f} Hz  tip speed mean {t.mean():.2f} max {t.max():.2f} m/s  ->  J = U/mean: " +
      "  ".join(f"{u} m/s: {u / t.mean():.2f}" for u in (2.25, 3.0, 5.0)))
