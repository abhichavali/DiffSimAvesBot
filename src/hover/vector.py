"""Force-vectored, speed-scheduled flight: every wingbeat sets the flap rate, a speed ripple and a phase offset per crank.

Input theta (13) = [g, a(4), b(4), delta(4)], cranks L_t1 L_t4 R_t1 R_t4 (hover.launch, K = 1): the common flap rate g
(log), the first-harmonic ripple of each crank's speed (depths a cos + b sin) and a constant phase offset delta [rad].
Together they set all six components of the wingbeat's mean aero wrench: equal left and right, the forward and vertical
force and the pitching moment; opposite, the side force, roll and yaw. The drive eases new offsets in over a wingbeat.

A flight control's ``vector_schedule = vec_sched.npz`` (built by ``opt/mini/vec.py build``) is a table over forward speed
v: the trim (u = [g, body pitch, delta_t4, a_t1, b_t1, a_t4, b_t4], ``theta(u)``), the strobed release state (q_ref,
x_orbit) and a per-wingbeat LQR gain K on [x, x_prev[3:], u_prev]. ``Vectored`` interpolates it at the commanded forward
speed; sideways and vertical velocity are flown as an offset of the reference from the same trims. Flown by
``opt/mini/vec.py fly`` and ``src/view_free_hover.py``.
"""

from __future__ import annotations

import numpy as np

from hover import launch as L

SYM = np.zeros((13, 7)); SYM[0, 0] = 1                                   # trim u -> theta; body pitch is not a crank input
SYM[[10, 12], 2] = SYM[[1, 3], 3] = SYM[[5, 7], 4] = SYM[[2, 4], 5] = SYM[[6, 8], 6] = 1
U_MAX = np.r_[.2, np.full(8, .25), .3, .2, .3, .2]                       # clip of the correction per input


def theta(u):
    """A trim u (trailing zeros may be left out) as a drive theta."""
    return SYM[:, :len(u)] @ np.asarray(u, float)


def load_schedule(path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files if k not in ("X", "U")}              # X, U: the identification flights


# How the schedule is flown; a schedule file may carry its own values (opt/mini/vec.py tune finds them).
FLIGHT = dict(
    p_max=np.full(3, .15),         # m (forward, left, up): the largest position error the feedback acts on
    v_max=.3,                      # m/s: the farthest the scheduled forward speed may be from the bird's own
    lead=np.r_[.8, 1., .3],        # share of the commanded acceleration (forward, left, up) that is fed forward
    kv=0.,                         # 1/s: a forward speed error also asks for this much acceleration
    keep=0.,                       # (one number or 13) share of each wingbeat's correction that stays in the trim: without it a bird heavier than its table sinks for good
)
A_MAX = np.r_[3., 3., 1.5]         # m/s^2: the largest acceleration fed forward


class Vectored:
    def __init__(self, table: dict, accel=1.5):
        order = np.argsort(table["v"])
        self.t = {k: np.asarray(table[k])[order] for k in ("v", "u", "q_ref", "x_orbit", "K", "ff")}
        self.v, self.accel = self.t["v"], accel
        self.how = {k: np.asarray(table.get(k, x)) for k, x in FLIGHT.items()}
        self.vel, self.target, self.p_ref, self.xp, self.up = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(9), np.zeros(13)
        self.kept = np.zeros(13)                # what the flight has added to the trim
        self.acc = np.zeros(3)                  # commanded acceleration over the last wingbeat

    def at(self, vf) -> dict:
        v = self.v
        j = int(np.clip(np.searchsorted(v, vf) - 1, 0, max(0, len(v) - 2))); j1 = min(j + 1, len(v) - 1)
        w = float(np.clip((vf - v[j]) / (v[j1] - v[j]), 0, 1)) if j1 > j else 0.0
        o = {k: (1 - w) * self.t[k][j] + w * self.t[k][j1] for k in ("u", "q_ref", "x_orbit", "K", "ff")}
        o["q_ref"] = o["q_ref"] / np.linalg.norm(o["q_ref"])
        return o

    def __call__(self, bird, d, com_ref, closed=True):
        """theta for the wingbeat starting now (``d`` after mj_forward) and the deviation state it acts on."""
        how, o = self.how, self.at(self.vel[0])
        lag = L.strobe(bird, d, com_ref, o["q_ref"])[6] - o["x_orbit"][6]
        o = self.at(self.vel[0] + lag - np.clip(lag, -how["v_max"], how["v_max"]))       # a bird that lags needs the trim of its own speed
        x = L.strobe(bird, d, com_ref, o["q_ref"]) - o["x_orbit"]
        x[:3] -= self.p_ref; x_full = x.copy()
        x[:3] = np.clip(x[:3], -how["p_max"], how["p_max"])                              # a far-off place must not pull the bird far off its trim
        acc = np.clip(how["lead"] * self.acc - np.r_[how["kv"] * x[6], 0, 0], -A_MAX, A_MAX)
        lead = o["ff"] @ np.r_[self.vel[1], max(self.vel[2], 0), max(-self.vel[2], 0), acc]; x[3:] -= lead[:9]        # the steady lean and command of this maneuver
        u = np.clip(-o["K"] @ np.r_[x, self.xp, self.up], -U_MAX, U_MAX) if closed else np.zeros(13)
        self.xp, self.up, kept = x[3:], u, self.kept
        self.kept = np.clip(kept + how["keep"] * u, -U_MAX, U_MAX)
        return theta(o["u"]) + np.clip(lead[9:], -U_MAX, U_MAX) + kept + u, x_full

    def advance(self, T):
        """After a wingbeat of T s: move the reference along, ramp the commanded velocity toward the target."""
        self.p_ref = self.p_ref + self.vel * T
        old, dv = self.vel, self.target - self.vel; s = np.linalg.norm(dv)
        self.vel = self.target.copy() if s <= self.accel * T else self.vel + dv * self.accel * T / s
        self.acc = (self.vel - old) / T
