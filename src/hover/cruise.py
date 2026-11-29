"""Speed-scheduled flight of the free bird: hover -> forward / reverse / climb / descent along trim ladders -> hover.

A flight control's ``cruise_schedule = cruise_schedule.npz`` is a table along trim ladders (built by
``opt/cruise/schedule.py build``): per ladder speed the trim (crank speed g, harmonic scale alpha of the control's
depths, body pitch about the lateral axis), the orbit's strobed release state (attitude q_ref, x_orbit) and a
per-wingbeat LQR gain identified around it. Column ``axis``: 0 = v along the forward axis (negative = reverse),
1 = v vertical (positive = climb); hover is the axis-0 row at v = 0. ``Cruise`` interpolates the table at the commanded
velocity (forward, up) once per wingbeat, ramps that velocity toward a target at ``accel`` and moves the position
reference along with it. One axis at a time: the table has no diagonal trims (adding the axes' offsets tumbles the bird),
so a change of axis goes through hover.
Flown by ``opt/cruise/schedule.py fly`` (CPU checks) and live in ``src/view_free_hover.py`` (arrow keys).
"""

from __future__ import annotations

import math

import numpy as np

from hover import launch as L
from hover.trim import attitude as rot_att

CRANK_LIMIT = 0.2      # N m: every direction, ramp and push was flown with the cranks limited to this


def load_schedule(path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


class Cruise:
    def __init__(self, table: dict, theta_h, attitude_h, accel=0.5):
        self.t, self.theta_h, self.accel = table, np.asarray(theta_h, float), accel
        v, axis = table["v"], table.get("axis", np.zeros(len(table["v"]), int))
        self.i_hover = int(np.flatnonzero((axis == 0) & (v == 0))[0])
        self.lines = [np.flatnonzero(axis == 0), np.flatnonzero((axis == 1) | (np.arange(len(v)) == self.i_hover))]
        self.lines = [ix[np.argsort(v[ix])] for ix in self.lines]        # each line sorted by speed, through hover
        self.e_f, self.dt_ms = table["e_f"], float(table["dt_ms"])
        self.v_max = float(v[self.lines[0][-1]])
        self.dirs = np.stack([self.e_f, [0, 0, 1.0]], 1)
        lat = np.cross([0, 0, 1.0], self.e_f)
        self.attitude0 = rot_att(attitude_h, tuple((math.radians(float(table["pitch"][self.i_hover])) * lat)[:2]))  # release
        self.vel, self.target, self.p_ref = np.zeros(2), np.zeros(2), np.zeros(3)

    def _line(self, axis, v) -> dict:
        ix = self.lines[axis]
        grid = self.t["v"][ix]
        i = int(np.clip(np.searchsorted(grid, v) - 1, 0, len(grid) - 2))
        w = float(np.clip((v - grid[i]) / (grid[i + 1] - grid[i]), 0, 1))
        return {k: (1 - w) * self.t[k][ix[i]] + w * self.t[k][ix[i + 1]] for k in ("g", "alpha", "pitch", "x_orbit", "K", "q_ref")}

    def at(self, vel) -> dict:
        """The table at velocity (forward, up), one of them zero: linear along that axis (attitude: normalized lerp of
        the neighbouring quaternions)."""
        o = self._line(1, vel[1]) if vel[1] else self._line(0, vel[0])
        o["q_ref"] = o["q_ref"] / np.linalg.norm(o["q_ref"])
        o["theta"] = np.r_[o["g"], o["alpha"] * self.theta_h[1:]]
        return o

    def theta0(self):
        return self.at((0.0, 0.0))["theta"]

    def ends(self) -> dict:
        vf, vz = (self.t["v"][ix] for ix in self.lines)
        return {"FWD": vf[-1], "REV": vf[0], "UP": vz[-1], "DOWN": vz[0]}

    def steer(self, f, z, v_fwd=None):
        """Arrow keys -> target: f, z in -1 / 0 / +1, each direction at its ladder's end (forward: at most v_fwd)."""
        e = self.ends()
        self.target = np.array([0.0 if not f else (v_fwd or e["FWD"]) if f > 0 else e["REV"],
                                0.0 if not z else e["UP"] if z > 0 else e["DOWN"]])

    def __call__(self, bird, d, com_ref, closed=True):
        """theta for the wingbeat starting now (``d`` after mj_forward) and the deviation state it acts on."""
        o = self.at(self.vel)
        x = L.strobe(bird, d, com_ref, o["q_ref"]) - o["x_orbit"]
        x[:3] -= self.p_ref
        return o["theta"] + (np.r_[0.0, np.clip(-o["K"] @ x, -0.3, 0.3)] if closed else 0.0), x

    def advance(self, T):
        """After a wingbeat of T s: move the reference along, ramp the commanded velocity toward the target."""
        self.p_ref = self.p_ref + self.dirs @ self.vel * T
        t = self.target.copy()
        if self.vel[1]:                                                  # the moving axis goes first, back through hover
            t[0] = 0.0
        elif self.vel[0] or t[0]:
            t[1] = 0.0
        a = self.accel * T * np.array([0.5 if self.vel[0] < 0 else 1.0, 1.0])  # reverse at 0.5 m/s^2 tumbles slowing from > 1.5 m/s
        self.vel = np.clip(t, self.vel - a, self.vel + a)


def beat_steps(drive, phi_next) -> int:
    """Steps from now to crank phase ``phi_next`` at the drive's current crank speed (keeps strobes at phase 0)."""
    return max(1, round((phi_next - drive.phi) / (drive.bird.omega * math.exp(drive.g) * drive.bird.model.opt.timestep)))
