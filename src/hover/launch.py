"""CPU side of free-flight hover: the phase-locked Fourier drive, the launch cradle, the strobed state.

Drive: each crank tracks its own Fourier velocity command AND the integral of it (encoder phase lock),
    ctrl_i = w_i(phi) + K_PHI (L_des_i - L_i),   L_des_i += w_i(phi) dt,
    w_i(phi) = A0 e^g (1 + sum_k a_ik cos k phi + b_ik sin k phi)        (actuator space)
A theta with 4 more entries (the phase offsets delta_i [rad], rad of flap phase ahead of the nominal clock) is a VECTORED
drive: L_des_i carries delta_i, and a new g, harmonics or delta set at a wingbeat's start is eased in over that wingbeat with
zero-slope ends, so an update costs a few mNm of rotor torque instead of a servo step. A beat then ends on phase, not
on a step count.
Without the lock the velocity servos let the t1/t4 crank lag drift (-0.07 / +0.05 deg per wingbeat, L/R
opposite), which slides the trim during flight.

Launch: a mean-only cradle holds the bird's wingbeat-averaged pose (PID on the one-wingbeat boxcar of the
pose error: the wobble stays free) while the flapping settles; it is removed at release. No force of any
kind acts after release.

State (strobed at the start of every wingbeat): COM position (3), attitude rotation vector vs the release
attitude (3), COM velocity (3), angular velocity in world (3) - relative to the orbit's own release state.
The policy reads it directly, or through a sensor model (``fly(..., sensor=hover.sensors.Sensors(...))``).
"""

from __future__ import annotations

import copy
import math, os
from dataclasses import dataclass

import mujoco
import numpy as np

import flying
from morphology.compile import compile_file
from morphology.tg_parser import load_morphology
from runtime.control_signal import load_control, load_control_for_morphology
from runtime.sim import PlateWingSim

K_PHI = 20.0            # crank phase-lock gain [1/s]
FAST = os.environ.get("HOVER_FAST") == "1"   # step in C (hover.fast): same numbers to ~1e-9, ~6x faster
SINKS = []              # fast path only: called with every run's per-step records (hover.fast.COLS)
N_MOTORS = 4


def unpack(theta, K):
    return theta[0], np.reshape(theta[1:1 + N_MOTORS * K], (N_MOTORS, K)), np.reshape(theta[1 + N_MOTORS * K:], (N_MOTORS, K))


def com_velocity(model, data):
    """Mass-weighted COM velocity of the whole bird (world frame) from ``data.cvel`` (fresh after mj_forward)."""
    r = data.xipos - data.subtree_com[model.body_rootid]
    v = data.cvel[:, 3:] + np.cross(data.cvel[:, :3], r)
    return (model.body_mass[:, None] * v).sum(0) / model.body_mass.sum()


def rotate_bird(model, data, quat, rotate_vel=False) -> None:
    """Rigidly rotate every free body (airframe + tendon-held struts) about the bird's COM.

    The free joints' linear velocities (world frame) are left as they are by default, so the rotation also
    changes the struts' and airframe's velocities relative to the COM (0.6-0.96 m/s at release): a spurious
    internal perturbation that hover.lqr's attitude columns inherit (the committed lqr.npz and the command
    policies are built this way). ``rotate_vel=True`` rotates them with the body about the COM velocity,
    v' = v_com + R (v - v_com), so the COM velocity and every relative velocity move rigidly."""
    if rotate_vel:
        mujoco.mj_forward(model, data)
        vc = com_velocity(model, data)
    com = (model.body_mass[:, None] * data.xipos).sum(0) / model.body_mass.sum()
    R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3)
    for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        a = model.jnt_qposadr[j]
        data.qpos[a:a + 3] = com + R @ (data.qpos[a:a + 3] - com)
        q = np.zeros(4); mujoco.mju_mulQuat(q, quat, data.qpos[a + 3:a + 7].copy()); data.qpos[a + 3:a + 7] = q
        if rotate_vel:
            v = model.jnt_dofadr[j]
            data.qvel[v:v + 3] = vc + R @ (data.qvel[v:v + 3] - vc)
    mujoco.mj_forward(model, data)


def kick(model, data, dx) -> None:
    """Rigid velocity kick of the whole bird: dx[6:9] COM velocity, dx[9:12] angular velocity (world)."""
    com = (model.body_mass[:, None] * data.xipos).sum(0) / model.body_mass.sum()
    for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        v, b = model.jnt_dofadr[j], model.jnt_bodyid[j]
        R = data.xmat[b].reshape(3, 3)
        data.qvel[v:v + 3] += dx[6:9] + np.cross(dx[9:12], data.xpos[b] - com)
        data.qvel[v + 3:v + 6] += R.T @ dx[9:12]
    mujoco.mj_forward(model, data)


@dataclass
class Bird:
    model: mujoco.MjModel
    morph: object
    a0: float            # signed design crank speed (actuator space) [rad/s]
    omega: float         # design flap angular frequency [rad/s]
    qadr: int
    vadr: int
    af: int              # airframe body id


def load_bird(tg, *, control=None, dt_ms=None, theta_g=0.0) -> Bird:
    """The free-standing bird, with dt snapped so one wingbeat at e^g x the control's rate is an
    integer number of steps (exact phase locking of the per-wingbeat strobe). ``control`` = a control
    .tg path (default: the one the design names). ``dt_ms`` None = the design's own ``world.timestep``
    (0.13 ms for every design down to free-fast; a smaller, stiffer bird needs less)."""
    morph = load_morphology(tg)
    dt_ms = morph.world.timestep * 1e3 if dt_ms is None else dt_ms
    ctl = load_control(control) if control else load_control_for_morphology(tg)
    m = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(tg)))
    m.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + os.environ.get("INTEGRATOR", "EULER"))   # env: integrator checks only
    wf = ctl.omega * math.exp(theta_g)
    m.opt.timestep = 2 * math.pi / wf / round(2 * math.pi / wf / (dt_ms * 1e-3))
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, flying.AIRFRAME_FREEJOINT)
    return Bird(m, morph, morph.motors.motor_direction * ctl.a0, ctl.omega, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "airframe"))


class Drive:
    """The phase-locked per-crank Fourier drive (CPU)."""

    def __init__(self, bird: Bird, sim: PlateWingSim, theta, K, k_phi=K_PHI):
        self.bird, self.sim, self.K, self.k_phi = bird, sim, K, k_phi
        self.phi = 0.0
        self.L_des = sim.data.actuator_length[sim.crank_ids].copy()
        self.delta = None                       # phase offsets (4,) of a vectored drive
        self.set_theta(theta)

    def set_theta(self, theta):
        theta, nh = np.asarray(theta, float), 1 + 2 * N_MOTORS * self.K
        g0, a0, b0 = getattr(self, "g", theta[0]), getattr(self, "a", None), getattr(self, "b", None)
        self.g, self.a, self.b = unpack(theta[:nh], self.K)
        if len(theta) > nh:
            if self.delta is None:              # at launch: the lock pulls the cranks to their offsets in the cradle
                self.delta = theta[nh:].copy()
                self.L_des = self.L_des + np.sign(self.bird.a0) * self.delta
                a0, b0 = self.a, self.b
            self.rate0, self.d_delta, self.delta = math.exp(g0), theta[nh:] - self.delta, theta[nh:].copy()
            # the harmonics change over the wingbeat too: a jump of ``a`` at its start is a step of crank speed, a torque spike.
            # Easing in sin(k tau) leaves a net angle -k / (k^2 - 1/4) per unit of b, which goes into the offset.
            ks = np.arange(1, self.K + 1); self.da, self.db = self.a - a0, self.b - b0
            self.d_delta = self.d_delta + self.db @ (ks / (ks ** 2 - 0.25))
            self.phi0 = 2 * math.pi * round(self.phi / (2 * math.pi))          # this wingbeat's start

    def rate(self):
        """(crank rate / design rate, extra relative rate per crank) now: constants unless the drive is vectored."""
        if self.delta is None:
            return math.exp(self.g), 0.0
        tau, g1 = self.phi - self.phi0, math.exp(self.g)
        if tau >= 2 * math.pi:
            return g1, 0.0
        s, ks = (1 - math.cos(tau / 2)) / 2, np.arange(1, self.K + 1)
        late = (1 - s) * (self.da * np.cos(ks * self.phi) + self.db * np.sin(ks * self.phi)).sum(1)
        return self.rate0 + (g1 - self.rate0) * s, self.d_delta * (1 - math.cos(tau)) / (2 * math.pi) - late

    def step(self):
        ks = np.arange(1, self.K + 1)
        G, extra = self.rate()
        w = self.bird.a0 * G * (1 + extra + (self.a * np.cos(ks * self.phi) + self.b * np.sin(ks * self.phi)).sum(1))
        d = self.sim.data
        ctrl = w + self.k_phi * (self.L_des - d.actuator_length[self.sim.crank_ids])
        lift = self.sim.step(list(ctrl))
        dt = self.bird.model.opt.timestep
        self.L_des += w * dt
        self.phi += self.bird.omega * G * dt
        return lift

    def beat(self, on_step=None):
        """Advance exactly one wingbeat (integer steps by construction of dt); ``on_step(data)`` after each step
        (the sensor model's hook: hover.sensors.Sensors.step)."""
        n = round(2 * math.pi / (self.bird.omega * math.exp(self.g)) / self.bird.model.opt.timestep)
        if self.delta is not None:                      # to the nearest step to the next multiple of 2 pi
            end = self.phi0 + 2 * math.pi - 0.5 * self.bird.omega * math.exp(self.g) * self.bird.model.opt.timestep
            if on_step is None and FAST:
                return self.advance(2 * n, phi_end=end)
            while self.phi < end:
                self.step()
                if on_step is not None:
                    on_step(self.sim.data)
            return None
        if on_step is None:
            return self.advance(n)
        for _ in range(n):
            self.step()
            on_step(self.sim.data)

    def advance(self, n, cradle=None, phi_end=0.0):
        """n steps (or up to phase ``phi_end``) with nothing to do in between: in C under HOVER_FAST=1 (the only path that
        takes a ``cradle`` or a ``phi_end``)."""
        if FAST:
            from hover import fast
            rec, wrench = fast.run(self, n, cradle, phi_end)
            for sink in SINKS:
                sink(rec)
            return wrench
        for _ in range(n):
            self.step()


def strobe(bird: Bird, d, com_ref, q_ref):
    q, v, af = bird.qadr, bird.vadr, bird.af
    com = d.subtree_com[0]; R = d.xmat[af].reshape(3, 3); w_world = R @ d.qvel[v + 3:v + 6]
    qc = np.zeros(4); mujoco.mju_negQuat(qc, q_ref); qe = np.zeros(4); mujoco.mju_mulQuat(qe, d.xquat[af], qc)
    vcom = d.qvel[v:v + 3] + np.cross(w_world, com - d.qpos[q:q + 3])
    return np.concatenate([com - com_ref, 2 * np.sign(qe[0]) * qe[1:], vcom, w_world])


@dataclass
class Released:
    sim: PlateWingSim
    drive: Drive
    com_ref: np.ndarray
    q_ref: np.ndarray
    x_orbit: np.ndarray
    cradle_wrench: np.ndarray    # mean cradle [force, moment] (world) over its last n_avg wingbeats = trim error


def release(bird: Bird, theta, attitude, K, *, n_cradle=12, n_avg=6, k_phi=K_PHI,
            body_inertia=None, v=None, cradle_hz=1.5) -> Released:
    """Settle the bird on ``theta`` at ``attitude`` (wxyz) in the mean-only cradle, then release it.
    ``v`` (3, world): a MOVING cradle (steady flight at v): every free joint starts at linear velocity v and the
    cradle holds the pose error against the target moving at v (strobe - [v t, 0, v, 0]); released at speed.
    None = the hover cradle (unchanged). ``cradle_hz``: the cradle's bandwidth (the flight control's ``cradle_hz``). It
    acts on a one-wingbeat moving average, i.e. half a wingbeat late: at 1.5 Hz a bird flapping below ~7 Hz rings
    it at ~2.4 Hz (period-5 beat-to-beat lift), which corrupts the trim; 0.75 Hz does not (finding
    2026-10-26-launch-cradle-rings-slow-birds)."""
    m, af = bird.model, bird.af
    m.opt.gravity[:] = 0
    sim = PlateWingSim(m, bird.morph); d = sim.data; d.qvel[:] = 0
    rotate_bird(m, d, np.asarray(attitude, float))
    if v is not None:
        v = np.asarray(v, float)
        for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 3] = v
    m.opt.gravity[:] = (0, 0, -9.81); mujoco.mj_forward(m, d)
    M, I, ws = m.body_mass.sum(), flying.cradle_inertia(m) if body_inertia is None else body_inertia, 2 * math.pi * cradle_hz
    kp, kd, ki = M * ws**2, 2 * 0.8 * M * ws, M * ws**3 / 4
    kr, krd, kri = I * ws**2, 2 * 0.8 * I * ws, I * ws**3 / 4
    com0, q0 = d.subtree_com[0].copy(), d.xquat[af].copy()
    drive = Drive(bird, sim, theta, K, k_phi)
    n = round(2 * math.pi / (bird.omega * math.exp(drive.g)) / m.opt.timestep)
    # the last wingbeat's strobes, oldest first: a (k, 12) array whose mean is bit-identical to np.mean over a
    # deque of the same rows (converting a 901-row deque every step was ~40% of the release: 10.4 -> 6.1 s locally)
    buf, nb, iE, acc = np.empty((n, 12)), 0, np.zeros(6), []
    if FAST:
        acc = [drive.advance(n_cradle * n, dict(kp=kp, kd=kd, ki=ki, kr=kr, krd=krd, kri=kri, com0=com0, q0=q0, nbuf=n,
                                                v=np.zeros(3) if v is None else v, acc_from=(n_cradle - n_avg) * n)) / (n_avg * n)]
    for i in range(0 if FAST else n_cradle * n):
        s = strobe(bird, d, com0, q0)
        if v is not None:
            s[:3] -= v * (i * m.opt.timestep); s[6:9] -= v
        if nb < n:
            buf[nb] = s; nb += 1
        else:
            buf[:-1] = buf[1:]; buf[-1] = s
        avg = np.mean(buf[:nb], 0); iE += avg[:6] * m.opt.timestep
        F = -kp * avg[:3] - kd * avg[6:9] - ki * iE[:3]; T = -kr * avg[3:6] - krd * avg[9:12] - kri * iE[3:]
        d.xfrc_applied[af, :3] = F; d.xfrc_applied[af, 3:] = T + np.cross(d.subtree_com[0] - d.xipos[af], F)
        drive.step()
        if i >= (n_cradle - n_avg) * n:
            acc.append(np.concatenate([F, T]))
        if not np.isfinite(d.qpos).all():
            raise FloatingPointError("unstable in the cradle")
    d.xfrc_applied[af] = 0.0
    mujoco.mj_forward(m, d)
    com_ref, q_ref = d.subtree_com[0].copy(), d.xquat[af].copy()
    return Released(sim, drive, com_ref, q_ref, strobe(bird, d, com_ref, q_ref), np.mean(acc, 0))


def fly(bird: Bird, rel: Released, theta, n_beats, *, policy=None, kicks=None, sensor=None):
    """Fly from a released state (copied, so ``rel`` is reusable). ``policy(obs) -> correction to theta``
    once per wingbeat; ``obs`` = the true strobed state (12) or, with ``sensor`` (hover.sensors.Sensors), its
    channel vector y (18; the sensor keeps every reading in ``sensor.log``). A policy with a ``reset()``
    (an observer) is reset first. Returns the TRUE strobed deviation states (n_beats+1, 12)."""
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim = sim; drive.L_des = rel.drive.L_des.copy()
    m, d = sim.model, sim.data
    if policy is not None and hasattr(policy, "reset"):
        policy.reset()
    if sensor is not None:
        sensor.start(bird, rel, sim, theta)
    on_step = sensor.step if sensor is not None else None
    out = []
    for n in range(n_beats):
        if kicks and n in kicks:
            kick(m, d, kicks[n])
        mujoco.mj_forward(m, d)
        s = strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit
        out.append(s)
        if not np.isfinite(s).all() or np.linalg.norm(s[3:5]) > math.radians(60):
            break
        obs = s if sensor is None else sensor.read(d, s)
        drive.set_theta(np.asarray(theta) + (policy(obs) if policy is not None else 0.0))
        try:
            drive.beat(on_step)
        except FloatingPointError:                       # the C loop's way to say what the next strobe says without it: lost
            out.append(np.full(12, np.nan)); break
    else:
        mujoco.mj_forward(m, d)
        out.append(strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit)
        if sensor is not None:
            sensor.read(d, out[-1])
    return np.array(out)
