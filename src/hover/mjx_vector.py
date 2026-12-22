"""Force-vectored flight (hover.vector) on MJX: the CPU loop of ``opt/mini/vec.py fly``, step for step, for vmap on a GPU.

``put(bird, rel)`` puts a bird released by vec.release on the device; ``fly`` flies it through one velocity command per wingbeat.
A wingbeat lasts until its phase is over, so its number of steps follows the flap rate, as on the CPU; under vmap every flight
waits for the slowest. The table (a hover.vector schedule), the commands, the pushes and the bird itself (``scale_mass``) are
arrays, so one jitted ``fly`` batches over all of them. Parity with the CPU: tests/test_mjx_vector.py.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from mujoco.mjx._src import forward as mjx_forward

from hover import mjx_flight as F
from hover.vector import A_MAX, FLIGHT, SYM, U_MAX
from runtime.mjx import aero_runtime, rollout

TILT_MAX, FAR = math.radians(70), 3.0                       # vec.fly's loss rule
KEYS = ("u", "q_ref", "x_orbit", "K", "ff")


class Drive(NamedTuple):
    """hover.launch.Drive of a vectored control; ``tau`` = the phase since this wingbeat's start."""
    g: Any
    a: Any
    b: Any
    delta: Any
    tau: Any


class State(NamedTuple):
    c: F.Carry
    drive: Drive
    vel: Any                                                # hover.vector.Vectored's memory
    acc: Any
    p_ref: Any
    xp: Any
    up: Any
    kept: Any
    alive: Any


def put(bird, rel, limit=0.15, **kw) -> tuple[F.Flight, Drive]:
    """The released flight on the device, its cranks limited to ``limit`` [N m], and its drive's state."""
    ids, m = rel.sim.crank_ids, bird.model
    m.actuator_forcelimited[ids], m.actuator_forcerange[ids] = 1, [-limit, limit]
    fl = F.Flight(bird, rel, np.zeros(9), 1, k_phi=rel.drive.k_phi, **kw)                       # theta 0: static rates at g = 0
    d, x = rel.drive, lambda v: jnp.asarray(v, F.fdtype())
    return fl, Drive(x(d.g), x(d.a[:, 0]), x(d.b[:, 0]), x(d.delta), x(d.phi - 2 * math.pi * round(d.phi / 2 / math.pi)))


def table(S: dict) -> dict:
    """A hover.vector schedule as device arrays, with the FLIGHT values it carries (or their defaults)."""
    order = np.argsort(S["v"])
    return {**{k: jnp.asarray(np.asarray(S[k])[order], F.fdtype()) for k in ("v", *KEYS)},
            **{k: jnp.asarray(S.get(k, x), F.fdtype()) for k, x in FLIGHT.items()}}


def scale_mass(ar: F.Arrays, body, k) -> F.Arrays:
    """The same bird with the mass and inertia of body id(s) ``body`` times ``k``; it is still released on the original's trim."""
    body = jnp.atleast_1d(jnp.asarray(body)); mx = ar.mx
    mass = mx.body_mass.at[body].multiply(k)
    return ar._replace(mx=mx.replace(body_mass=mass, body_inertia=mx.body_inertia.at[body].multiply(k)), body_mass=mass)


def at(t, vf) -> dict:
    """hover.vector.Vectored.at"""
    v = t["v"]
    j = jnp.clip(jnp.searchsorted(v, vf) - 1, 0, max(0, len(v) - 2)); j1 = min(1, len(v) - 1) + j
    w = jnp.clip((vf - v[j]) / (v[j1] - v[j]), 0, 1) if len(v) > 1 else 0.0
    o = {k: (1 - w) * t[k][j] + w * t[k][j1] for k in KEYS}
    return {**o, "q_ref": o["q_ref"] / jnp.linalg.norm(o["q_ref"])}


def law(S: F.Static, ar: F.Arrays, t, s: State, dx):
    """hover.vector.Vectored.__call__: (theta, its u, xp and kept to remember, the deviation state)."""
    raw = lambda o: F.strobe(S, ar._replace(q_ref=o["q_ref"], x_orbit=o["x_orbit"]), dx)
    lag = raw(o := at(t, s.vel[0]))[6]
    x = raw(o := at(t, s.vel[0] + lag - jnp.clip(lag, -t["v_max"], t["v_max"])))
    x = x.at[:3].add(-s.p_ref); full = x
    x = x.at[:3].set(jnp.clip(x[:3], -t["p_max"], t["p_max"]))
    acc = jnp.clip((t["lead"] * s.acc).at[0].add(-t["kv"] * x[6]), -A_MAX, A_MAX)
    lead = o["ff"] @ jnp.concatenate([jnp.stack([s.vel[1], jnp.maximum(s.vel[2], 0), jnp.maximum(-s.vel[2], 0)]), acc])
    x = x.at[3:].add(-lead[:9])
    u = jnp.clip(-o["K"] @ jnp.concatenate([x, s.xp, s.up]), -U_MAX, U_MAX)
    trim = jnp.asarray(SYM[:, :t["u"].shape[1]], u.dtype) @ o["u"]
    return trim + jnp.clip(lead[9:], -U_MAX, U_MAX) + s.kept + u, u, x[3:], jnp.clip(s.kept + t["keep"] * u, -U_MAX, U_MAX), full


def on_phase(ar: F.Arrays, c: F.Carry, tau, rate, w, crank):
    """For derivatives only, the values stay: a wingbeat ends on a whole step, so its derivative is taken at a fixed step and misses that a
    faster flap ends it sooner. Carries the state along its own motion back to a fixed phase. Returns the carry, tau and the time taken off."""
    late = (tau - jax.lax.stop_gradient(tau)) / rate; dx = c.dx                   # zero, but its derivative is not
    qpos = mjx_forward._integrate_pos(ar.mx.jnt_type, dx.qpos, dx.qvel, -late)
    return c._replace(dx=dx.replace(qpos=qpos, qvel=dx.qvel - late * dx.qacc), e=c.e - late * (w - dx.actuator_velocity[crank])), \
        jax.lax.stop_gradient(tau), late


def beat(S: F.Static, ar: F.Arrays, c: F.Carry, d: Drive, th):
    """hover.launch.Drive.set_theta and .beat with K = 1: one wingbeat under ``th`` (13).
    Returns the carry, the drive and [steps, mean motoring power [W], peak |crank torque| [N m]]."""
    g, a, b, delta = th[0], th[1:5], th[5:9], th[9:]
    da, db, rate0, rate1 = a - d.a, b - d.b, jnp.exp(d.g), jnp.exp(g)
    d_delta = delta - d.delta + db / 0.75
    crank, cq = jnp.asarray(S.crank_ids, jnp.int32), jnp.asarray(S.crank_qadr, jnp.int32)
    gear, two_pi = jnp.asarray(S.crank_gear, g.dtype), 2 * math.pi
    end = two_pi - 0.5 * S.w_flap * rate1 * S.dt

    def step(state):
        c, tau, st = state
        dx = c.dx; cos, sin = jnp.cos(tau), jnp.sin(tau)
        s = jnp.where(tau < two_pi, (1 - jnp.cos(tau / 2)) / 2, 1.0)
        G = rate0 + (rate1 - rate0) * s
        extra = jnp.where(tau < two_pi, d_delta * (1 - cos) / two_pi, 0.0) - (1 - s) * (da * cos + db * sin)
        w = S.speed * G * (1 + extra + a * cos + b * sin)
        q_c = dx.qpos[cq]
        ctrl = jnp.zeros_like(dx.ctrl).at[crank].set(w + S.k_phi * (c.e + gear * q_c - dx.actuator_length[crank]))

        def aero(dd):
            def recompute(_):
                qf, _, ns, _, _ = aero_runtime.aero_wrench(ar.mx, dd, S.aero, c.st)
                return qf, ns
            qf, ns = jax.lax.cond(c.i % S.substep == 0, recompute, lambda _: (c.qfrc, c.st), None)
            return qf, (qf, ns)

        dx, (qf, ast) = rollout.physics_step(ar.mx, dx, ctrl, ar.pitch, aero, S.strings)
        f = dx.actuator_force[crank]
        st = jnp.stack([st[0] + 1, st[1] + jnp.maximum(f * dx.actuator_velocity[crank], 0).sum(), jnp.maximum(st[2], jnp.abs(f).max())])
        nc = F.Carry(dx, ast, qf, (c.i + 1) % S.substep, c.e + w * S.dt - gear * (dx.qpos[cq] - q_c))
        return rollout.match_dtypes((nc, tau + S.w_flap * G * S.dt, st), state)

    c, tau, st = jax.lax.while_loop(lambda s: s[1] < end, step, (c, d.tau, jnp.zeros(3, g.dtype)))
    c, tau, late = on_phase(ar, c, tau, S.w_flap * rate1, S.speed * rate1 * (1 + a), crank)
    return c._replace(dx=F.unwind(S, c.dx)), Drive(g, a, b, delta, tau - two_pi), st.at[1].divide(st[0]).at[0].add(-late / S.dt)


def fly(S: F.Static, ar: F.Arrays, d0: Drive, t: dict, targets, kicks, v0=0.0, accel=1.5):
    """vec.fly for len(targets) wingbeats: released at forward speed ``v0``, commanded toward the velocity ``targets[k]`` (forward, left,
    up) from the end of wingbeat k on, kicked by ``kicks[k]`` (12) at its start. Returns per wingbeat a dict: x (12, the uncapped
    deviation), u, cmd and vel (velocities), n, P [W], peak [N m], alive. A lost flight (alive False) is parked at the release."""
    z = lambda n: jnp.zeros(n, targets.dtype)
    c0 = F.carry0(ar); c0 = c0._replace(dx=F.forward(ar, c0.dx))

    def one(s: State, xs):
        target, kick = xs
        c = s.c._replace(dx=F.kick(S, ar, s.c.dx, kick))
        th, u, xp, kept, x = law(S, ar, t, s, c.dx)
        alive = s.alive & jnp.isfinite(x).all() & (jnp.linalg.norm(x[3:6]) <= TILT_MAX) & (jnp.linalg.norm(x[:3]) <= FAR)
        old = Drive(*(jnp.where(alive, p, q) for p, q in zip(s.drive, d0)))
        th = jnp.where(alive, th, jnp.concatenate([d0.g[None], d0.a, d0.b, d0.delta]))
        c = F.park(alive, c, c0); com = c.dx.subtree_com[0]
        c, drive, st = beat(S, ar, c, old, th)
        T = st[0] * S.dt
        dv = target - s.vel; far = jnp.linalg.norm(dv)
        vel = jnp.where(far <= accel * T, target, s.vel + dv * accel * T / jnp.maximum(far, 1e-12))
        mean = (F._com(ar, F.forward(ar, c.dx)) - com) / T
        out = dict(x=x, u=u, cmd=s.vel, vel=mean, n=st[0], P=st[1], peak=st[2], alive=alive)
        return State(c, drive, vel, (vel - s.vel) / T, s.p_ref + s.vel * T, xp, u, kept, alive), out

    s0 = State(c0, d0, z(3).at[0].set(v0), z(3), z(3), z(9), z(13), z(13), jnp.asarray(True))
    return jax.lax.scan(one, s0, (targets, kicks))[1]
