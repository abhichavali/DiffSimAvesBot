"""Quasi-steady blade-element wing aerodynamics, in JAX.

JAX port of the numpy ``runtime.aero.aerodynamics`` strip model (plus its
``_cl`` / ``_cd`` / ``_ry`` helpers). Computes the per-strip
aerodynamic force and pitching moment for a wing, expressed in the wing root-site
frame — the same quantities the numpy model returns, ready to be rotated to world
and applied at each blade site by the MJX runtime layer.

Two design choices serve the autodiff goal:

* Branch-free. The ``norm_v == 0`` guard, the ``lift_sign``/``chord_sign``
  flips, and the CoP clip are all expressed with
  ``where``/``clip`` so the function is smooth enough to ``jit``/``vmap``/``grad``.
* The Sane & Dickinson polar coefficients (and the other empirical constants)
  are ``runtime.aero.AeroParams``, the one table both models read.

Left vs right wings differ only by the CPU model's ``_SIDE_SIGNS`` mirror flips;
``side`` ("L"/"R") selects them at trace time. The geometry inputs
(``length``/``root``/``chords``/``x_rot``) come from the host-side
``wing_geometry`` STL parse and are passed in as constants.
"""

from __future__ import annotations

import math
import jax
import jax.numpy as jnp

from runtime.aero import _SIDE_SIGNS, CRD_CHORD34, RHO_AIR, AeroParams

_PI = math.pi


def _cd(alpha: jax.Array, p: AeroParams) -> jax.Array:
    alpha_deg = alpha * 180.0 / _PI
    return p.a - p.b * jnp.cos((p.c * alpha_deg - p.d) * _PI / 180.0)


def _cl(alpha: jax.Array, p: AeroParams) -> jax.Array:
    alpha_deg = alpha * 180.0 / _PI
    return p.e + p.f * jnp.sin((p.g * alpha_deg - p.h) * _PI / 180.0)


def _ry_apply(theta: jax.Array, v: jax.Array) -> jax.Array:
    """Apply a right-handed rotation about the Y axis to vector ``v``."""
    cos = jnp.cos(theta)
    sin = jnp.sin(theta)
    return jnp.stack(
        [
            cos * v[0] + sin * v[2],
            v[1],
            -sin * v[0] + cos * v[2],
        ]
    )


def aero_strip(
    omega_w: jax.Array,
    omega_b: jax.Array,
    vel_h: jax.Array,
    omega_w_d: jax.Array,
    vel_h_prev: jax.Array,
    span_fraction: jax.Array,
    chord: jax.Array,
    x_rot: jax.Array,
    *,
    side: str,
    params: AeroParams,
    length: float,
    root: float,
    num_blade: int,
    rho: float = RHO_AIR,
    dt: float,
    chord34: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Force and pitching moment for one blade strip, in the root-site frame.

    All vector inputs are length-3 in the root-site frame. ``span_fraction`` is
    the strip's fractional span position (``i`` in the numpy model), ``chord`` its
    chord, ``x_rot`` the hinge's distance behind its leading edge in chords and
    ``root`` the hinge-to-wing-root distance. ``dt`` is the finite-difference
    window (timestep * substep) used for the added-mass acceleration term. Returns
    ``(force[3], torque[3], alpha, norm_v)``: the last two are the folded angle of
    attack and the strip speed.
    """
    p = params
    sFik, sLift, sRot, sAddo, sAdd2, sCof = _SIDE_SIGNS[side]
    Rw = length
    # Active numpy code zeroes both CoP offsets regardless of x_rot.
    r_cof_rot = 0.0
    r_cof_add = 0.0

    # --- Rotational drag: exact chordwise integral (see the numpy model) ---
    wsum = omega_w[1] + omega_b[1]
    k0 = 0.5 * rho * wsum * jnp.abs(wsum) * (Rw / num_blade) * (CRD_CHORD34 if chord34 else p.Crd)
    u0, u1 = x_rot, x_rot - 1.0
    Fik_lt = sFik * k0 * chord**3 * (u0**2 * jnp.abs(u0) - u1**2 * jnp.abs(u1)) / 3.0
    Tik_lt = -k0 * chord**4 * (u0**3 * jnp.abs(u0) - u1**3 * jnp.abs(u1)) / 4.0

    # --- Blade-element velocity at the strip's hinge point ---
    rle = -(root + span_fraction * Rw)
    lever = jnp.stack([jnp.zeros_like(rle), rle, jnp.zeros_like(rle)])
    vle = jnp.cross(omega_w + omega_b, lever) + vel_h
    vle = vle.at[1].set(0.0)

    omega_wLI = omega_w - omega_w_d * dt
    vleLI = jnp.cross(omega_wLI + omega_b, lever) + vel_h_prev
    vleLI = vleLI.at[1].set(0.0)

    acc_xw = (vle[0] - vleLI[0]) / dt
    omega_yw_dot = omega_w_d[1]
    c4 = p.c4
    if chord34:  # the polar at the 3/4-chord point, no separate rotational forces (see the numpy model)
        lead = (vle[2] == 0.0) | ((vle[2] > 0.0) == (sLift > 0))
        vle = vle.at[0].add(wsum * sCof * (x_rot - jnp.where(lead, 0.75, 0.25)) * chord)
        Fik_lt, c4 = jnp.zeros_like(Fik_lt), 0.0

    # --- Velocity direction & folded angle of attack (branch-free) ---
    # Double where: sqrt and arctan2 never see the 0 (their tangents there are NaN,
    # and NaN * 0 survives a single where). Forward values are linalg.norm's.
    sq = jnp.sum(vle * vle)
    safe = sq > 0.0
    norm_v = jnp.where(safe, jnp.sqrt(jnp.where(safe, sq, 1.0)), 0.0)
    denom = jnp.where(safe, norm_v, 1.0)
    dir_vle = jnp.where(safe, vle / denom, jnp.zeros(3))
    alpha = jnp.arctan2(jnp.abs(dir_vle[0]), jnp.where(safe, jnp.abs(dir_vle[2]), 1.0))

    dir_drag = -dir_vle
    dir_drag = dir_drag.at[1].set(0.0)
    lift_sign = jnp.where(vle[0] >= 0.0, 1.0, -1.0)
    # Lift flips with the chordwise flow (see the numpy model); sLift breaks the vz == 0 tie.
    chord_sign = jnp.where(vle[2] == 0.0, sLift, jnp.sign(vle[2]))
    dir_lift = chord_sign * _ry_apply(-lift_sign * _PI / 2.0, dir_vle)

    # --- Translational lift & drag ---
    q = 0.5 * rho * norm_v**2
    span_chord = chord * (Rw / num_blade)
    FDi = q * _cd(alpha, p) * span_chord * dir_drag
    FLi = q * _cl(alpha, p) * span_chord * dir_lift

    # Far edge leading: the CoP and the 3/4-chord point are measured from it (x -> 1 - x).
    hinge_leads = chord_sign == sLift
    x_cop = p.ct1 * jnp.abs(alpha) / _PI + p.ct2
    r_cof_trans = x_rot - jnp.where(hinge_leads, x_cop, 1.0 - x_cop)
    r_cof_trans = jnp.clip(r_cof_trans, x_rot - 1.0, x_rot) * chord

    # --- Rotational circulation force ---
    circulation_rot = _PI * (jnp.where(hinge_leads, 0.75, 0.25) - x_rot) * chord**2 * omega_w[1]
    f_rot_x = c4 * (Rw / num_blade) * rho * circulation_rot * norm_v
    F_rot_i = jnp.stack([f_rot_x, jnp.zeros_like(f_rot_x), jnp.zeros_like(f_rot_x)])

    # --- Added mass ---
    cr = (-x_rot + 0.5) * chord
    lamda_x = _PI * rho * (0.5 * chord) ** 2
    lamda_xo = -_PI * rho * (0.5 * chord) ** 2 * cr
    F_addx_i = -lamda_x * acc_xw + sAddo * lamda_xo * omega_yw_dot
    F_add_i = (Rw / num_blade) * jnp.stack(
        [F_addx_i, jnp.zeros_like(F_addx_i), jnp.zeros_like(F_addx_i)]
    )
    f_add2 = (
        sAdd2
        * p.Cadd2
        * _PI
        * rho
        * (0.5 * chord) ** 2
        * Rw
        * (Rw / num_blade)
        * omega_w[2]
        * omega_w[1]
    )
    F_add2_vec = jnp.stack([f_add2, jnp.zeros_like(f_add2), jnp.zeros_like(f_add2)])

    # --- Sums (force in root frame, pure chordwise pitching moment) ---
    force = (
        FDi
        + FLi
        + F_add_i
        + sRot * F_rot_i
        + jnp.stack([Fik_lt, jnp.zeros_like(Fik_lt), jnp.zeros_like(Fik_lt)])
        + F_add2_vec
    )
    torque = (
        jnp.cross(jnp.array([0.0, 0.0, sCof * r_cof_trans]), FDi + FLi)
        + jnp.cross(jnp.array([0.0, 0.0, sCof * r_cof_add]), F_add_i + F_add2_vec)
        + jnp.cross(jnp.array([0.0, 0.0, sCof * r_cof_rot]), sRot * F_rot_i)
        + jnp.stack([jnp.zeros_like(Tik_lt), Tik_lt, jnp.zeros_like(Tik_lt)])
    )
    return force, torque, alpha, norm_v


def aero_wing(
    omega_w: jax.Array,
    omega_b: jax.Array,
    vel_h: jax.Array,
    omega_w_d: jax.Array,
    vel_h_prev: jax.Array,
    *,
    side: str,
    chords: jax.Array,
    x_rot: jax.Array,
    params: AeroParams = AeroParams(),
    length: float,
    root: float,
    num_blade: int,
    rho: float = RHO_AIR,
    dt: float,
    chord34: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-strip forces/torques for a whole wing, in the root-site frame.

    Returns ``(forces[num_blade, 3], torques[num_blade, 3], alpha[num_blade],
    norm_v[num_blade])`` — one row per blade strip, matching the numpy model's
    per-strip calls. Strip span fractions are ``(j + 0.5) / num_blade``.
    """
    span_fracs = (jnp.arange(num_blade, dtype=chords.dtype) + 0.5) / num_blade

    def strip(span_fraction, chord, x_rot_j):
        return aero_strip(
            omega_w,
            omega_b,
            vel_h,
            omega_w_d,
            vel_h_prev,
            span_fraction,
            chord,
            x_rot_j,
            side=side,
            params=params,
            length=length,
            root=root,
            num_blade=num_blade,
            rho=rho,
            dt=dt,
            chord34=chord34,
        )

    return jax.vmap(strip)(span_fracs, chords, x_rot)
