"""Is a mini bird physically credible? PASS / FAIL lines over the last settled cradle wingbeats of one trim.

    python opt/mini/realism.py <design dir> [--v 0] [--u g,pitch,...]        # exit code 1 if anything fails

The trim is the row for speed v in <dir>/vec_ladder.json, or --u (hover.vector.theta's inputs), or, without a ladder, the
control.tg's own hover policy. The wingbeats are stepped by the Python reference (hover.launch), not by fast.c; the timestep
check runs fast.c and must agree with it. Limits are in LIM. One process, about 30 s.
Clearances use the drawn geometry, except that crank arms and pins are lines of half-width ARM (they are drawn 5 mm wide).
The wing is its convex hull, except against the midplane (mesh vertices).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import vec                                                                # sets HOVER_FAST and the import paths
import mujoco
import numpy as np

from hover import launch as L
from hover.policy import load_flight_policy
from hover.trim import attitude as rot_att
from hover.vector import theta
from runtime import aero as A

LIM = dict(energy_mW=20, gain_mW=2, wing_mm=2.0, solid_mm=1.0, tendon_mm=0.0, strain=1.0, slack=0.5, push_N=0.1, stroke=160, aoa=(20, 60), chord=(20, 70),
           share=(0.3, 0.7), spread=0.005, over=0.05, CL=1.8, fom=0.6, lift=0.005, moment=0.05, power=0.02, peak_mNm=150, disk_I=2.0, added=0.25)
ARM = 1.0e-3                                                              # assumed half-width of a crank arm and pin [m]
MOTOR = dict(name="ECX SPEED 6 M HP", nom=0.413e-3, w=1e5 * math.pi / 30, kt=0.37e-3, R=0.766, eta=0.7, g=3.0)   # datasheet, without gearhead
CR = ("L_t1", "L_t4", "R_t1", "R_t4")
N_CRADLE, N_AVG, KEEP = 22, 6, 3
fails = []


def line(ok, name, text):
    """ok None = a note, not a check."""
    if ok is not None and not ok:
        fails.append(name)
    print(f"{'note' if ok is None else 'PASS' if ok else 'FAIL'}  {name:28s} {text}", flush=True)


def settle(d, v, trim, dt, hook=None):
    """Cradle flight at a trim (theta, attitude, phase lock): (bird, Released, fast.c's records or None)."""
    th, att, lock = trim
    bird = L.load_bird(d / "shoulder.tg", control=d / "control.tg", theta_g=th[0], dt_ms=dt)
    bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    bird.model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    rows, step = [], L.Drive.step
    L.FAST = hook is None
    L.SINKS.append(rows.append)
    if hook:
        L.Drive.step = lambda s: hook(bird, s, step)
    try:
        rel = L.release(bird, th, att, (len(th) - 1) // 8, n_cradle=N_CRADLE, n_avg=N_AVG, k_phi=lock, v=v * vec.FWD,
                        cradle_hz=bird.omega * math.exp(th[0]) / 2 / math.pi / 5.5)
    finally:
        L.Drive.step, L.FAST = step, True
        L.SINKS.pop()
    return bird, rel, rows[0] if rows else None


class Recorder:
    """Every force's exact work per step (its force times the step's mean velocity) and the state, over the last KEEP beats."""

    def __init__(self):
        self.i, self.P, self.S, self.aero = 0, [], [], []

    def __call__(self, bird, s, step):
        m, d, ae = bird.model, s.sim.data, s.sim.aero
        self.n = round(2 * math.pi / (bird.omega * math.exp(s.g)) / m.opt.timestep); self.i += 1
        if self.i <= (N_CRADLE - KEEP) * self.n:
            return step(s)
        q0, v0, k = d.qpos.copy(), d.qvel.copy(), ae._step_counter
        lift = step(s); v = (v0 + d.qvel) / 2
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBodyCom(m, d, jp, jr, bird.af); x = d.xfrc_applied[bird.af]
        pj = [j.dof_adr for j in s.sim.pitch.joints]
        # Euler takes the joint damping at the step's end; d.qfrc_damper holds it at the start, plus the tendons' dampers
        push = d.qfrc_applied - ae._qfrc; push[pj] = 0                        # what runtime.sim takes off the tendons (slack_damping = false)
        self.P.append([d.qfrc_actuator @ v, -(m.dof_damping * d.qvel) @ v, (d.qfrc_damper + m.dof_damping * v0 + push) @ v, d.qfrc_constraint @ v,
                       ae._qfrc @ v, *((d.qfrc_applied - ae._qfrc)[pj] * v[pj]), x[:3] @ (jp @ v) + x[3:] @ (jr @ v)])
        R = d.xmat[bird.af].reshape(3, 3); az = []
        for w, sg in zip(ae.wings, (1, -1)):
            y = -R.T @ d.site_xmat[w.root_site_id].reshape(3, 3)[:, 1]; az += [math.atan2(y[0], sg * y[1]), math.asin(y[2])]
        self.S.append(dict(q=q0, E=d.energy.sum(), T=d.actuator_force[s.sim.crank_ids].copy(), W=d.actuator_velocity[s.sim.crank_ids].copy(),
                           L=d.ten_length.copy(), Lv=d.ten_velocity.copy(), lift=lift, az=az))
        if k % ae.substep == 0:
            self.aero.append([(d.site_xmat[w.root_site_id].reshape(3, 3).copy(), w.previous_omega_local, w.previous_velocity_local,
                               np.array(w.cached_forces), np.array(w.cached_torques)) for w in ae.wings])
        return lift


STRINGS = False                                                           # main: the design says slack_damping = false


def tension(m, ln, lv):
    """Every tendon's force (+ = pull): a spring beyond the rest length, and a damper that never lets go (unless ``slack_damping = false``)."""
    lo, hi = m.tendon_lengthspring.T
    if STRINGS:
        return np.where(ln > hi, np.maximum(m.tendon_stiffness * (ln - hi) + m.tendon_damping * lv, 0), 0)
    return m.tendon_stiffness * (np.maximum(ln - hi, 0) + np.minimum(ln - lo, 0)) + m.tendon_damping * lv


def energy(rec, m):
    P = np.array(rec.P)[:-1]; E = [s["E"] for s in rec.S]; dE = (E[-1] - E[0]) / len(P) / m.opt.timestep * 1e3
    names = ("cranks", "crank damping", "tendon damping", "limit rows", "aero + body drag", "hinge L", "hinge R", "cradle"); q = P.mean(0) * 1e3
    r = q.sum() - dE; f = LIM["energy_mW"]
    line(abs(r) < f, "energy balance", "mW: " + ", ".join(f"{n} {x:+.0f}" for n, x in zip(names, q)) + f", stored {dE:+.0f}; unexplained {r:+.1f} (limit {f})")
    ln = np.array([s["L"] for s in rec.S]); F = tension(m, ln, np.array([s["Lv"] for s in rec.S]))
    W = -(F[:-1] * np.diff(ln, axis=0)).mean(0) / m.opt.timestep * 1e3                        # power each tendon gives the bird
    gain = [(x, n) for x, n in [*zip(q[1:7], names[1:7]), *((W[t], m.tendon(t).name) for t in range(m.ntendon))] if x > LIM["gain_mW"]]
    line(not gain, "no element adds energy", ", ".join(f"{n} {x:+.0f} mW" for x, n in sorted(gain, reverse=True)) or f"largest gain {max(*q[1:7], *W):+.1f} mW")


def clearances(rec, bird, every=8):
    m = bird.model; d = mujoco.MjData(m); fr = [s["q"] for s in rec.S[-rec.n::every]]; n = len(fr); far = 0.05; ft = np.zeros(6); best = {}
    G = lambda *starts: [g for g in range(m.ngeom) if m.geom(g).name.startswith(starts)]
    wing = [next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_bodyid[g] == m.body(s + "_wing").id) for s in "LR"]
    M, F, hub = ([G(*(s + x for x in ends)) for s in "LR"] for ends in (("_part_1_",), ("_part_2_",), ("_wing_pitch", "_wing_mount")))
    M2, F2, box, disk = M[0] + M[1], F[0] + F[1], G("payload_box"), [m.geom(c + "_disk_geom").id for c in CR]
    pin, axis = [m.site("crank_disks_" + c).id for c in CR], [m.joint(c + "_disk_hinge").id for c in CR]
    ends = np.array([m.wrap_objid[m.tendon_adr[t]:][:2] for t in range(m.ntendon)]); tn = [m.tendon(t).name for t in range(m.ntendon)]
    name = lambda g: m.geom(g).name.replace("_part_1_", "_M_").replace("_part_2_", "_F_") or m.body(m.geom_bodyid[g]).name
    pen = m.geom("L_t1_pillar_geom").id; m.geom_type[pen] = mujoco.mjtGeom.mjGEOM_CAPSULE      # an unused geom, laid along any line that needs one

    def see(key, x, k, who):
        b = best.setdefault(key, [np.inf, 0, "", set()])
        if x < b[0]:
            b[:3] = x, k / n, who
        if x < 0:
            b[3].add(k)

    def dist(a, b):
        """mj_geomDistance, which now and then returns exactly 0 for a mesh several mm away (MuJoCo 3.10): ask again a micron off."""
        x, p = mujoco.mj_geomDistance(m, d, a, b, far, ft), d.geom_xpos[a].copy()
        for i in range(6):
            if x != 0:
                break
            d.geom_xpos[a] = p + (i // 2 + 1) * 1e-6 * np.roll([1, -.7, .4], i); x = mujoco.mj_geomDistance(m, d, a, b, far, ft)
        d.geom_xpos[a] = p
        return x

    def gap(key, As, Bs, k, who=None):
        for a in As:
            for b in Bs:
                see(key, dist(a, b), k, f"{who or name(a)} x {name(b)}")

    def rod(p, q, r):
        quat, R = np.zeros(4), np.zeros(9); h = np.linalg.norm(q - p); mujoco.mju_quatZ2Vec(quat, (q - p) / h); mujoco.mju_quat2Mat(R, quat)
        d.geom_xpos[pen], d.geom_xmat[pen], m.geom_size[pen, :2] = (p + q) / 2, R, (r, h / 2)
        return [pen]

    V = [m.mesh_vert[m.mesh_vertadr[i]:][:m.mesh_vertnum[i]].astype(float) for i in m.geom_dataid[wing]]; X, C = [], []
    for k, q in enumerate(fr):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); X.append(d.site_xpos.copy()); C.append(d.xanchor[axis].copy()); R, o = d.xmat[bird.af].reshape(3, 3), d.xpos[bird.af]
        for i, sg in enumerate((1, -1)):
            y = sg * ((d.geom_xpos[wing[i]] + V[i] @ d.geom_xmat[wing[i]].reshape(3, 3).T - o) @ R)[:, 1]
            see("wing - midplane", y.min(), k, "LR"[i])
            gap("wing - crank disks", [wing[i]], disk, k); gap("wing - struts", [wing[i]], F2 + M[1 - i], k); gap("wing - own mobile strut", [wing[i]], M[i], k)
            gap("wing - payload box", [wing[i]], box, k); gap("wing hinge - F strut, disks", hub[i], F2 + disk + box, k); gap("strut M - strut F", M[i], F2, k)
        gap("wing - other wing", wing[:1], wing[1:], k); gap("mobile strut L - R", M[0], M[1], k); gap("struts, disks - payload", M2 + F2 + disk, box, k)
        gap("struts - crank disks", M2 + F2, disk, k)
        gap("crank disks L - R", disk[:2], disk[2:], k); gap("crank disks t1 - t4", disk[::2], disk[1::2], k)
        for j, c in enumerate(CR):
            a = rod(C[k][j], X[k][pin[j]], ARM)
            for key, gs in (("wing - crank arms", wing), ("struts - crank arms", M2 + F2), ("crank arm - other disks", disk[:j] + disk[j + 1:]), ("crank arm - payload", box)):
                gap(key, a, gs, k, c + "_arm")
        for t, (i, j) in enumerate(ends):
            a = rod(X[k][i], X[k][j], m.tendon_width[t])
            own = [disk[pin.index(j)]] if j in pin else []
            for key, gs in (("tendon - wing", wing), ("tendon - payload", box), ("tendon - other crank disks", [g for g in disk if g not in own])):
                gap(key, a, gs, k, tn[t])
            if own:                                                        # past the first 2 mm from its pin
                gap("motor tendon - own disk", rod(X[k][i], X[k][j] + 2e-3 * (X[k][i] - X[k][j]) / np.linalg.norm(X[k][i] - X[k][j]), m.tendon_width[t]), own, k, tn[t])
    X, C = np.array(X), np.array(C); P = X[:, pin]; ph = np.linspace(0, 2 * math.pi, 181)[:-1, None]
    ring = [C[-1, j] + np.cos(ph) * (P[-1, j] - C[-1, j]) + np.sin(ph) * np.cross(d.xaxis[axis[j]], P[-1, j] - C[-1, j]) for j in range(4)]   # each pin's circle
    for i, j in ((0, 2), (1, 3), (0, 3), (1, 2), (0, 1), (2, 3)):
        x = vec.segments(C[:, i], P[:, i], C[:, j], P[:, j])[0] - 2 * ARM; key = "crank arm L - R" if i < 2 <= j else "crank arm t1 - t4"
        for k in range(n):
            see(key, x[k], k, f"{CR[i]} x {CR[j]}")
        see(key + ", any phase", np.linalg.norm(ring[i][:, None] - ring[j][None], axis=-1).min() - 2 * ARM, 0, f"pin circles of {CR[i]} x {CR[j]}, should a crank slip")
    for key, (x, p, who, hit) in best.items():
        lim = LIM["wing_mm" if key.startswith("wing - ") and "own" not in key else "tendon_mm" if key.startswith("tendon") else "solid_mm"]
        line(None if "any phase" in key or "hinge" in key else x * 1e3 >= lim, key,
             f"{'>' if x >= far else ''}{x * 1e3:.1f} mm at phase {p:.2f} (limit {lim:g}) {who}" + (f"; overlap in {100 * len(hit) / n:.0f}% of the beat" if len(hit) > 1 else ""))
    bad, rub, near = [], 0, (9, "")
    for i in range(m.ntendon):
        for j in range(i):
            if len({*ends[i], *ends[j]}) < 4:
                continue
            x, side = vec.segments(*(X[:, e] for e in (*ends[i], *ends[j]))); x = x - m.tendon_width[i] - m.tendon_width[j]; near = min(near, (x.min(), f"{tn[j]} x {tn[i]}"))
            through = int(((side[1:] * side[:-1] < 0) & (np.minimum(x[1:], x[:-1]) < 1e-3)).sum()); rub += x.min() < 0
            if through:
                bad.append(f"{tn[j]} x {tn[i]} {through}x")
    line(not bad, "tendon - tendon", (f"{len(bad)} pairs pass through each other each beat: {', '.join(bad)}; " if bad else "none pass through each other; ") +
         f"{rub} pairs touch at the drawn {2e3 * m.tendon_width.max():.1f} mm, closest {near[0] * 1e3:+.2f} mm {near[1]}")


def tendons(rec, m):
    ln = np.array([s["L"] for s in rec.S]); F = tension(m, ln, np.array([s["Lv"] for s in rec.S])); hi = m.tendon_lengthspring[:, 1]; st = ln / hi - 1
    nm = np.array([m.tendon(t).name for t in range(m.ntendon)]); mo = np.array(["motor" in x for x in nm]); EA = m.tendon_stiffness * hi
    top = lambda x, f, sel=slice(None), k=3: ", ".join(f"{a} {f.format(b)}" for b, a in sorted(zip(x[sel], nm[sel]), reverse=True)[:k])
    for lab, sel in (("structural", ~mo), ("motor", mo)):
        line(st[:, sel].max() <= LIM["strain"], f"{lab} tendon strain", f"peak {top(st.max(0), '{:.2f}', sel)} (limit {LIM['strain']}); peak tension {top(F.max(0), '{:.1f} N', sel, 2)}; "
             f"as rubber of 5 MPa: up to {2e3 * math.sqrt(EA[sel].max() / 5e6 / math.pi):.1f} mm thick (drawn {2e3 * m.tendon_width[sel].max():.1f})")
    sl = (st < 0).mean(0); p, held = np.maximum(-F, 0).max(0), np.where(st < 0, np.abs(F), 0).max()
    line(sl.max() <= LIM["slack"], "tendon slack", f"share of the beat: {top(sl, '{:.0%}', k=5)} (limit {LIM['slack']:.0%})")
    line(p.max() <= LIM["push_N"], "no tendon pushes", f"worst push {top(p, '{:.2f} N')} (limit {LIM['push_N']} N); force on a slack tendon up to {held:.2f} N")


def wingbeat(rec, v, sim, W):
    ae, g, n, S = sim.aero, sim.aero.geometry, rec.n, rec.S; NB, b, hov = len(g.chords), n // ae.substep, abs(v) < 0.5
    az = np.degrees(np.unwrap(np.array([s["az"] for s in S]), axis=0)); st = np.ptp(az[-n:, [0, 2]], axis=0); net = abs(az[-1, 0] - az[-1 - n, 0])
    tip = -np.array([c[0][0][:, 1] for c in rec.aero[-b:]]); a = az[::ae.substep][-b:, 0]; ch = tip[a.argmax()] - tip[a.argmin()]
    line(st.max() <= LIM["stroke"] and net < 2, "stroke", f"L {st[0]:.0f}, R {st[1]:.0f} deg (limit {LIM['stroke']}), L from {az[-n:, 0].min():+.0f} to {az[-n:, 0].max():+.0f} ahead of straight out, "
         f"elevation {az[-n:, 1].min():+.0f}..{az[-n:, 1].max():+.0f}, drift {net:.1f} deg a beat; front end of the stroke plane {math.degrees(math.asin(ch[2] / np.linalg.norm(ch))):+.0f} deg from level")
    dr = g.length / NB; r = g.root_offset + (np.arange(NB) + .5) * dr; j = int(np.abs(r / r[-1] - .7).argmin()); xi = (np.arange(8) + .5) / 8
    par, al = A.AERO_PARAMS, np.radians(np.arange(91)); top = np.hypot(A._cd(al, *par[:4]), A._cl(al, *par[4:8])).max(); over = tot = qS = push = brake = 0.0; T = []
    for call in rec.aero:
        for s, (R, w, vh, F, Mo) in zip((-1, 1), call):                    # in the wing's frame, relative to the air
            U = np.cross(w, np.c_[0 * r, -r, 0 * r]) + vh; f = F @ R; at = lambda x: U[:, 0] + w[1] * s * (g.x_rot - x) * g.chords      # normal speed x chords behind the hinge edge
            q = .5 * A.RHO_AIR * (U[:, 2] ** 2 + np.mean([at(x) ** 2 for x in xi], 0)) * g.chords * dr                                 # chord-mean dynamic pressure x area
            hot = np.linalg.norm(f, axis=1) > top * q; over += np.abs(F[hot, 2]).sum(); tot += np.abs(F[:, 2]).sum(); qS += q.sum()
            p = (f * U).sum() + (Mo @ R @ w).sum(); push, brake = push + max(p, 0), brake + max(-p, 0); lead = U[:, 2] * s >= 0
            if s < 0:                                                      # the left wing: angle of attack at 3/4 chord, leading edge above horizontal, lift
                T.append([math.degrees(math.atan2(abs(at(np.where(lead, .75, .25))[j]), abs(U[j, 2]))), math.degrees(math.asin(R[2, 2] * s * (1 if lead[j] else -1))), F[:, 2].sum()])
    t = np.array(T[-b:]); rate = np.gradient(a); mid = (a.max() + a.min()) / 2; share = t[rate > 0, 2].sum() / t[:, 2].sum()
    fw, bk = (t[int(np.where(rate * sg > 0, np.abs(a - mid), 1e9).argmin())] for sg in (1, -1)); ok = lambda key, *x: all(LIM[key][0] <= y <= LIM[key][1] for y in x) if hov else None
    line(ok("aoa", fw[0], bk[0]), "angle of attack", f"mid half-stroke at 70% span: forward {fw[0]:.0f}, back {bk[0]:.0f} deg (hover limits {LIM['aoa']})")
    line(ok("chord", fw[1], bk[1]), "chord angle", f"leading edge above horizontal: forward {fw[1]:.0f}, back {bk[1]:.0f} deg (hover limits {LIM['chord']}; negative = the wing has not flipped)")
    line(ok("share", share), "lift per half-stroke", f"forward {share:.0%}, back {1 - share:.0%} (hover limits {LIM['share']})")
    lift = np.array([s["lift"] for s in S]).reshape(KEEP, n); pk = np.abs([s["T"] for s in S]).max(1).reshape(KEEP, n).max(1); sp = np.ptp(lift.mean(1)) / W
    line(sp <= LIM["spread"], "beat to beat", f"mean lift moves by {sp:.2%} of weight, peak torque by {np.ptp(pk) / pk.max():.1%}; within a beat the lift runs {lift.min() / W:+.1f}..{lift.max() / W:+.1f} weights")
    line(over / tot <= LIM["over"], "force inside the polar", f"{over / tot:.0%} of the lift is made above the polar's largest force coefficient {top:.2f} (limit {LIM['over']:.0%})")
    Pa, CL = (brake - push) / len(rec.aero), lift.mean() / (qS / len(rec.aero)); area = math.radians(st.mean()) * (r[-1] + dr / 2) ** 2; ideal = lift.mean() ** 1.5 / math.sqrt(2 * A.RHO_AIR * area)
    line(CL <= LIM["CL"], "mean lift coefficient", f"{CL:.2f} on the chord-mean speed (limit {LIM['CL']}, about a hummingbird's hover maximum)")
    line(ideal / Pa <= LIM["fom"] if hov else None, "aero power", f"{Pa:.2f} W against the air, {push / brake:.1%} of it given back to the wing; momentum theory's hover floor {ideal:.2f} W, figure of merit {ideal / Pa:.2f} (limit {LIM['fom']})")
    ask = sim.morph_aero.induced; vi = math.sqrt(W / (2 * A.RHO_AIR * area))
    line(not ask or ae.v_hover > 0, "downwash", f"{ask:g} x momentum theory's {ae.v_hover:.2f} m/s in hover, {ae.w_air:.2f} m/s at this speed; momentum theory over the stroke actually swept {vi:.2f} m/s" + ("" if ask else " (the wings meet still air)"))


def motors(rec, m):
    T, w = (np.array([s[k] for s in rec.S]) for k in "TW"); pk, rms, P, M = np.abs(T).max(0) * 1e3, np.sqrt((T ** 2).mean(0)) * 1e3, T * w, MOTOR
    line(pk.max() <= LIM["peak_mNm"], "crank torque", f"{'/'.join(CR)}: peak {pk.round(0)} rms {rms.round(1)} mNm (limit {LIM['peak_mNm']} peak); mean power {P.mean(0).round(2)} motoring {P.clip(0).mean(0).round(2)} W; "
         f"speed {np.abs(w).min():.0f}..{np.abs(w).max():.0f} rad/s")
    N = M["w"] / np.abs(w).max(); r = rms.max() * 1e-3 / N / M["eta"]
    line(r <= M["nom"], "a real motor holds it", f"{M['name']} ({M['g']} g without its gearhead; the model gives motor, gears and crank {m.body('L_t1_disk').mass[0] * 1e3:.1f} g) at {N:.0f}:1, {M['eta']:.0%} efficient: "
         f"rms {r / M['nom']:.2f}x its continuous torque, copper loss {(r / M['kt']) ** 2 * M['R']:.1f} W a motor")


def mass(m, sim, af):
    d, i = sim.data, m.body("L_t1_disk").id; (r, h), mw = m.geom("L_t1_disk_geom").size[:2], m.body("L_wing").mass[0]
    own, real, com, J, D, B = m.body_inertia[i].max(), m.body_mass[i] * (3 * r * r + 4 * h * h) / 12, d.subtree_com[0], 0, 0, d.xmat[af].reshape(3, 3)
    for b in range(1, m.nbody):
        x, p = d.ximat[b].reshape(3, 3), d.xipos[b] - com; I = x @ np.diag(m.body_inertia[b]) @ x.T
        J = J + I + m.body_mass[b] * (p @ p * np.eye(3) - np.outer(p, p)); D = D + I * m.body(b).name.endswith("_disk")
    part = np.diag(B.T @ D @ B) / np.diag(B.T @ J @ B)
    line(own <= LIM["disk_I"] * real, "crank disk inertia", f"{own:.1e} kg m^2 against {real:.1e} for its {m.body_mass[i] * 1e3:.1f} g cylinder ({own / real:.0f}x); the four are {part[0]:.0%} / {part[1]:.0%} / {part[2]:.0%} "
         "of the bird's roll / pitch / yaw inertia")
    g = sim.aero.geometry; am = A.RHO_AIR * math.pi / 4 * (g.chords ** 2).sum() * g.length / len(g.chords)
    line(am <= LIM["added"] * mw, "air's added mass", f"{am * 1e3:.2f} g of air is carried by each {mw * 1e3:.2f} g wing (normal to it) and is not in the model (limit {LIM['added']:.0%})")
    line(None, "mass budget", f"total {m.body_mass.sum() * 1e3:.1f} g: payload {m.body('payload').mass[0] * 1e3:.1f}, 4 motors with cranks {4e3 * m.body_mass[i]:.1f}, wings {2e3 * mw:.2f}, "
         f"struts {1e3 * sum(m.body(s).mass[0] for s in ('L_part_1', 'R_part_1', 'L_part_2', 'R_part_2')):.2f}, the frame that joins them {m.body_mass[af] * 1e3:.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path); ap.add_argument("--v", type=float, default=0.0); ap.add_argument("--u", type=lambda s: [float(x) for x in s.split(",")])
    a = ap.parse_args(); fp = load_flight_policy(a.dir / "control.tg"); lad = a.dir / "vec_ladder.json"
    assert abs(vec.segments(*np.array([[-1., 0, 0], [1, 0, 0], [0, -1, .5], [0, 1, .5]]))[0] - .5) < 1e-12
    if a.u is None and lad.exists():
        a.u = next((e["u"] for e in json.loads(lad.read_text()) if abs(e["v"] - a.v) < 1e-6), None)
    if a.u is None and (a.v or lad.exists()):
        raise SystemExit("no trim for this speed: give --u, or a vec_ladder.json that has it")
    trim = (fp.theta, fp.attitude, fp.phase_lock) if a.u is None else (theta(a.u), rot_att(fp.attitude, (0.0, a.u[1])), fp.phase_lock)
    print(f"{a.dir} at {a.v:g} m/s, trim {'of its control.tg' if a.u is None else np.round(a.u, 3).tolist()}", flush=True)
    rec = Recorder(); bird, rel, _ = settle(a.dir, a.v, trim, 0.02, rec); m, sim, W = bird.model, rel.sim, bird.model.body_mass.sum() * 9.81; sim.morph_aero = bird.morph.wing.aero; globals()["STRINGS"] = sim.strings
    F, Mo = -rel.cradle_wrench[:3] / W, -rel.cradle_wrench[3:] * 1e3
    line(np.abs(F).max() < .015 and np.abs(Mo).max() < LIM["moment"], "trimmed", f"{1 / rec.n / m.opt.timestep:.1f} Hz, {W / 9.81e-3:.1f} g; left over: force {F.round(4)} weights, moment {Mo.round(3)} mNm")
    wingbeat(rec, a.v, sim, W); energy(rec, m); tendons(rec, m); motors(rec, m); mass(m, sim, bird.af)
    o, C = [], vec.C
    for dt in (0.02, 0.01):
        b, rl, r = settle(a.dir, a.v, trim, dt); r = r[-KEEP * (len(r) // N_CRADLE):]
        o.append(np.r_[r[:, C["lift"]].mean() / W, -rl.cradle_wrench[3:] * 1e3, r[:, C["P_mot"]].mean(), r[:, C["peak"]].max() * 1e3])
    x, y = o; py = np.mean([s["lift"] for s in rec.S]) / W
    line(abs(x[0] - y[0]) < LIM["lift"] and np.abs(x[1:4] - y[1:4]).max() < LIM["moment"] and np.abs(x[4:] / y[4:] - 1).max() < LIM["power"], "timestep 0.02 / 0.01 ms",
         f"lift {x[0]:.4f} / {y[0]:.4f} weights, pitching moment {x[2]:+.3f} / {y[2]:+.3f} mNm, motoring {x[4]:.2f} / {y[4]:.2f} W, peak {x[5]:.1f} / {y[5]:.1f} mNm")
    line(abs(py - x[0]) < 1e-3, "Python and C agree", f"lift {py:.5f} / {x[0]:.5f} weights")
    clearances(rec, bird)
    print(f"{len(fails)} FAIL: " + ", ".join(fails)); return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
