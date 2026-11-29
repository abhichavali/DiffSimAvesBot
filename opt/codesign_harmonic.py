#!/usr/bin/env python3
"""Co-design experiment: does learning the tendon net together with the harmonic flight policy beat learning the
policy alone? (opt/learn_harmonic_policy.py's forward-mode gradients, inside a small geometry population.)

OUTER, geometry (host-compiled, not differentiable): --pop individuals per generation = the best parent unmutated +
Gaussian mutations of opt/codesign_flight.py's GEOM genes; the top --mu by the codesign arm's validation cost parent
the next generation, which inherits their gain, harmonics and tendons.
INNER, per individual: a device trim (crank speed, 24 harmonic depths, tilt; hover.mjx_cradle) so it hovers at all,
then a shared policy-only stage (base, --schedule) that adapts the inherited gain to the geometry, then two arms that
branch from the base's best checkpoint with the same steps (--branch-schedule) and the same random flights:
  policy    gradient steps on [gain G (8K x 12), open-loop harmonic depths (8K), crank speed]; tendons frozen.
  codesign  the same, plus the tendon log-factors of codesign_flight.Space (12 L/R-pair stiffness, 12 pretension,
            motor tendon stiffness and rest length) in the same gradient (stepped along the block's averaged
            gradient, its largest entry moving --lr-tendon per step; everything else takes Adam steps).
A checkpoint (every --rerelease steps) that validates worse than the stage's best is rejected: the stage goes back to
its best and halves its step, so no stage ends worse than it started and codesign cannot end worse than the base on
the validation flights. The arms are compared on held-out test flights (--test-n, never used for selection).
Loss: learn_harmonic_policy's (hover.lqr.cost over H wingbeats of the CPU-exact MJX flight from random perturbations)
+ --w-power x mean crank motoring power / P_REF + --w-torque x mean per-wingbeat smooth peak crank torque / T_REF, both
measured in those same flights. The crank speed is learned too (free-bird power is mostly crank speed): the wingbeat
keeps its step count, so dt follows it. Gradient: jax.jvp, one tangent per parameter; per-flight clip; Adam.
After every step the current tendons, harmonics and crank speed are baked into the .tg files and the bird is
re-released from the CPU launch cradle, so every gradient is taken on the design's own orbit; every --rerelease steps
validation (fixed flights) is scored there. All individuals share one compile: every bird flies the same number of
steps per wingbeat (its dt follows its crank speed, within a few %).
Result so far (finding 2026-11-13-codesign-harmonic-tendons-do-not-help): the codesign arm never beat the policy arm.

    .venv/bin/python opt/codesign_harmonic.py --out opt/runs_coh/R          # on the GPU box (gpu-box skill)
    (rerun the same command to resume: finished trims and arms are read back from --out)

Outputs in --out: g<gen>_t<try>/trim.json, g<gen>_t<try>/<base|policy|codesign>/{shoulder.tg, control.tg, gain.npz, log.jsonl,
final.json}, summary.jsonl (one row per individual: both arms' test and validation cost, hover power, peak crank torque).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt")]

from codesign_flight import GEOM, Space, log  # noqa: E402
from learn_harmonic_policy import LOST, Trainer  # noqa: E402

FREE_FAST = ROOT / "designs/hummer/free-fast"
G_LO = -0.15                 # lowest crank speed log-factor the trim may reach (sizes the cradle scan)
TEND_BOX = 0.5               # |tendon log-factor| bound (codesign_flight's)
P_REF, T_REF = 8.57, 0.123   # free-fast's hover motoring power [W] and smooth peak crank torque [Nm]: the loss's units
SKIP = 5                     # steps at each wingbeat start left out of the smooth peak (opt/hover_cmd.py torque)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tg", type=Path, default=FREE_FAST / "shoulder.tg")
    ap.add_argument("--control", type=Path, default=FREE_FAST / "control.tg")
    ap.add_argument("--init-gain", type=Path, default=FREE_FAST / "diffsim_gain_tune.npz", help="every individual's start gain")
    ap.add_argument("--geom", default=",".join(GEOM))
    ap.add_argument("--pop", type=int, default=5)
    ap.add_argument("--mu", type=int, default=2)
    ap.add_argument("--gens", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=0.06, help="geometry mutation step (gene units)")
    ap.add_argument("--schedule", nargs="+", default=["4:8", "8:8"], help="horizon:steps of the shared policy-only stage")
    ap.add_argument("--branch-schedule", nargs="+", default=["16:16"], help="horizon:steps of each arm, from the base's best")
    ap.add_argument("--terminal-weight", type=float, default=16.0,
                    help="training loss += (this / H) x the last wingbeat's cost (a short horizon is blind to slow drift)")
    ap.add_argument("--test-n", type=int, default=64, help="held-out flights (--val-beats long) the arms are compared on")
    ap.add_argument("--rerelease", type=int, default=8, help="steps between bake + re-release + validation")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr-gain", type=float, default=None, help="Adam step (default: 2%% of the start gain's rms entry)")
    ap.add_argument("--lr-depth", type=float, default=0.001, help="Adam step of the harmonic depths (fractions of a0)")
    ap.add_argument("--lr-tendon", type=float, default=0.003, help="Adam step of the tendon log-factors (motor rest length: x0.1)")
    ap.add_argument("--lr-speed", type=float, default=0.001, help="Adam step of the crank speed log-factor")
    ap.add_argument("--w-power", type=float, default=5.0, help="loss weight of motoring power / P_REF")
    ap.add_argument("--w-torque", type=float, default=10.0, help="loss weight of the smooth peak crank torque / T_REF")
    ap.add_argument("--trim-iters", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.05, help="trim force tolerance [weights]")
    ap.add_argument("--tol-moment", type=float, default=0.3, help="trim moment tolerance [mNm]")
    ap.add_argument("--dt-ms", type=float, default=0.13)
    ap.add_argument("--val-n", type=int, default=32)
    ap.add_argument("--val-beats", type=int, default=40)
    ap.add_argument("--tchunk", type=int, default=None, help="tangents per device call (default: all)")
    ap.add_argument("--cradle-beats", type=int, default=12, help="wingbeats in the launch cradle before release (hover.launch.release: 12)")
    ap.add_argument("--check", action="store_true", help="compare the depth / tendon / crank speed gradient with central differences, then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x64", action="store_true", help="float64 on the device (slow: for --check)")
    a = ap.parse_args(argv)

    import jax
    if a.x64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import mujoco
    from codesign.rig import motor_tendon_ids
    from hover import launch as L
    from hover import mjx_cradle as MCR
    from hover import mjx_flight as F
    from hover.policy import load_flight_policy, write_flight_control
    from hover.trim import SCALE, attitude

    a.out.mkdir(parents=True, exist_ok=True)
    space = Space(a.tg, [n for n in a.geom.split(",") if n])
    fp0 = load_flight_policy(a.control)
    K, att0 = fp0.K, np.asarray(fp0.attitude, float)
    nt, nu = 1 + 8 * K, 8 * K
    nG, nD, nT = nu * 12, nu, space.n_tend
    iT = slice(nG + nD, nG + nD + nT)                                   # z = [G, depths, tendons, crank speed log-factor g]
    P = nG + nD + nT + 1
    G0 = np.load(a.init_gain)["K"]
    N = round(2 * math.pi / fp0.control.omega / (a.dt_ms * 1e-3))       # steps per wingbeat, the same for every bird
    lr = np.r_[np.full(nG, a.lr_gain or 0.02 * float(np.sqrt(np.mean(G0 ** 2)))), np.full(nD, a.lr_depth), np.full(nT, a.lr_tendon), a.lr_speed]
    lr[-2] *= 0.1                                                       # motor rest length: a lift cliff (codesign_flight)
    sched = lambda ss: [tuple(int(x) for x in s.split(":")) for s in ss]
    frozen = np.r_[np.ones(nG + nD), np.zeros(nT), 1.0]
    STAGES = {"base": (frozen, sched(a.schedule)), "policy": (frozen, sched(a.branch_schedule)),
              "codesign": (np.ones(P), sched(a.branch_schedule))}
    ARMS = ("policy", "codesign")
    ref = {}                                                            # the first bird's cradle / flight: everyone's trace

    def write_design(d, gg, tp, a0, depths, att):
        d.mkdir(parents=True, exist_ok=True)
        (d / "shoulder.tg").write_text(space.tg_text(gg, tp))
        write_flight_control(d / "control.tg", a0=a0, depth_a=depths[:4 * K].reshape(4, K), depth_b=depths[4 * K:].reshape(4, K),
                             attitude=att, phase_lock=fp0.phase_lock, bird=fp0.control.bird, cradle_hz=fp0.cradle_hz,
                             header="opt/codesign_harmonic.py")

    def same_trace(S, ar, S0, ar0):
        """None if (S, ar) can run on (S0, ar0)'s compiled trace (codesign_flight's check; dt-like fields are traced)."""
        dyn = lambda s: dataclasses.replace(s, dt=0.0, w_flap=0.0, speed=0.0, phi0=0.0, aero=None)
        if dyn(S) != dyn(S0):
            return "static"
        la, lb = (jax.tree_util.tree_leaves(s.aero._replace(dt=0.0)) for s in (S, S0))
        if len(la) != len(lb) or any(np.shape(x) != np.shape(y) or not (x == y if isinstance(x, str) else np.allclose(x, y))
                                     for x, y in zip(la, lb)):
            return "aero config"
        if [np.shape(x) for x in jax.tree_util.tree_leaves(ar)] != [np.shape(x) for x in jax.tree_util.tree_leaves(ar0)]:
            return "array shapes"
        return None

    # ------------------------------------------------------------------ the launch cradle on the device: trim + hover stats
    def cradle(tg, X):
        """Cradle runs of design ``tg`` at X (B, nt + 2) = [g, depths, tilt x, tilt y] (g relative to --control):
        (wrench (B, 6), stats (B, 4) = [P_net, P_mot, peak crank torque, w_std]), weight [N]."""
        bird = L.load_bird(tg, control=a.control, dt_ms=a.dt_ms)
        cr = MCR.Cradle(bird, K, k_phi=fp0.phase_lock, cradle_hz=fp0.cradle_hz, ls_iterations=8, disable_contact=True)
        if "cr" not in ref:
            n_max = cr.n_steps(G_LO)
            ref["cr"] = cr
            ref["ev"] = jax.jit(jax.vmap(lambda ar, th, q: (lambda o: (o[0], o[5]))(cr.run(ar, th, q, 16, 8, n_max)),
                                         in_axes=(None, 0, 0)))
        why = same_trace(cr.fl.static, cr.fl.arrays, ref["cr"].fl.static, ref["cr"].fl.arrays)
        if why:
            raise ValueError(f"another model shape ({why})")
        W, ST = ref["ev"](cr.fl.arrays, jnp.asarray(X[:, :nt], F.fdtype()),
                          jnp.asarray([attitude(att0, x[nt:]) for x in X], F.fdtype()))
        return np.asarray(W, float), np.asarray(ST, float), float(bird.model.body_mass.sum() * 9.81)

    STEP = np.r_[0.01, np.full(nt + 1, 0.02)]
    E = np.concatenate([np.zeros((1, nt + 2))] + [sg * s * np.eye(nt + 2)[j:j + 1] for j, s in enumerate(STEP) for sg in (1, -1)])

    def hover_stats(tg, x):
        W, ST, wN = cradle(tg, x + 0 * E)                              # the trim's batch width: no recompile
        return dict(force_W=float(np.abs(W[0, :3]).max() / wN), moment_mNm=float(np.abs(W[0, 3:]).max() * 1e3), weight_N=wN,
                    P_mot_W=float(ST[0, 1]), W_per_N=float(ST[0, 1] / wN), peak_mNm=float(ST[0, 2] * 1e3), w_std=float(ST[0, 3]),
                    hz=float(fp0.control.omega * math.exp(x[0]) / (2 * math.pi)))

    def trim(d, gg, tp, x):
        """hover.mjx_cradle.trim's Gauss-Newton from x; returns the trim.json record (cached in d)."""
        if (d / "trim.json").exists():
            return json.loads((d / "trim.json").read_text())
        d.mkdir(parents=True, exist_ok=True)
        tg = d / "shoulder.tg"
        tg.write_text(space.tg_text(gg, tp))
        rec, t = dict(ok=False, gg=np.asarray(gg).tolist()), time.time()
        try:
            for it in range(a.trim_iters + 1):
                W, ST, wN = cradle(tg, x + E)
                w = W[0]
                if not np.isfinite(W).all():
                    raise FloatingPointError("unstable in the cradle")
                log(f"  {d.name} trim it{it}: F {np.round(w[:3] * 1e3, 2)} mN  M {np.round(w[3:] * 1e3, 3)} mNm  g {x[0]:+.4f}  "
                    f"P_mot {ST[0, 1]:.2f} W  peak {ST[0, 2] * 1e3:.0f} mNm")
                if it == a.trim_iters:
                    break
                J = np.stack([(W[1 + 2 * j] - W[2 + 2 * j]) * SCALE / (2 * STEP[j]) for j in range(nt + 2)], 1)
                x = x - np.linalg.pinv(J) @ (w * SCALE)
                x[0] = max(x[0], G_LO)
            rec.update(x=x.tolist(), force_W=float(np.abs(w[:3]).max() / wN), moment_mNm=float(np.abs(w[3:]).max() * 1e3))
            rec["ok"] = bool(rec["force_W"] <= a.tol and rec["moment_mNm"] <= a.tol_moment)
            rec["why"] = None if rec["ok"] else "trim did not converge"
        except Exception as e:                                          # noqa: BLE001 - a geometry that does not build / fly
            rec["why"] = f"{type(e).__name__}: {e}"
        rec["sec"] = time.time() - t
        (d / "trim.json").write_text(json.dumps(rec))
        return rec

    # ------------------------------------------------------------------ the released flight: cost, gradient
    def release(d):
        """The design in d at N steps per wingbeat, at rest before its launch cradle -> (device arrays, [dt, log crank speed
        over the first bird's, release attitude]). The cradle itself runs on the device, inside the cost (CoTrainer.launch)."""
        fp = load_flight_policy(d / "control.tg")
        bird = L.load_bird(d / "shoulder.tg", control=d / "control.tg", dt_ms=2 * math.pi / fp.control.omega / N * 1e3)
        cr = MCR.Cradle(bird, K, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz, ls_iterations=8, disable_contact=True)
        S = cr.fl.static
        assert S.n_step == N, (S.n_step, N)
        if "fl" not in ref:
            nm = lambda s: mujoco.mj_name2id(bird.model, mujoco.mjtObj.mjOBJ_TENDON, s)
            ids = np.array([[nm(f"L_{s}"), nm(f"R_{s}")] for s in space.pairs])
            assert (ids >= 0).all(), "tendon override names not in the compiled model"
            # ponytail: every bird is held with the first bird's cradle gains (its mass); per-bird gains if masses spread
            ref.update(fl=cr.fl, rel=cr, Lid=jnp.asarray(ids[:, 0]), Rid=jnp.asarray(ids[:, 1]), mot=jnp.asarray(np.asarray(motor_tendon_ids(bird.model))))
        why = same_trace(S, cr.fl.arrays, ref["fl"].static, ref["fl"].arrays)
        assert why is None, f"{d}: another model shape ({why})"
        return cr.fl.arrays, jnp.asarray([S.dt, math.log(bird.omega / ref["rel"].bird.omega), *fp.attitude], F.fdtype())

    def perturb(mx, dp):                                                # codesign_flight's: scatter-set factor vectors
        n, (Lid, Rid, mot) = len(space.pairs), (ref[k] for k in ("Lid", "Rid", "mot"))
        one = jnp.ones_like(mx.tendon_stiffness)
        fs = one.at[Lid].set(jnp.exp(dp[:n])).at[Rid].set(jnp.exp(dp[:n])).at[mot].set(jnp.exp(dp[2 * n]))
        fq = one.at[Lid].set(jnp.exp(dp[n:2 * n])).at[Rid].set(jnp.exp(dp[n:2 * n])).at[mot].set(jnp.exp(dp[2 * n + 1]))
        return mx.replace(tendon_stiffness=mx.tendon_stiffness * fs, tendon_lengthspring=mx.tendon_lengthspring * fq[:, None])

    class CoTrainer(Trainer):
        """Trainer on z = [G, harmonic depths, tendon log-factors]; the flight (ar, dyn) and the tendons baked into it
        and crank speed baked into it (p0) are arguments of the compiled functions, so every individual and every re-release shares them."""
        jits: dict = {}

        def launch(self, z, ar, dyn, p0, frozen=False):
            """z's launch cradle and release on the device (hover.launch.release, differentiable) -> (flight Static, Arrays,
            mean cradle wrench). The release state is a function of the tendons, harmonics and crank speed, so their
            gradient is that of a bird built and settled with them. ``frozen``: cut that path (the release state held
            fixed while the parameters change in flight: a kick at release) - only for --check."""
            cr = ref["rel"]
            S0 = cr.fl.static
            dp = z[nG + nD:] - p0
            e = jnp.exp(dp[-1])                                         # crank speed up by e: every step shorter by e
            dt = dyn[0] / e
            S = dataclasses.replace(S0, dt=dt, aero=S0.aero._replace(dt=dt * S0.substep))
            mx = perturb(ar.mx, dp)
            ar = ar._replace(mx=mx.replace(opt=mx.opt.replace(timestep=mx.opt.timestep / e)))
            g = dyn[1] + dp[-1]
            me = SimpleNamespace(fl=SimpleNamespace(static=S), bird=cr.bird, gains=cr.gains)
            w, c, com_ref, q_ref, phi, _ = MCR.Cradle.run(me, ar, jnp.concatenate([g[None], z[nG:nG + nD]]), dyn[2:6],
                                                          a.cradle_beats, a.cradle_beats // 2, N)
            rel = (c, com_ref, q_ref, phi)
            c, com_ref, q_ref, phi = jax.lax.stop_gradient(rel) if frozen else rel
            S = dataclasses.replace(S, w_flap=cr.bird.omega * jnp.exp(g), speed=cr.bird.a0 * jnp.exp(g), phi0=phi)
            ar = ar._replace(dx0=c.dx, aero_st0=c.st, qfrc0=c.qfrc, i0=c.i, e0=c.e, com_ref=com_ref, q_ref=q_ref,
                             x_orbit=jnp.zeros(12, z.dtype))
            return S, ar._replace(x_orbit=F.strobe(S, ar, c.dx)), w

        def flight_cost(self, z, pert, S, ar, H, tw=0.0):
            Ss, Us, As, Cs = F.fly(S, ar, H, jnp.zeros((H, 12), z.dtype), policy=F.linear_policy(z[:nG].reshape(nu, 12), self.u_max),
                               pert=pert, theta=jnp.concatenate([jnp.zeros(1, z.dtype), z[nG:nG + nD]]), crank_skip=SKIP)
            s, alive = Ss[1:], As[1:]
            c = jnp.einsum("ti,ij,tj->t", s, self.Q, s) + jnp.einsum("ti,ij,tj->t", Us, self.R, Us)
            tilt = jnp.degrees(jnp.linalg.norm(s[:, 3:5], axis=1))
            c = jnp.where(alive, c, LOST)
            pw, pk = jnp.where(alive[:, None], Cs, jnp.asarray([P_REF, T_REF], Cs.dtype)).mean(0)   # a lost beat: non-finite
            return (c.mean() + tw / H * c[-1] + a.w_power * pw / P_REF + a.w_torque * pk / T_REF,
                    (alive.all(), jnp.where(alive, tilt, 90.0).max(), c.mean(), pw, pk))

        def batch_cost(self, z, perts, ar, dyn, p0, H, tw=0.0, frozen=False):
            S, arf, w = self.launch(z, ar, dyn, p0, frozen)
            c, aux = jax.vmap(lambda p: self.flight_cost(z, p, S, arf, H, tw))(perts)
            return c, (*aux, w)

        def cost_fn(self, H, tw=0.0):
            if ("c", H, tw) not in self.jits:
                self.jits["c", H, tw] = jax.jit(lambda z, perts, ar, dyn, p0: self.batch_cost(z, perts, ar, dyn, p0, H, tw))
            return lambda z, perts: self.jits["c", H, tw](jnp.asarray(z, F.fdtype()), perts, self.ar, self.dyn, jnp.asarray(self.p0, F.fdtype()))

        def jv(self, H, frozen=False):
            """Compiled (z, tangents V (n, P), perts, ar, dyn, p0) -> (cost (B,), directional derivatives (n, B), aux)."""
            if ("g", H, frozen) not in self.jits:
                def jv(z, V, perts, ar, dyn, p0):
                    f = lambda z_: self.batch_cost(z_, perts, ar, dyn, p0, H, a.terminal_weight, frozen)
                    return jax.vmap(lambda v: jax.jvp(f, (z,), (v,), has_aux=True), out_axes=(None, 0, None))(V)
                self.jits["g", H, frozen] = jax.jit(jv)
            return self.jits["g", H, frozen]

        def grads(self, z, perts, H):
            tc, eye, tans = self.tchunk or P, np.eye(P), []
            for s0 in range(0, P, tc):
                V = eye[s0:s0 + tc]
                V = np.concatenate([V, np.zeros((tc - len(V), P))])
                val, tan, aux = self.jv(H)(z, jnp.asarray(V, z.dtype), perts, self.ar, self.dyn, jnp.asarray(self.p0, z.dtype))
                tans.append(np.asarray(tan)[:min(tc, P - s0)])
            return np.asarray(val), np.concatenate(tans).T, [np.asarray(x) for x in aux[:2]]

        def validate(self, z, tag, perts=None):
            c, (ok, tmax, trk, pw, pk, w) = self.cost_fn(self.val_beats)(z, self.val_perts if perts is None else perts)
            c, ok, tmax, w = np.asarray(c), np.asarray(ok), np.asarray(tmax), np.asarray(w, float)
            return {"tag": tag, "cost_mean": float(c.mean()), "cost_median": float(np.median(c)), "survived": int(ok.sum()),
                    "n": len(ok), "tilt_max_median": float(np.median(tmax)), "track": float(np.mean(trk)),
                    "P_mot_W": float(np.mean(pw)), "peak_mNm": float(np.mean(pk) * 1e3),
                    "cradle_mN": float(np.abs(w[:3]).max() * 1e3), "cradle_mNm": float(np.abs(w[3:]).max() * 1e3)}

    def fd_check(tr, z, H, settle):
        """Batch-mean directional derivatives of the training loss along random directions of each block: AD through the
        cradle, AD with the release state frozen, central differences of the same function, and central differences
        with the change baked into the .tg files and the bird rebuilt (the truth for a design change)."""
        perts = jnp.asarray(tr.rng.standard_normal((a.batch, 12)) * tr.pert_std, F.fdtype())
        cf = lambda z_: float(np.mean(np.asarray(tr.cost_fn(H, a.terminal_weight)(z_, perts)[0], float)))
        ar, dyn, p0 = tr.ar, tr.dyn, jnp.asarray(tr.p0, F.fdtype())

        def baked(z_):
            settle(z_)
            return cf(z_)
        for name, sl, eps, n in (("depths", slice(nG, nG + nD), 0.01, 2), ("tendons", slice(iT.start, iT.stop - 1), 0.02, 3),
                                 ("speed", slice(P - 1, P), 0.005, 1)):
            D = np.zeros((n, P))
            D[:, sl] = tr.rng.standard_normal((n, sl.stop - sl.start))
            D /= np.linalg.norm(D, axis=1, keepdims=True)
            ad, fz = (np.asarray(tr.jv(H, fr)(jnp.asarray(z, F.fdtype()), jnp.asarray(D, F.fdtype()), perts, ar, dyn, p0)[1]).mean(1)
                      for fr in (False, True))
            log(f"  check {name} (H={H}) batch-mean dJ per direction: AD {np.round(ad, 3).tolist()} | AD frozen release {np.round(fz, 3).tolist()}")
            for e in (eps, eps / 4):
                fd = [(cf(z + e * dv) - cf(z - e * dv)) / (2 * e) for dv in D]
                fb = [(baked(z + e * dv) - baked(z - e * dv)) / (2 * e) for dv in D]
                settle(z)
                log(f"    eps {e:.3g}: FD {np.round(fd, 3).tolist()} | FD rebuilt {np.round(fb, 3).tolist()}")

    def train(d, arm, gg, z0, x):
        """One stage (base / policy / codesign) of one individual from z0; returns its final.json record (cached)."""
        da = d / arm
        if (da / "final.json").exists():
            return json.loads((da / "final.json").read_text())
        tilt = x[nt:]
        att = attitude(att0, tilt)
        bake = lambda dd, z: write_design(dd, gg, z[iT], fp0.control.a0 * math.exp(z[-1]), z[nG:nG + nD], att)
        z, (mask, schedule), t0 = z0.copy(), STAGES[arm], time.time()
        if "fl" not in ref:                                             # the first bird's flight: the shared trace
            bake(da, z)
            release(da)
        tr = CoTrainer(ref["fl"], batch=a.batch, lr=lr * mask, tchunk=a.tchunk, val_n=a.val_n, val_beats=a.val_beats, seed=a.seed)
        tr.P = P
        test_perts = jnp.asarray(np.random.default_rng(54321).standard_normal((a.test_n, 12)) * tr.pert_std, F.fdtype())
        better = lambda v, b: (-v["survived"], v["cost_mean"]) < (-b["survived"], b["cost_mean"])

        def settle(z):
            """Bake z and rebuild the bird from its .tg files: the cradle then starts from z's own rest state."""
            bake(da, z)
            tr.ar, tr.dyn = release(da)
            tr.p0 = z[nG + nD:].copy()

        def rerelease(z, tag):
            settle(z)
            v = tr.validate(z, tag)
            v.update(it=tr.it, tendon_max=float(np.abs(z[iT]).max()), g=float(z[-1]), sec=time.time() - t0)
            log(f"  {d.name}/{arm} VAL {json.dumps(v)}")
            with open(da / "log.jsonl", "a") as fh:
                fh.write(json.dumps(v) + "\n")
            return v

        v0 = rerelease(z, "init")
        best = (v0, z.copy(), tr.ar, tr.dyn, None, None)
        test0 = tr.validate(z, "test_init", test_perts)

        def checkpoint(z, best):
            v = rerelease(z, "learned")
            if better(v, best[0]):
                return z, (v, z.copy(), tr.ar, tr.dyn, tr.m.copy(), tr.v.copy())
            tr.lr = tr.lr * 0.5                                         # rejected: back to the best, half the step
            log(f"  {d.name}/{arm} checkpoint rejected: back to it{best[0]['it']}, step x0.5")
            return back(best), best

        def back(best):
            """The best checkpoint's design, flight and Adam moments (a bad stretch's momentum would steer on)."""
            _, z, tr.ar, tr.dyn, m, v = best
            tr.m, tr.v = (None, None) if m is None else (m.copy(), v.copy())
            tr.p0 = z[nG + nD:].copy()
            return z.copy()

        norms = []
        if a.check:
            fd_check(tr, z, schedule[0][0], settle)
            sys.exit(0)
        for H, n_it in schedule:
            for _ in range(n_it):
                zp = z
                z, rec = tr.step(z, H)
                rec["tendon_m"] = np.round(tr.m[iT], 3).tolist()
                if norms and rec["grad_norm"] > 10 * np.median(norms):
                    # A gradient far above the stage's own scale: the design sits on a cliff of the flight (one such
                    # sample owns Adam's momentum for dozens of steps). Not applied; back to the best checkpoint.
                    log(f"  {d.name}/{arm} it{rec['it']}: gradient norm {rec['grad_norm']:.0f} vs median {np.median(norms):.0f}: "
                        f"step dropped, back to it{best[0]['it']}")
                    z = back(best)
                    with open(da / "log.jsonl", "a") as fh:
                        fh.write(json.dumps(dict(rec, dropped=True)) + "\n")
                    continue
                norms.append(rec["grad_norm"])
                # Tendons step along their block's averaged gradient, not Adam's per-coordinate one: in a run this short
                # Adam moves every coordinate a full step, gradient or noise, and 26 noise steps walk the bird off its trim.
                m = tr.m[iT]
                z[iT] = zp[iT] - tr.lr[iT] * m / (np.abs(m).max() + 1e-30)
                z[iT] = np.clip(z[iT], -TEND_BOX, TEND_BOX)
                z[-1] = max(z[-1], G_LO)
                with open(da / "log.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log(f"  {d.name}/{arm} it{rec['it']} H{H} cost {rec['cost']:.3f} survived {rec['survived']}/{a.batch} {rec['sec']:.0f} s")
                if tr.it % a.rerelease == 0:
                    z, best = checkpoint(z, best)
                else:
                    try:
                        settle(z)
                    except Exception as e:                              # noqa: BLE001 - a step onto a bird that does not release
                        log(f"  {d.name}/{arm} it{tr.it}: {type(e).__name__}: {e}; back to it{best[0]['it']}")
                        z = back(best)
        if tr.it % a.rerelease:
            z, best = checkpoint(z, best)
        v, z = best[0], back(best)
        bake(da, z)
        np.savez(da / "gain.npz", K=z[:nG].reshape(nu, 12), z=z, x=np.r_[z[-1], z[nG:nG + nD], tilt], gg=gg)
        rec = dict(arm=arm, val_init=v0, val=v, test_init=test0, test=tr.validate(z, "test", test_perts), hover=hover_stats(da / "shoulder.tg", np.r_[z[-1], z[nG:nG + nD], tilt]),
                   tendons=z[iT].tolist(), g=float(z[-1]), steps=tr.it, sec=time.time() - t0)
        (da / "final.json").write_text(json.dumps(rec))
        return rec

    # ------------------------------------------------------------------ generations
    parents = [dict(gg=np.zeros(len(space.geom)), z=np.r_[G0.reshape(-1), fp0.theta[1:], np.zeros(nT), fp0.theta[0]], x=np.r_[fp0.theta, 0.0, 0.0])]
    for gen in range(a.gens):
        rng, kids, tries = np.random.default_rng([a.seed, gen]), [], 0
        while len(kids) < a.pop and tries < 5 * a.pop:
            p = parents[len(kids) % len(parents)]
            gg = p["gg"] if not kids else np.clip(p["gg"] + rng.normal(0, a.sigma, len(space.geom)), space.lo, space.hi)
            d = a.out / f"g{gen}_t{tries}"
            tries += 1
            # the trim starts from the parent's crank speed, learned harmonics and tilt
            t = trim(d, gg, p["z"][iT], np.r_[p["z"][-1], p["z"][nG:nG + nD], p["x"][nt:]])
            if not t["ok"]:
                log(f"gen {gen}: {d.name} skipped ({t['why']})")
                continue
            x = np.array(t["x"])
            kids.append(dict(d=d, gg=np.asarray(gg, float), x=x, z=np.r_[p["z"][:nG], x[1:nt], p["z"][iT], x[0]]))
        rows = []
        for k in kids:
            rb = train(k["d"], "base", k["gg"], k["z"], k["x"])
            zb = np.load(k["d"] / "base" / "gain.npz")["z"]
            r = {arm: train(k["d"], arm, k["gg"], zb, k["x"]) for arm in ARMS}
            zc = np.load(k["d"] / "codesign" / "gain.npz")["z"]
            k.update(z=zc, x=np.r_[zc[-1], zc[nG:nG + nD], k["x"][nt:]], fit=(-r["codesign"]["val"]["survived"], r["codesign"]["val"]["cost_mean"]))
            row = dict(gen=gen, id=k["d"].name, genes=dict(zip(space.geom, np.round(k["gg"], 4).tolist())),
                       **{f"{arm}_{key}": r[arm][sec][key] for arm in ARMS for sec, key in
                          (("val", "cost_mean"), ("val", "survived"), ("val", "tilt_max_median"), ("hover", "W_per_N"),
                           ("hover", "peak_mNm"), ("hover", "P_mot_W"), ("hover", "hz"))},
                       **{f"{arm}_test": r[arm]["test"]["cost_mean"] for arm in ARMS},
                       **{f"{arm}_test_{key}": r[arm]["test"][key] for arm in ARMS for key in ("track", "P_mot_W", "peak_mNm")},
                       **{f"{arm}_test_survived": r[arm]["test"]["survived"] for arm in ARMS},
                       init_cost_mean=rb["val_init"]["cost_mean"], init_survived=rb["val_init"]["survived"],
                       init_test=rb["test_init"]["cost_mean"], base_cost_mean=rb["val"]["cost_mean"], base_test=rb["test"]["cost_mean"])
            rows.append(row)
            with open(a.out / "summary.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            log(f"gen {gen} {row['id']}: test cost init {row['init_test']:.3f} -> base {row['base_test']:.3f} -> policy {row['policy_test']:.3f} "
                f"({row['policy_test_survived']}/{a.test_n}) | codesign {row['codesign_test']:.3f} ({row['codesign_test_survived']}/{a.test_n}) "
                f"[validation {row['policy_cost_mean']:.3f} | {row['codesign_cost_mean']:.3f}] || in flight: tracking "
                f"{row['policy_test_track']:.3f} | {row['codesign_test_track']:.3f}, P {row['policy_test_P_mot_W']:.2f} | "
                f"{row['codesign_test_P_mot_W']:.2f} W, smooth peak {row['policy_test_peak_mNm']:.0f} | {row['codesign_test_peak_mNm']:.0f} mNm || "
                f"hover W/N {row['policy_W_per_N']:.1f} | {row['codesign_W_per_N']:.1f}, peak mNm {row['policy_peak_mNm']:.0f} | {row['codesign_peak_mNm']:.0f}")
        parents = sorted(kids, key=lambda k: k["fit"])[:a.mu]
        log(f"gen {gen} done: parents {[k['d'].name for k in parents]}")


if __name__ == "__main__":
    main()
