#!/usr/bin/env python3
"""Joint morphology + flight co-design of the free bird: a Pareto front of hover efficiency vs top speed.

OUTER, geometry (compiled host-side, not differentiable): (mu + lambda) NSGA-II selection (non-dominated rank, then
crowding) with Gaussian mutation over .tg scalars, as opt/evolve_codesign.py's geometry genes (log-factor around the
base value, additive for a zero base). Default genes: placement, strut arrangement, motor attach point, crank phase
lag and crank throws (GEOM).
TENDONS (MJX model arrays, differentiable): one shared vector of 12 L/R-pair stiffness + 12 pretension log-factors +
the motor tendon's stiffness and rest length, written into every candidate's .tg. After each generation it takes one
MGDA step (the common descent direction of both objectives) along the implicit gradient at the generation's best
candidates' trims: dP*/dp = dP/dp + lam^T dw/dp with J_x^T lam = -grad_x P, dP/dp and dw/dp by jax.jacfwd through the
cradle run (a directional finite difference is logged next to it every generation).
INNER, per candidate (all candidates batched on the device): min-power trims of the launch cradle (hover.mjx_cradle),
x = [crank speed g, 24 harmonic depths, tilt x, tilt y, yaw]: a Gauss-Newton step onto w(x) = 0 plus a null-space
step down the crank motoring power, both from one central-difference batch; at hover, then up a forward speed ladder
on the moving cradle (each stage warm-started from the last).

Objectives (both minimised): hover motoring power per weight [W/N] and -V_max, the fastest contiguous ladder speed
whose trim converges (cradle force <= --tol weights, moment <= --tol-moment mNm) with peak crank torque <=
--torque-cap x the base design's hover peak.

    .venv/bin/python opt/codesign_flight.py --out opt/runs_cf/R          # on the GPU box (gpu-box skill)
    .venv/bin/python opt/codesign_flight.py --out opt/runs_cf/R --resume # continue after an eviction or a stop
    .venv/bin/python opt/hover_gpu.py derive --tg D/shoulder.tg --control D/control_trimmed.tg --out D/derive
                                                                         # a front design's closed loop (finalists)

Outputs in --out: archive.jsonl (every candidate: genes, tendons, trims, objectives), state.json (resume), front.json
(the current non-dominated parents), cands/<id>/ (shoulder.tg, control_trimmed.tg = its hover trim).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt")]

from design_paths import FREE_HOVER_TG  # noqa: E402

GEOM = ("placement.mount_height", "placement.lateral_offset", "arrange.gap", "arrange.angle", "arrange.mobile_dx",
        "arrange.inplane_offset", "motors.attach_along_edge", "motors.attach_radius", "motors.crank_phase_lag",
        "motors.disk.crank_throw", "motors.crank_throw_t4")
# Gene bounds; default +-0.35 (log-factor) or +-3 (additive: x 0.1 rad / 5 deg / 5 mm). The crank pins stay past the
# 18 mm disk rim (a pin inside it drops the rigid arm: another model shape) and attach_radius is a 0..1 fraction.
BOUNDS = {"motors.attach_radius": (-0.7, 0.0), "motors.disk.crank_throw": (-0.15, 0.35),
          "motors.crank_throw_t4": (-0.25, 0.35), "placement.payload_drop": (-1.0, 0.2)}
# attach_radius < 1 adds a rigid bridging rod (4 more geoms: another model shape), so every candidate, the base too,
# searches from 0.999 (a ~0.03 mm rod) and keeps the rod.
BASE = {"motors.attach_radius": 0.999}
# Gene step scale. Lift peaks sharply in mount_height (CPU cradle at the base trim: +-6% = +-15 mm costs 0.55 / 0.93 of
# the weight in Fz, and +-4 mNm pitch; every other gene at +-6% leaves a trimmable residual), so it moves 10x finer.
GENE_SCALE = {"placement.mount_height": 0.1}
# Additive genes with a non-zero base, in the .tg literal's unit per gene unit: the battery height has to be able to
# cross the shoulder line (payload_drop 60 mm -> negative), which a log-factor cannot do.
ADDITIVE = {"placement.payload_drop": 100.0}
OBJ_LABEL = {"wpn": "W/N", "peak": "peak mNm", "envelope_peak": "envelope peak mNm"}
OBJ_KEY = {"wpn": "hover_W_per_N", "peak": "hover_peak_mNm", "envelope_peak": "envelope_peak_mNm"}
G_BOX = (-0.5, 0.2)      # crank speed log-factor. Fast forward trims slow the crank (at -0.2 every 1.2 m/s trim hit the
                         # bound): the scan length follows each call's slowest crank, in 100-step buckets (few compiles)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def nd_rank(F):
    """Non-dominated sorting rank (0 = the front) of objective rows F (n, k), all minimised."""
    rank, left, r = np.full(len(F), -1), set(range(len(F))), 0
    while left:
        front = [i for i in left if not any(dominates(F[j], F[i]) for j in left if j != i)]
        rank[front] = r
        left -= set(front)
        r += 1
    return rank


def crowding(F):
    d = np.zeros(len(F))
    for k in range(F.shape[1]):
        o = np.argsort(F[:, k])
        d[o[0]] = d[o[-1]] = np.inf
        with np.errstate(invalid="ignore"):                   # inf - inf: an all-infeasible column
            span = F[o[-1], k] - F[o[0], k]
        if np.isfinite(span) and span > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def select(F, mu):
    """Indices of the mu survivors: by rank, the last front cut by crowding distance."""
    rank, keep = nd_rank(F), []
    for r in range(rank.max() + 1):
        idx = np.flatnonzero(rank == r)
        if len(keep) + len(idx) > mu:
            idx = idx[np.argsort(-crowding(F[idx]))][:mu - len(keep)]
        keep += idx.tolist()
        if len(keep) >= mu:
            break
    return keep


def mgda(g1, g2):
    """Min-norm element of the convex hull of two gradients: a direction that descends both (0 = Pareto-stationary)."""
    d = g1 - g2
    a = 0.5 if d @ d == 0 else float(np.clip((g2 - g1) @ g2 / (d @ d), 0.0, 1.0))
    return a * g1 + (1 - a) * g2


class Space:
    """The .tg genes: geometry (searched) and tendons (shared, gradient). Writes a candidate's .tg text."""

    def __init__(self, tg: Path, geom):
        import tg_scalars
        self.ts = tg_scalars
        self.src, self.params = tg.read_text(), tg_scalars.parse_tg(tg)
        self.by = {p.name: p for p in self.params}
        self.geom = list(geom)
        for n in self.geom:
            assert n in self.by and self.by[n].tunable, f"{n}: not a scalar of {tg}"
        self.lo = np.array([BOUNDS.get(n, (-3.0, 3.0) if abs(self.by[n].number) < 1e-12 else (-0.35, 0.35))[0] for n in self.geom])
        self.hi = np.array([BOUNDS.get(n, (-3.0, 3.0) if abs(self.by[n].number) < 1e-12 else (-0.35, 0.35))[1] for n in self.geom])
        self.pairs = [n.split(".")[2][2:] for n in self.by if n.startswith("tendons.overrides.L_") and n.endswith(".stiffness")
                      and f"tendons.overrides.R_{n.split('.')[2][2:]}.stiffness" in self.by]
        self.n_tend = 2 * len(self.pairs) + 2

    def values(self, gg, tp) -> dict:
        from evolve_codesign import geom_value
        out = {n: self.by[n].number + float(v) * ADDITIVE[n] if n in ADDITIVE else
               geom_value(min(BASE.get(n, self.by[n].number), self.by[n].number), float(v) * GENE_SCALE.get(n, 1.0), self.by[n].unit)
               for n, v in zip(self.geom, gg)}
        n = len(self.pairs)
        for i, s in enumerate(self.pairs):
            for side in "LR":
                k = f"tendons.overrides.{side}_{s}"
                out[k + ".stiffness"] = self.by[k + ".stiffness"].number * math.exp(tp[i])
                out[k + ".pretension"] = self.by[k + ".pretension"].number * math.exp(tp[n + i])
        out["motors.tendon_stiffness"] = self.by["motors.tendon_stiffness"].number * math.exp(tp[2 * n])
        out["motors.tendon_rest_length"] = self.by["motors.tendon_rest_length"].number * math.exp(tp[2 * n + 1])
        return out

    def tg_text(self, gg, tp) -> str:
        return self.ts.substitute(self.src, self.params, self.values(gg, tp))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tg", type=Path, default=FREE_HOVER_TG)
    ap.add_argument("--control", type=Path, default=FREE_HOVER_TG.parent / "control.tg", help="flight control: the trims' start")
    ap.add_argument("--geom", default=",".join(GEOM), help="comma-separated .tg scalars to search")
    ap.add_argument("--pop", type=int, default=16, help="candidates per generation (one batch)")
    ap.add_argument("--mu", type=int, default=8, help="parents kept")
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--sigma", type=float, default=0.06, help="mutation step (gene units)")
    ap.add_argument("--sigma-decay", type=float, default=0.97)
    ap.add_argument("--sigma-min", type=float, default=0.02)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], help="forward ladder [m/s]")
    ap.add_argument("--hover-iters", type=int, default=8, help="hover trim steps (then one final evaluation)")
    ap.add_argument("--stage-iters", type=int, default=4, help="trim steps per ladder speed")
    ap.add_argument("--n-cradle", type=int, default=16)
    ap.add_argument("--n-avg", type=int, default=8)
    ap.add_argument("--tol", type=float, default=0.05, help="trim force tolerance [weights]")
    ap.add_argument("--tol-moment", type=float, default=0.15, help="trim moment tolerance [mNm]. With --tol ~3x each "
                    "component's device noise floor (window-to-window spread at the base trim: ~0.016 W, ~0.03-0.1 mNm); "
                    "the trim works in residual / tolerance units, so moment noise cannot stall the force correction")
    ap.add_argument("--eta", type=float, default=0.5, help="null-space power step per iteration [FD steps]")
    ap.add_argument("--trust", type=float, default=6.0, help="max step per component [FD steps]")
    ap.add_argument("--tilt-max-deg", type=float, default=25.0)
    ap.add_argument("--yaw-max-deg", type=float, default=10.0)
    ap.add_argument("--torque-cap", type=float, default=1.5, help="x the base design's hover peak crank torque")
    ap.add_argument("--objective", choices=("wpn", "peak", "envelope_peak"), default="wpn",
                    help="first objective: hover motoring power per weight [W/N], hover peak crank torque [mNm], or the "
                    "worst peak crank torque over the flight envelope (hover and every feasible ladder speed) [mNm]")
    ap.add_argument("--g-max", type=float, default=G_BOX[1], help="upper bound of the crank speed log-factor (fast "
                    "cruise trims speed the crank up: ~0.45 at 5 m/s on the free-lowtorque line)")
    ap.add_argument("--w-std-max", type=float, default=0.0, help="periodicity gate on every trim (hover and ladder): the "
                    "cradle's per-wingbeat body-rate spread [rad/s] (0 = off; ~0.3 separates flyers from aperiodic birds)")
    ap.add_argument("--stroke-max-deg", type=float, default=0.0, help="flapping gate on every trim: the range of the left "
                    "wing's unwrapped stroke angle over the scored wingbeats [deg] (0 = off). A wing that goes round the "
                    "shoulder (a rotor: the model's tendons pass through each other) reads n_avg x 360")
    ap.add_argument("--tendon-lr", type=float, default=0.01, help="max log-factor change per generation (0: frozen tendons)")
    ap.add_argument("--trim-dirs", choices=("full", "reduced"), default="full", help="trim finite differences along every "
                    "component of x (full) or only crank speed, body pitch about the lateral axis and the start control's "
                    "harmonic pattern (reduced: 7 runs per candidate instead of 3 + 2 NX; needs --tendon-lr 0)")
    ap.add_argument("--iterations", type=int, default=8, help="solver iterations (opt/hover_cmd.py's: the vmapped solver "
                    "loop runs as long as its slowest lane, so the model's 100 lets one unstable run stall the batch)")
    ap.add_argument("--dt-ms", type=float, default=0.13)
    ap.add_argument("--scan-bucket", type=int, default=100, help="scan length rounding [steps]: every new length recompiles "
                    "(~30 s); coarser buckets trade padded steps for fewer compiles")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp
    import mujoco
    from evolve_codesign import stack_models
    from codesign.rig import motor_tendon_ids
    from hover import launch as L
    from hover import mjx_cradle as MCR
    from hover.command import forward_axis
    from hover.policy import load_flight_policy, write_flight_control
    from hover.trim import SCALE

    a.out.mkdir(parents=True, exist_ok=True)
    space = Space(a.tg, [n for n in a.geom.split(",") if n])
    fp = load_flight_policy(a.control)
    K, att0 = fp.K, np.asarray(fp.attitude, float)
    nt = 1 + 8 * K
    NX = nt + 3
    STEP = np.r_[0.01, np.full(nt - 1, 0.02), np.full(3, 0.02)]       # central differences (hover.trim's steps)
    E = np.zeros((2 * NX, NX))
    E[0::2], E[1::2] = np.diag(STEP), -np.diag(STEP)
    R = 1 + 2 * NX
    TOL = np.r_[np.full(3, a.tol), np.full(3, a.tol_moment)]          # residual units: w * SCALE / TOL
    M = a.pop
    ang_box = np.radians([a.tilt_max_deg, a.tilt_max_deg, a.yaw_max_deg])
    g_box = (G_BOX[0], a.g_max)
    e_f = forward_axis(att0)
    if a.trim_dirs == "reduced":                                # FD only along g, body pitch and the harmonic pattern: they
        assert a.tendon_lr == 0, "--trim-dirs reduced needs --tendon-lr 0 (the tendon step uses the full Jacobian)"
        DIRS = np.zeros((3, NX)); DIRS[0, 0] = 1.0                # zero forward / vertical force and pitch moment of a
        DIRS[1, nt:nt + 2] = np.cross([0.0, 0.0, 1.0], e_f)[:2]   # symmetric bird (lateral residuals stay ~0)
        DIRS[2, 1:nt] = fp.theta[1:] / max(np.abs(fp.theta[1:]).max(), 1e-9)
        STEP_D = np.array([0.01, 0.02, 0.02])
        E = np.zeros((6, NX)); E[0::2], E[1::2] = STEP_D[:, None] * DIRS, -STEP_D[:, None] * DIRS
        R = 1 + 2 * len(DIRS)
        assert abs(e_f[0]) > 0.99, "--trim-dirs reduced assumes the forward axis is world +-x"
        TOL = TOL * np.r_[1.0, 10.0, 1.0, 10.0, 1.0, 10.0]          # lateral force, roll, yaw: no direction trims them;
                                                                   # sub-mNm residues the closed loop absorbs
    rng = np.random.default_rng(a.seed)
    arch = (a.out / "archive.jsonl").open("a")

    # ------------------------------------------------------------------ morphologies -> one stacked device batch
    def build(cid, gg, tp):
        d = a.out / "cands" / f"{cid:05d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "shoulder.tg").write_text(space.tg_text(gg, tp))
        # open loop: the base closed_loop MLP belongs to the base morphology (and its npz is not copied here)
        (d / "control.tg").write_text("".join(ln for ln in Path(a.control).read_text().splitlines(True)
                                              if not ln.lstrip().startswith("closed_loop")))
        bird = L.load_bird(d / "shoulder.tg", control=a.control, dt_ms=a.dt_ms)
        return d, MCR.Cradle(bird, K, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz, solver_iterations=a.iterations, ls_iterations=8,
                                       disable_contact=True)

    def compatible(cr, cr0):
        """Same trace (Static, aero config, array shapes) as the reference: then cr0's compiled run serves cr."""
        S, S0 = cr.fl.static, cr0.fl.static
        if dataclasses.replace(S, aero=None) != dataclasses.replace(S0, aero=None):
            return "static"
        la, lb = jax.tree_util.tree_leaves(S.aero), jax.tree_util.tree_leaves(S0.aero)
        if len(la) != len(lb) or any(np.shape(x) != np.shape(y) or not (np.array_equal(x, y) if isinstance(x, str) or np.asarray(x).dtype.kind not in "fc"
                                                                        else np.allclose(x, y)) for x, y in zip(la, lb)):
            return "aero config"
        if [np.shape(x) for x in jax.tree_util.tree_leaves(cr.fl.arrays)] != [np.shape(x) for x in jax.tree_util.tree_leaves(cr0.fl.arrays)]:
            return "array shapes"
        return None

    def stack(ars):
        def tree(ts):
            leaves = [jax.tree_util.tree_leaves(t) for t in ts]
            return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(ts[0]), [jnp.stack(x) for x in zip(*leaves)])
        return ars[0]._replace(mx=stack_models([x.mx for x in ars]), **{f: tree([getattr(x, f) for x in ars])
                                                                        for f in ars[0]._fields if f != "mx"})

    def tendon_index(model):
        nm = lambda s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, s)
        ids = np.array([[nm(f"L_{s}"), nm(f"R_{s}")] for s in space.pairs])
        assert (ids >= 0).all(), "tendon override names not in the compiled model"
        return jnp.asarray(ids[:, 0]), jnp.asarray(ids[:, 1]), jnp.asarray(np.asarray(motor_tendon_ids(model)))

    def perturb_fn(Lid, Rid, mot):
        n = len(space.pairs)

        def perturb(mx, dp):                                    # factor vectors: scatter-set (scatter_mul has no jvp)
            one = jnp.ones_like(mx.tendon_stiffness)
            fs = one.at[Lid].set(jnp.exp(dp[:n])).at[Rid].set(jnp.exp(dp[:n])).at[mot].set(jnp.exp(dp[2 * n]))
            fq = one.at[Lid].set(jnp.exp(dp[n:2 * n])).at[Rid].set(jnp.exp(dp[n:2 * n])).at[mot].set(jnp.exp(dp[2 * n + 1]))
            return mx.replace(tendon_stiffness=mx.tendon_stiffness * fs, tendon_lengthspring=mx.tendon_lengthspring * fq[:, None])
        return perturb

    # ------------------------------------------------------------------ state
    st_path = a.out / "state.json"
    if a.resume and st_path.exists():
        S_ = json.loads(st_path.read_text())
        gen0, parents, tp, sigma, tau_cap, next_id = S_["gen"] + 1, S_["parents"], np.array(S_["tendons"]), S_["sigma"], S_["tau_cap"], S_["next_id"]
        for p_ in parents:
            p_["F"] = np.array(p_["F"], float)
        log(f"resume at gen {gen0}: {len(parents)} parents, sigma {sigma:.3f}, tau_cap {tau_cap:.4f}")
    else:
        gen0, parents, tp, sigma, tau_cap, next_id = 0, [], np.zeros(space.n_tend), a.sigma, None, 0
    x_base = np.r_[fp.theta, 0.0, 0.0, 0.0]
    ev = jac = None

    def attitudes(X):
        return np.array([MCR.attitude3(att0, r) for r in X.reshape(-1, 3)]).reshape(*X.shape[:-1], 4)

    def trim(ar, x0, vel, iters, alive, tag):
        """Min-power trims, one cell per morph (M), all in one batched call per iteration. Levenberg-Marquardt on
        w(x) = 0 from the central-difference Jacobian: a trial point whose residual exceeds max(accepted, tol) is
        rejected (back to the accepted point, 4x the damping; no extra runs). Near the manifold a null-space step
        walks down the crank motoring power. Returns the accepted point's x, w (scaled), crank stats (P_net, P_mot,
        peak), residual, Jz (M, 6, NX) and gz (M, NX) (per FD step), alive."""
        V = np.broadcast_to(np.asarray(vel, float)[:, None, :], (M, R, 3))
        dp0 = np.zeros((M, R, space.n_tend))
        x, acc, lam = x0.copy(), None, np.full(M, 1e-2)
        for it in range(iters + 1):
            X = np.concatenate([x[:, None], x[:, None] + E[None]], 1)
            W, ST = ev(X[..., 0], ar, jnp.asarray(dp0, jnp.float32), jnp.asarray(X[..., :nt], jnp.float32),
                       jnp.asarray(attitudes(X[..., nt:]), jnp.float32), jnp.asarray(V, jnp.float32))
            W, ST = np.asarray(W, float), np.asarray(ST, float)
            Jz = ((W[:, 1::2] - W[:, 2::2]) * SCALE / TOL).transpose(0, 2, 1) / 2
            gz = (ST[:, 1::2, 1] - ST[:, 2::2, 1]) / 2
            Jz[~np.isfinite(Jz)], gz[~np.isfinite(gz)] = 0.0, 0.0
            w = W[:, 0] * SCALE / TOL
            fin = np.isfinite(w).all(1)
            new = dict(x=x.copy(), w=w, stats=ST[:, 0], res=np.where(fin, np.abs(w).max(1), np.inf),
                       n2=np.where(fin, np.linalg.norm(np.where(np.isfinite(w), w, 0.0), axis=1), np.inf), Jz=Jz, gz=gz)
            if acc is None:
                acc = new
                alive = alive & np.isfinite(acc["res"])
            else:
                take = alive & (new["n2"] <= np.maximum(acc["n2"], 1.0))      # LM's own measure: the 2-norm
                for k_ in acc:
                    acc[k_][take] = new[k_][take]
                lam = np.where(take, np.maximum(lam / 3, 1e-4), lam * 4)
            ok = alive & (acc["res"] <= 1.0)
            bad = alive & ~ok
            log(f"  {tag} it{it}: res med {np.median(acc['res'][alive]) if alive.any() else np.nan:.4f}, {ok.sum()}/{alive.sum()} "
                f"converged, P_mot med {np.median(acc['stats'][alive, 1]) if alive.any() else np.nan:.3f} W"
                + (f" | unconverged: med |F| {np.round(np.median(np.abs(acc['w'][bad, :3]), 0) * a.tol, 3).tolist()} W_b, med |M| "
                   f"{np.round(np.median(np.abs(acc['w'][bad, 3:]), 0) * a.tol_moment, 3).tolist()} mNm, g {np.round(acc['x'][bad, 0], 3).tolist()}"
                   if bad.any() else ""))
            if it == iters or (a.trim_dirs == "reduced" and it >= 1 and alive.any() and ok.sum() == alive.sum()):
                break                                   # reduced: no null-space walk left once all converged
            x = acc["x"].copy()
            for m in np.flatnonzero(alive):
                J, r = acc["Jz"][m], acc["w"][m]
                JJ = J @ J.T
                dz = -J.T @ np.linalg.solve(JJ + lam[m] * max(np.trace(JJ) / 6, 1e-12) * np.eye(6), r)
                if acc["res"][m] < 3.0:                       # on (near) the trim manifold: walk down the power
                    g = acc["gz"][m]
                    d = -(g - np.linalg.pinv(J) @ (J @ g))
                    if np.abs(d).max() > 0:
                        dz += a.eta * d / np.abs(d).max()
                x[m] += (np.clip(dz, -a.trust, a.trust) * STEP_D) @ DIRS if a.trim_dirs == "reduced" else np.clip(dz, -a.trust, a.trust) * STEP
                x[m, 0] = np.clip(x[m, 0], *g_box)
                x[m, nt:] = np.clip(x[m, nt:], -ang_box, ang_box)
        return dict(**acc, alive=alive)

    # ------------------------------------------------------------------ generations
    for gen in range(gen0, a.gens):
        t_gen = time.time()
        if gen == 0 and not parents:
            kids = [dict(gg=np.zeros(len(space.geom)), x_h=x_base.copy())]
            kids += [dict(gg=np.clip(rng.normal(0, sigma, len(space.geom)), space.lo, space.hi), x_h=x_base.copy()) for _ in range(M - 1)]
        else:
            kids = []
            for _ in range(M):
                p_ = parents[rng.integers(len(parents))]
                kids.append(dict(gg=np.clip(np.array(p_["gg"]) + rng.normal(0, sigma, len(space.geom)), space.lo, space.hi),
                                 x_h=np.array(p_["x_h"], float), parent=p_["id"]))
        for k in kids:
            k["id"], next_id = next_id, next_id + 1
        t0 = time.time()
        if ev is None:                                          # the reference: base geometry; its trace serves all
            d0, cr0 = build(10 ** 6, np.zeros(len(space.geom)), tp)
            shutil.rmtree(d0, ignore_errors=True)
        ars = []
        for k in kids:
            try:
                k["dir"], cr = build(k["id"], k["gg"], tp)
                why = compatible(cr, cr0)
                k["weight_N"] = float(cr.bird.model.body_mass.sum() * 9.81)
            except Exception as e:                              # noqa: BLE001 - a geometry that does not compile
                cr, why = None, f"build: {type(e).__name__}: {e}"
            k["ok"] = why is None
            if not k["ok"]:
                log(f"  cand {k['id']}: skipped ({why})")
            ars.append(cr.fl.arrays if k["ok"] else cr0.fl.arrays)
        ar = stack(ars)
        Lid, Rid, mot = tendon_index(cr0.bird.model)
        perturb = perturb_fn(Lid, Rid, mot)
        log(f"gen {gen}: built {sum(k['ok'] for k in kids)}/{M} morphologies in {time.time() - t0:.0f} s; sigma {sigma:.3f}")
        if ev is None:                                          # cr0's trace serves every candidate; one compile per scan length
            fns = {}

            def compiled(n_max):
                if n_max not in fns:
                    def one(ar_, dp, th, q, v):
                        out = cr0.run(ar_._replace(mx=perturb(ar_.mx, dp)), th, q, a.n_cradle, a.n_avg, n_max, v)
                        return out[0], out[5]

                    def obj(ar_, dp, th, q, v):                 # (7,) = [w SCALE / TOL (6), P_mot]: the trim's units
                        w, s = one(ar_, dp, th, q, v)
                        return jnp.concatenate([w * jnp.asarray(SCALE / TOL, w.dtype), s[1:2]])

                    fns[n_max] = (jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0, 0, 0, 0)), in_axes=(0, 0, 0, 0, 0))),
                                  jax.jit(jax.vmap(jax.vmap(jax.jacfwd(obj, argnums=1), in_axes=(None, None, 0, 0, 0)),
                                                   in_axes=(0, None, 0, 0, 0))))
                return fns[n_max]

            scan_len = lambda g: int(math.ceil(cr0.n_steps(float(np.min(g))) / a.scan_bucket) * a.scan_bucket)   # slowest crank
            ev = lambda g, *args: compiled(scan_len(g))[0](*args)
            jac = lambda g, *args: compiled(scan_len(g))[1](*args)

        alive = np.array([k["ok"] for k in kids])
        h = trim(ar, np.array([k["x_h"] for k in kids]), np.zeros((M, 3)), a.hover_iters, alive, "hover")
        if tau_cap is None:
            if not (h["alive"][0] and h["res"][0] <= 1.0):
                log(f"WARNING: the base design did not converge at hover (residual {h['res'][0]:.4f}); its peak sets the cap anyway")
            tau_cap = a.torque_cap * float(h["stats"][0, 2])
            log(f"torque cap {tau_cap * 1e3:.1f} mNm = {a.torque_cap} x the base hover peak")
        periodic = lambda st: ((st[:, 3] <= a.w_std_max if a.w_std_max > 0 else np.ones(len(st), bool))
                               & (st[:, 4] <= math.radians(a.stroke_max_deg) if a.stroke_max_deg > 0 else np.ones(len(st), bool)))
        feas = h["alive"] & (h["res"] <= 1.0) & (h["stats"][:, 2] <= tau_cap) & periodic(h["stats"])
        cells = [dict(v=0.0, x=h["x"].copy(), stats=h["stats"].copy(), res=h["res"].copy(), Jz=h["Jz"], gz=h["gz"], feas=feas.copy())]
        vmax, top = np.zeros(M), np.zeros(M, int)
        live = feas.copy()
        for s, v in enumerate(a.speeds):
            if not live.any():
                break
            xp = cells[-1]["x"]
            x0 = xp + (xp - cells[-2]["x"]) * (v - cells[-1]["v"]) / (cells[-1]["v"] - cells[-2]["v"]) if s >= 1 else xp.copy()
            x0[:, 0] = np.clip(x0[:, 0], *g_box)
            x0[:, nt:] = np.clip(x0[:, nt:], -ang_box, ang_box)
            o = trim(ar, x0, v * np.tile(e_f, (M, 1)), a.stage_iters, live, f"v {v:.2f}")
            ok = live & o["alive"] & (o["res"] <= 1.0) & (o["stats"][:, 2] <= tau_cap) & periodic(o["stats"])
            cells.append(dict(v=v, x=o["x"], stats=o["stats"], res=o["res"], Jz=o["Jz"], gz=o["gz"], feas=ok))
            vmax[ok], top[ok] = v, len(cells) - 1
            live = ok
        W_N = np.array([k.get("weight_N", np.nan) for k in kids])
        upto = np.arange(len(cells))[None, :] <= top[:, None]          # hover .. the last feasible speed
        f0 = {"peak": h["stats"][:, 2] * 1e3, "wpn": h["stats"][:, 1] / W_N,
              "envelope_peak": np.where(upto, np.stack([c["stats"][:, 2] for c in cells], 1), -np.inf).max(1) * 1e3}[a.objective]
        F = np.stack([np.where(feas, f0, np.inf), np.where(feas, -vmax, np.inf)], 1)

        # ---------------------------------------------------------------- records
        for m, k in enumerate(kids):
            k["F"], k["x_h"] = F[m], h["x"][m]
            rec = dict(gen=gen, id=k["id"], parent=k.get("parent"), ok=k["ok"], weight_N=k.get("weight_N"),
                       genes=dict(zip(space.geom, np.round(k["gg"], 5).tolist())), tendons=np.round(tp, 5).tolist(),
                       values={n: v_ for n, v_ in space.values(k["gg"], tp).items() if n in space.geom},
                       hover_W_per_N=float(h["stats"][m, 1] / W_N[m]) if feas[m] else float("inf"),
                       hover_peak_mNm=float(h["stats"][m, 2] * 1e3), hover_w_std=float(h["stats"][m, 3]), hover_stroke_deg=float(np.degrees(h["stats"][m, 4])), objective=float(F[m, 0]),
                       v_max=float(vmax[m]),
                       ladder=[dict(v=c["v"], feasible=bool(c["feas"][m]), res=float(c["res"][m]), P_net=float(c["stats"][m, 0]),
                                    P_mot=float(c["stats"][m, 1]), peak_Nm=float(c["stats"][m, 2]), w_std=float(c["stats"][m, 3]), g=float(c["x"][m, 0]),
                                    tilt_deg=np.degrees(c["x"][m, nt:]).round(2).tolist()) for c in cells],
                       x_hover=np.round(h["x"][m], 6).tolist(), w_hover_over_tol=np.round(h["w"][m], 4).tolist())
            arch.write(json.dumps(rec) + "\n")
            if k["ok"] and feas[m]:
                x = h["x"][m]
                write_flight_control(k["dir"] / "control_trimmed.tg", a0=fp.control.a0 * math.exp(x[0]),
                                     depth_a=x[1:1 + 4 * K].reshape(4, K), depth_b=x[1 + 4 * K:nt].reshape(4, K),
                                     attitude=MCR.attitude3(att0, x[nt:]), phase_lock=fp.phase_lock, bird=fp.control.bird, cradle_hz=fp.cradle_hz,
                                     header=f"Min-power hover trim (opt/codesign_flight.py gen {gen}): residual {h['res'][m]:.4f}.")
        arch.flush()
        log(f"gen {gen}: {OBJ_LABEL[a.objective]} {np.round(F[:, 0], 3).tolist()} | V_max {vmax.tolist()}")

        # ---------------------------------------------------------------- tendons: one MGDA step along the implicit gradient
        rk = nd_rank(F)
        best = [m for m in np.flatnonzero(feas) if rk[m] == rk[feas].min()] if feas.any() else []
        if a.tendon_lr > 0 and best:
            cs = [(cells[0], cells[top[m]]) for m in range(M)]
            th = np.array([[c[0]["x"][m, :nt], c[1]["x"][m, :nt]] for m, c in enumerate(cs)])
            at = attitudes(np.array([[c[0]["x"][m, nt:], c[1]["x"][m, nt:]] for m, c in enumerate(cs)]))
            vv = np.array([[np.zeros(3), c[1]["v"] * e_f] for c in cs])
            Jp = np.asarray(jac(th[..., 0], ar, jnp.zeros(space.n_tend), jnp.asarray(th, jnp.float32), jnp.asarray(at, jnp.float32),
                                jnp.asarray(vv, jnp.float32)), float)          # (M, 2, 7, n_tend)
            dirs = []
            for m in best:
                gs = []
                for j, c in enumerate(cs[m]):
                    lam = np.linalg.lstsq(c["Jz"][m].T, -c["gz"][m], rcond=None)[0]
                    dP = Jp[m, j, 6] + lam @ Jp[m, j, :6]
                    f = c["stats"][m, 1]                        # relative gradient: both objectives on one scale
                    gs.append(dP / max(f, 1e-9))
                g2 = gs[1] if vmax[m] > 0 else gs[0]
                dirs.append(mgda(gs[0], g2))
            d = np.mean(dirs, 0)
            if np.isfinite(d).all() and np.abs(d).max() > 0:
                # the motor tendon's rest length is a lift cliff (2% shorter at the base: +19% lift, 3-4 mNm pitch / yaw;
                # with geometry mutations, lift collapses), so it steps 10x finer, as mount_height does
                ts = np.ones(space.n_tend)
                ts[-1] = 0.1
                step = -a.tendon_lr * ts * d / np.abs(ts * d).max()
                # directional check of the partial derivative at the first best candidate's hover trim
                m = best[0]
                X = np.tile(cs[m][0]["x"][m], (M, R, 1))
                dp = np.zeros((M, R, space.n_tend))
                dp[m, 0], dp[m, 1] = 0.25 * step, -0.25 * step
                _, STc = ev(X[..., 0], ar, jnp.asarray(dp, jnp.float32), jnp.asarray(X[..., :nt], jnp.float32),
                            jnp.asarray(attitudes(X[..., nt:]), jnp.float32), jnp.asarray(np.zeros((M, R, 3)), jnp.float32))
                fd, jv = float(STc[m, 0, 1] - STc[m, 1, 1]) / 0.5, float(Jp[m, 0, 6] @ step)
                # the step is taken only where the derivative is trustworthy: jacfwd and FD agree within 50%
                agree = abs(jv - fd) <= 0.5 * max(abs(jv), abs(fd))
                log(f"  tendons: MGDA over {len(best)} candidates, |step|inf {np.abs(step).max():.3f}; dP_mot along it: jacfwd "
                    f"{jv * 1e3:+.3f} mW vs FD {fd * 1e3:+.3f} mW -> {'step taken' if agree else 'REJECTED (derivative disagrees)'}")
                if agree:
                    tp = np.clip(tp + step, -0.5, 0.5)

        # ---------------------------------------------------------------- selection
        pool = parents + [dict(id=k["id"], gg=k["gg"].tolist(), x_h=k["x_h"].tolist(), F=k["F"]) for k in kids]
        Fp = np.array([p_["F"] for p_ in pool])
        parents = [pool[i] for i in select(Fp, a.mu)]
        sigma = max(a.sigma_min, sigma * a.sigma_decay)
        front = [p_ for p_, r in zip(parents, nd_rank(np.array([p_["F"] for p_ in parents]))) if r == 0 and np.isfinite(p_["F"]).all()]
        js = lambda p_: {**p_, "F": [float(x) for x in p_["F"]], "gg": [float(x) for x in p_["gg"]], "x_h": [float(x) for x in p_["x_h"]]}
        (a.out / "front.json").write_text(json.dumps([{**js(p_), "dir": str(a.out / "cands" / f"{p_['id']:05d}"),
                                                       OBJ_KEY[a.objective]: float(p_["F"][0]), "v_max": -float(p_["F"][1])} for p_ in front], indent=1))
        st_path.write_text(json.dumps(dict(gen=gen, parents=[js(p_) for p_ in parents], tendons=tp.tolist(), sigma=sigma,
                                           tau_cap=tau_cap, next_id=next_id, args={k_: str(v_) for k_, v_ in vars(a).items()})))
        log(f"gen {gen} done in {time.time() - t_gen:.0f} s | front: " +
            ", ".join(f"#{p_['id']} {p_['F'][0]:.3f} {OBJ_LABEL[a.objective]} @ {-p_['F'][1]:.2f} m/s" for p_ in front))


if __name__ == "__main__":
    main()
