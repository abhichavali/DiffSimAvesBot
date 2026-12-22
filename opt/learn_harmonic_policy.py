#!/usr/bin/env python3
"""Learn the free bird's per-wingbeat harmonic feedback policy by gradient descent through the differentiable
MJX free flight, instead of LQR on an identified linear model.

Policy: u = clip(-G s, +-u_max) on the 8K harmonic depths (the per-crank Fourier a_n / b_n corrections), s the
strobed 12-state: the same form as hover.lqr's gain K, so every gain tool scores it (``--lqr gain.npz``).
Loss: hover.lqr.cost's Q, R (the LQR's own objective) summed over H wingbeats of the nonlinear CPU-exact
flight (hover.mjx_flight.fly, full solver) from random rigid perturbations, + LOST per lost wingbeat.
Gradient: forward-mode AD (jax.jvp; reverse mode cannot trace MJX's solver while_loop), one tangent per gain
entry. Forward mode yields every flight's own gradient, so each is clipped to CLIP x the batch median norm
before averaging (robust to the odd chaotic flight), then Adam. :class:`Trainer` is reused by
opt/cruise/learn_schedule.py (the cruise schedule's gains, position reference moving at the trim speed).

    .venv/bin/python opt/learn_harmonic_policy.py --tg designs/hummer/free-fast/shoulder.tg \
        --control designs/hummer/free-fast/control.tg --out opt/runs_harm/zero --init zero \
        --schedule 4:40 8:50 16:60 24:40
    .venv/bin/python opt/hover_gpu.py --tg ... --control ... sweep --lqr opt/runs_harm/zero/gain.npz

Outputs in --out: gain.npz (K = G, loadable as an LQR gain), log.jsonl (per iteration), val.jsonl (fixed
validation flights: learned vs the reference LQR gain). Finding 2026-11-09-diffsim-harmonic-gain-parity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

import numpy as np

LOST = 2000.0                      # per-beat cost of a lost wingbeat (60 deg tilt alone costs ~900)
PERT_STD = np.r_[0, 0, 0, 0.03, 0.03, 0.03, 0.15, 0.15, 0.15, 1.0, 1.0, 2.0]   # att rad, vel m/s, w rad/s


class Trainer:
    """Forward-mode gradient descent on a linear harmonic gain for one released flight (hover.mjx_flight.Flight)."""

    def __init__(self, fl, *, v_ref=None, u_max=0.15, batch=16, clip=3.0, lr=0.0035, pert_scale=1.0, tchunk=None,
                 val_n=32, val_beats=40, seed=0, log=print, terminal_weight=0.0):
        import jax
        import jax.numpy as jnp
        from hover import mjx_flight as F
        from hover.lqr import cost
        self.jax, self.jnp, self.F = jax, jnp, F
        self.S, self.ar = fl.static, fl.arrays
        self.nu = 8 * self.S.K
        self.P = self.nu * 12
        self.Q, self.R = (jnp.asarray(m, F.fdtype()) for m in cost(self.nu))
        self.v_ref = None if v_ref is None else jnp.asarray(v_ref, F.fdtype())
        self.u_max, self.batch, self.clip, self.lr, self.tchunk, self.log = u_max, batch, clip, lr, tchunk, log
        self.rng = np.random.default_rng(seed)
        self.pert_std = PERT_STD * pert_scale
        self.val_perts = jnp.asarray(np.random.default_rng(12345).standard_normal((val_n, 12)) * PERT_STD, F.fdtype())
        self.val_beats = val_beats
        self._jit, self._val = {}, None
        self.m = self.v = None
        self.it = 0
        self.terminal_weight = terminal_weight   # training loss += (tw / H) x the last wingbeat's cost (validation: plain mean)

    def flight_cost(self, g, pert, H, tw=0.0):
        jnp, F = self.jnp, self.F
        G = g.reshape(self.nu, 12)
        Ss, Us, As = F.fly(self.S, self.ar, H, jnp.zeros((H, 12), g.dtype), policy=F.linear_policy(G, self.u_max),
                           pert=pert, v_ref=self.v_ref)
        s, alive = Ss[1:], As[1:]
        c = jnp.einsum("ti,ij,tj->t", s, self.Q, s) + jnp.einsum("ti,ij,tj->t", Us, self.R, Us)
        c = jnp.where(alive, c, LOST)
        tilt = jnp.degrees(jnp.linalg.norm(s[:, 3:5], axis=1))
        return c.mean() + tw / H * c[-1], (alive.all(), jnp.where(alive, tilt, 90.0).max())

    def batch_cost(self, g, perts, H, tw=0.0):
        return self.jax.vmap(self.flight_cost, in_axes=(None, 0, None, None))(g, perts, H, tw)

    def grads(self, g, perts, H):
        """(cost (B,), per-flight gradient (B, P), aux) by forward mode, in tangent chunks."""
        jax, jnp = self.jax, self.jnp
        if H not in self._jit:
            def jv(g, V, perts):
                f = lambda g_: self.batch_cost(g_, perts, H, self.terminal_weight)
                one = lambda v: jax.jvp(f, (g,), (v,), has_aux=True)
                return jax.vmap(one, out_axes=(None, 0, None))(V)
            self._jit[H] = jax.jit(jv)
        P, tc = self.P, self.tchunk or self.P
        eye, tans = np.eye(P), []
        for s0 in range(0, P, tc):
            V = eye[s0:s0 + tc]
            if len(V) < tc:
                V = np.concatenate([V, np.zeros((tc - len(V), P))])
            val, tan, aux = self._jit[H](g, jnp.asarray(V, g.dtype), perts)
            tans.append(np.asarray(tan)[:min(tc, P - s0)])
        return np.asarray(val), np.concatenate(tans).T, [np.asarray(x) for x in aux]

    def validate(self, g, tag):
        if self._val is None:
            self._val = self.jax.jit(lambda g: self.batch_cost(g, self.val_perts, self.val_beats))
        c, (ok, tmax) = self._val(self.jnp.asarray(np.asarray(g).reshape(-1), self.F.fdtype()))
        c, ok, tmax = np.asarray(c), np.asarray(ok), np.asarray(tmax)
        return {"tag": tag, "cost_mean": float(c.mean()), "cost_median": float(np.median(c)),
                "survived": int(ok.sum()), "n": len(ok), "tilt_max_median": float(np.median(tmax))}

    def step(self, g, H):
        """One Adam step on gain vector g (P,); returns (new g, log record)."""
        t = time.time()
        if self.m is None:
            self.m, self.v = np.zeros(self.P), np.zeros(self.P)
        perts = self.jnp.asarray(self.rng.standard_normal((self.batch, 12)) * self.pert_std, self.F.fdtype())
        c, Gb, (ok, tmax) = self.grads(self.jnp.asarray(g, self.F.fdtype()), perts, H)
        fin = np.isfinite(Gb).all(1) & np.isfinite(c)
        norms = np.linalg.norm(Gb, axis=1)
        med = np.median(norms[fin]) if fin.any() else 0.0
        sc = np.where(fin, np.minimum(1.0, self.clip * med / (norms + 1e-30)), 0.0)
        grad = (Gb * sc[:, None]).sum(0) / max(fin.sum(), 1)
        self.it += 1
        b1, b2 = 0.9, 0.999
        self.m = b1 * self.m + (1 - b1) * grad
        self.v = b2 * self.v + (1 - b2) * grad ** 2
        g = g - self.lr * (self.m / (1 - b1 ** self.it)) / (np.sqrt(self.v / (1 - b2 ** self.it)) + 1e-12)
        rec = {"it": self.it, "H": H, "cost": float(np.mean(c)), "cost_median": float(np.median(c)),
               "survived": int(np.sum(ok)), "tilt_max_median": float(np.median(tmax)), "grad_norm": float(np.linalg.norm(grad)),
               "flight_grad_median": float(med), "flight_grad_max": float(norms[fin].max()) if fin.any() else None,
               "n_clipped": int((sc < 1).sum()), "n_nonfinite": int((~fin).sum()), "G_rms": float(np.sqrt(np.mean(g ** 2))),
               "sec": time.time() - t}
        return g, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tg", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--ref-lqr", type=Path, default=None, help="reference gain (default: lqr.npz beside --control)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", default="zero", choices=("zero", "lqr"))
    ap.add_argument("--dt-ms", type=float, default=0.13)
    ap.add_argument("--batch", type=int, default=16, help="perturbed flights per gradient")
    ap.add_argument("--schedule", nargs="+", default=["4:30", "8:40", "16:60", "24:60"], help="horizon:iters")
    ap.add_argument("--lr", type=float, default=None, help="Adam step (default: 2%% of the ref gain's rms entry)")
    ap.add_argument("--pert-scale", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=3.0, help="per-flight gradient clip, x the batch median norm")
    ap.add_argument("--tchunk", type=int, default=None, help="tangents per device call (default: all)")
    ap.add_argument("--val-n", type=int, default=32)
    ap.add_argument("--val-beats", type=int, default=40)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--check", action="store_true", help="first compare the AD gradient with central differences")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x64", action="store_true")
    a = ap.parse_args()

    import jax
    if a.x64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import hover_gpu as HG
    from hover import mjx_flight as F

    a.out.mkdir(parents=True, exist_ok=True)
    fl, bird, rel, fp = HG.flight(Namespace(tg=a.tg, control=a.control, iterations=None, ls_iterations=8,
                                            no_contact=True), a.dt_ms)
    K_ref = np.load(a.ref_lqr or a.control.parent / "lqr.npz")["K"]
    lr = a.lr or 0.02 * float(np.sqrt(np.mean(K_ref ** 2)))
    tr = Trainer(fl, batch=a.batch, clip=a.clip, lr=lr, pert_scale=a.pert_scale, tchunk=a.tchunk, val_n=a.val_n,
                 val_beats=a.val_beats, seed=a.seed)
    S, P, nu = tr.S, tr.P, tr.nu
    print(f"{a.tg} | dt {S.dt * 1e3:.4f} ms, {S.n_step} steps/wingbeat, {nu} harmonic inputs, {P} gain entries | "
          f"{F.fdtype().__name__} | lr {lr:.3g} | ref |K| rms {np.sqrt(np.mean(K_ref ** 2)):.3g}", flush=True)

    g = np.zeros(P) if a.init == "zero" else K_ref.reshape(-1).copy()
    t = time.time()
    ref_val = tr.validate(K_ref, "lqr_ref")
    print(f"validation ({a.val_n} flights x {a.val_beats} wb, compile {time.time() - t:.0f} s): ref LQR {ref_val}", flush=True)
    with open(a.out / "val.jsonl", "a") as fh:
        fh.writelines(json.dumps({"it": -1, **v}) + "\n" for v in (ref_val, tr.validate(g, "init")))

    if a.check:          # AD vs central differences along a random direction, H = first schedule horizon
        H = int(a.schedule[0].split(":")[0])
        perts = jnp.asarray(tr.rng.standard_normal((a.batch, 12)) * tr.pert_std, F.fdtype())
        gj = jnp.asarray(g if a.init == "lqr" else 0.3 * K_ref.reshape(-1), F.fdtype())
        t = time.time()
        val, Gb, _ = tr.grads(gj, perts, H)
        print(f"check: gradient H={H} B={a.batch}: {time.time() - t:.0f} s (with compile)", flush=True)
        t = time.time(); tr.grads(gj, perts, H); print(f"check: gradient again {time.time() - t:.1f} s", flush=True)
        cf = jax.jit(lambda g_: tr.batch_cost(g_, perts, H)[0])
        for k in range(3):
            d = tr.rng.standard_normal(P); d /= np.linalg.norm(d)
            ad = Gb @ d
            for eps in (1e-3, 1e-2):
                eps_ = eps * float(np.linalg.norm(K_ref))
                fd = (np.asarray(cf(gj + eps_ * d)) - np.asarray(cf(gj - eps_ * d))) / (2 * eps_)
                cos = float(ad @ fd / (np.linalg.norm(ad) * np.linalg.norm(fd) + 1e-30))
                print(f"check dir {k} eps {eps:g}|K|: per-flight AD vs FD cosine {cos:.4f}, |AD| {np.linalg.norm(ad):.3g}"
                      f" |FD| {np.linalg.norm(fd):.3g}, mean-grad AD {ad.mean():.4g} FD {fd.mean():.4g}", flush=True)

    best = (np.inf, g.copy())
    for stage in a.schedule:
        H, n_it = (int(x) for x in stage.split(":"))
        for i in range(n_it):
            g, rec = tr.step(g, H)
            print(json.dumps(rec), flush=True)
            with open(a.out / "log.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if tr.it % a.val_every == 0 or (stage == a.schedule[-1] and i == n_it - 1):
                vr = tr.validate(g, "learned")
                vr["it"] = tr.it
                print("VAL", json.dumps(vr), flush=True)
                with open(a.out / "val.jsonl", "a") as fh:
                    fh.write(json.dumps(vr) + "\n")
                np.savez(a.out / f"gain_it{tr.it:04d}.npz", K=g.reshape(nu, 12))
                if vr["cost_mean"] < best[0]:
                    best = (vr["cost_mean"], g.copy())
                    np.savez(a.out / "gain.npz", K=g.reshape(nu, 12))
    np.savez(a.out / "gain_last.npz", K=g.reshape(nu, 12))
    print(f"done: best validation cost {best[0]:.4g} (ref LQR {ref_val['cost_mean']:.4g}) -> {a.out / 'gain.npz'}", flush=True)


if __name__ == "__main__":
    main()
