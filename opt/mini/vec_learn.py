#!/usr/bin/env python3
"""Learn a force-vectored bird's feedback gain at one speed by gradient descent through the differentiable flight (hover.mjx_vector): the
policy is u = clip(-K [x, x_prev[3:], u_prev]), the harmonics (flap rate, ripple and phase offset per crank) set once a wingbeat, the form of
vec.py's LQR gain, so the two swap. opt/learn_harmonic_policy.py's Trainer: Adam, forward mode, one tangent per free entry of K, shared out
over the job's GPUs. K keeps the bird's left-right symmetry, which halves the entries. The loss is the LQR's own cost over the flight, after a random kick at its start.

    .venv/bin/python opt/mini/vec_learn.py D --v 0 --init zero --schedule 4:40 8:50 16:60 --out OUT      # on a GPU
    .venv/bin/python opt/mini/vec_learn.py D --v 0 --init zero --cpu --batch 4 --out OUT            # no GPU: central differences in C flights
    .venv/bin/python opt/mini/vec_learn.py D --v 0 --check                       # the gradient against central differences (CPU, x64)

D holds a vec_sched.npz (vec.py build): its trims, its gain (the reference to beat) and the units. OUT gets gain.npz (K, v, cost, reference
cost), log.jsonl, val.jsonl and state.npz: the same command again goes on from the last step.
"""
import argparse
import copy
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt"), str(Path(__file__).resolve().parent)]
import numpy as np

import mujoco

import vec
from hover import launch as L
from hover.vector import Vectored
from learn_harmonic_policy import LOST, Trainer

UNIT_X = 1 / vec.WEIGHTS["q"]
UNIT_K = (vec.U_TOL * vec.WEIGHTS["r"])[:, None] * np.r_[UNIT_X, UNIT_X[3:], 1 / (vec.U_TOL * vec.WEIGHTS["r"])]    # input / state tolerances


def basis(cols=34):
    """(P, 13, 34): the gains that treat left and right alike, one free number each, in units of the cost's tolerances. Only the first
    ``cols`` columns are free: 12 = the motion now, 21 = and a wingbeat ago, 34 = and the last inputs."""
    out = []
    for i in range(13):
        for j in range(cols):
            i2, j2, s = vec.MIRROR_U[i], (j if j < 21 else 21 + vec.MIRROR_U[j - 21]), (np.r_[vec.MIRROR_X, vec.MIRROR_X[3:], np.ones(13)][j])
            if (i2, j2) < (i, j) or ((i2, j2) == (i, j) and s < 0):
                continue
            E = np.zeros((13, 34)); E[i, j] = 1; E[i2, j2] = s; out.append(E * UNIT_K)
    return np.array(out)


class VecTrainer(Trainer):
    def __init__(self, dev, d0, table, v, cols=34, **kw):
        super().__init__(SimpleNamespace(static=dev.static, arrays=dev.arrays), **kw)
        jnp, dt = self.jnp, self.F.fdtype()
        self.E = jnp.asarray(basis(cols), dt); self.nu, self.P = 13, len(self.E)
        self.Q, self.R = (jnp.asarray(np.diag(x ** 2), dt) for x in (UNIT_X, 1 / (vec.U_TOL * vec.WEIGHTS["r"])))
        self.d0, self.v0, self.table = d0, float(v), {**table, "lead": table["lead"] * 0, "kv": table["kv"] * 0, "keep": table["keep"] * 0}      # steady flight: no anticipation

    def flight_cost(self, g, pert, H, tw=0.0):
        from hover import mjx_vector as V
        jnp = self.jnp
        K = jnp.tensordot(g, self.E, 1); t = {**self.table, "K": jnp.broadcast_to(K, self.table["K"].shape)}
        o = V.fly(self.S, self.ar, self.d0, t, jnp.zeros((H + 1, 3), g.dtype).at[:, 0].set(self.v0), jnp.zeros((H + 1, 12), g.dtype).at[0].set(pert), self.v0)
        x, u, alive = o["x"][1:], o["u"][:-1], o["alive"][1:]
        c = jnp.where(alive, jnp.einsum("ti,ij,tj->t", x, self.Q, x) + jnp.einsum("ti,ij,tj->t", u, self.R, u), LOST)
        tilt = jnp.degrees(jnp.linalg.norm(x[:, 3:6], axis=1))
        return c.mean() + tw / H * c[-1], (alive.all(), jnp.where(alive, tilt, 90.0).max())


    def grads(self, g, perts, H):
        """The Trainer's, with the tangents shared out over the GPUs."""
        jax, n = self.jax, self.jax.local_device_count(); m = -(-self.P // n)
        if H not in self._jit:
            f = lambda g, V, perts: jax.vmap(lambda v: jax.jvp(lambda g: self.batch_cost(g, perts, H, self.terminal_weight), (g,), (v,), has_aux=True),
                                             out_axes=(None, 0, None))(V)
            self._jit[H] = jax.pmap(f, in_axes=(None, 0, None))
        V = np.zeros((n * m, self.P)); V[:self.P] = np.eye(self.P)
        c, t, aux = self._jit[H](g, self.jnp.asarray(V.reshape(n, m, self.P), g.dtype), perts)
        return np.asarray(c)[0], np.asarray(t).reshape(n * m, -1)[:self.P].T, [np.asarray(x)[0] for x in aux]


MOVE = np.array([1., .5, .25])      # m/s: --moves changes the commanded velocity by up to this at the start of every flight


def _cpu_start(d, v, S, moves=False):
    vec._init(d, v, S["u"][int(np.flatnonzero(S["v"] == v)[0])]); vec.Q._W["moves"] = moves
    vec.Q._W["S"] = S if moves else {**S, "lead": np.zeros(3), "kv": 0., "keep": 0.}


def _cpu_flight(a):
    """VecTrainer.flight_cost of the gain K as one flight in C: (cost of the fore-aft motion and inputs, of the sideways ones, survived, largest tilt [deg])."""
    K, pert, H = a; bird, rel, v, S = (vec.Q._W[k] for k in ("bird", "rel", "v", "S"))
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy(); m, d = sim.model, sim.data
    m.actuator_forcelimited[sim.crank_ids] = 1; m.actuator_forcerange[sim.crank_ids] = [-.15, .15]
    fl = Vectored({**S, "K": np.broadcast_to(K, S["K"].shape)}); fl.vel, fl.target = v.copy(), v.copy(); cost, tilt = np.zeros(2), 0.
    if vec.Q._W["moves"]:               # drawn from the kick, so that a flight and its nudged twins fly the same move
        fl.target = v + MOVE * np.random.default_rng(abs(int(1e9 * pert[0]))).uniform(-1, 1, 3); fl.target[0] = np.clip(fl.target[0], 0, S["v"][-1])
    L.kick(m, d, pert)
    try:
        for k in range(H + 1):
            mujoco.mj_forward(m, d); th, x = fl(bird, d, rel.com_ref); lean = math.degrees(np.linalg.norm(x[3:6]))
            if not np.isfinite(x).all() or lean > 70 or np.linalg.norm(x[:3]) > 3:
                break
            if k:
                z, w = (x * UNIT_X) ** 2, u / (vec.U_TOL * vec.WEIGHTS["r"]); side = vec.MIRROR_X < 0; tilt = max(tilt, lean)
                cost += [z[~side].sum() + (((w + w[vec.MIRROR_U]) / 2) ** 2).sum(), z[side].sum() + (((w - w[vec.MIRROR_U]) / 2) ** 2).sum()]
            if k == H:
                return *cost / H, True, tilt
            u, t0 = fl.up, d.time; drive.set_theta(th); drive.beat(); fl.advance(d.time - t0)
    except FloatingPointError:
        pass
    return *(cost + LOST / 2 * (H + 1 - max(k, 1))) / H, False, 90.


class CpuTrainer(VecTrainer):
    """The same descent with central differences of C flights for gradients: about as fast on 7 cores as an A40. One flight nudges a gain of the
    fore-aft motion and one of the sideways motion together, each judged by its own half of the cost: a small motion does not mix them."""
    STEP = .05

    def __init__(self, pool, *a, **kw):
        super().__init__(*a, **kw); self.pool = pool; j = np.abs(np.asarray(self.E)).sum(1).argmax(1)         # the column of K that an entry fills
        side = np.r_[vec.MIRROR_X, vec.MIRROR_X[3:], np.zeros(13)][j]; self.half = [np.flatnonzero(side == s) for s in (1, -1)]

    def flights(self, G, perts, H):
        K = np.tensordot(np.asarray(G, float), np.asarray(self.E, float), 1); perts = np.asarray(perts, float)
        o = np.array(self.pool.map(_cpu_flight, [(k, p, H) for k in K for p in perts], chunksize=4), float)
        return np.moveaxis(o.reshape(len(K), len(perts), 4), 2, 0)

    def grads(self, g, perts, H):
        g, n = np.asarray(g, float), max(map(len, self.half)); e = np.zeros((n, self.P)); Gb = np.zeros((len(perts), self.P))
        assert sum(map(len, self.half)) == self.P, "--cpu learns the columns of the motion: --cols 21 or less"
        for h in self.half:
            e[np.arange(len(h)), h] = self.STEP
        fore, side, ok, tilt = self.flights(np.concatenate([g[None], g + e, g - e]), perts, H)
        for h, c in zip(self.half, (fore, side)):
            Gb[:, h] = ((c[1:n + 1] - c[n + 1:]) / 2 / self.STEP).T[:, :len(h)]
        return fore[0] + side[0], Gb, [ok[0] > 0, tilt[0]]

    def validate(self, g, tag):
        fore, side, ok, tilt = self.flights(np.asarray(g)[None], self.val_perts, self.val_beats)[:, 0]; c = fore + side
        return {"tag": tag, "cost_mean": float(c.mean()), "cost_median": float(np.median(c)), "survived": int(ok.sum()), "n": len(ok), "tilt_max_median": float(np.median(tilt))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path); ap.add_argument("--v", type=float, default=0.0); ap.add_argument("--out", type=Path)
    ap.add_argument("--init", default="zero", help="zero, lqr (the schedule's gain) or a gain.npz"); ap.add_argument("--schedule", nargs="+", default=["4:40", "8:50", "16:60"], help="wingbeats:steps[:learning rate]")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=0.02); ap.add_argument("--pert-scale", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=10); ap.add_argument("--cols", type=int, default=21, help="free columns of K: 12 the motion now, 21 and a wingbeat ago, 34 and the last inputs"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--moves", action="store_true", help="with --cpu: every flight also changes speed, under the schedule's own lead, kv and keep; without it, steady flight only"); a = ap.parse_args()
    assert a.cpu or not a.moves, "--moves needs --cpu"
    from hover import mjx_flight as F
    if a.check or a.cpu:
        F.enable_x64()
    import jax.numpy as jnp
    from hover import mjx_vector as V
    S = dict(np.load(a.dir / "vec_sched.npz")); i = int(np.flatnonzero(S["v"] == a.v)[0])
    bird, rel = vec.release(a.dir, a.v, S["u"][i]); dev, d0 = V.put(bird, rel)
    make = (lambda *x, **k: CpuTrainer(pool, *x, **k)) if a.cpu else VecTrainer; pool = Pool(vec.NP, _cpu_start, (a.dir, a.v, S, a.moves)) if a.cpu else None
    tr = make(dev, d0, V.table(S), a.v, cols=a.cols, batch=a.batch, lr=a.lr, pert_scale=a.pert_scale, seed=a.seed)
    E = np.asarray(tr.E).reshape(tr.P, -1); ref = np.linalg.lstsq(E.T, S["K"][i].ravel(), rcond=None)[0]
    print(f"{a.dir} at {a.v:g} m/s: {tr.P} free entries; {np.abs(ref @ E - S['K'][i].ravel()).max():.1e} of the schedule's gain lies outside them", flush=True)
    if a.check:
        import jax
        rng = np.random.default_rng(0); pert = jnp.asarray(tr.val_perts[0] * .5); g = jnp.asarray(ref); f = jax.jit(lambda g: tr.flight_cost(g, pert, 3)[0])
        jv = jax.jit(lambda g, v: jax.jvp(lambda g: tr.flight_cost(g, pert, 3)[0], (g,), (v,)))
        for _ in range(2):
            d = jnp.asarray(rng.normal(size=tr.P) * np.abs(ref)); c, t = jv(g, d); n = {h: float((f(g + h * d) - f(g - h * d)) / (2 * h)) for h in (1e-6, .01, .03, .1, .2)}
            print(f"cost {float(c):.6f}, slope {float(t):+.6e}, central differences", {h: f"{x:+.6e}" for h, x in n.items()}, flush=True)
            assert abs(t - n[.03]) < .1 * abs(n[.03]) + .02 * float(c)       # not the 1e-6 one: a wingbeat ends on a whole step (mjx_vector.on_phase)
        return
    a.out.mkdir(parents=True, exist_ok=True); log = lambda name, r: (print(name, json.dumps(r), flush=True), open(a.out / f"{name}.jsonl", "a").write(json.dumps(r) + "\n"))
    g = ref.copy() if a.init == "lqr" else np.zeros(tr.P) if a.init == "zero" else np.linalg.lstsq(E.T, np.load(a.init)["K"].ravel(), rcond=None)[0]
    state = a.out / "state.npz"; full = make(dev, d0, V.table(S), a.v, pert_scale=a.pert_scale); tr.val_beats = full.val_beats = 64 if a.moves else tr.val_beats; lqr = full.validate(np.linalg.lstsq(np.asarray(full.E).reshape(full.P, -1).T, S["K"][i].ravel(), rcond=None)[0], "lqr")
    log("val", lqr); start = tr.validate(g, "start"); log("val", start); best = (start["cost_mean"], g)
    if state.exists():                                                       # the job was interrupted: go on from its last step
        z = np.load(state); g, tr.m, tr.v, tr.it, best = z["g"], z["m"], z["v2"], int(z["it"]), (float(z["best"]), z["best_g"])
        tr.rng = np.random.default_rng([a.seed, tr.it]); print(f"resumed after step {tr.it}, best {best[0]:.4g}", flush=True)
    done = 0
    for stage in a.schedule:
        H, n, *lr = stage.split(":"); H, n = int(H), int(n); done += n; tr.lr = float(lr[0]) if lr else a.lr
        for k in range(max(0, tr.it - done + n), n):
            g, r = tr.step(g, H); log("log", r)
            if tr.it % a.val_every == 0 or k == n - 1:
                r = dict(tr.validate(g, "learned"), it=tr.it); log("val", r)
                if r["cost_mean"] < best[0]:
                    best = (r["cost_mean"], g.copy()); np.savez(a.out / "gain.npz", K=(g @ E).reshape(13, 34), v=a.v, cost=best[0], cost_lqr=lqr["cost_mean"])
            np.savez(a.out / "new.npz", g=g, m=tr.m, v2=tr.v, it=tr.it, best=best[0], best_g=best[1]); (a.out / "new.npz").replace(state)
    print(f"best {best[0]:.4g} against the LQR's {lqr['cost_mean']:.4g}")


if __name__ == "__main__":
    main()
