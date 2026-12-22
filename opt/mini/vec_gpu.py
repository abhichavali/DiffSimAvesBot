#!/usr/bin/env python3
"""``vec.py tune`` on a GPU, for birds that are not quite the modelled one (hover.mjx_vector).

    .venv/bin/python opt/mini/vec_gpu.py D --pop 64 --gens 60 --out D/vec_sched_robust.npz
    .venv/bin/python opt/mini/vec_gpu.py D --pop 2 --gens 1 --beats 2        # does it run?

D holds shoulder.tg, control.tg and a vec_sched.npz from ``vec.py build`` (or ``tune``: the search starts from its weights).
Every candidate flies vec.TUNE_FLIGHTS on every bird of BIRDS: the modelled one, and ones whose wings or payload weigh more or
less than the controller was made for. Same cost as on the CPU, summed over the flights and averaged over the birds. Each
flight is cut to --beats wingbeats. Check the result with ``vec.py fly`` on the CPU before you use it.
"""

import argparse
import math
import time
from pathlib import Path

import vec                                                                # sets the import paths
import jax
import jax.numpy as jnp
import numpy as np

from hover import mjx_flight as F
from hover import mjx_vector as V
from vec_search import CMAES

BIRDS = [(1., 1.), (.9, 1.), (1.1, 1.), (.8, 1.), (1.2, 1.), (1., .95), (1., 1.05), (.9, 1.05), (1.1, .95)]        # x wing mass, x payload mass


def commands(route, v0, beats, T, accel=1.5):
    """vec.fly's route as one target velocity per wingbeat of about T s: a leg's hold starts when its speed is reached."""
    out, vel = [], np.array([v0, 0., 0.])
    for target, held in route:
        n = math.ceil(np.linalg.norm(np.array(target) - vel) / accel / T) + held + 1
        out += [target] * n; vel = np.array(target, float)
    return np.array((out + [out[-1]] * beats)[:beats], float)


def flight(d, S, spec, beats):
    """One TUNE_FLIGHTS entry as f(stacked tables) -> cost (candidates, birds), jitted for the device."""
    kw, weight, _ = spec; v0 = kw.get("v0", 0.0)
    row = int(np.flatnonzero(np.sort(S["v"]) == v0)[0]); u = np.asarray(S["u"])[np.argsort(S["v"])][row]
    bird, rel = vec.release(d, v0, u); dev, d0 = V.put(bird, rel); st, dt = dev.static, F.fdtype()
    targets = jnp.asarray(commands(kw["route"], v0, beats, 2 * math.pi / bird.omega / math.exp(u[0])), dt)
    kicks = np.zeros((beats, 12))
    for k, x in (vec.pushes(kw.get("push", 0)) or {}).items():
        if k < beats:
            kicks[k] = x
    m = bird.model; wings, load = [m.body(s + "_wing").id for s in "LR"], [m.body("payload").id]
    kicks, birds = jnp.asarray(kicks, dt), jnp.asarray(BIRDS, dt)

    def cost(ar, t, b):
        o = V.fly(st, V.scale_mass(V.scale_mass(ar, wings, b[0]), load, b[1]), d0, t, targets, kicks, v0)
        ok = o["alive"]; mean = lambda x: jnp.where(ok, x, 0).sum() / jnp.maximum(ok.sum(), 1); top = lambda x: jnp.where(ok, x, 0).max()
        dv = mean(jnp.linalg.norm(o["vel"] - o["cmd"], axis=1))
        flown = 5 * dv + jnp.degrees(top(jnp.linalg.norm(o["x"][:, 3:6], axis=1))) / 20 + .3 * top(jnp.linalg.norm(o["x"][:, :3], axis=1)) \
            + jnp.maximum(0, top(o["peak"]) * 1e3 - 60) / 20
        return weight * jnp.where(ok.all(), flown, 14 + 2 * dv - 8 * ok.mean()), ok.all()          # vec._tune_flight's

    f = jax.jit(jax.vmap(jax.vmap(cost, (None, None, 0)), (None, 0, None)))
    return lambda t: f(dev.arrays, t, birds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path); ap.add_argument("--out", type=Path); ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--gens", type=int, default=60); ap.add_argument("--beats", type=int, default=96); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args(); S = dict(np.load(a.dir / "vec_sched.npz"))
    if "X" not in S:
        raise SystemExit(f"{a.dir}/vec_sched.npz has no identification flights (X, U): use the file vec.py build wrote (free-mini3's: opt/runs_vec/r7)")
    out = a.out or a.dir / "vec_sched_robust.npz"
    flights = [flight(a.dir, S, spec, a.beats) for spec in vec.TUNE_FLIGHTS]
    es, best = CMAES(vec.tune_start(S), vec.TUNE_LOW, vec.TUNE_HIGH, .35, a.pop, np.random.default_rng(a.seed)), math.inf
    print(f"{a.pop} candidates x {len(flights)} flights x {len(BIRDS)} birds x {a.beats} wingbeats on {jax.devices()[0]}", flush=True)
    for gen in range(a.gens):
        t0, Z, tables, bad = time.time(), es.ask(), [], np.zeros(a.pop, bool)
        for i, z in enumerate(Z):
            try:
                tables.append(V.table(vec.tuned(S, z)))
            except (np.linalg.LinAlgError, ValueError):                    # no stabilizing LQR: fly the start's, score it as lost
                tables.append(V.table(S)); bad[i] = True
        t = jax.tree.map(lambda *x: jnp.stack(x), *tables)
        cost, ok = (np.stack(x) for x in zip(*(map(np.asarray, f(t)) for f in flights)))       # (flights, candidates, birds)
        f = np.where(bad, 120., cost.sum(0).mean(1)); es.tell(f + es.penalty); i = f.argmin()
        if f[i] < best:
            best = f[i]; np.savez(out, **vec.tuned(S, Z[i]))
        print(f"generation {gen}: best {best:.2f}, this one {f[i]:.2f} ({ok[:, i].sum()} of {ok[:, i].size} flights survive), median {np.median(f):.2f}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
