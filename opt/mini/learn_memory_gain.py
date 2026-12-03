#!/usr/bin/env python3
"""Learn the mini bird's hover gain WITH one wingbeat of memory by gradient descent through the differentiable MJX
flight: opt/learn_harmonic_policy.py's Trainer with the policy u = clip(-G [s, s_prev, u_prev]) (8K x (24 + 8K) entries;
hover.mjx_flight.memory_policy). A memoryless gain cannot hold free-mini (finding 2026-11-29-free-mini-redesign).

    .venv/bin/python opt/mini/learn_memory_gain.py --dir designs/hummer/free-mini --out opt/runs_mini/gain_tune \
        --init lqr --schedule 12:30 [--limit 0.4] [--lr 0.002] [--init-gain other/gain.npz]

--dir holds shoulder.tg, control.tg and hover_arx.npz (the reference controller, opt/mini/sysid.py). The gain is
learned in units of the reference's column rms (each state channel's own scale). --limit: crank torque limit [N m] in
every flight. Outputs in --out: gain.npz and gain_it*.npz (hover.reduced controllers: opt/verify_hover.py --ctrl),
log.jsonl, val.jsonl.
"""
import argparse, json, sys, time
from argparse import Namespace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt")]
import numpy as np
from learn_harmonic_policy import LOST, Trainer


class MemoryTrainer(Trainer):
    def __init__(self, fl, scale, **kw):
        super().__init__(fl, **kw)
        self.nz = 24 + self.nu
        self.P = self.nu * self.nz
        self.scale = self.jnp.asarray(scale, self.F.fdtype())

    def flight_cost(self, g, pert, H, tw=0.0):
        jnp, F = self.jnp, self.F
        G = g.reshape(self.nu, self.nz) * self.scale
        Ss, Us, As = F.fly(self.S, self.ar, H, jnp.zeros((H, 12), g.dtype), policy=F.memory_policy(G, self.u_max), pert=pert,
                           v_ref=self.v_ref)
        s, alive = Ss[1:], As[1:]
        c = jnp.einsum("ti,ij,tj->t", s, self.Q, s) + jnp.einsum("ti,ij,tj->t", Us, self.R, Us)
        c = jnp.where(alive, c, LOST)
        tilt = jnp.degrees(jnp.linalg.norm(s[:, 3:5], axis=1))
        return c.mean() + tw / H * c[-1], (alive.all(), jnp.where(alive, tilt, 90.0).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", default="hover_arx.npz"); ap.add_argument("--init", default="lqr", choices=("zero", "lqr"))
    ap.add_argument("--dt-ms", type=float, default=0.02); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--schedule", nargs="+", default=["12:30"], help="horizon:iters")
    ap.add_argument("--lr", type=float, default=0.02, help="Adam step in units of the reference gain's column rms")
    ap.add_argument("--limit", type=float, default=0.0, help="crank torque limit [N m] (0 = none)")
    ap.add_argument("--pert-scale", type=float, default=1.0); ap.add_argument("--clip", type=float, default=3.0)
    ap.add_argument("--tchunk", type=int, default=None); ap.add_argument("--val-n", type=int, default=32)
    ap.add_argument("--val-beats", type=int, default=40); ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-gain", type=Path, default=None, help="start from this saved gain (a polish stage) instead of --init")
    a = ap.parse_args()

    import jax.numpy as jnp
    from hover import evaluate as E
    from hover import mjx_flight as F
    from hover import reduced as Rd

    tg, control = a.dir / "shoulder.tg", a.dir / "control.tg"
    bird, rel, fp = E.load(tg, control, a.dt_ms)
    if a.limit:                                   # after the release (the trim needs less), as opt/cruise/schedule.py --limit
        ids = rel.sim.crank_ids
        bird.model.actuator_forcelimited[ids] = 1; bird.model.actuator_forcerange[ids] = [-a.limit, a.limit]
    # the Flight is built from THIS bird (hover_gpu.flight loads its own, without the limit); MJX clips to forcerange
    fl = F.Flight(bird, rel, fp.theta, fp.K, k_phi=fp.phase_lock, solver_iterations=None, ls_iterations=8, disable_contact=True)
    ref = Rd.load_controller(a.dir / a.ref)
    K_ref = np.asarray(ref["K"])
    col = np.sqrt((K_ref ** 2).mean(0)); scale = np.maximum(col, 1e-3 * col.max())
    a.out.mkdir(parents=True, exist_ok=True)
    tr = MemoryTrainer(fl, scale, u_max=float(ref["u_max"]), batch=a.batch, clip=a.clip, lr=a.lr, pert_scale=a.pert_scale,
                       tchunk=a.tchunk, val_n=a.val_n, val_beats=a.val_beats, seed=a.seed)
    S, P, nu = tr.S, tr.P, tr.nu
    print(f"{tg} | dt {S.dt * 1e3:.4f} ms, {S.n_step} steps/wingbeat, {nu} inputs, {P} gain entries | {F.fdtype().__name__} | lr {a.lr} | "
          f"limit {a.limit * 1e3:.0f} mNm | ref |K| column rms {np.round(col, 2)}", flush=True)

    def save(path, g):
        Rd.save_controller(path, {**ref, "K": np.asarray(g).reshape(nu, tr.nz) * scale,
                                  "info": {**ref.get("info", {}), "learned": True, "limit": a.limit}})

    g_ref = (K_ref / scale).reshape(-1)
    g = np.zeros(P) if a.init == "zero" else g_ref.copy()
    if a.init_gain:
        g = (np.asarray(Rd.load_controller(a.init_gain)["K"]) / scale).reshape(-1)
    t = time.time()
    # the device's peak crank torque in one pushed-off flight: does the limit bind on MJX?
    Ss, Us, As, Cs = F.fly(S, tr.ar, 8, jnp.zeros((8, 12), F.fdtype()), policy=F.memory_policy(jnp.asarray(K_ref, F.fdtype()), tr.u_max),
                           pert=tr.val_perts[0], crank_skip=5)
    print(f"one reference flight of 8 wb ({time.time() - t:.0f} s with compile): alive {bool(np.asarray(As).all())}, crank torque peak per wingbeat "
          f"{np.round(np.asarray(Cs)[:, 1] * 1e3)} mNm, motoring power {np.round(np.asarray(Cs)[:, 0], 1)} W", flush=True)
    t = time.time()
    ref_val = tr.validate(g_ref, "lqr_ref")
    print(f"validation ({a.val_n} flights x {a.val_beats} wb, compile {time.time() - t:.0f} s): ref {ref_val}", flush=True)
    with open(a.out / "val.jsonl", "a") as fh:
        fh.write(json.dumps({"it": -1, **ref_val}) + "\n")
        if a.init == "zero" or a.init_gain:
            fh.write(json.dumps({"it": 0, **tr.validate(g, "init")}) + "\n")
    best = (np.inf, g.copy())
    for stage in a.schedule:
        H, n_it = (int(x) for x in stage.split(":"))
        for i in range(n_it):
            g, rec = tr.step(g, H)
            print(json.dumps(rec), flush=True)
            with open(a.out / "log.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if tr.it % a.val_every == 0 or (stage == a.schedule[-1] and i == n_it - 1):
                vr = tr.validate(g, "learned"); vr["it"] = tr.it
                print("VAL", json.dumps(vr), flush=True)
                with open(a.out / "val.jsonl", "a") as fh:
                    fh.write(json.dumps(vr) + "\n")
                save(a.out / f"gain_it{tr.it:04d}.npz", g)
                if vr["cost_mean"] < best[0]:
                    best = (vr["cost_mean"], g.copy()); save(a.out / "gain.npz", g)
    print(f"done: best validation cost {best[0]:.4g} (ref {ref_val['cost_mean']:.4g}) -> {a.out / 'gain.npz'}", flush=True)


if __name__ == "__main__":
    main()
