"""The cruise schedule (hover.cruise) with every per-wingbeat gain learned through the differentiable flight instead of
an LQR on an identified model (opt/learn_harmonic_policy.Trainer; finding 2026-11-09-diffsim-harmonic-gain-parity).

learn: walk one ladder of an existing schedule table outward from hover (--chain f+ forward, f- reverse, z+ climb,
    z- descent). Per row: the trim's flight control (cruise_fly.write_trim), its moving-cradle release on CPU (as
    schedule.py build), then forward-mode gradient descent on the gain through hover.mjx_flight with the position
    reference moving at the trim speed (u clipped at 0.3, as hover.cruise). Each row starts from the previous row's
    learned gain, the first from --init (no LQR anywhere when --init is a learned hover gain); --from DIRS instead refines
    every row from its own earlier gain (rows independent), --terminal-weight adds the end state to the training loss. Per row it scores the
    learned gain and the table's LQR gain on the same fixed perturbed flights. Writes <out>/row_<axis><v>.npz + log.
merge: replace the table's K row by row with the learned gains (first dir wins; --allow-missing keeps the table's
    gain where none was learned) -> a schedule npz that schedule.py fly / export take.
Env DT_MS (0.065, as the table).

    python learn_schedule.py learn <shoulder.tg> <control.tg> <sched.npz> --chain f+ --init gain.npz --out D
    python learn_schedule.py merge <sched.npz> D1 D2 ... --out sched_learned.npz
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import mujoco
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), str(Path(__file__).resolve().parents[1])]
import cruise, cruise_fly, evalw
from evalw import L
from hover.policy import load_flight_policy

DT = float(os.environ.get("DT_MS", 0.065))


def chain_rows(z, chain, with_hover=False):
    ax, sg = {"f": 0, "z": 1}[chain[0]], 1 if chain[1] == "+" else -1
    ix = [i for i in range(len(z["v"])) if int(z["axis"][i]) == ax and sg * z["v"][i] > 0]
    if chain == "f+" or with_hover:                                # the hover row leads the ladder
        ix = [int(np.flatnonzero((z["axis"] == 0) & (z["v"] == 0))[0])] + ix
    return sorted(ix, key=lambda i: abs(z["v"][i]))


def release(tg, control, z, i, out, axes):
    ax, v = int(z["axis"][i]), float(z["v"][i])
    e = {"v": v, "g": float(z["g"][i]), "alpha": float(z["alpha"][i]), "pitch_deg": float(z["pitch"][i]), "axis": "fz"[ax]}
    ctl = out / "trims" / f"cruise_{'fz'[ax]}{v:.2f}.tg"
    v_vec, f = cruise_fly.write_trim(tg, control, e, ctl, axes)
    fp = load_flight_policy(ctl)
    bird = L.load_bird(Path(tg), control=ctl, dt_ms=DT)
    bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    rel = L.release(bird, fp.theta, fp.attitude, fp.K, k_phi=fp.phase_lock, v=v_vec, cradle_hz=f / 5.5)
    evalw.REC.clear()                                              # evalw records every CPU step; not needed here
    return bird, rel, fp, v_vec, f


def learn(a):
    from hover import mjx_flight as F
    from learn_harmonic_policy import Trainer
    a.out.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(a.sched))
    axes = cruise.axes(a.tg, a.control)
    g = np.load(a.init)["K"].reshape(-1).copy()
    stages = [tuple(int(x) for x in s.split(":")) for s in a.schedule]
    start = a.start_from
    for i in chain_rows(z, a.chain, a.with_hover):
        ax, v = int(z["axis"][i]), float(z["v"][i])
        name = f"row_{'fz'[ax]}{v:+.2f}"
        if (a.out / f"{name}.npz").exists():                       # resume
            g = np.load(a.out / f"{name}.npz")["K"].reshape(-1).copy(); print(f"{name}: done, resuming from it", flush=True)
            continue
        if a.from_dirs:                                            # refine: every row starts from its own earlier gain
            g = next(np.load(d / f"{name}.npz")["K"].reshape(-1).copy() for d in a.from_dirs if (d / f"{name}.npz").exists())
        elif start:                                                # the first row to learn starts from this gain instead
            g = np.load(start)["K"].reshape(-1).copy(); start = None
        t0 = time.time()
        bird, rel, fp, v_vec, f = release(a.tg, a.control, z, i, a.out, axes)
        orbit_err = float(np.abs(rel.x_orbit - z["x_orbit"][i]).max())
        fl = F.Flight(bird, rel, fp.theta, fp.K, k_phi=fp.phase_lock, ls_iterations=8, disable_contact=True)
        t_rel = time.time() - t0
        tr = Trainer(fl, v_ref=v_vec, u_max=0.3, batch=a.batch, lr=a.lr, val_n=a.val_n, val_beats=a.val_beats, seed=i,
                     terminal_weight=a.terminal_weight)
        v_init, v_lqr = tr.validate(g, "init"), tr.validate(z["K"][i], "lqr")
        best = (v_init["cost_mean"], g.copy(), "init")
        for H, n in stages:
            for _ in range(n):
                g, rec = tr.step(g, H)
                with open(a.out / "log.jsonl", "a") as fh:
                    fh.write(json.dumps({"row": name, **rec}) + "\n")
            vr = tr.validate(g, f"H{H}")
            if vr["cost_mean"] < best[0]:
                best = (vr["cost_mean"], g.copy(), vr["tag"])
        g = best[1]
        res = {"row": name, "axis": ax, "v": v, "f_hz": f, "steps_per_beat": tr.S.n_step, "orbit_err": orbit_err,
               "init": v_init, "lqr": v_lqr, "learned": vr, "kept": best[2], "best_cost": best[0],
               "sec_release": t_rel, "sec": time.time() - t0}
        print(json.dumps(res), flush=True)
        with open(a.out / "rows.jsonl", "a") as fh:
            fh.write(json.dumps(res) + "\n")
        np.savez(a.out / f"{name}.npz", K=g.reshape(tr.nu, 12), axis=ax, v=v)


def merge(a):
    z = dict(np.load(a.sched))
    done = set()
    for d in a.dirs:                                               # the first dir with a row wins
        for p in sorted(d.glob("row_*.npz")):
            r = np.load(p)
            i = int(np.flatnonzero((z["axis"] == int(r["axis"])) & np.isclose(z["v"], float(r["v"])))[0])
            if i not in done:
                z["K"][i] = r["K"]; done.add(i)
    missing = sorted(set(range(len(z["v"]))) - done)
    if missing and not a.allow_missing:
        raise SystemExit(f"rows without a learned gain: {[(int(z['axis'][i]), float(z['v'][i])) for i in missing]}")
    np.savez(a.out, **z)
    print(f"wrote {a.out}: {len(done)} learned gains, {len(missing)} kept from the table")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("learn"); b.add_argument("tg", type=Path); b.add_argument("control", type=Path); b.add_argument("sched", type=Path)
    b.add_argument("--chain", required=True, choices=("f+", "f-", "z+", "z-"))
    b.add_argument("--init", type=Path, required=True, help="gain npz (K) the first row starts from")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--schedule", nargs="+", default=["12:12"], help="horizon:iters per row")
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--lr", type=float, default=0.002)
    b.add_argument("--val-n", type=int, default=16)
    b.add_argument("--val-beats", type=int, default=24)
    b.add_argument("--with-hover", action="store_true", help="learn the hover row first (f+ always does)")
    b.add_argument("--from", dest="from_dirs", nargs="+", type=Path, default=None,
                   help="refine: each row starts from its own gain in the first of these dirs that has it")
    b.add_argument("--terminal-weight", type=float, default=0.0, help="training loss += (w / H) x the last wingbeat's cost")
    b.add_argument("--start-from", type=Path, help="gain npz the first not-yet-learned row starts from (default: the previous row's)")
    m = sub.add_parser("merge"); m.add_argument("sched", type=Path); m.add_argument("dirs", nargs="+", type=Path)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--allow-missing", action="store_true", help="rows without a learned gain keep the table's (LQR) gain")
    a = ap.parse_args()
    {"learn": learn, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    main()
