"""CPU evolution strategy for the mini bird's seed design, on the repo's own pieces: codesign_flight.Space writes each
candidate .tg (log-factor genes on named scalars + the tendon factors), opt/cruise/evalw.measure scores it in the
launch cradle at the control's frequency. Maximises lift under the crank torque cap.

Kept for its gene table (es4.py imports GEOM / TEND) and as the negative result: with no check on the stroke this search
converges on a rotor, the wing turning a full revolution per crank revolution (finding 2026-11-29-free-mini-redesign).
Use es4.py.

    DT_MS=0.02 .venv/bin/python opt/mini/es.py --tg SEED/shoulder.tg --control SEED/control.tg --out OUT
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from multiprocessing import Pool
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt"), str(ROOT / "opt/cruise")]

# gene: (lo, hi) in codesign_flight's gene units (log-factor; mount_height moves 10x finer)
GEOM = {"placement.mount_height": (-0.25, 0.25), "motors.attach_radius": (-0.9, 0.17), "motors.crank_phase_lag": (-2.0, 2.2),
        "motors.disk.crank_throw": (-0.5, 0.6), "motors.crank_throw_t4": (-0.5, 0.6), "motors.disk.disk_dy": (-1.5, 1.2),
        "motors.tendon_damping": (-2.0, 1.5), "wing.pitch.free_angle": (-0.3, 2.3), "wing.pitch.stiffness": (-2.0, 1.7),
        "arrange.gap": (-0.1, 0.1), "arrange.mobile_dx": (-0.1, 0.1), "wing.attach_drop": (-0.5, 0.4)}
TEND = {"stiffness": (-1.2, 1.4), "pretension": (-0.2, 0.2), "motor_stiffness": (-1.2, 1.8), "motor_rest": (-0.2, 0.2)}
LO = np.array([v[0] for v in list(GEOM.values()) + list(TEND.values())]); HI = np.array([v[1] for v in list(GEOM.values()) + list(TEND.values())])
NG = len(GEOM)


def write(space, z, d: Path, control: Path) -> Path:
    n = len(space.pairs)
    tp = np.r_[np.full(n, z[NG]), np.full(n, z[NG + 1]), z[NG + 2], z[NG + 3]]
    d.mkdir(parents=True, exist_ok=True)
    (d / "shoulder.tg").write_text(space.tg_text(z[:NG], tp))
    (d / "control.tg").write_text(control.read_text())
    return d / "shoulder.tg"


def score(job):
    import evalw
    tg, control, cap = job
    try:
        o = evalw.measure(tg, control, 0.0, harm=False, n_cradle=16, n_avg=6)
        lift = (o["W"] - o["F"][2]) / o["W"]
        fit = lift - max(0.0, o["peak"] * 1e3 - cap) / 50.0 - 2.0 * max(0.0, o["lift_cvd"] - 0.03) if o["sane"] else -1.0
        return dict(fit=float(fit), lift_W=float(lift), **o)
    except Exception as e:                                     # a geometry that does not compile or blows up
        return dict(fit=-1.0, err=f"{type(e).__name__}: {str(e)[:80]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tg", type=Path, required=True); ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--pop", type=int, default=92); ap.add_argument("--mu", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.12, help="in units of each gene's range")
    ap.add_argument("--cap", type=float, default=200.0, help="peak crank torque [mNm]"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, default=None, help="a best.json to start the mean from")
    a = ap.parse_args()
    from codesign_flight import Space
    space = Space(a.tg, list(GEOM))
    rng = np.random.default_rng(a.seed)
    mean, sigma, best = (np.array(json.loads(a.init.read_text())["z"]) if a.init else np.zeros(len(LO))), a.sigma, None
    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / "es.jsonl").open("a")
    names = list(GEOM) + list(TEND)
    with Pool(a.pop) as pool:
        for gen in range(a.gens):
            t0 = time.time()
            Z = [mean.copy()] + [np.clip(mean + sigma * (HI - LO) * rng.normal(size=len(LO)), LO, HI) for _ in range(a.pop - 1)]
            if best is not None:
                Z[1] = np.array(best["z"])
            jobs = [(write(space, z, a.out / "cands" / f"g{gen:03d}_{i:03d}", a.control), a.control, a.cap) for i, z in enumerate(Z)]
            res = pool.map(score, jobs)
            fit = np.array([r["fit"] for r in res]); order = np.argsort(-fit)
            for i in order:
                log.write(json.dumps(dict(gen=gen, i=int(i), z=[float(x) for x in Z[i]], **res[i])) + "\n")
            log.flush()
            w = np.log(a.mu + 0.5) - np.log(np.arange(1, a.mu + 1)); w /= w.sum()
            mean = sum(wi * Z[i] for wi, i in zip(w, order[:a.mu]))
            sigma = max(0.03, sigma * 0.97)
            b = order[0]
            if best is None or fit[b] > best["fit"]:
                best = dict(fit=float(fit[b]), z=[float(x) for x in Z[b]], dir=str(jobs[b][0].parent), res=res[b])
                (a.out / "best.json").write_text(json.dumps(best, indent=1))
            r = res[b]
            print(f"gen {gen} ({time.time() - t0:.0f} s) sigma {sigma:.3f} | best {fit[b]:.3f} median {np.median(fit):.3f} fails {(fit <= -1).sum()} | "
                  + (f"lift {r['lift_W']:.2f} W peak {r['peak'] * 1e3:.0f} mNm P_mot {r['P_mot']:.1f} W cvd {r['lift_cvd']:.3f} F {np.round(np.array(r['F']) / r['W'], 2)} M {np.round(r['M_mNm'], 1)}" if "lift_W" in r else r.get("err", ""))
                  + f" | all-time {best['fit']:.3f} [{Path(best['dir']).name}]", flush=True)
            print("    z: " + " ".join(f"{n.split('.')[-1]}={v:+.2f}" for n, v in zip(names, Z[b])), flush=True)
