"""Fourth CPU search for the mini bird: a FLAPPING wingbeat only. es1-es3 found a rotor: the wing went round the
shoulder once per crank revolution (the model lets tendons pass through each other), which no tensegrity joint can do.
Here the left wing's stroke angle is recorded every step; a peak-to-peak stroke above 160 deg, a net rotation per
wingbeat, or a pitch that never reverses costs fitness. Otherwise as es3: frequency is a gene, the battery mass is
free (trim by weight afterwards), minimise peak crank torque subject to a lift capacity of --lift grams and a regular
wingbeat. Genes are log-factors on the seed's .tg scalars (codesign_flight.Space).

    DT_MS=0.02 .venv/bin/python opt/mini/es4.py --tg SEED/shoulder.tg --control SEED/control.tg --out OUT
"""
import argparse, json, math, os, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from multiprocessing import Pool
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt"), str(ROOT / "opt/cruise"), str(ROOT / "opt/mini")]
import es

SCAL = list(es.GEOM) + ["wing.pitch.damping", "placement.payload_x"]
BOUNDS = {**es.GEOM, "wing.pitch.damping": (-1.0, 1.5), "placement.payload_x": (-0.9, 0.7), **es.TEND, "freq": (-0.35, 0.30)}
names = list(BOUNDS)
LO = np.array([v[0] for v in BOUNDS.values()]); HI = np.array([v[1] for v in BOUNDS.values()])
NS, FAIL = len(SCAL), -40.0
AZ, IDS = [], {}


def hook():
    """Record the left wing's stroke angle (span axis azimuth in the body frame) and passive pitch every step."""
    import evalw
    L, prev = evalw.L, evalw.L.Drive.step
    if getattr(prev, "stroke_hook", False):
        return evalw

    def rec(self):
        out = prev(self)
        m, d = self.sim.model, self.sim.data
        if id(m) not in IDS:
            IDS.clear(); IDS[id(m)] = (m.body("airframe").id, m.body("L_wing").id, m.joint("L_wing_pitch").qposadr[0])
        af, w, p = IDS[id(m)]
        span = d.xmat[af].reshape(3, 3).T @ d.xmat[w].reshape(3, 3)[:, 2]
        AZ.append((math.atan2(span[0], span[1]), d.qpos[p]))
        return out
    rec.stroke_hook = True
    L.Drive.step = rec
    if L.FAST:
        L.SINKS.append(lambda r: AZ.extend(r[:, 9:11]))
    return evalw


def stroke_stats(n, n_avg):
    a = np.array(AZ[-n_avg * n:]); az = np.unwrap(a[:, 0]).reshape(n_avg, n)
    return dict(stroke_pp=float(np.ptp(az, axis=1).max()), stroke_net=float(abs(az[-1, -1] - az[0, 0]) / n_avg),
                pitch_min=float(a[:, 1].min()), pitch_max=float(a[:, 1].max()))


def write(space, z, d: Path, control: Path) -> Path:
    n = len(space.pairs)
    tp = np.r_[np.full(n, z[NS]), np.full(n, z[NS + 1]), z[NS + 2], z[NS + 3]]
    d.mkdir(parents=True, exist_ok=True)
    (d / "shoulder.tg").write_text(space.tg_text(z[:NS], tp))
    (d / "control.tg").write_text(control.read_text())
    return d / "shoulder.tg"


def one(job, n_cradle=20, n_avg=10):
    from hover.policy import load_flight_policy
    tg, control, g = job
    try:
        evalw = hook()
        w = load_flight_policy(control).control.omega * math.exp(g)
        os.environ["CRADLE_HZ"] = f"{w / 2 / math.pi / 5.5:.6g}"
        AZ.clear()
        o = evalw.measure(tg, control, g, harm=False, n_cradle=n_cradle, n_avg=n_avg)
        n = len(AZ) // n_cradle
        return dict(cap_g=float((o["W"] - o["F"][2]) / 9.81e-3), **stroke_stats(n, n_avg), **o)
    except Exception as e:                                     # a geometry that does not compile or blows up
        return dict(sane=False, err=f"{type(e).__name__}: {str(e)[:80]}")


def fitness(a, cap, lift, power=0.0):
    """power > 0: minimise motoring power (in units of `power` W) instead of peak torque; the torque cap still binds."""
    if not a.get("sane"):
        return FAIL
    L0 = max(a["cap_g"], 1e-3)
    return (-(a["P_mot"] / power if power else a["peak"] * 1e3 / cap) - max(0.0, a["peak"] * 1e3 - cap) / 20.0 - 10 * max(0.0, 1 - a["cap_g"] / lift)
            - 5 * max(0.0, a["stroke_pp"] - math.radians(160)) - 5 * min(3.0, a["stroke_net"]) - (1.0 if a["pitch_min"] * a["pitch_max"] > 0 else 0.0)
            - 10 * max(0.0, a["lift_cvd"] - 0.006) - 0.5 * max(0.0, a["w_std"] - 0.4)
            - 0.3 * max(0.0, abs(a["M_mNm"][1]) - 1.0) - 1.0 * max(0.0, abs(a["F"][0]) / (L0 * 9.81e-3) - 0.25))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tg", type=Path, required=True); ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--pop", type=int, default=92); ap.add_argument("--mu", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.12, help="in units of each gene's range")
    ap.add_argument("--cap", type=float, default=190.0, help="peak crank torque [mNm]")
    ap.add_argument("--lift", type=float, default=21.0, help="lift capacity the bird must reach [grams]"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--power", type=float, default=0.0, help="W: minimise motoring power / this instead of peak torque")
    a = ap.parse_args()
    from codesign_flight import Space
    space = Space(a.tg, SCAL)
    rng = np.random.default_rng(a.seed)
    mean, sigma, best = np.zeros(len(LO)), a.sigma, None
    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / "es.jsonl").open("a")
    with Pool(a.pop) as pool:
        for gen in range(a.gens):
            t0 = time.time()
            Z = [mean.copy()] + [np.clip(mean + sigma * (HI - LO) * rng.normal(size=len(LO)), LO, HI) for _ in range(a.pop - 1)]
            if best is not None:
                Z[1] = np.array(best["z"])
            tgs = [write(space, z, a.out / "cands" / f"g{gen:03d}_{i:03d}", a.control) for i, z in enumerate(Z)]
            res = pool.map(one, [(tg, a.control, z[-1]) for tg, z in zip(tgs, Z)], chunksize=1)
            fit = np.array([fitness(r, a.cap, a.lift, a.power) for r in res]); order = np.argsort(-fit)
            for i in order:
                log.write(json.dumps(dict(gen=gen, i=int(i), fit=float(fit[i]), z=[float(x) for x in Z[i]], **res[i])) + "\n")
            log.flush()
            w = np.log(a.mu + 0.5) - np.log(np.arange(1, a.mu + 1)); w /= w.sum()
            mean = sum(wi * Z[i] for wi, i in zip(w, order[:a.mu]))
            sigma = max(0.04, sigma * 0.97)
            b = order[0]
            if best is None or fit[b] > best["fit"]:
                best = dict(fit=float(fit[b]), z=[float(x) for x in Z[b]], dir=str(tgs[b].parent), res=res[b])
                (a.out / "best.json").write_text(json.dumps(best, indent=1))
            p = res[b]
            print(f"gen {gen} ({time.time() - t0:.0f} s) sigma {sigma:.3f} | best {fit[b]:.3f} median {np.median(fit):.3f} fails {(fit <= FAIL).sum()} | "
                  + (f"f {p['f_hz']:.2f} Hz lift {p['cap_g']:.1f} g peak {p['peak'] * 1e3:.0f} mNm P_mot {p['P_mot']:.1f} W stroke {math.degrees(p['stroke_pp']):.0f} deg "
                     f"(net {math.degrees(p['stroke_net']):.0f}) pitch {math.degrees(p['pitch_min']):.0f}..{math.degrees(p['pitch_max']):.0f} "
                     f"cvd {p['lift_cvd']:.4f} w_std {p['w_std']:.2f} Fx {p['F'][0] * 1e3:+.0f} mN My {p['M_mNm'][1]:+.1f} mNm" if p.get("sane") else "failed")
                  + f" | all-time {best['fit']:.3f} [{Path(best['dir']).name}]", flush=True)
            print("    z: " + " ".join(f"{n.split('.')[-1]}={v:+.2f}" for n, v in zip(names, Z[b])), flush=True)
