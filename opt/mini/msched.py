"""Speed-scheduled flight of the mini bird: opt/cruise/schedule.py with the per-wingbeat model with memory.

    DT_MS=0.02 python opt/mini/msched.py build <dir> <ladder.json>[:<pattern control.tg>]... --out <dir>/sched.npz [--limit 0.4] [--trials 240]
    DT_MS=0.02 python opt/mini/msched.py fly <dir>/shoulder.tg <dir>/control_pat.tg <dir>/sched.npz --v 1.5 --limit 0.4 [schedule.py fly's flags]

build: for every trimmed ladder entry (ladder.py; its pattern control defaults to <dir>/control_pat.tg, and ladders may
use different patterns: each row stores its own theta) whose tethered peak crank torque is under --limit, write the flight
control at that speed, identify the ARX model with one wingbeat of memory around its moving-cradle release (sysid.py)
and store the LQR gain on the stacked state [x, x_prev, u_prev] (8 x 32) in schedule.py's table format. fly:
schedule.py's flight with hover.cruise.Cruise replaced by one that keeps x_prev and u_prev.
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/cruise"), str(Path(__file__).resolve().parent)]
import cruise, cruise_fly, schedule, sysid
from hover import lqr as Q
from hover.cruise import Cruise
from hover.policy import load_flight_policy

U_MAX = 0.15


class MemCruise(Cruise):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.x_prev, self.u_prev = np.zeros(12), None

    def at(self, vel) -> dict:
        o = super().at(vel)                              # each row has its own harmonic pattern: theta is tabulated
        line = self.lines[1 if vel[1] else 0]
        grid = self.t["v"][line]; v = vel[1] if vel[1] else vel[0]
        i = int(np.clip(np.searchsorted(grid, v) - 1, 0, len(grid) - 2))
        w = float(np.clip((v - grid[i]) / (grid[i + 1] - grid[i]), 0, 1))
        o["theta"] = (1 - w) * self.t["theta"][line[i]] + w * self.t["theta"][line[i + 1]]
        return o

    def __call__(self, bird, d, com_ref, closed=True):
        o = self.at(self.vel)
        x = schedule.L.strobe(bird, d, com_ref, o["q_ref"]) - o["x_orbit"]
        x[:3] -= self.p_ref
        if self.u_prev is None:
            self.u_prev = np.zeros(o["K"].shape[0])
        u = np.clip(-o["K"] @ np.concatenate([x, self.x_prev, self.u_prev]), -U_MAX, U_MAX) if closed else 0 * self.u_prev
        self.x_prev, self.u_prev = x, u
        return o["theta"] + np.r_[0.0, u], x


def init(tg, ctl, v_vec, cradle_hz):
    cruise_fly.init(tg, ctl, v_vec, cradle_hz)
    Q._W["v_T"] = np.asarray(v_vec) * 2 * np.pi / Q._W["bird"].omega


def build(argv):
    out, limit, trials, r = Path(argv[argv.index("--out") + 1]), 0.4, 240, 0.02
    if "--limit" in argv:
        limit = float(argv[argv.index("--limit") + 1])
    if "--trials" in argv:
        trials = int(argv[argv.index("--trials") + 1])
    d = Path(argv[0]); tg = str(d / "shoulder.tg")
    pat0 = argv[argv.index("--control") + 1] if "--control" in argv else str(d / "control_pat.tg")
    lad = {(0, 0.0): dict(v=0.0, axis="f", g=0.0, pitch_deg=0.0, alpha=0.0, ok=True, peak=float("inf"), ctl0=pat0)}   # plain hover, unless a ladder trims v = 0
    for p in argv[1:]:
        name, _, pat = p.partition(":")
        if name.endswith(".json"):
            for e in json.loads(Path(name).read_text()):
                key = (int(e.get("axis", "f") == "z"), round(e["v"], 4))       # several ladders: keep the lower peak torque
                if e["ok"] and e["peak"] <= limit and (key not in lad or e["peak"] < lad[key]["peak"]):
                    lad[key] = dict(e, ctl0=pat or pat0)
    axes = cruise.axes(tg, pat0)
    rows = []
    for ax, v in sorted(lad):
        e = lad[ax, v]
        ctl = out.parent / f"{out.stem}_tg" / f"cruise_{'fz'[ax]}{v:.2f}.tg"
        v_vec, f = cruise_fly.write_trim(tg, e["ctl0"], e, ctl, axes)
        theta = load_flight_policy(Path(e["ctl0"])).theta * e["alpha"]; theta[0] = e["g"]
        with Pool(min(trials, os.cpu_count() - 2), initializer=init, initargs=(tg, str(ctl), v_vec, f / 5.5)) as pool:
            data = [x for x in pool.map(sysid.trial, [(s, int(os.environ.get("SYSID_BEATS", 8))) for s in range(trials)], chunksize=1) if x is not None]
            q_ref, x_orbit = pool.apply(cruise_fly._orbit, (None,))
        nu = data[0][1].shape[1]; cut = int(0.8 * len(data))
        W = sysid.fit(data[:cut], 2); Phi, Y = sysid.regress(data[cut:], 2)
        err = np.sqrt(((Y - Phi @ W.T)[:, 3:] ** 2).mean() / ((Y - Phi[:, :12])[:, 3:] ** 2).mean())
        c, rho = sysid.controller(sysid.fit(data, 2), 2, nu, r)
        print(f"{'fz'[ax]} {v:+.2f} m/s f {f:.2f} Hz pitch {e['pitch_deg']:+.1f} deg alpha {e['alpha']:+.2f} peak {e['peak'] * 1e3:.0f} mNm: {len(data)} flights, "
              f"held-out one-step error {err:.3f}, closed-loop |eig| {rho:.3f}", flush=True)
        rows.append(dict(axis=ax, v=v, g=e["g"], alpha=e["alpha"], pitch=e["pitch_deg"], f=f, q_ref=q_ref, x_orbit=x_orbit, K=c["K"], theta=theta))
        np.savez(out, e_f=axes[0], dt_ms=schedule.DT, **{k: np.array([row[k] for row in rows]) for k in rows[0]})


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2:])
    else:
        schedule.Cruise = MemCruise
        schedule.main()
