"""pat.py <dir>: which steady crank-speed harmonic gives the mini bird a pitching moment? free-mini's control has no
harmonics, so opt/cruise/cruise.py's third trim variable (the scale alpha of the control's depths) does nothing on it.
One cradle run at hover per symmetric first-harmonic pattern (the same depth on the left and right crank of a pair:
sine or cosine, the t1 pair or the t4 pair), at +-DEPTH, and a sweep of the crank speed g. Prints each pattern's
effect on forward force, vertical force, pitching moment and peak crank torque per 1% of depth, and writes
<dir>/pat_<name>.tg, the control with that pattern at 1% depth (alpha = depth in %)."""
import math, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/cruise")]
import cruise
from hover.policy import load_flight_policy, write_flight_control

DEPTH = 2.0                       # % of the crank speed
PATTERNS = {"sin_t1": ("b", (0, 2)), "sin_t4": ("b", (1, 3)), "cos_t1": ("a", (0, 2)), "cos_t4": ("a", (1, 3))}   # cranks L_t1 L_t4 R_t1 R_t4


def write(d: Path, name: str) -> Path:
    fp = load_flight_policy(d / "control.tg")
    A, B = np.zeros((4, 1)), np.zeros((4, 1))
    kind, cranks = PATTERNS[name]
    (A if kind == "a" else B)[list(cranks), 0] = 0.01
    out = d / f"pat_{name}.tg"
    write_flight_control(out, a0=fp.control.a0, depth_a=A, depth_b=B, attitude=fp.attitude, phase_lock=fp.phase_lock, bird=fp.control.bird,
                         cradle_hz=fp.cradle_hz, header=f"{d.name}/control.tg + the trim pattern {name} at 1% depth: opt/cruise/cruise.py's alpha = its depth in %.")
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1]); tg = str(d / "shoulder.tg")
    e_f, lat = cruise.axes(tg, str(d / "control.tg"))
    jobs, tags = [(tg, str(d / "control.tg"), 0.0, (0.0, 0.0, 0.0), e_f, lat)], ["hover"]
    for name in PATTERNS:
        ctl = str(write(d, name))
        for sg in (1, -1):
            jobs.append((tg, ctl, 0.0, (0.0, 0.0, sg * DEPTH), e_f, lat)); tags.append(f"{name} {sg * DEPTH:+g}%")
    for g in (-0.10, -0.05, 0.05, 0.10, 0.15, 0.20):
        jobs.append((tg, str(d / "control.tg"), 0.0, (g, 0.0, 0.0), e_f, lat)); tags.append(f"g {g:+.2f}")
    with Pool(len(jobs)) as pool:
        res = pool.map(cruise.run, jobs, chunksize=1)
    row = lambda o: (f"f {o['f']:.2f} Hz F_f {o['F_f'] * 1e3:+7.2f} F_z {o['F_z'] * 1e3:+7.2f} mN M_lat {o['M_lat']:+7.3f} mNm peak {o['peak'] * 1e3:4.0f} mNm "
                     f"P {o['P_mot']:.1f} W cvd {o['lift_cvd']:.4f} w_std {o['w_std']:.3f}") if o else "unstable"
    for t, o in zip(tags, res):
        print(f"{t:14s} {row(o)}", flush=True)
    print("per 1% of depth (central difference): d F_f, d F_z [mN], d M_lat [mNm], d peak [mNm]")
    for i, name in enumerate(PATTERNS):
        p, m = res[1 + 2 * i], res[2 + 2 * i]
        if p and m:
            print(f"  {name}: {(p['F_f'] - m['F_f']) * 1e3 / (2 * DEPTH):+.2f} {(p['F_z'] - m['F_z']) * 1e3 / (2 * DEPTH):+.2f} {(p['M_lat'] - m['M_lat']) / (2 * DEPTH):+.4f} "
                  f"{(max(p['peak'], m['peak']) - res[0]['peak']) * 1e3 / DEPTH:+.1f}")
