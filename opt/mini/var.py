"""var.py <shoulder.tg> <control.tg> <out dir>: what makes the mini bird's wingbeat irregular? One cradle run per
variant of the .tg (text substitutions), 40 beats, the last 20 scored: lift, peak torque, beat-to-beat lift spread
(cvd) and body-rate spread (w_std; ~0.1 rad/s on a period-1 orbit)."""
import math, re, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import dtrim
from dtrim import cruise

num = lambda key, f: (re.compile(rf"({key}\s*[:=]\s*)([-\d.eE+]+)"), lambda m: f"{m[1]}{float(m[2]) * f:.8g}")
SD, MD, PD, PK = "defaults {[^}]*damping", "tendon_damping", r"pitch:\n(?:.*\n)*?\s*damping", r"pitch:\n(?:.*\n)*?\s*stiffness"
TWO = (re.compile(r"\n\s*pull_only = true"), "")
VARIANTS = {"base": [], "struct damping x3": [num(SD, 3)], "struct damping x10": [num(SD, 10)], "struct damping x30": [num(SD, 30)],
            "struct damping x100": [num(SD, 100)], "two-way springs": [TWO], "two-way + struct x10": [TWO, num(SD, 10)],
            "motor tendon damping x0.3": [num(MD, 0.3)], "motor tendon damping x3": [num(MD, 3)],
            "pitch damping x3": [num(PD, 3)], "pitch damping x10": [num(PD, 10)], "pitch stiffness x2": [num(PK, 2)],
            "struct x10 + pitch damping x3": [num(SD, 10), num(PD, 3)], "struct x30 + motor x3": [num(SD, 30), num(MD, 3)]}

if len(sys.argv) > 5 and sys.argv[5] == "grid":         # structural tendon damping x pitch hinge damping
    VARIANTS = {f"struct x{a:g} + pitch damping x{b:g}": [num(SD, a), num(PD, b)] for a in (5, 10, 20, 40) for b in (2, 3, 4.5, 6)}

if __name__ == "__main__":
    src, ctl, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pitch = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    e_f, lat = cruise.axes(str(src), str(ctl))
    jobs = []
    for i, (name, subs) in enumerate(VARIANTS.items()):
        text = src.read_text()
        for rx, rep in subs:
            text, n = rx.subn(rep, text, count=1)
            assert n == 1, (name, rx.pattern)
        d = out / f"v{i:02d}"; d.mkdir(parents=True, exist_ok=True)
        (d / "shoulder.tg").write_text(text); (d / "control.tg").write_text(ctl.read_text())
        jobs.append((str(d / "shoulder.tg"), str(ctl), 0.0, math.radians(pitch), e_f, lat))
    with Pool(len(jobs)) as pool:
        for (name, _), d, o in zip(VARIANTS.items(), jobs, pool.map(dtrim.run, jobs, chunksize=1)):
            print(f"{Path(d[0]).parent.name} {name:30s} " + (f"lift {(o['W'] - o['F_z']) / o['W']:.3f} W F_f {o['F_f'] * 1e3:+6.1f} mN M_lat {o['M_lat']:+.3f} mNm | "
                  f"peak {o['peak'] * 1e3:.0f} mNm P_mot {o['P_mot']:.1f} W cvd {o['lift_cvd']:.4f} w_std {o['w_std']:.3f}" if o else "unstable"), flush=True)
