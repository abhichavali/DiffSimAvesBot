"""sweep.py <shoulder.tg> <zero-harmonic control.tg> <pitch deg> g1 g2 ...: the cradle wrench against crank speed."""
import math, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import dtrim
from dtrim import cruise

if __name__ == "__main__":
    tg, ctl, pitch = sys.argv[1], sys.argv[2], math.radians(float(sys.argv[3]))
    gs = [float(x) for x in sys.argv[4:]]
    e_f, lat = cruise.axes(tg, ctl)
    with Pool(len(gs)) as pool:
        for g, o in zip(gs, pool.map(dtrim.run, [(tg, ctl, g, pitch, e_f, lat) for g in gs])):
            print(f"g {g:+.3f} " + (f"{o['f']:.2f} Hz | lift {(o['W'] - o['F_z']) / o['W']:.3f} W F_f {o['F_f'] * 1e3:+.1f} mN M_lat {o['M_lat']:+.3f} mNm | "
                  f"peak {o['peak'] * 1e3:.0f} mNm P_mot {o['P_mot']:.1f} W cvd {o['lift_cvd']:.4f} w_std {o['w_std']:.3f}" if o else "unstable"), flush=True)
