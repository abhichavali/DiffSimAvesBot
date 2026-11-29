"""Design trim of the mini bird at a FIXED flap frequency, without harmonics: unknowns [battery mass (g), body pitch
(rad), battery x (mm)]; residual = forward force, vertical force (weights), pitching moment (2 mNm units). Newton with
forward differences on opt/cruise/cruise.py's cradle run at v = 0. Why not frequency and harmonics, as hover.trim does:
the wingbeat is a clean period-1 orbit only in patches of frequency (sweep.py), so a frequency trim walks off it, and
at ~21 Hz the rotor inertia makes harmonics cost 17 mNm per 1% of first-harmonic depth. Weight, tilt and battery
position leave the wingbeat alone.

    DT_MS=0.02 N_CRADLE=20 N_AVG=8 python dtrim.py <shoulder.tg> <zero-harmonic control.tg> <out dir> [g] [iters]
Writes <out>/shoulder.tg (battery moved) and <out>/control.tg (K = 1, zero depths, trimmed speed and attitude).
"""
import math, os, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/cruise")]
import cruise
from hover.policy import load_flight_policy, write_flight_control
from hover.trim import attitude as rot_att

PX = re.compile(r"(payload_x\s*=\s*)([-\d.eE+]+)( mm)")
PM = re.compile(r"(payload_mass\s*=\s*)([-\d.eE+]+)( g)")


def variant(src: Path, mass_g: float, px_mm: float, d: Path, ctl: Path) -> str:
    d.mkdir(parents=True, exist_ok=True)
    text = PX.sub(lambda m: f"{m[1]}{px_mm:.6f}{m[3]}", src.read_text(), count=1)
    (d / "shoulder.tg").write_text(PM.sub(lambda m: f"{m[1]}{mass_g:.6f}{m[3]}", text, count=1))
    (d / "control.tg").write_text(ctl.read_text())
    return str(d / "shoulder.tg")


def run(job):
    tg, ctl, g, pitch, e_f, lat = job
    return cruise.run((tg, ctl, 0.0, (g, pitch, 1.0), e_f, lat))


def resid(o):
    return np.array([o["F_f"] / o["W"], o["F_z"] / o["W"], o["M_lat"] / 2.0])


if __name__ == "__main__":
    tg0, ctl, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    g = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    iters = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    fp = load_flight_policy(ctl)
    assert np.abs(fp.theta[1:]).max() == 0, "the control must carry no harmonics"
    e_f, lat = cruise.axes(str(tg0), str(ctl))
    src = tg0.read_text()
    u, steps, cap = np.array([float(PM.search(src)[2]), 0.0, float(PX.search(src)[2])]), np.array([0.3, 0.02, 1.0]), np.array([6.0, 0.15, 8.0])
    with Pool(4) as pool:
        for it in range(iters):
            U = [u] + [u + steps[j] * np.eye(3)[j] for j in range(3)]
            o = pool.map(run, [(variant(tg0, x[0], x[2], out / f"w{k}", ctl), str(ctl), g, x[1], e_f, lat) for k, x in enumerate(U)])
            if any(x is None or not x["sane"] for x in o):
                raise SystemExit(f"it{it}: unstable rollout at u {u}")
            r0 = resid(o[0])
            print(f"it{it}: {o[0]['f']:.3f} Hz battery {u[0]:.3f} g (bird {o[0]['W'] / 9.81e-3:.2f} g) pitch {math.degrees(u[1]):+.2f} deg battery x {u[2]:.2f} mm | F_f {o[0]['F_f'] * 1e3:+.2f} "
                  f"F_z {o[0]['F_z'] * 1e3:+.2f} mN M_lat {o[0]['M_lat']:+.4f} mNm | peak {o[0]['peak'] * 1e3:.0f} mNm P_mot {o[0]['P_mot']:.1f} W "
                  f"cvd {o[0]['lift_cvd']:.4f} w_std {o[0]['w_std']:.3f}", flush=True)
            if np.abs(r0).max() < 0.003:
                break
            J = np.stack([(resid(o[1 + j]) - r0) / steps[j] for j in range(3)], 1)
            u = u + np.clip(-np.linalg.solve(J, r0), -cap, cap)
    variant(tg0, u[0], u[2], out, ctl)
    a0 = fp.control.a0 * math.exp(g)
    write_flight_control(out / "control.tg", a0=a0, depth_a=np.zeros((4, 1)), depth_b=np.zeros((4, 1)),
                         attitude=rot_att(fp.attitude, tuple((u[1] * lat)[:2])), phase_lock=fp.phase_lock, bird=fp.control.bird,
                         cradle_hz=a0 / 2 / math.pi / 5.5,
                         header=f"Design trim (dtrim.py): no harmonics; the cradle carries F_f {o[0]['F_f'] * 1e3:+.2f} F_z {o[0]['F_z'] * 1e3:+.2f} mN, "
                                f"M_lat {o[0]['M_lat']:+.4f} mNm.")
    print(f"-> {out}/shoulder.tg, control.tg")
