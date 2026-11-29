"""ladder.py <dir> v1 v2 ... [--out ladder.json]: opt/cruise/cruise.py's trim ladder for the mini bird (env AXIS, DT_MS,
N_CRADLE, N_AVG, ITERS, PITCH_STEP as there). Two changes: the third trim variable alpha scales a harmonic pattern
(the control itself has no harmonics; 4% of depth per unit alpha), written to <dir>/control_pat[_<PAT>].tg, and the
pitching-moment residual is in 0.5 mNm units (5 mNm, the 0.70 m bird's, would leave this bird 0.05 mNm out of trim:
3 rad/s^2). Env PAT picks the pattern (pat.py measures each one's moment and torque cost): cos_t4 (default: the same
cosine depth on the left and right t4 cranks; the strongest moment per depth, but its nose-down sign raises the peak
crank torque by 15 mNm per 1%) or sinmix (sine depths, + on the t4 pair and - on the t1 pair: nose-down for
positive alpha, and that sign lowers the t4 peak)."""
import os
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "opt/cruise")]
import cruise
from hover.policy import load_flight_policy, write_flight_control

UNIT = 0.04


PAT = os.environ.get("PAT", "cos_t4")
KH = int(os.environ.get("KH", 1))          # harmonics in the pattern control (the pattern is first-harmonic; 3 = the hover controller's)


def pattern(d: Path) -> Path:
    fp = load_flight_policy(d / "control.tg")
    A, B = np.zeros((4, KH)), np.zeros((4, KH))                    # cranks L_t1 L_t4 R_t1 R_t4
    if PAT == "cos_t4":
        A[[1, 3], 0] = UNIT
    else:
        B[[1, 3], 0], B[[0, 2], 0] = UNIT, -UNIT
    out = d / (("control_pat" if PAT == "cos_t4" else f"control_pat_{PAT}") + ("" if KH == 1 else f"_k{KH}") + ".tg")
    if not out.exists():
        write_flight_control(out, a0=fp.control.a0, depth_a=A, depth_b=B, attitude=fp.attitude, phase_lock=fp.phase_lock,
                             bird=fp.control.bird, cradle_hz=fp.cradle_hz,
                             header=f"control.tg + the trim pattern {PAT} at {UNIT:.0%} depth: opt/cruise's alpha scales it (0 = hover).")
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1])
    cruise.resid = lambda o: np.array([o["F_f"] / o["W"], o["F_z"] / o["W"], o["M_lat"] / 0.5])
    sys.argv = [sys.argv[0], str(d / "shoulder.tg"), str(pattern(d)), *sys.argv[2:]]
    if "--u0" not in sys.argv:
        sys.argv += ["--u0", "0,0,0"]
    cruise.main()
