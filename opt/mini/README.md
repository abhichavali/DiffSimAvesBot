# opt/mini: the free bird at the planned robot's size

How `designs/hummer/free-mini` was made (finding `docs/findings/2026-11-29-free-mini-redesign.md`). CPU only. Every
tool here steps at 0.02 ms (`DT_MS=0.02`); they reuse `opt/codesign_flight.Space`, `opt/cruise/evalw.py` and
`opt/cruise/cruise.py`.

| file | what it does |
|---|---|
| `mkmini.py` | a scaled copy of `designs/hummer/free-fast` as a seed: joint and drive x0.4, a new wing mesh, pull-only tendons, a battery box |
| `var.py` | which change makes the wingbeat regular: one cradle run per `.tg` variant (damping, two-way springs, ...) |
| `es4.py` | the search: evolution strategy on the launch cradle, frequency a gene, a flapping stroke enforced |
| `es.py` | the first search (lift at a fixed frequency). It finds a rotor. Kept for the gene table and as the negative result |
| `sweep.py` | cradle wrench against flap frequency for one design |
| `dtrim.py` | trim by battery mass, body pitch and battery x at a fixed frequency, no harmonics |
| `sysid.py` | per-wingbeat model with memory (ARX) from random-input flights, and LQR controllers on it (`--ctrl` files) |
| `flychk.py` | one closed-loop flight with pushes: crank torque (optionally limited), power, stroke angle |
| `pat.py` | which steady harmonic gives a pitching moment, and at what torque cost |
| `ladder.py` | `opt/cruise/cruise.py`'s trim ladder with a harmonic pitch pattern as the third trim variable |
| `msched.py` | `opt/cruise/schedule.py` with the model with memory: build the speed schedule, fly it |
| `mkseed2.py` | `free-mini2`'s seed: `free-mini` at 0.21 m span with the crank motor's damping, rotor inertia and servo gain x0.16 |
| `lookcmp.py` | render designs side by side at rest pose, framed by bird size (the look check against free-fast) |
| `learn_memory_gain.py` | GPU: learn the gain with one wingbeat of memory through the differentiable flight |

```bash
export DT_MS=0.02 PYTHONPATH=src
python -c "import sys; sys.path.insert(0, 'opt/mini'); import mkmini; from pathlib import Path; \
  mkmini.make(Path('opt/runs_mini/seed'), wing_len=0.100, chord=0.050, total_mass=0.020, dt_ms=0.02); \
  mkmini.control(Path('opt/runs_mini/seed/control.tg'), 20.0, K=1)"      # then x10 structural / x3 pitch damping (var.py's SD, PD)
python opt/mini/es4.py --tg SEED/shoulder.tg --control SEED/control.tg --out OUT          # 92 processes, ~3 min per generation
N_CRADLE=30 N_AVG=12 python opt/mini/dtrim.py CAND/shoulder.tg CAND/control.tg D <the search's freq gene>
python opt/mini/sysid.py D                                                               # writes D/arx2_r*.npz
python opt/verify_hover.py --tg D/shoulder.tg --control D/control.tg --ctrl D/arx2_r0.02.npz --dt-ms 0.02
python opt/mini/flychk.py D arx2_r0.02.npz 120 0.2 0                                     # cranks limited to 200 mNm, no pushes
```

What does not carry over from the 0.70 m birds: `hover.trim` (its harmonic trim costs about 15 mNm of crank torque per
1% of depth at 19 Hz and moves the bird off its steady wingbeat) and `hover.lqr` (its memoryless per-wingbeat model
mispredicts the lateral motion; the crank rotors hold several times the bird's angular momentum).

Forward flight and the battery height: finding `2026-11-29-free-mini-battery-height-tradeoff`.

free-mini2 (finding `2026-12-02-free-mini2-sized-motor`): `mkseed2.py`, then `dtrim.py`, then `KICK_SCALE=0.1 U_STD=0.002 sysid.py D 600 6`;
ladders and schedules as above with `SYSID_BEATS=6` and one trim pattern per schedule. `es4.py --power W` minimises motoring power instead
of peak torque; check any result in free flight, the cradle score alone overfits.
