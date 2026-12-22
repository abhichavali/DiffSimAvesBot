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
| `vec.py` | force-vectored flight: trim it up the speeds, identify it, build its schedule, fly it (below) |
| `vec_search.py` | shape search over the whole speed range (below) |
| `realism.py` | is a design physically credible: PASS / FAIL lines (below) |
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
mispredicts the lateral motion; one wingbeat of memory fixes it). The rotor's `armature` is not the reason: in MuJoCo it
slows the crank but adds no angular momentum to the body.

**Read this first:** `free-mini`, `free-mini2` and `free-mini2-codesign` were made on physics that a later audit found
wrong (finding `2026-12-21-mini-physics-audit`). Their wings pass through each other. Turn on the corrected keys for a
new design (the `add-or-edit-design` skill).

Forward flight and the battery height: finding `2026-11-29-free-mini-battery-height-tradeoff`.

free-mini2 (finding `2026-12-02-free-mini2-sized-motor`): `mkseed2.py`, then `dtrim.py`, then `KICK_SCALE=0.1 U_STD=0.002 sysid.py D 600 6`;
ladders and schedules as above with `SYSID_BEATS=6` and one trim pattern per schedule. `es4.py --power W` minimises motoring power instead
of peak torque; check any result in free flight, the cradle score alone overfits.

## Force-vectored flight (`vec.py`)

Each wingbeat sets the flap rate, a speed ripple per crank and a phase offset per crank (`src/hover/vector.py`). Equal
inputs left and right set the forward force, the lift and the pitching moment. Opposite inputs set the side force, roll
and yaw. `designs/hummer/free-mini3` is flown this way (finding `2026-12-21-free-mini3-force-vectored-flight`).

The drive eases every change (flap rate, ripple, offsets) in over the wingbeat. As a step, 0.05 more in the `a`
coefficients costs 963 mNm of crank torque on `free-mini2-codesign`. Eased, the peak is 68 mNm (62 without a change). Only a
vectored control is eased, one whose input has the four phase offsets. Every other flight control still steps.

```bash
python opt/mini/vec.py ladder D 0,0.5                       # trims -> D/vec_ladder.json
python opt/mini/vec.py build D                              # finite differences, maneuver commands and LQR per speed -> D/vec_sched.npz
python opt/mini/vec.py tune D --gens 15                     # its feedback weights on simulated flights, ~1 min a generation
python opt/mini/vec.py tune D --random 32 --pop 32 --gens 45 --out D/vec_sched_random.npz   # the same on random flights with weight errors
python opt/mini/vec.py random D --n 40                      # survivors of random routes with pushes: as modelled, wings 10% and payload 6% off; ~3 min
python opt/mini/vec.py fly D --route "0.3,0,0:5 0,0,0:5"    # forward,left,up m/s : wingbeats held
```

`D` holds a `shoulder.tg` and a `control.tg` with `hover_attitude`; the files are written into it. `NP` sets the number of
processes. `ladder` prints `clear a/b/c mm`, the smallest gaps: a = wing to midplane, b = wing to battery box, c = between the
rigid parts of the left joint that move against each other (struts, crank disks, crank arms), from them to the payload's boxes, and
from the left crank arms to the right cranks. Negative means overlap. c does not check tendons or the wing. The search also charges for a
motor tendon through its own disk and for how deep tendons pass through each other.

`tune --random N` adds N random flights to the six fixed ones: four legs from hover, three pushes of up to 3x, wings up to 15% and payload up to 7%
off. Every generation draws new ones, so the result is the search's mean, written after every generation. `vec.py random` flies others, never seen in tuning. The same command goes on after a stop.
A generation of 32 candidates (1,216 flights) takes 3.5 min on 44 cores of an EPYC 9B14, about 20 min on a laptop.

## Shape search (`vec_search.py`)

`vec_search.py` searches the shape for the whole speed range: a separable CMA-ES (it adapts one
variance per gene) over the strut, crank, hinge, wing-size and tendon genes. It trims every candidate at each speed (flap rate and body pitch), puts the battery where it best cancels the
pitching moments, and adds up power, torque, clearances and the moments left. The base design needs a battery box, the
corrected physics keys, and explicit `mass` and pitch `rest` lines in its `wing` block. `--start` takes the genes, trims
and battery position from an earlier `best/info.json`. With `placement.board_mass` set, the balance also places the flight
board above the wings, which cancels the pitching moment at every speed. `OUT/best/` holds the best design at the battery position it was
flown with (`pay`); its cost is for the position `pay2` in `info.json`. Re-trim it with `vec.py ladder` and
run `realism.py` before you trust it: every limit in the cost is soft, and hover is measured on 13 cradle wingbeats (22 at
forward speeds).

What the cost charges for beyond power and torque, and why. free-mini3 is the measure: its controller holds it up to 5 m/s.

- **Spare lift** (`LIFT`): the hover trim is flown again 10% faster and should then lift 1.2x the weight. free-mini3 reaches 1.09x.
- **Tipping over** (`GROWTH`, `vec.growth`): at the top speed the bird flies 8 wingbeats with no feedback after a small nudge of its nose.
  A 36 g shape drifted 37x the nudge at 5 m/s and lost its pushes there under a tuned gain; other shapes swing back by themselves (2-3x).
- **Sideslip** (`SLIP`, `SLIP_ROLL`): the forward trims are flown again while slipping sideways at 0.5 m/s. A 28.5 g shape with 1.23x lift trimmed
  at every speed but turned away from the slip (-1.8 to -2.6 mNm per N of weight, free-mini3 +0.4 to +0.5) and rolled twice as hard. No
  controller we tuned kept it up above about 3 m/s.
- **Tendon crossings** (`CROSSING`), a tendon through its own motor (`own`), and the pitching moment left after the boxes are placed (`moment_cost`).

There is no charge for how fast the nose runs away. The pitching moment of a gust, and the growth per wingbeat worked out from it, are no
better on free-mini3 than on a shape that is lost, and a shape that looked worse on both flies. A shape with a low cost, or a controller with a low tuning
cost, may still not fly. Fly it.

```bash
python opt/mini/vec_search.py --base D --self-check          # under a second
python opt/mini/vec_search.py --base D --out OUT --procs 4 --pop 24 --gens 400 --speeds 0 2.5 5 --speed-weights 1.5 1 1
```

`keep` (hover.vector's `FLIGHT`, a gene of `tune`) leaves a share of each wingbeat's correction in the trim. Without it the feedback can hold a wrong trim only
with a lasting error, and its position error is capped, so a bird that is heavier than its table sinks for good. A 36 g bird with 2.8 g more payload sank out of
the 0-5-0 flight at `keep` 0 and flew it at 0.02. More than about 0.05 tips it over. `keep` can also be 13 numbers, one per input: only the flap rate takes a
large share safely (`free-mini4`: 0.08 there, 0.006 on the ripples and offsets; 0.015 on all of them loses side moves at 5 m/s).

## On a GPU (`vec_gpu.py`, `vec_learn.py`)

`hover.mjx_vector` flies the same wingbeats on MJX: in x64 it matches the CPU loop to 5e-11 (`tests/test_mjx_vector.py`).
`vec_gpu.py` is `vec.py tune` on it. Every candidate also flies birds whose wings or payload weigh 5-20% more or less than the
controller was made for. It pays only for thousands of flights at once: a flight is half a million steps in a row, and an RTX 5090 flies 226 wingbeats/s with 512
flights, 883 with 4,096 and 1,271 with 8,192, against 1,900 for `vec.py tune` on 46 CPU cores. `D/vec_sched.npz` needs its identification flights (`X`, `U`); `designs/hummer/free-mini3` leaves them out.

```bash
.venv/bin/python opt/mini/vec_gpu.py D --pop 64 --gens 60 --out D/vec_sched_robust.npz
.venv/bin/python opt/mini/vec_gpu.py D --random 32 --pop 32 --gens 80 --beats 300 --out OUT/sched.npz    # vec.py tune --random; goes on after a stop
.venv/bin/python opt/mini/vec_gpu.py D --pop 2 --gens 1 --beats 2        # does it run?
.venv/bin/python opt/mini/vec_learn.py D --v 0 --check                   # the learned gain's gradient against flights (CPU, ~1 min)
.venv/bin/python opt/mini/vec_learn.py D --v 0 --out OUT                 # learn the gain at one speed from zero (GPU)
.venv/bin/python opt/mini/vec_learn.py D --v 0 --out OUT --cpu --batch 4  # the same on the CPU, NP processes
```

`vec_learn.py` learns the feedback gain itself, by gradient descent through the flight (forward mode, 136 free entries; `--cols 34` adds the memory of the last inputs, 221). It has the form of
`vec.py`'s LQR gain and is scored on the same cost, so the two can be compared directly. It holds one speed.
On an A40 a step takes about 60 s for 16 flights of 4 wingbeats with all 221 entries (`delta-jobs` skill). `--cpu` takes central differences of `fast.c` flights
instead, two entries per flight (one of the fore-aft motion, one of the sideways motion: on two flights the gradient pointed the same way to 0.994 and 0.999).
A step for 4 flights of 2 wingbeats takes about 10 s on 5 busy cores. The same command goes on from the last step after an interruption.

Steady flight alone teaches a gain that takes pushes but loses the bird when the speed changes. `--moves` (with `--cpu`) starts every flight with a change of
the commanded velocity, up to 1 m/s forward, 0.5 sideways and 0.25 up or down, flown under the schedule's own `lead`, `kv` and `keep`, and validates on 64
wingbeats. Learn in steady flight first, then go on with moves (`wingbeats:steps:learning rate`):

```bash
.venv/bin/python opt/mini/vec_learn.py D --v 3 --cpu --batch 4 --out A
.venv/bin/python opt/mini/vec_learn.py D --v 3 --cpu --moves --batch 4 --init A/gain.npz --schedule 24:8:.01 48:14:.005 --out B    # ~30 min on 7 cores
```

`vec.py tune` also takes a schedule of learned gains. Put them in its `K0` (speeds, 13, 34), with `keep0` the 13 shares of `keep` and `tune` = 24 zeros and a 1
(or a tuned schedule's last 8 numbers after 17 zeros): it then scales the rows and columns of `K0` where it would solve the LQR again.
The learning cost does not see a slow drift: judge a learned gain on whole flights (finding `2026-12-22-learned-vs-finite-difference-gain`).

## Is it credible? (`realism.py`)

`realism.py` flies one trim on the cradle and prints PASS or FAIL for the stroke, both half-strokes, the energy balance, the
tendons, the motors, the inertias, the time step and every clearance. It exits with 1 if anything fails. The trim is the row
for `--v` in `D/vec_ladder.json`, or `--u`, or the control's own hover. It takes about 30 s. `free-mini2` fails it: its
wings overlap, and nearly all its lift comes from one half-stroke. Its added-mass line does not know that `free-mini3`'s wing mass
already includes the air it carries.

```bash
python opt/mini/realism.py D --v 0
```

## The C step loop (`HOVER_FAST=1`)

`HOVER_FAST=1` runs the free-flight step loop in C (`src/hover/fast.c`, built on first use into `build/hover_fast/`).
It took 6 to 9 times less CPU time than Python in a quick check. The Python loop stays the reference, and
`tests/test_hover_fast.py` compares the two. It has no unsteady aero. A tool that hooks `Drive.step` sees no steps in this
mode; add a function to `hover.launch.SINKS` instead, as `flychk.py` does. `vec.py` turns it on by itself.

```bash
HOVER_FAST=1 python opt/mini/flychk.py D hover_arx.npz 40 0.4 1
```
