---
title: The free bird cruises at 5 m/s in closed loop on CPU (designs/hummer/free-fast) at 170 mNm smooth peak crank torque; the earlier "aperiodic above 3 m/s" was the CPU trim's Newton, not the bird
date: 2026-11-01
status: current
tags: [free-flight, design, aero, cpu, codesign]
---

## Finding
`designs/hummer/free-fast` (GPU co-design run pk4 candidate #2: free-lowtorque with small geometry moves, same wing
and tendons) trims on the moving launch cradle from hover to 5.5 m/s and flies 120-wingbeat closed-loop cruises
(per-wingbeat LQR around each trim, `opt/cruise/cruise_fly.py`) at 3.5, 4.0, 4.5 and 5.0 m/s on CPU, with and without
pushes. It hovers at 5.89 Hz, 8.57 W, smooth peak crank torque 123 mNm (free-hover: 8.54 Hz, 16.7 W, 220-265 mNm; its
command policy tops out at 0.75 m/s).

- Speed comes from crank speed: the trim keeps the body ~90 deg nose-down (relative to the hover attitude) from
  4.5 m/s and raises the flap frequency 5.9 -> 9.2 Hz at 5 m/s. The crank linkage fixes the stroke amplitude, so tip
  speed scales with frequency (hover mean wingtip speed 5.46 m/s, `opt/cruise/tipspeed.py`): the trims hold the advance
  ratio U / tip speed near 0.55-0.65 from 3 to 5 m/s.
- Peak crank torque barely rises (147 mNm hover cradle -> 171 at 5 m/s): the rise is about the disk hinges' viscous
  damping torque (0.001 x omega: 37 -> 58 mNm). Power rises 8.5 -> 18.4 W at 5 m/s (75% hinge damping), 31.8 W at
  5.5 m/s (12.45 Hz, 190 mNm): past 5 m/s the frequency, and so the power, climb steeply.
- The CPU trims at dt 0.065 and 0.04 ms (24-beat cradle) agree within 1% in power and peak, and the device trims of
  `opt/codesign_flight.py` (dt 0.08, 16 beats) within 1-2%: the device result was not optimistic.
- Why last week's ladder stopped at 3.0-3.5 m/s: with an 8-beat average the cradle's mean force is noisy above
  ~3 m/s (lift spread 2-8%), the finite-difference Newton (full pitch steps, 5 iterations) wanders and the run is
  scored "aperiodic". With `N_AVG=16 ITERS=8 PITCH_STEP=0.1` the same points converge.

## Evidence
CPU ladder from the design's own files (`opt/cruise/cruise.py designs/hummer/free-fast/{shoulder,control}.tg 2.0 2.5 ...
5.5 --u0 -0.054,57.2,-0.23` with `DT_MS=0.065 N_CRADLE=24 N_AVG=16 ITERS=8 PITCH_STEP=0.1`; saved as
`designs/hummer/free-fast/cruise_trims.json`; the same ladder at 0.04 ms in brackets):

| v m/s | f Hz | body pitch deg | P W | cradle peak mNm | lift spread | body-rate spread rad/s |
|---|---|---|---|---|---|---|
| 2.0 | 5.55 | 56 | 8.01 | 147 | 0.5% | 0.03 |
| 3.0 | 5.77 | 71 | 8.64 | 151 | 1.4% | 0.03 |
| 3.5 | 6.13 | 77 | 9.53 [9.66] | 155 [155] | 2.9% | 0.06 |
| 4.0 | 6.77 | 83 | 11.15 [11.12] | 159 [158] | 3.6% | 0.08 |
| 4.5 | 7.80 | 86 | 13.98 [13.72] | 168 [167] | 9.3% | 0.27 |
| 5.0 | 9.21 | 89 | 18.48 [18.37] | 171 [170] | 2.7% | 0.07 |
| 5.25 | 10.42 | 90 | 22.93 | 173 | 2.0% | 0.06 |
| 5.5 | 12.42 | 90 | 31.67 | 190 | 0.8% | 0.02 |

free-lowtorque under the same Newton: periodic trims to 2.5 m/s (7.85 W, 158 mNm; the old ladder stopped at 2.25),
aperiodic at 3.0 (lift spread 21%, body-rate spread 0.37), tumbling at 3.5. So the co-design's geometry moves, not
only the Newton fix, carry free-fast past 3 m/s.

Closed loop, 120 wingbeats (pushes: 0.3 m/s side + forward at wingbeat 30, 2 rad/s roll + pitch at 60):

| v m/s | dt ms | distance m | tilt max deg (pushed) | tracking error mm (pushed) | P W | smooth peak mNm (pushed) |
|---|---|---|---|---|---|---|
| 0 (hover) | 0.13 / 0.065 | - | 0.5 (7.4) | 17 (52) | 8.57 | 123 (146-150) |
| 3.5 | 0.065 | 68 | 1.0 (3.3) | 14 (66) | 9.55 | 157 (175) |
| 4.0 | 0.065 | 71 | 1.3 (3.2) | 5 (56) | 11.14 | 159 (184) |
| 4.5 | 0.065 | 69 | 3.6 (3.6) | 42 (91) | 13.99 | 174 (203) |
| 5.0 | 0.065 | 65 | 0.7 (3.5) | 12 (47) | 18.46 | 171 (231) |
| 5.0 | 0.04 | 65 | 0.5 (3.6) | 11 (44) | 18.35 | 170 (234) |

Rows 3.5-5.0 fly the pk4 #2 device trim's ladder (`opt/runs_cf/pk4/cands/00002`, gitignored); from the committed files
the 5 m/s flight repeats to the mm: `DT_MS=0.065 opt/cruise/cruise_fly.py designs/hummer/free-fast/shoulder.tg
designs/hummer/free-fast/control.tg designs/hummer/free-fast/cruise_trims.json 5.0` -> 65 m, 18.46 W, 171 mNm (235 pushed).

Hover policy (`designs/hummer/free-fast/control.tg`: `hover.trim`, `hover.lqr --rigid-rotation`, `opt/distill_hover.py`):
`opt/verify_hover.py` flies 120 wingbeats at dt 0.10 / 0.13 / 0.16 and 400 at 0.13 with and without pushes (tilt
<= 0.3 deg, 4.0 deg pushed, position within 13-40 mm); `opt/push_sweep.py`: all 19 pushes RECOVERED.

## Consequences
- 5 m/s is reachable in this model at well under free-hover's peak crank torque; cost is power (2.2x hover at
  5 m/s). Lower hinge damping (`emit_mjcf.py` hard-codes 0.001; finding `2026-10-26-crank-hinge-damping-dominates-power`)
  would cut both the peak and the power at speed the most: it is a model question, not a design knob.
- Score fast trims with >= 16-beat averages and damped Newton steps; a trim that "fails" with the default may exist.
- Cruise ladders must warm-start up from slow speeds: a cold start at 3+ m/s diverges (86 deg, aperiodic).
- `opt/codesign_flight.py` needs `--g-max` ~0.8 and `--tilt-max-deg` > 90 to see these speeds (defaults cap ~4 m/s).

## Status notes
Negative result, GPU co-design around free-fast (`opt/codesign_flight.py --objective envelope_peak --g-max 0.8 --tilt-max-deg 100
--w-std-max 0.3`, ladder to 5.5 m/s, run pk5, one generation in 1 h 56 min on a 5090; `opt/cruise/box_pk5.sh`): every
candidate's device ladder ended at <= 4.5 m/s, the base itself at 3.5 m/s. free-fast's 4.25-4.75 m/s band is only marginally
periodic on CPU (body-rate spread 0.19-0.27) and the 16-beat device cradle is noisier, so the 0.3 gate cuts the ladder there.
A rerun needs a looser gate (or 24+ beats) in that band. Best of that generation: #90 4.5 m/s at 180 mNm, #73 4.0 m/s at
171 mNm (archive kept locally in the gitignored `opt/runs_cf/box58724168/`).
The flights above start at speed from a moving launch cradle; free-fast now also flies from hover to 5 m/s and back
under a speed-scheduled LQR (`cruise.tg`, finding `2026-11-02-free-fast-hover-to-cruise`).
The aero polar is the Sane-Dickinson fruit-fly fit; the body has no drag.
