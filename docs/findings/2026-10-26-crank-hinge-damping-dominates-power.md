---
title: ~3/4 of the free bird's crank power is the crank disk hinges' viscous damping, so hover power ~ crank speed^2
date: 2026-10-26
status: current
tags: [free-flight, design, cpu, tendons]
---

## Finding
The compiler gives every crank disk hinge `damping="0.001"` (N m s/rad) and `armature="0.0001"`
(`src/morphology/emit_mjcf.py:350`, hard-coded since the first compiler commit 15764ad; not a `.tg` key).
At hover crank speeds (38-54 rad/s) that is 4 x 0.001 x w^2 = 6-12 W, about 3/4 of the motoring
power. The aero takes ~1/5. So for the free bird, hover power is dominated by w^2, not by aerodynamics.
What lowers W/N is more lift per crank revolution (bigger stroke, better angle of attack), so the bird
hovers at a lower crank speed. Aero-only efficiency gains buy little.

## Evidence
`designs/hummer/free-hover`, CPU launch cradle (`hover.launch.release`, 12 beats, mean of the last 6),
constant crank speed, no harmonics, dt 0.13 ms. Power = mean of `qfrc_X . qvel`:

| f (Hz) | actuator | disk-hinge + tendon damper | aero (+ pitch limiter) | constraints | lift |
|---|---|---|---|---|---|
| 8.54 | 16.27 W | 11.92 W (disk hinges alone 4 x 0.001 x 53.7^2 = 11.5 W) | 3.53 W | 0.84 W | 247 mN |

The flight trim's harmonics raise motoring power to 16.5 W (73 W/N; 62-63 W/N without them).
The `opt/codesign_flight.py` campaign's gain (71.8 -> 34.7 W/N, bigger throw + lower frequency) is this
effect: its trims run at 5.2-5.4 Hz instead of 8.5 Hz.

## Consequences
- A design (or optimizer) comparing W/N is mostly comparing crank speeds. Report `P_damp` and `P_aero`
  separately when judging an aero change.
- The 0.001 is a modelling choice, not a measured motor/bearing loss (2.9 W of drag per 2.5 g motor
  at 54 rad/s is a lot). The velocity actuator (kv = 1) already damps the crank 1000x harder, so the
  hinge damping is not needed for stability. Making it a `.tg` key (default 0.001) would let a design
  state its bearing loss. Changing the default moves every golden CPU item and every W/N number.
- With the hinge damping patched to 0 on the trimmed free-hover bird, cradle power is 8.03 W (35.5 W/N) instead of
  16.54 W, and peak crank torque is 165 instead of 217 mNm (0.0001: 8.75 W).

## Status notes
Measured with the scratch scorer behind `designs/hummer/free-le-hinge` (finding `2026-10-26-le-hinge-free-bird`).
