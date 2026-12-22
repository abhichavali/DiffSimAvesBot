---
title: A shape that tips over slowly by itself at 5 m/s (free-mini4) is what makes 5 m/s flight recover from pushes; tuning the controller did not
date: 2026-12-22
status: current
tags: [free-flight, design, codesign, cpu]
---

## Finding
`designs/hummer/free-mini4` flies from hover to 5 m/s and back, moves sideways, up and down in hover, at 3 and at 5 m/s, and recovers
three times the verify pushes at all three speeds. Its tendons are strings (`slack_damping = false`), so they never push.

Earlier shapes with string tendons hovered well but lost pushes at 5 m/s, and no controller tuning fixed it. The cause was the shape:
without control, a small nudge at 5 m/s grew 1.57 times per wingbeat. `vec_search.py` now charges for that growth
(`vec.growth`, limit `GROWTH = 1.15`). free-mini4 grows 1.23 times per wingbeat, and it recovered every 5 m/s push before any tuning.

## Evidence
CPU, Euler, 0.02 ms, contacts off, true state (no sensor noise). 36.1 g with 24.4 g of battery and electronics, up to 0.27 m tip to tip.

| speed | flap | motoring power | peak crank torque |
|---|---|---|---|
| hover | 27.7 Hz | 8.1 W | 56 mNm |
| 5 m/s | 24.6 Hz | 7.5 W | 51 mNm |

| flight | largest path error | at the end | largest attitude error |
|---|---|---|---|
| 0 -> 5 -> 0 m/s at 1.5 m/s^2 | 0.67 m | 0.07 m | 8 deg |
| 0 -> 5 -> 0 m/s at 2.5 m/s^2 | 0.97 m | 0.49 m | 14 deg |
| side, up, down in hover / at 3 / at 5 m/s | 0.30 / 0.54 / 1.46 m | 0.06 / 0.11 / 0.89 m | 11 / 11 / 13 deg |
| 3x pushes in hover / at 3 / at 5 m/s | 0.20 / 0.17 / 0.32 m | 0.13 / 0.08 / 0.30 m | 13 / 24 / 18 deg |

- All 16 flights hold at 0.01 ms too, with path errors within 0.06 m of these. Peak torque never passes 74 mNm.
- Hover lift peaks at 1.24 times the weight, near 31 Hz. Above that the stroke shrinks and the lift falls.
- `keep` leaves a share of each wingbeat's correction in the trim, so the bird adapts in flight. A share of 0.08 on the flap rate and 0.006 on
  the other inputs flies wings 10% too heavy or too light and a battery 2 mm off. With 0.015 on all inputs it loses the side, up and down moves at 5 m/s.

Limits:
- 2.8 g more payload or wings 30% off their mass lose the 5 m/s flight with this controller. With the battery re-balanced and a new trim and gain, the bird
  with 2.8 g more (38.9 g, 8.7 W) flies 0-5-0 and takes all the pushes, but loses side moves at 3 and 5 m/s; its lift peaks at 1.16 times its weight.
- On random flights (four legs at 0-5 m/s with side and vertical speed, and three pushes of up to 3 times the verify size) it survives 71 of 80; 33 of 40 with wings 10%
  off their mass, and 29 of 40 with 1.5 g more or less payload. With 1 g too much it sinks 2.3 m below the path in 0-5-0, and with 1.5 g more than 3 m (finding
  `2026-12-22-learned-vs-finite-difference-gain`). Weigh the bird and re-trim before it flies fast.
- `opt/mini/realism.py` still fails 7 checks in hover and 6 at 5 m/s: 4 tendon pairs cross, 25% of the hover lift is above the polar's
  largest force coefficient, and in hover the crank torque is 1.20 times what the assumed 3 g motor holds continuously (it passes at 5 m/s).
- 36.1 g is above the 20-30 g target.

Tried and dropped:
- A height error that also moves the flap rate (an integrator on height): it lost 9 or 10 of 11 flights at every setting tried.
- One adaptation share for all inputs: 0.03 loses the 0-5-0 flight and the side, up and down moves at 5 m/s.

## Consequences
- Judge a shape at its top speed with the controller off. The growth of a nudge over 8 wingbeats predicts whether a controller can hold it;
  use the largest drift, not the ratio of the last two wingbeats, which an oscillation fools.
- Start new target-size work from free-mini4. free-mini3's tendon dampers push when slack; free-mini4's do not.

```bash
HOVER_FAST=1 python opt/mini/vec.py fly designs/hummer/free-mini4 --route "5,0,0:60 0,0,0:60"
```
