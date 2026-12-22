---
title: On corrected physics a 28.5 g, 0.23 m bird (free-mini3) flies hover to 5 m/s and back by force vectoring, with 9% spare lift
date: 2026-12-21
status: current
tags: [free-flight, design, codesign, cpu, aero]
---

## Finding
`designs/hummer/free-mini3` hovers, flies to 5 m/s and back, moves sideways, climbs and descends at every forward speed
from 0 to 5 m/s, and recovers pushes, in simulation on the corrected physics (finding `2026-12-21-mini-physics-audit`).
Its weak points are lift margin and buildability, not control.

It is steered by the flap rate, a speed ripple per crank and a phase offset per crank, set once a wingbeat (`hover.vector`).

## Evidence
CPU, Euler, 0.02 ms, contacts off, true state (no sensor noise), true mass. 28.5 g with 16.9 g of battery and electronics.

| speed | flap | motoring power | peak / rms crank torque |
|---|---|---|---|
| hover | 27.7 Hz | 9.8 W | 46 / 20 mNm |
| 5 m/s | 26.2 Hz | 9.1 W | 38 mNm peak |

- 0 -> 5 -> 0 m/s at 1.5 m/s^2 (303 wingbeats): largest path error 596 mm, 32 mm at the end, attitude error 8.6 deg, torque
  52 mNm. The pure-Python loop gives the same path to 0.1 mm; at 0.01 ms the largest error is 588 mm. It also flies at 2.5 m/s^2.
- Pushes: `VERIFY_PUSHES` (0.2 m/s forward; 1 rad/s roll; 0.2 m/s side + 0.1 up + 0.5 rad/s pitch) at 1, 2 and 3 times
  their size, in hover, at 3 and at 5 m/s: 9 of 9 recovered, 25 deg and 69 mNm at worst.
- 0.5 m/s sideways, 0.25 and 0.5 m/s climb, 0.5 m/s descent at 0, 1, 2, 3, 4, 5 m/s: 24 of 24 flown. The 0.5 m/s climb reaches
  0.4 m/s up to 2 m/s forward and 0.14-0.32 m/s above. The sideways speed overshoots to 1.0 m/s at 1 and 3 m/s.
- Lost: a sequence of side, climb and descent legs at 5 m/s, in the climb.
- Lift against 4, 8 and 16 wing strips and 0.02, 0.01 and 0.005 ms: within 1.6% of the weight.

Limits:
- **Lift.** Hover lift peaks at 1.09 times the weight, near 31 Hz. Faster flapping shrinks the stroke and the lift falls. It flies with
  1 g more payload and sinks with 1.7 g. The 30 g payload of the project description is out of reach.
- **Wing mass.** 10% more or less wing mass than the controller was made for loses the 5 m/s flight. Weigh the wing and re-derive.
- **Downwash.** `induced` is 0.5 by choice. At 0.75 the same controller still flies 0 -> 5 -> 0 (1.7 m path error). At 1.0 the
  trimmed lift falls by 9-10%, which is the whole hover margin.
- **Buildability** (`opt/mini/realism.py`): struts clear each other by 0.2 mm, 12 tendon pairs pass through each other,
  a motor tendon runs through its own disk, slack tendon dampers push up to 1.6 N, 27% of the hover lift is above the polar's
  largest force coefficient, and the crank torque is 1.16 times what the assumed 3 g motor holds continuously.
  Four motors with gears, a battery and a frame come to about 36-44 g by estimate, not 28.5 g.
  The flight board sits 35 mm above the joints, and the model has no mast (nor its mass) to hold it.

What the controller needed, in the order it mattered:
- Identify with excitations of a size that matters: 0.3 of the first guess. At 1.0 the model errs by 15-26%, at 0.1 it is
  accurate only close to the trim and the bird is lost in maneuvers.
- Fit every flight with its mirror image. Without it the model couples climb to yaw and asks for 10-20 deg of yaw.
- Cap the position error the feedback sees, and take the trim of the bird's own speed when it lags.
- Take climb and forward acceleration from forces measured in the cradle, not from the identified model.
- Tune the LQR tolerances on flights (`vec.py tune`). By hand, no single set flew all the routes well.

Tried and dropped:
- An outer velocity loop on top of the LQR: better in hover, loses the bird at 3 m/s and above.
- An integrator on the height error, to learn a wrong mass: worse at the right mass, and it does not save a heavier bird.

## Consequences
- The battery alone cannot balance the pitching moment at all speeds inside its height limits. A second box above the wings
  (`placement.board_*`, the 4.2 g flight board) takes the leftover from 1.2 to 0.1 mN m.
- Next: more lift margin (a larger wing or stroke), then strut and tendon clearances, then sensors.
- Paper: the target-size numbers from `free-mini`, `free-mini2` and `free-mini2-codesign` do not hold. Re-measure them on corrected physics before citing them.

```bash
python opt/mini/vec.py fly designs/hummer/free-mini3 --route "5,0,0:60 0,0,0:60"
```
To derive the controller again: `vec.py ladder D 0,1,2,3,4,5 --u0=0.398,0.483`, `build --trials 240`, `tune` (opt/mini/README.md).
