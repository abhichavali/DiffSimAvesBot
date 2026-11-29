---
title: Moving the wing's pitch hinge toward its leading edge (mount_arm 55 -> 80 mm) + a 1.5x symmetric tendon net cuts the free bird's closed-loop hover power 16.7 -> 12.7 W
date: 2026-10-26
status: re-check
tags: [free-flight, design, aero, tendons, cpu]
---

## Finding
Hand-tuned on CPU from `designs/hummer/free-hover` -> `designs/hummer/free-le-hinge` (two `.tg` changes):
1. `wing.mount_arm` 55 -> 80 mm. The key slides the wing mesh along its CHORD (`wing_geometry.wing_mesh_pose`), so it
   sets the pitch hinge position: x_rot (hinge, in chords behind the hinge-side edge) 0.24/0.28/0.36/0.63 per strip at
   55 mm, 0.10/0.12/0.15/0.17 at 80 mm, ~0.05 at 90. Behind the edge the CoP (x_cop = 0.82 alpha/pi + 0.05) balances the
   hinge at a q-weighted AoA of ~65 deg (Sane-Dickinson CD/CL^1.5 = 1.64; 0.70 at 45 deg). Nearer the edge the pitch
   spring sets the AoA and lift per crank revolution rises ~1.5x (L/W 1.09 -> 1.6 at 8.54 Hz, hinge 85-90 mm).
2. Tendon net: both sides take free-hover's L overrides, every stiffness x1.5. free-hover's net snaps through below
   ~7.5 Hz (mean stroke angle +10 -> -27 deg, stroke 115 -> 30 deg, lift -> 0); the R-side set is the one that
   snaps (both sides on R collapse below 6 Hz, both on L do not). Symmetric also removes a ~7 mNm roll moment.
Lift per revolution matters because hover power is ~3/4 crank-hinge damping (P ~ w^2, finding
`2026-10-26-crank-hinge-damping-dominates-power`): the bird hovers at 7.0 Hz instead of 8.54 Hz.

## Evidence
CPU, re-derived like free-hover (`hover.trim` -> `hover.lqr` -> `opt/distill_hover.py` -> `opt/verify_hover.py`);
power = sum over cranks of max(0, force x velocity) during the closed-loop flight, 120 wingbeats with pushes, dt 0.13 ms:

| | free-hover | free-le-hinge |
|---|---|---|
| hover frequency | 8.54 Hz | 7.00 Hz |
| crank power (W/N at 226 mN) | 16.66 W (73.6) | 12.73 W (56.3), -23.5% |
| of which disk-hinge damping / aero | 11.9 / 3.4 W | 8.2 / 3.0 W |
| smooth peak crank torque (steps at wingbeat boundaries dropped) | 220-265 mNm | 201-208 mNm |
| closed loop: verify dt 0.10 / 0.13 / 0.16, with and without pushes | 120/120 | 120/120 |
| steady tilt off the release orbit | 0.3 deg | 3.1-3.6 deg (~80 mm offset) |
| open loop alone | ~49 wingbeats | 18 wingbeats |
| LQR closed-loop max abs eig | 0.65 | 0.66 |

Also flies 400 wingbeats (57 s) at dt 0.13 / 0.16 with and without pushes. With the crank-hinge damping
(`emit_mjcf.py` 0.001) patched out, the trimmed birds in the cradle still differ: 0.0001 -> 8.75 vs 7.56 W (-14%),
0 -> 8.03 vs 7.05 W (-12%; peak 165 vs 147 mNm). So the gain is not only the bearing model, which amplifies it to -23%.
`opt/push_sweep.py`: flies all 81 strobes for every push (side 0.8 m/s, fwd 0.8, up 0.6, roll/pitch 4 rad/s, yaw 8)
and returns to its 3.4-4.0 deg steady tilt; the tool's pass rule (< 2 deg absolute) marks them all "not settled".
The trim's harmonics cost 1.44 W (11.33 -> 12.77 W in the cradle): they cancel a -12.7 mNm pitching moment the hinge move
creates, which body tilt cannot (tilting the bird does not change it).

## Consequences
- Below ~7 Hz this structure's flapping is not period-1. Beat-to-beat lift spread (std / mean over 6 beats):
  free-hover 0.22% at 8.54 Hz, 2.8% at 7.7; free-le-hinge 0.2-0.7% at 6.85-7.6 Hz, 15% at 6.3 Hz. A 6.6 Hz variant
  (hinge 85 mm, pitch stiffness 0.035) trimmed fine in the cradle (11.3 W) but the released bird left the trim orbit
  within a beat (one-beat drift 0.44 rad), flew 19 deg off it at 12.5 W, and a re-trim at its flown attitude converged
  to a third point. Neither more pitch damping (1e-4, 3e-4), no dead zone (free_angle 0), tendon damping 0.15-0.6,
  motor-tendon damping 0.3-3 nor a 2-2.5x net moved that floor. Periodicity trades against stroke: motor-tendon
  rest length 52 mm gives +35% lift at 6.65 Hz but 38-66% spread; 56 mm is period-1 from 6.3 Hz but lifts 30% less;
  pitch free play 15 deg lifts more and spreads more, 5 deg the reverse; motor tendons at 2000 N/m collapse the stroke
  (55 deg), 500 N/m shrink it (81 deg), 4000 N/m diverge. A wider wing (mesh chord x1.15 / x1.3, hinge re-placed)
  lifts 15-35% more per revolution but spreads more (18% / 117% at 6.33 Hz), so it cannot hover slower either; span
  x1.1 likewise (+33% lift at 7.13 Hz, 3.1% spread there), span x0.9 is period-1 to 6.3 Hz but lifts 20-30% less.
  Every lever that adds lift per revolution raised the spread: this design sits on that frontier.
- Negative results: crank throw above 22/25 mm snaps or diverges at once on this geometry (also with 2-2.5x nets);
  stroke plane +10 deg cuts the pitching moment to -9 mNm but trims at 7.44 Hz for 13.57 W; `mobile_dx` 15 mm halves the
  moment but goes aperiodic; `crank_phase_lag` -20 deg (was 6) nulls it (trims with almost no harmonics) but needs
  7.25 Hz, flies only ~2% cheaper (12.5 W) and its closed loop loses the bird at wingbeat ~70 (open-loop |eig| 1.25);
  the `opt/codesign_flight.py` candidate #348 does not transfer to CPU (69 mN lift at its
  5.18 Hz trim speed), #319 gives 44.5 W/N at constant crank speed on CPU (no closed loop derived).
- Score free-bird candidates with >= 30 cradle beats (an earlier candidate switched mode at beat ~17) and check the
  beat-to-beat lift spread before trimming.

## Status notes
Snap-through re-measured 2026-11-28 (finding `2026-11-28-free-fast-physics-audit`): the +10 -> -27 deg / 115 -> 30 deg
snap reproduces at 7.0 and 6.5 Hz in the 1.5 Hz cradle (dt 0.065 ms); in 0.7 and 1.0 Hz cradles the net flaps
irregularly instead (per-beat lift -124..154 mN) and does not snap within 24 wingbeats.
Re-check (2026-10-27): every "aperiodic below ~7 Hz" number here was measured in the 1.5 Hz launch cradle, which rings
under slow birds (finding `2026-10-26-launch-cradle-rings-slow-birds`); in a ~1.2 Hz cradle the low-frequency variants
are period-1, and the design was carried further to 5.87 Hz / 9.25 W (`designs/hummer/free-lowfreq`, finding
`2026-10-27-free-lowfreq-search`). The power, torque and flight numbers of free-le-hinge itself stand.
The committed policy is one derivation that passes; derivation is fragile on this orbit. A second one (trim restarted
from the flown attitude, 3.4 deg off) converged to the same trim within 0.1 deg, but its LQR came out different
(open-loop |eig| 1.23 vs 1.10; per-wingbeat finite differences of a 0.5%-spread orbit are noisy) and its MLP lost the
bird at wingbeat 35. Re-derive with the free-flight-policy skill as usual, but verify every derivation.
The scorer (cradle power/lift/spread per crank speed) was a session scratch script, not committed. No command
(FWD/REV/...) policy derived for the new design yet.
