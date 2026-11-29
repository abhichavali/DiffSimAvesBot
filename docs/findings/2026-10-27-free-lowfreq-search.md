---
title: A CPU evolution strategy on trimmed hover power, with a non-ringing launch cradle and a rigid-rotation LQR, gives a free bird that hovers at 5.87 Hz for 9.25 W (free-hover 16.7 W)
date: 2026-10-27
status: current
tags: [free-flight, design, codesign, cpu]
---

## Finding
`designs/hummer/free-lowfreq` (from `designs/hummer/free-le-hinge`) hovers at 5.87 Hz on 9.25 W of crank power
(40.7 W/N at 228 mN), against free-le-hinge's 7.0 Hz / 12.7 W and free-hover's 8.54 Hz / 16.7 W, with a lower smooth
peak crank torque (154-160 vs 201-208 / 220-265 mNm) and tighter station keeping. Three things made it possible:
1. `cradle_hz` ~ flap frequency / 5.5 (finding `2026-10-26-launch-cradle-rings-slow-birds`): with the 1.5 Hz cradle every
   bird below ~7 Hz looked aperiodic and its trim did not match free flight.
2. A search score that includes the trim: power at the hover crank speed with free-le-hinge's trimmed harmonic
   pattern scaled to cancel the pitching moment, gated on the per-wingbeat spread of the body rate (< 0.3 rad/s) and
   of the lift. Without harmonics in the score, the stage-1 winner (8.1 W, 5.45 Hz) turned aperiodic once trimmed (body
   rate spread 1.43 rad/s) and was lost at wingbeat 12; spread separates flyers from non-flyers (lost: 1.43; fly: 0.05-0.17).
3. `hover.lqr --rigid-rotation`: with the default (attitude columns without rotated velocities, AGENTS.md Known bugs)
   the raw LQR and its MLP both lose this bird at wingbeat ~60; with it, 400 wingbeats at every dt.
Design changes (vs free-le-hinge): wing span x1.134, chord x1.041 (new mesh `assets/free-lowfreq/wing.stl`), lateral
offset 31 -> 36 mm, crank throws 22/25 -> 23.6/27.1 mm, attach_radius 0.949 (rigid bridging rod), motor tendon
1111 N/m / 55.5 mm, smaller moves elsewhere (see the `shoulder.tg` header).

## Evidence
CPU, closed loop, `opt/verify_hover.py --beats 400 --dt-ms 0.10 0.13 0.16`: all flown with and without pushes,
position within 15-39 mm, tilt 3.5-3.6 deg. `opt/push_sweep.py`: every push recovered (side/fwd 0.8 m/s, up 0.6,
roll/pitch 4 rad/s, yaw 8) with 18-118 mm excursions (free-le-hinge 83-287 mm); the tool's < 2 deg absolute rule marks
them "not settled" because the bird's steady tilt is 3.6 deg. Power in flight (pushes, dt 0.13): 9.25 W, of which disk
hinge damping 5.8 W and aero 2.4 W. Search: (mu/mu_w, lambda)-ES, 19 genes (11 campaign geometry genes, hinge, pitch
spring, motor tendon, stroke-plane pitch, wing span/chord), ~8 generations x 16 candidates per stage, ~20-50 s per
candidate on one core; scripts in the session scratch (not committed).

Stage 3 (43 genes: the 19 above + 12 L/R tendon-pair stiffness and pretension factors, from free-lowfreq; lift-spread
gate 3%, body-rate gate 0.3 rad/s; ~6 generations x 24) found 7.4 W / 129 mNm candidates at ~5.1 Hz. Stage 4 (same genes,
from the best of those, score = 100 x trimmed peak [Nm] + 0.1 x power [W]; ~11 generations x 16) gave
`designs/hummer/free-lowtorque`: 5.43 Hz, 7.89 W (34.3 W/N), smooth peak 125-136 mNm in closed-loop flight, and a periodic
orbit (body-rate spread 0.02 rad/s; one-beat release drift 0.06): 400 wingbeats at every dt with pushes at 0.7-1.0 deg
steady tilt, every `push_sweep` push RECOVERED under the tool's < 2 deg rule. Its lower peak at a HIGHER frequency than
stage 3's best (129 mNm at 5.1 Hz) came from geometry and tendons (attach_radius 0.845, throws 25.0/28.9 mm, motor
tendon 58.8 mm), not from flapping slower.

## Consequences
- With the cradle fixed and the trim in the score, wing area and stroke (throw, attach_radius, lateral offset) are the
  levers again, as in the GPU flight-codesign campaign; the throw no longer snaps when the net and link move with it.
- Use `--rigid-rotation` when linearizing slow birds; re-check free-le-hinge's policy with it before relying on it.

## Status notes
No command (FWD/REV/...) policy and no GPU parity run for this design yet.
