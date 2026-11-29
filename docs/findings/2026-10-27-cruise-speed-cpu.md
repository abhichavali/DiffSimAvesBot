---
title: On CPU the low-frequency free birds cruise to 2.25 m/s at hover power and ~hover peak torque; 5 m/s is not reached, blocked by aperiodic flapping at the nose-down attitudes forward flight needs
date: 2026-10-27
status: superseded
superseded_by: 2026-11-01-free-fast-5mps (the 2.25-3 m/s limits were the CPU trim's Newton wandering on a noisy 8-beat average; free-fast flies 5 m/s in closed loop)
tags: [free-flight, design, aero, cpu]
---

## Finding
Cruise trims on the MOVING launch cradle (`hover.launch.release(v=...)`; unknowns crank speed, body pitch about the
lateral axis, scale of the design's trim-harmonic pattern; residual forward force, vertical force, pitching moment)
and a per-wingbeat LQR identified around the moving release (`hover.lqr`'s perturbations, rigid rotation; the policy
subtracts the reference travel v t from the position state). Scripts: `opt/cruise/` (recreated 2026-11-01).
- `designs/hummer/free-lowfreq` trims from hover to 1.75 m/s with power FALLING (9.21 -> 8.49 W) and peak crank torque
  127-147 mNm, nosing down ~12 deg per 0.5 m/s (43 deg at 1.75 m/s). Closed loop at 1.5 and 1.75 m/s: 120 wingbeats
  (21 s, 31-37 m) with and without pushes, tilt within 1.2-1.6 deg (5.6 deg after the pushes), tracking error 26-77 mm,
  8.5-8.6 W, smooth peak crank torque 143-161 mNm. free-hover's command policy tops out at 0.75 m/s at 220-265 mNm.
- `designs/hummer/free-lowtorque` trims to 2.25 m/s with flat power (7.89 -> 7.67 W) and peak 124-156 mNm, nosing
  down to 57 deg, the flapping staying periodic (lift spread <= 2.9%, body-rate spread <= 0.08 rad/s). Closed loop at
  2.0 and 2.25 m/s: 120 wingbeats (45-51 m) with and without pushes, tilt within 1.6-1.8 deg (3.4-5.7 after pushes),
  tracking within 8-54 mm, 7.65 W, smooth peak 149-160 mNm: 3x free-hover's command top speed at ~35% less torque.
  At 2.5 m/s the trim does not converge (60 deg nose-down, lift spread 7.8%).
- free-lowfreq: above ~2 m/s no clean trim was found. The forward force needs > 50 deg nose-down, where its flapping
  goes aperiodic (2.25 m/s: lift spread 3-23%, Newton oscillates); more crank speed (+10%) gives a near-trim at ~52 deg
  (peak still 147 mNm). Pre-tilting the stroke plane +-20 deg, a 2x stiffer or damped pitch hinge, and an asymmetric
  pitch hinge (soft wide upstroke / stiff downstroke and the reverse) were all worse.

## Evidence
`free-lowfreq` ladder (dt 0.13, 24-beat cradle): v 0 / 0.5 / 1 / 1.5 / 1.75 m/s -> P 9.21 / 8.95 / 8.74 / 8.59 / 8.49 W, body
pitch 1 / 13 / 25 / 36 / 43 deg, peak 147 / 133 / 127 / 135 / 141 mNm. At 5 m/s (body pitch 50-88 deg) every run diverges
at dt 0.13 ms; at 0.04 ms they run but the bird tumbles in the cradle (body-rate spread 9-25 rad/s, cradle force ~2-3
weights): the moving cradle starts the bird at full speed and a ~1 Hz cradle cannot hold that. A what-if with the
drag polar's zero-lift drag cut from 0.39 to 0.10 (a = 1.773, b = 1.698; fruit-fly fit vs a Re ~ 2e4 wing) did not
change that result, so CD0 alone is not the blocker.

## Consequences
- Fast flow needs a small timestep: >= 2 m/s at 0.065 ms, 5 m/s at <= 0.04 ms (0.13 ms diverges).
- Reaching 5 m/s will need a launch that accelerates from a trimmed slow cruise (speed and attitude ramped in the
  cradle) and a design or controller that keeps the flapping periodic at 50-80 deg nose-down (or a body-relative
  stroke-plane change at speed). The aero polar (Sane-Dickinson fruit-fly fit, L/D <= 1.9) is also pessimistic for
  this wing's Reynolds number; re-fitting it is a physics change for the user to decide.
- In this model (no body drag) moderate speed is cheaper than hover, and peak crank torque does not rise with speed.

## Status notes
Only CPU trims and 120-wingbeat cruises; no command (transition) policy for these designs yet.
Superseded 2026-11-01: the closed-loop results above still hold, but the speed limits do not. With a 16-beat average and damped
Newton steps (`opt/cruise/cruise.py` `N_AVG=16 ITERS=8 PITCH_STEP=0.1`) the ladders converge past 3 m/s, and a ladder warm-started
from slow speed holds 5 m/s in the moving cradle (the 5 m/s tumbling above was a cold start at full speed). See
`2026-11-01-free-fast-5mps`.
