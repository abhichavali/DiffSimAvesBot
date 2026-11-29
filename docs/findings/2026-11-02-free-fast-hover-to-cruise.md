---
title: free-fast flies from hover to 5 m/s and back on CPU under a speed-scheduled per-wingbeat LQR, with the cranks limited to 200 mNm
date: 2026-11-02
status: current
tags: [free-flight, policy, cpu]
---

## Finding
`designs/hummer/free-fast/cruise.tg` (+ `cruise_schedule.npz`; `src/hover/cruise.py`) takes free-fast from a hover
release to 5.0 m/s at 0.5 m/s^2, holds it and brings it back to hover: 186 wingbeats, 27.9 s, 72 m, attitude error
<= 3.0 deg, tracking error <= 90 mm, with and without two pushes at speed. Smooth peak crank torque (unlimited
servos) 179 mNm accelerating, 170 at 5 m/s, 190 decelerating, 127 in hover; with the four cranks torque-limited to
200 mNm it flies the same, pushes included (the limit is reached during the ramps and the pushes).
`src/view_free_hover.py` flies it live (arrow keys).

- The controller is a table, not a learned policy: per ladder speed (0-2.0 m/s every 0.25, 2.5, 3.0-5.0 every 0.25)
  the moving-cradle trim (crank speed g, body pitch, harmonic scale alpha), the strobed orbit state and a per-wingbeat
  LQR identified around it (`hover.lqr` perturbations, rigid rotation). Every wingbeat the trim, orbit and gain are
  interpolated linearly at the commanded speed and the position reference integrates it; the strobe stays at crank
  phase 0 while the frequency changes (5.88 -> 9.21 Hz).
- The new 0-2.0 m/s trims (warm-started from hover, dt 0.065): pitch climbs 0 -> 56 deg (about 7 deg per 0.25 m/s)
  while alpha goes 0.99 -> -0.22 and power falls 8.53 -> 7.96 W (1.5 m/s) -> 8.04 W; the 2.0 m/s trim matches the
  device-warm-started ladder's (pitch 56.0 vs 56.1 deg, alpha -0.22 both). Every speed's closed loop is stable
  (|eig| 0.57-0.67, 0.73 at 4.75, 0.79 at 5.0).
- The cranks' unlimited kv-1 servos turn every per-wingbeat input change into a one-step impulse; with the crank speed
  changing every wingbeat of a ramp they reach 1.5-2.2 N m (10 N m after a push). Limited to 200 mNm the flight is
  identical to the printed precision, so the impulses carry nothing the bird needs.

## Evidence
`opt/cruise/cruise.py designs/hummer/free-fast/{shoulder,control}.tg 0 0.25 ... 2.0 --u0 0,0,1` (env `DT_MS=0.065
N_AVG=16 ITERS=8 PITCH_STEP=0.1`) + the committed `cruise_trims.json` for 2.0-5.0 m/s; `opt/cruise/schedule.py build`
(19 speeds), `fly --v 5 [--pushes] [--limit 0.2]` (dt 0.065), `export`. Run dir `opt/runs_cf/sched/` (gitignored).

In brackets: the same flight with the cranks limited to 200 mNm (`--limit 0.2`).

| stage | wingbeats | forward speed m/s | att err max deg | tracking max mm | f Hz | P max W | smooth peak mNm | all-steps peak mNm |
|---|---|---|---|---|---|---|---|---|
| ramp up | 63 | 0 -> 4.98 | 3.0 | 90 | 5.56-9.21 | 18.9 | 179 (200) | 1480 (200) |
| at 5 m/s | 40 | 5.00-5.05 | 1.5 | 74 | 9.21 | 18.5 | 170 (170) | 851 (200) |
| at 5 m/s, pushed | 40 | 4.97-5.26 | 3.9 (3.3) | 74 | 9.21 | 19.7 | 228 (200) | 10254 (200) |
| ramp down | 63 | 5.00 -> 0.05 | 2.0 | 82 | 5.56-9.21 | 18.5 | 190 (200) | 2153 (200) |
| hover | 20 | 0 | 1.8 | 26 | 5.88 | 8.5 | 127 (127) | 490 (200) |

Pushes: 0.3 m/s side + forward at hold wingbeat 10, 2 rad/s roll + pitch at 25. Viewer: a headless run of
`view_free_hover.py` with `cruise.tg` (stub viewer, Right toggled) reaches 0.59 m/s at 21 deg pitch in 1.5 s.

## Consequences
- 5 m/s is now a flight from hover, not only a launch at speed; a design or physics change re-runs the ladder and
  `schedule.py build` (the `free-flight-policy` skill, "Cruise").
- Quote crank torque for this controller as the smooth peak and confirm with `--limit`; the all-steps peak of the
  unlimited servos is a modelling artefact here.

## Status notes
Forward along the hover heading here; reverse, climb and descent were added the same day (finding
`2026-11-02-free-fast-arrow-key-flight`, also the faster ramps). No turn.
CPU at dt 0.065 only: no device (MJX) version, no sensor model (true strobed state).
