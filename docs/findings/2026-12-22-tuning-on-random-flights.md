---
title: Tuning free-mini4's controller on random flights with weight errors cuts its losses on unseen flights from 118 to 28 of 600
date: 2026-12-22
status: current
tags: [free-flight, design, cpu]
---

## Finding
`opt/mini/vec.py tune D --random 32 --pop 32` (6 fixed maneuvers + 32 random flights per candidate, new ones every generation, wings +-15% and payload +-7%
off) makes a controller that stands weight errors much better than tuning on the 6 maneuvers alone. free-mini4 now carries it.
The price is a looser path. The gain is still an LQR of the same identified model: only its 26 settings moved.
The half-learned gain, tuned the same way, loses 56 of 600 and one fixed test, so the LQR stays.

## Evidence
CPU, 0.02 ms, true state. 48 generations (8, then 40 from their result), about 58,000 flights, about 5.5 hours on 32 to 46 EPYC cores.

Unseen random flights (`vec.py random D`) survived:

| of 200 each | fixed tests | as modelled | wings 10% off | payload 6% (1.5 g) off |
|---|---|---|---|---|
| LQR, not tuned | 12 of 16 | 36 | 28 | 17 |
| LQR, 6 maneuvers | 16 | 179 | 161 | 142 |
| **LQR, random flights** (free-mini4) | 16 | 200 | 192 | 180 |
| learned, 6 maneuvers | 12 | 69 | 0 | 33 |
| half of each, 6 maneuvers | 16 | 190 | 109 | 116 |
| half of each, random flights | 15 (loses side / up / down at 5 m/s) | 199 | 190 | 155 |

The new gain passes the 16 tests on the Linux box and on macOS with the same numbers. Largest path error [m]:

| test | 6 maneuvers | random flights |
|---|---|---|
| 0-5-0 m/s | 0.67 | 0.93 |
| side, up, down at 5 m/s | 1.46 | 1.80 |
| 3x pushes at 5 m/s | 0.32 | 0.85 |

Attitude error after 3x pushes at 0 / 3 / 5 m/s: 10 / 25 / 19 deg (was 13 / 24 / 18). Peak torque and power do not differ.
0-5-0 with extra payload: 1 g 1.6 m off the path, 2 g 2.5 m, 2.5 g lost (over 3 m); before, 1 g 2.3 m and 1.5 g lost. Wings 20% heavier: 2.9 m.

What moved: the kept share of the flap-rate correction (`keep`) 0.08 -> 0.17, `p_max` 0.15 / 0.12 -> 0.20 / 0.23 m, `v_max` 0.98 -> 0.31 m/s, `kv` 0.69 -> 0.89 1/s.

## Consequences
- Judge a controller on unseen random flights with weight errors. The LQR passes all 16 fixed tests with either tuning.
- The cost of one generation jumps by a factor of two with its flights, so the best single candidate is mostly luck: take the search's mean (`tune` does).
- This job is bound by single-core speed: use many CPU cores, not a GPU (`gpu-box` skill).
- The half-learned gain still tilts less after 3x pushes (9 / 16 / 12 deg). After them it is farther off in hover and at 3 m/s (0.42 and 0.27 m against 0.21 and 0.15 m)
  and closer at 5 m/s (0.48 against 0.85 m). It had 40 generations against 48, and its step size was not shrinking yet: more tuning could narrow the gap.
- The schedules are in `opt/runs_vec/rand_out/box2` (gitignored): `out/lqr.npz`, `out/mix.npz`; the others in `tab/`.
