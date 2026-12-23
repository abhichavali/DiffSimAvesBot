---
title: Tuning free-mini4's controller on random flights with weight errors cuts its losses on unseen flights from 27 to 6 of 160
date: 2026-12-22
status: current
tags: [free-flight, design, cpu]
---

## Finding
`opt/mini/vec.py tune D --random 32 --pop 32` (6 fixed maneuvers + 32 random flights per candidate, new ones every generation, wings +-15% and payload +-7%
off) makes a controller that stands weight errors much better than tuning on the 6 maneuvers alone. free-mini4 now carries it.
The price is a looser path. The gain is still an LQR of the same identified model: only its 26 settings moved.

## Evidence
CPU, 0.02 ms, true state. 48 generations (8, then 40 from their result), about 58,000 flights, about 5.5 hours on 32 to 46 EPYC cores.

Unseen random flights (`vec.py random D`) survived:

| | tuned on 6 maneuvers | tuned on random flights |
|---|---|---|
| as modelled | 71 of 80 | 80 of 80 |
| wings 10% off | 33 of 40 | 38 of 40 |
| payload 6% (1.5 g) off | 29 of 40 | 36 of 40 |

Both pass the 16 fixed tests (the new one on the Linux box and on macOS, same numbers). Largest path error [m]:

| test | 6 maneuvers | random flights |
|---|---|---|
| 0-5-0 m/s | 0.67 | 0.93 |
| side, up, down at 5 m/s | 1.46 | 1.80 |
| 3x pushes at 5 m/s | 0.32 | 0.85 |

Attitude error after 3x pushes at 0 / 3 / 5 m/s: 10 / 25 / 19 deg (was 13 / 24 / 18). Peak torque and power do not differ.
0-5-0 with extra payload: 1 g 1.6 m off the path, 2 g 2.5 m, 2.5 g lost (over 3 m); before, 1 g 2.3 m and 1.5 g lost. Wings 20% heavier: 2.9 m.

What moved: the kept share of the flap-rate correction (`keep`) 0.08 -> 0.17, `p_max` 0.15 / 0.12 -> 0.20 / 0.23 m, `v_max` 0.98 -> 0.31 m/s, `kv` 0.69 -> 0.89 1/s.

## Consequences
- Judge a controller on unseen random flights with weight errors. Both controllers here pass all 16 fixed tests.
- The cost of one generation jumps by a factor of two with its flights, so the best single candidate is mostly luck: take the search's mean (`tune` does).
- This job is bound by single-core speed: use many CPU cores, not a GPU (`gpu-box` skill).

## Status notes
The half-learned gain (finding `2026-12-22-learned-vs-finite-difference-gain`) is being tuned the same way; it replaces this one if it does better on the same unseen flights.
