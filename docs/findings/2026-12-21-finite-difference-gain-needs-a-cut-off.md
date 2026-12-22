---
title: A finite-difference LQR flies the target-size birds when it keeps one wingbeat of memory and drops the weak directions of the fit
date: 2026-12-21
status: current
tags: [free-flight, cpu, design]
---

## Finding
`opt/mini/vec.py build` now nudges the trim in each rigid motion (9) and each input (13), up and down, for six wingbeats, and fits the
per-wingbeat model to those 44 flights. Two things decide whether the LQR on it flies:
- **One wingbeat of memory.** The classic matrix, x+ = A x + B u from a single wingbeat, loses the bird in all eight test flights.
- **A singular-value cut-off** (`CUT = 3e-3`, it was 1e-8). Without it the model of a 36 g bird at 5 m/s has a second runaway motion (1.28 to
  1.38 a wingbeat) that the measured forces do not show (1.10). The LQR fights it with gains of 3.7. A 0.1 m/s nudge then tips the bird by
  19 deg in three wingbeats, against 2.7 deg with no feedback at all.

## Evidence
CPU, 0.02 ms, true state, default LQR weights (free-mini3: its tuned weights). Flights: 0 -> 5 -> 2 m/s; side, climb and descent at 3 and
at 5 m/s; the same in hover with 2x pushes.

| bird, gain | 0-5-2 | at 3 | at 5 | hover |
|---|---|---|---|---|
| free-mini3, 240 random flights | flew | flew | flew | flew |
| free-mini3, classic differences | lost | lost | lost | lost |
| free-mini3, differences + memory, no cut-off | flew | flew | flew | flew |
| r12, 240 random flights | lost | lost | lost | flew |
| r12, classic differences | lost | lost | lost | lost |
| r12, differences + memory, no cut-off | lost | lost | lost | flew |
| r12, differences + memory, cut-off 3e-3 | flew | flew | lost | not flown |
| r11, differences + memory, cut-off 3e-3 | flew | flew | flew | flew |
| r8, differences + memory, cut-off 3e-3 | lost | lost | lost | flew |

- r8 (28.5 g), r11 and r12 (36 g) are shapes of `vec_search.py` (`opt/runs_vec`, not committed). r12's tendons are strings (`slack_damping = false`).
- r12's 5 m/s nudge flies with cut-offs from 3e-3 to 3e-2 and is lost at 1e-8 and 1e-1. On the random flights only 1e-2 and 3e-2 hold it.
- Before any tuning, r12 with the cut-off recovers 3x pushes in hover and at 3 m/s, but loses 1x pushes at 5 m/s and the longer runs
  that reach 5 m/s.
- free-mini3's committed gain does not change with the cut-off (0.0).

## Consequences
- r11 had been dropped because an LQR from random flights lost it, tuned for ten rounds. Its shape was fine. Do not judge a shape by one controller.
- r8 is lost with every gain tried. It turns away from a sideslip, which `vec_search.py` charges for.
- Tried and removed: search charges for the gust moment and for the growth rate worked out from it. They were meant to explain r11.
- A gain learned through the simulator (`opt/mini/vec_learn.py`) has the same form, so the two can be flown in turn.
- `hover.mjx_vector` ends a wingbeat on a whole step. Its plain derivative misses that a faster flap ends the wingbeat sooner, and one
  test direction came out as +0.22 where flights give -0.005. `on_phase` carries that term. Values are unchanged.
