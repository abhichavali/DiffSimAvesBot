---
title: On free-mini4 a gain learned from zero takes pushes with less tilt than the finite-difference LQR but loses long maneuvers; a tuned mix of the two passes every test and stands weight errors worse
date: 2026-12-22
status: current
tags: [free-flight, harmonics, design, cpu]
---

## Finding
Both controllers have the same form: once a wingbeat, 13 harmonic commands (flap rate, ripple and phase offset per crank) = -K x the motion now and a
wingbeat ago; the finite-difference gain also reads its own last command. Only K differs. The bird is `designs/hummer/free-mini4`.

- **Finite differences** (`vec.py build`, then `tune`): passes all 16 flight tests. This is the controller in the design.
- **Learned** (`vec_learn.py --cpu`, from zero; the trims and the flight settings `lead`, `kv`, `keep` are free-mini4's): better on 64-wingbeat flights from hover to 4 m/s, and it tilts less after a push,
  but it is soft on position and height. On long flights it falls behind and sinks. The same whole-flight tuning took it to 12 of 16.
- **Half of each**: 14 of 16 as it is and 16 of 16 tuned, with less tilt than the finite-difference gain on every push. On random flights it does as well at the
  expected weight and worse at a wrong one, so free-mini4 keeps the finite-difference gain.

## Evidence
CPU, Euler, 0.02 ms, contacts off, true state. Tests: 7 routes (0-5-0 m/s at 1.5 and 2.5 m/s^2; side, up, down in hover, at 3 and 5 m/s; a diagonal
climb; 200 beats of hover) and 1x, 2x, 3x the verify pushes at 0, 3 and 5 m/s.

| gain | routes | pushes | largest attitude error, 3x push at 0 / 3 / 5 m/s |
|---|---|---|---|
| finite-difference, not tuned | 4 of 7 | 8 of 9 | 12 / lost / 21 deg |
| finite-difference, tuned (free-mini4) | 7 of 7 | 9 of 9 | 13 / 24 / 18 deg |
| learned in steady flight | 2 of 7 | 9 of 9 | 8 / 19 / 13 deg |
| learned with speed changes | 2 of 7 | 8 of 9 | 8 / 11 / lost |
| the same, tuned on whole flights | 3 of 7 | 9 of 9 | 7 / 22 / 10 deg |
| half tuned finite-difference, half learned with speed changes | 5 of 7 | 9 of 9 | 12 / 17 / 13 deg |
| the same mix, tuned on whole flights | 7 of 7 | 9 of 9 | 7 / 17 / 14 deg |

Random flights that no gain was tuned on (`vec.py random D`), the same for each (4 legs of 30-35 wingbeats at 0-5 m/s forward, up to 0.5 m/s sideways and 0.4 up or down,
and three pushes of 0-3 times the verify size), survived:

| | tuned finite-difference | tuned mix | tuned learned | finite-difference, not tuned |
|---|---|---|---|---|
| expected weight | 71 of 80 | 76 of 80 | 31 of 80 | 17 of 80 |
| wings 10% off their mass | 33 of 40 | 25 of 40 | 0 of 40 | 8 of 40 |
| payload 6% (1.5 g) off | 29 of 40 | 19 of 40 | 4 of 40 | 0 of 40 |

The mix with free-mini4's larger `keep` survives 71, 28 and 17. Both tuned gains hold the 16 tests at 0.01 ms too. Power and peak torque do not differ (7.9 W).

Mean cost (and survivors) of 32 random kicks with a speed change, 64 wingbeats, kicks that neither gain was made on:

| speed | tuned finite-difference | half and half |
|---|---|---|
| 0 | 13.9 (32) | 7.0 (32) |
| 1 m/s | 9.1 (32) | 5.1 (32) |
| 2 m/s | 147 (29) | 6.8 (32) |
| 3 m/s | 10.3 (32) | 5.3 (32) |
| 4 m/s | 11.6 (32) | 7.3 (32) |
| 5 m/s | 7.7 (32) | 6.7 (32) |

- The learned gain falls behind because the feedback acts on 0.15 m of position error at most (`p_max`). With 0.6 m it keeps up with the speed and sinks 1.7 m.
- Learning directly at 4 m/s from the 3 m/s gain reached 19 of 32 survivors; the mean of the 3 and 5 m/s gains has 32 of 32. The table's 4 m/s row is that mean.

## Consequences
- A score over 64 wingbeats does not see a slow drift. Rank gains on whole flights (`TUNE_FLIGHTS` or longer), never on the learning cost alone.
- Learning needs speed changes in its flights (`--moves`): a gain from steady flight survived 5 of 32 such flights at 5 m/s, and 28 after 12 steps with them.
- Learned gains at neighbouring speeds average well, and so do a learned and an LQR gain.
- Sixteen fixed tests, all flown, still left 11% of random flights lost. Compare controllers on random flights with weight errors, not on the tests they were tuned to pass.
- The gains, all gitignored: `opt/runs_vec/s6_mv*` (learned), `s6_mvt` (tuned), `s6_mix` (tuned mix).

## Status notes
The "tuned finite-difference" gain here is free-mini4's of the morning of 2026-12-22. Since then the design carries one tuned on random flights (finding
`2026-12-22-tuning-on-random-flights`). The mix tuned the same way loses twice as many of 600 unseen flights as that one.

`vec.py fly`'s `mass` errors were wrong until this date: MuJoCo kept the old mass sums, so the bird's center of mass read about 4% of the distance flown too far
away with 6% more payload, and the controller chased it (0 or 1 of 40 flights survived). `tune` uses one such flight, so free-mini4 and all gains here were tuned with it.
The numbers above are from the fixed code. `vec_gpu.py` never had the error.
