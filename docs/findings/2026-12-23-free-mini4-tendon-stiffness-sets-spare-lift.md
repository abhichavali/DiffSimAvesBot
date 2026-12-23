---
title: A stiffer shoulder net gives free-mini4 more spare lift at more hover power; tendons that push ruin its hover
date: 2026-12-23
status: current
tags: [free-flight, design, physics, cpu]
---

## Finding
The stiffness of free-mini4's 24 structural tendons sets how much its wings can lift and at what flapping rate. Nets 1.25 and 1.5 times stiffer lift 1.58
and 1.87 times the weight at most (the design: 1.24), for 9.1 and 9.9 W in hover instead of 8.1 W. A net at 0.8 times the stiffness finds no hover trim.
The design also depends on slack tendons that carry nothing: with two-way springs it needs 20.0 W and 109 mNm to hover.

## Evidence
`PYTHONPATH=src python paper/rss2026/make_data.py tendons` (CPU, Euler, 0.02 ms, launch cradle, about 40 s): one factor on every structural stiffness, rest lengths kept,
the hover command at 0.5 to 1.5 times its flapping rate, then a new hover trim.

| stiffness | most lift / weight | at | new hover trim |
|---|---|---|---|
| 0.4 | 0.46 | 27.7 Hz | none; above 25 Hz the wingbeat stops repeating and the stroke falls to 28-61 deg |
| 0.6 | 0.76 | 33.2 Hz | none |
| 0.8 | 1.00 | 36.0 Hz | none |
| 1 (free-mini4) | 1.24 | 30-33 Hz | 27.7 Hz, 8.1 W, 56 mNm |
| 1.25 | 1.58 | 33.2 Hz | 29.5 Hz, 9.1 W, 48 mNm |
| 1.5 | 1.87 | 36.0 Hz | 28.8 Hz, 9.9 W, 53 mNm |

| tendons | same command | new hover trim |
|---|---|---|
| strings (free-mini4) | 1.00 of the weight, 8.1 W | 27.7 Hz, 8.1 W, 56 mNm |
| the damper of a slack tendon pushes (no `slack_damping = false`) | 0.84, 9.5 W | 29.9 Hz, 11.0 W, 46 mNm |
| two-way springs (no `pull_only` either) | 0.44, 15.7 W | 33.3 Hz, 20.0 W, 109 mNm |

Also measured on free-mini4: steps of 0.01 and 0.005 ms move hover and 5 m/s lift, power and peak torque by less than 1%; the 16 fixed tests pass at 0.01 ms with the
controller tuned on random flights; three wingbeats on MJX in x64 match the CPU to 5e-12.

Power and torque over the flight envelope (`make_data.py loads`): from hover to 5 m/s the peak torque of t4 (PECT) falls from 56 to 40 mNm and that of t1 (SUPRA) rises from
34 to 51, equal near 3 m/s; the rms of the busier one is 21 to 19 mNm against about 17 that the assumed motor holds, geared for hover. Climbing at 0.5 m/s while flying at 5 m/s takes
the most of any held motion: 9.0 W, 68 mNm. No wingbeat of the 16 fixed tests needs more than 11.8 W or 69 mNm.

## Consequences
- Spare lift for a payload is there for a stiffer net: 1.87 times 36.1 g is 67 g, about what the bird and the planned 30 g payload weigh together, with nothing to spare. None of
  the stiffer nets has been flown freely, and each needs its own ladder and controller.
- The shape was searched with strings, so the second table does not rank the best design of each kind.
