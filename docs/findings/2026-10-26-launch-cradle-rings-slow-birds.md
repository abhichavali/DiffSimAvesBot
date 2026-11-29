---
title: The 1.5 Hz launch cradle rings at ~2.4 Hz under birds flapping below ~7 Hz; that, not the bird, was the "periodic-flapping floor"
date: 2026-10-26
status: current
tags: [free-flight, cpu, tooling]
---

## Finding
`hover.launch.release` holds the bird with a PID (bandwidth 1.5 Hz, damping 0.8, integral) on the ONE-WINGBEAT
MOVING AVERAGE of the strobed pose: the feedback is half a wingbeat late. The slower the flapping, the larger that
delay against the loop, and below ~7 Hz (flap / cradle frequency < ~4.7) the cradle loop itself rings at ~2.4 Hz.
The per-beat lift then repeats with period ~5 (lag-1 autocorrelation -0.8), the mean cradle wrench the trim solves for
is that of a ringing bird, and the released bird starts off its orbit. A bird that flaps periodically in free flight
looks aperiodic in the cradle. The flight control key `cradle_hz` (default 1.5, unchanged for every existing design)
sets the cradle bandwidth for `hover.trim`, `hover.lqr`, `hover.evaluate` (verify / push_sweep / hover_mc), the viewer
and the device cradle (`hover.mjx_cradle`, `opt/hover_gpu.py`, `opt/hover_cmd.py`, `opt/codesign_flight.py`).

## Evidence
`designs/hummer/free-le-hinge` morphology at constant crank speed, CPU cradle, 48-64 beats:

| flap f | cradle 1.5 Hz | 1.2 Hz | 1.0 Hz | 0.75 Hz |
|---|---|---|---|---|
| 6.33 Hz | lift spread 1.0-6%, lag-1 -0.75 | 0.03% | 0.41% | 0.14% (+1%/beat drift) |
| 5.96 Hz | 7.8-11%, period-5 lift (174,156,134,185,127, ...) | | | 0.56% |
| 5.73 Hz | 142% (collapses) | 0.05% | 0.08% | 1.9% (sags ~20 beats) |

Spectra of the lift: side bands at f +- 2.4-2.5 Hz on this design at 5.96 and 6.33 Hz and on free-hover at 7.73 Hz,
the same frequency for the x1.0 and x1.5 tendon nets (so not a tendon-net mode). Raising the cradle damping to 2-4 or
its bandwidth to 3 Hz makes the cradle loop unstable; below ~0.75 Hz the bird sags for 10-20 beats after release of
the gravity-free settle. 1.0-1.2 Hz (~ flap frequency / 5.5) settles within ~12 beats and does not ring.
In free flight the slow bird trimmed with `cradle_hz = 1.1` flies (6.3 Hz, 120 wingbeats with pushes, 3.0 deg steady
tilt, one-beat release drift 0.26 vs 0.63 for the 7.0 Hz bird trimmed at 1.5 Hz).

## Consequences
- Trim a bird flapping below ~7 Hz with `cradle_hz` ~ flap frequency / 5.5 in its flight control (`hover.trim`
  carries the key into its output; set it in the start control).
- Earlier "below ~7 Hz the flapping goes aperiodic" conclusions (finding `2026-10-26-le-hinge-free-bird`) were
  measured in the 1.5 Hz cradle; re-scored with ~1.2 Hz the low-frequency variants are periodic.
- Not changed: the 1.5 Hz default (changing it moves every existing trim), and the cradle's moving-average design.

## Status notes
The tests that cover the CPU/device cradle parity (`tests/test_hover_mjx.py`, `tests/test_hover_command.py`) pass with
the default; on macOS three of them fail at a clean checkout because they spawn Python with `PATH=""` and `import
mujoco` needs `sysctl` (run them with `PATH=/usr/sbin:/usr/bin:/bin` in that env to check).
