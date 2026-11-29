---
title: free-fast flies forward 5, reverse 2, climb 2 and descent 1.5 m/s on the arrow keys, one axis at a time; diagonals by adding trim offsets tumble
date: 2026-11-02
status: current
tags: [free-flight, policy, cpu]
---

## Finding
`designs/hummer/free-fast/cruise.tg` (41-row `cruise_schedule.npz`) now covers four directions under the same
speed-scheduled per-wingbeat LQR, cranks limited to 200 mNm. Random arrow-key flights (`schedule.py fly --keys 400`, a
key change every 5-40 wingbeats, mid-ramp too, seeds 0-5) all flew: attitude error at most 11.1 deg, tracking error at
most 441 mm, up to 140 m forward and 25 m up.

- **One axis at a time.** The table has trims along the forward axis and the vertical axis only. Adding the two axes'
  offsets from hover (a target of `2,2` or `5,2`) tumbled the bird within 26 wingbeats, at (1.9, 1.9) m/s. `Cruise.advance`
  therefore finishes the moving axis, back through hover, before starting the other. Pressing Up at 5 m/s takes 10 s to
  slow down first. Real diagonals need a 2-D trim grid.
- **Reverse ramps at half rate.** Slowing from -1.75 or -2 m/s at 0.5 m/s^2 diverges around -1 m/s (attitude error grows
  ~1.4x per wingbeat, lost at 58-63 deg), though every steady closed loop on the way is stable (|eig| 0.62-0.78). From
  -1.5 m/s it survives at 8 deg; from -2 m/s at 0.25 m/s^2 it stays at 2.6 deg. Cause not identified. `advance` uses half
  the rate while the commanded forward speed is negative.
- **Forward ramp rate:** 1 m/s^2 flies hover -> 5 m/s -> hover with cranks limited (attitude error 7.9 deg, tracking 243 mm);
  2 m/s^2 is lost at beat 23. The default stays 0.5.
- **Descent** stops at 1.5 m/s: the trim's crank frequency falls to 3.82 Hz and body pitch jumps (-3.7 deg at 1.25 m/s,
  -17 at 1.5, -24 at 1.75); the -2 m/s trim fails (1.88 Hz, cycle-to-cycle lift variation 45%).
- **Floor:** a descending cradle reached the floor at 0.25 m below the release, which read as a -5.6 weight residual.
  `cruise.py AXIS=z`, `cruise_fly.init` and `schedule.py fly` now fly contacts off. Separately, `view_free_hover.py`'s
  `geom_pos[planes, 2] -= 100` never moved the floor: MuJoCo ignores `geom_pos` for a geom with `geom_sameframe` set (the
  floor stayed 0.25 m below the release). It now clears that flag; the floor is a visual reference only, 5 m below the
  release and sinking to stay 3 m below the bird.

## Evidence
Ladders: `AXIS=f` / `AXIS=z opt/cruise/cruise.py ... --u0 -0.0016,0.39,0.989` (env `DT_MS=0.065 N_AVG=16 ITERS=8 PITCH_STEP=0.1`,
0.25 m/s steps). `schedule.py build`, `fly`, `export`; run dir `opt/runs_cf/sched/` (gitignored).

Trims, closed-loop |eig| and the flown smooth peak over a 30-wingbeat hold (unlimited servos):

| direction | speed m/s | f Hz | body pitch deg | P W | trim peak mNm | closed-loop |eig| | flown att err max deg | flown smooth peak mNm |
|---|---|---|---|---|---|---|---|---|
| reverse | 2.0 | 4.85 | -38.5 | 5.89 | 108 | 0.78 | 2.6 | 126 |
| climb | 2.0 | 9.02 | +7.0 | 17.7 | 161 | 0.68 | 2.6 | 223 |
| descent | 1.5 | 3.82 | -17.0 | 4.25 | 102 | 0.67 | 4.1 | 108 |

Routes with cranks limited to 200 mNm:

| route (`fly --limit 0.2`) | result |
|---|---|
| `--route "5,0 -2,0 0,2 0,-1.5 5,0 0,2 -2,0 0,-1.5 0,0" --hold 15 --tail 10` | flew 731 wingbeats, 123 s; attitude error at most 10.0 deg (entering or leaving descent) |
| `--route "5,0 -2,0 0,2 0,-1.5 0,0" --hold 30 --tail 10 --pushes` | flew 430 wingbeats; attitude error at most 13.4 deg (push at -2 m/s) |
| `--keys 400`, seeds 0-5 | all flew; attitude error 4.2-11.1 deg |

The limit is reached in every ramp and at 2 m/s climb, whose unlimited smooth peak (223 mNm) is above it. A headless run of
the viewer with each arrow key (stub viewer) reaches the commanded direction with the expected flap frequency and pitch.

## Consequences
- The viewer flies a cruise control with the cranks limited to `hover.cruise.CRANK_LIMIT`, as every flight here was checked.
- Any design or physics change re-runs all ladders (the `free-flight-policy` skill, "Cruise").

## Status notes
CPU at dt 0.065 only, true strobed state, no sensor model, no device (MJX) version. No turning, no diagonals. Reverse and
climb stop at 2 m/s because the ladders stopped there, not because a trim failed.
