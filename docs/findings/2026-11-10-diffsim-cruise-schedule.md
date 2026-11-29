---
title: The learned (diffsim) cruise schedule flies every free-fast certification route; better than the LQR under pushes, worse at forward tracking
date: 2026-11-10
status: current
tags: [mjx, free-flight, cruise, harmonics]
---

**Claim.** The forward-mode gradient learner of finding `2026-11-09-diffsim-harmonic-gain-parity`, run on all 41 rows of
`designs/hummer/free-fast/cruise_schedule.npz` (fwd -2..5, vertical -1.5..2 m/s), gives a schedule
(`designs/hummer/free-fast/cruise_schedule_diffsim.npz`) that flies every arrow-key-flight certification route on CPU
(cranks limited to 200 mNm) at dt 0.065, 0.05 and 0.04 ms. It holds attitude as well as or better than the LQR schedule
under pushes, but tracks forward cruise about 1.8x worse (161 vs 90 mm at 5 m/s).

**How.** `opt/cruise/learn_schedule.py learn` per ladder (`--chain f+ f- z+ z-`), each row warm-started from its
neighbour's gain, `u_max` 0.3, the reference moving at the row's velocity (`mjx_flight.fly(v_ref=)`), then
`learn_schedule.py merge`; certified with `opt/cruise/schedule.py fly ... --limit 0.2 [--dt-ms]`. Three stages
(2x-3x RTX 5090, ~14 h in total):

1. 12-step rows, H 4/8/12: everything flew except descent at 1.5 m/s (lost at every dt, pushed tour lost in that leg).
   The -1.5 row was unconverged (48-beat validation 130 vs LQR 3.65; its warm start from -1.25 m/s tumbles), not a dt
   or torque-limit problem. 70 more steps (`--start-from`, `--schedule 8:30 16:40`) -> 2.48 vs LQR 3.68, 16/16.
2. Refine of every row from its own gain: `--from <dirs> --schedule 24:8 --terminal-weight 24 --val-beats 48`
   (24-beat horizon plus a terminal cost, best of init / refined kept on 48-beat validation).

**Numbers** (worst over dt 0.065 / 0.05 / 0.04; att err / track err; pushed = `--pushes`):

| route | LQR | learned, 12 steps | learned, refined |
|---|---|---|---|
| fwd 5, pushed, 120-beat hold | 3.3 deg / 90 mm | 5.3 / 174 | 4.8 / 161 |
| rev 2, pushed | 13.3 / 219 | 8.8 / 169 | 7.4 / 145 |
| up 2, pushed | 7.5-10.0 / 154-209 | 5.9 / 177 | 6.2 / 167 |
| down 1.5, pushed | 10.5 / 79 | lost | 10.8 / 86 |
| tour (731 beats) | 10.0 / 158 | 20.0 / 177 | 10.0 / 168 |
| pushed tour (430 beats) | 13.4 / 287 | lost | 10.8 / 166 |
| pushed tour, dt 0.04 | 13.1 / 558 | lost | 10.7 / 166 |
| arrow keys, seeds 0-5 (worst) | 11.3 / 441 | 24.2 / 183 | 11.4 / 168 |

All refined flights flew (28 per-axis + 9 tour/key). Learned gains are ~0.5-0.7x the LQR's norm with a slower linear
spectral radius (0.83-1.04 vs 0.55-0.79), so they ride out pushes softly but leave a steady forward tracking offset; the
24-beat refine only moved it 7%.

**Artifacts.** `opt/runs_harm/cruise/` (gitignored): `box1..box5` (stage 1 + descent re-train), `r_fwd`, `r_rest`
(refine), `full` (LQR and stage-1 tour/keys), `refined` (merged schedule and its tour/keys flights).
