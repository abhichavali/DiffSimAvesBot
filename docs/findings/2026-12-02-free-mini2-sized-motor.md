---
title: With a crank motor sized for the bird, the target-scale design hovers at 13 W inside 200 mNm and flies 2 m/s on every axis but down
date: 2026-12-02
status: superseded
superseded_by: 2026-12-21-mini-physics-audit (the lift, power and 2 m/s claims; the notes on method stand)
tags: [free-flight, design, cpu, gpu, control, cruise, codesign]
---

## Finding
`designs/hummer/free-mini2` is `free-mini` at 0.21 m tip to tip (86 x 54 mm wing, hinges 30 mm apart) with the crank
disk's bearing damping, rotor inertia and servo gain scaled by 0.16, the square of the crank radius scale
(`disk { damping, armature, kv }`; `opt/mini/mkseed2.py`). `free-mini` kept the 0.70 m birds' motor model, and that
model was the cause of its two problems (63 W, no forward flight).

| | free-mini | free-mini2 |
|---|---|---|
| span, mass | 0.25 m, 22.2 g | 0.21 m, 23.1 g |
| hover | 19.41 Hz, 139 deg stroke | 19.41 Hz, 150 deg stroke |
| tethered peak crank torque | 189 mNm | 87 mNm |
| motoring power | 63.2 W (290 W/N) | 13.2 W (58 W/N) |
| pushed hover (verify's pushes, cranks limited to 400 mNm) | tilt 16.5 deg, torque at the limit | tilt 12.0 deg, torque never above 108 mNm |
| closed-loop flight | hover only | 2 m/s forward, 2 m/s reverse, 2 m/s up, 1 m/s down |

- Hover: `hover_arx.npz` (ARX(2) LQR on the sine depths, r 0.02) flies 120 wingbeats with verify's pushes, pos max 85 mm.
- Forward: `sched_fwd.npz` flies hover to 2 m/s and back at 0.25 m/s^2: 412 wingbeats, 19.3 m, tracking error 75 mm,
  attitude error 5.0 deg, 19.4 to 24.1 Hz, 41.7 W and 304 mNm at 2 m/s. At 2.5 m/s it is lost; the tethered trim there
  needs 424 mNm.
- Other axes: `sched_axes.npz` flies 2 m/s in reverse (tracking 59 mm, 149 mNm), 2 m/s up (322 mm, 288 mNm) and 1 m/s
  down (329 mm, 132 mNm). 2 m/s down is lost.

Three things had to change for the light rotor:
- **Identification needs a tenth of the excitation.** With `sysid.py`'s old kicks and input noise the 8-beat flights
  leave the linear range (the open-loop bird is faster without the rotor's momentum): one-step longitudinal error
  0.30, and the LQR loses every push. With `KICK_SCALE=0.1 U_STD=0.002` and 6-beat flights the error is 0.13 and
  every push is recovered.
- **One trim pattern per schedule.** The cheaper of the two pitch patterns per speed switched from `sinmix` to
  `cos_t4` between 1.75 and 2.0 m/s, and every flight through the switch was lost. A forward schedule built from
  `cos_t4` alone flies to 2 m/s. `sinmix` alone is lost at 1.3 m/s.
- **A cradle-only search overfits.** `es4.py --power` on this design reached 6.4 W at 13.7 Hz (25 W/N) in 38
  generations, but that design's free-flight wingbeat is irregular: model error 0.30 at the smallest excitation,
  hover lost at 60 wingbeats. The best candidate with a regular wingbeat (16.0 Hz, 8.8 W, 36 W/N, 25.2 g) hovers 400
  wingbeats and recovers the pushes, and loses every maneuver. Flight checks have to be in the loop.

GPU co-design (`opt/codesign_flight.py`, one RTX 5090): started from `free-mini2`, three generations of population 24
at sigma 0.06 left the front at the base design (56.4 W/N at 0.5 m/s, 103 W/N at 1.5 m/s); its hover trim converged
on 1 to 5 candidates per generation.
With sigma 0.02 (run cf6, 4 generations, 35 to 39 min each, 11 to 13 of 24 hover trims converging) generation 3
produced candidate 73: 53.8 W/N, 73 mNm and a 2.5 m/s top trim speed at 188 mNm on the GPU model, against the base's
56.1 W/N, 87 mNm and 0.5 m/s on the same ladder. Promoted as `designs/hummer/free-mini2-codesign`. CPU check: lift equals
weight at its trim (18.61 Hz, first-harmonic depths up to 20%), 12.22 W, peak 62 mNm, stroke 146 deg, ARX(2) error
0.022, pushes recovered with a 6.7 deg peak tilt and torque never above 92 mNm. Forward flight on CPU: its hover needs harmonics, so the schedule's hover row must be trimmed in the ladder's own
pattern (`opt/mini/ladder.py <dir> 0.0`, 20 iterations; `msched.py build` now lets a ladder row replace the plain hover
row). With that it flies hover to 1.5, 2 and 2.25 m/s and back (2.25: 446 wingbeats, 64 mm, 7.9 deg, 290 mNm, 40 W;
2.0: 259 mNm, 35.3 W); the cos_t4 trim fails at 2.5 m/s (303 mNm). 
Discretization checks (2026-12-03; controllers, trims and schedules unchanged from 0.02 ms Euler; `INTEGRATOR` env in
`hover.launch.load_bird`, `DT_MS` in `opt/mini/flychk.py`, `msched.py fly --dt-ms`):

| | free-mini2 | free-mini2-codesign |
|---|---|---|
| tethered lift / power / peak, Euler 0.02, 0.01, 0.005 ms | within 0.3%, power and peak unchanged | 227.5, 226.4, 225.9 mN; 12.22 W; 62.4, 62.1, 62.0 mNm |
| tethered, RK4 0.02 ms | 227.1 mN, 13.21 W, 86.7 mNm | 227.8 mN, 12.22 W, 59.0 mNm |
| tethered lift, implicitfast 0.02, 0.01, 0.005, 0.0025 ms | 212.9, 220.0, 223.1, 224.6 mN | 214.1, 221.5, 224.3, 225.1 mN |
| pushed hover, Euler 0.01 / 0.015 / 0.025 ms | recovers | recovers, tilt 6.5 / 6.4 / 9.2 deg |
| pushed hover, RK4 0.02 ms | recovers, 12.6 deg | recovers, 6.7 deg |
| pushed hover, implicitfast 0.02 / 0.005 / 0.0025 ms | lost at 13 wb / lost at 70 wb / recovers (11.3 deg, 266 mm) | lost at 13 wb / recovers (13.7 deg) / recovers (9.4 deg) |
| 2 m/s forward, Euler 0.01 / 0.025 ms | flies, 41.4 / 41.3 W, 301 mNm, 105 / 55 mm | flies, 34.7 / 34.5 W, 255 / 253 mNm, 83 / 40 mm |
| 2 m/s forward, RK4 0.02 ms | flies, 39.7 W, 284 mNm | flies, 33.3 W, 241 mNm |
| 2 m/s forward, implicitfast 0.02 ms | lost at 65 wb | lost at 65 wb |

implicitfast's lift error is first order in the step and converges to the Euler / RK4 value (as its peak torque did on
free-fast); at 0.02 ms it is 6% short of weight, so a trim made with Euler does not hold there.

Learned gain on free-mini2 (`opt/mini/learn_memory_gain.py --init lqr --schedule 12:30 --limit 0.4`, GPU): at the
free-mini step `--lr 0.02` the first Adam step breaks the LQR (validation 810 against 263). At `--lr 0.002` the mean
validation cost ends at 208 against 269 (31 against 30 of 32 flights surviving) but the median doubles (103 against 52),
and on CPU with verify's pushes the tuned gain is worse than the LQR (13.6 deg, 294 mm, 365 mNm against 12.0 deg, 85 mm,
108 mNm).
From zero (`--init zero --lr 0.01 --schedule 4:40 8:50 ...`, stopped at step 100): validation mean / median 82 / 70 at
step 90 with 32 of 32 flights surviving (LQR 271 / 52, 30 of 32); it worsened to 360 at step 100, after the switch to
12-wingbeat flights. A polish stage from step 90 (`--init-gain m2_zero/gain_it0090.npz --lr 0.002 --batch 16 --tchunk 64
--schedule 12:20`) reached 39 / 30 at its step 10, 45 / 38 at step 15 and 29 / 24 at step 20. The step-20 gain is
`designs/hummer/free-mini2/hover_learned.npz`. On CPU with verify's pushes: tilt 7.0 deg (LQR 12.0), drift 59 mm (85),
cranks at the 400 mNm limit after each push (LQR 108 mNm); without pushes 0.2 deg and 15 mm over 120 wingbeats. The
step-10 gain: 7.1 deg, 130 mm. The
step-90 gain before the polish: 7.1 deg, 73 mm, last-20 mean tilt 4.1 deg. Candidate 82 (47.6 W/N) has no forward
trim. One generation from the 16 Hz hand-search candidate (run cf5) gave 35.0 W/N at 1.5 m/s and 40.2 W/N at 2.0 m/s
on the GPU model; that base loses every maneuver on CPU, so the run was stopped.

## Evidence
`opt/runs_mini/phase3/` (gitignored): `a2.tgz` (pipeline dirs `a2` = free-mini2, `sB` = its identification, `a60.00` =
the 16 Hz candidate, and all logs), `cf4.tgz`, `cf5.tgz` (the earlier co-design runs), `box4_final.tgz` (everything on the box at the end, run cf6 included;
its archive was `paper/rss2026/figs/data/codesign_mini.jsonl`, last in commit 30bde6c). Local re-runs of the committed files:
`opt/mini/flychk.py designs/hummer/free-mini2 hover_arx.npz 120 0.4 1` and
`opt/mini/msched.py fly D/shoulder.tg D/control_pat.tg D/sched_fwd.npz --limit 0.4 --v 2 --accel 0.25`.

## Caveats
The 0.16 factor is a scaling rule, not a measured motor. `free-mini2` was not searched: it is `free-mini`'s net with
a smaller wing, so its 150 deg stroke and 19.4 Hz are inherited. Flights use the true state.

## Status notes
Superseded 2026-12-21 by `2026-12-21-mini-physics-audit`. The wings pass through each other, the tendon limits feed
energy in, and most of the lift comes from rotational terms that do not stall. With those corrected the same control
lifts 54-59% of the bird's weight, so the hover and the 2 m/s flights do not hold. The 0.16 motor factor is also
4-7x too high in damping.
What survives, as results on the default physics: the integrator and step-size checks, the small excitation for
identification, one trim pattern per schedule, and that a cradle-only search overfits. The "rotor's momentum"
explanation is wrong: `armature` adds no momentum to the body, only the disk's own small inertia does.
