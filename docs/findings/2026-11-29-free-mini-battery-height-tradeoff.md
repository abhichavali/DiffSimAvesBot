---
title: On free-mini the battery height trades forward-flight trim torque against control authority, and a higher torque cap alone does not fix the battery-up bird
date: 2026-11-29
status: re-check
tags: [free-flight, design, cpu, control, cruise, negative-result]
---

## Finding
Work in progress (the sweep at an 800 mNm cap was still running when this was written). `placement.payload_drop` is the
height of the battery box below the shoulder line; `designs/hummer/free-mini` has 60 mm.

- **Trim.** The tethered forward ladder (`opt/mini/ladder.py`: crank speed, body pitch and a harmonic pitch pattern;
  two patterns, `cos_t4` and `sinmix`, the cheaper one per speed) needs peak crank torque 328 / 478 / 629 mNm at
  0.5 / 0.75 / 1.0 m/s with the battery 60 mm down. At -10 mm (10 mm ABOVE the shoulder line) it stays under 400 mNm
  to 5 m/s forward (372), 2 reverse (353), 2 up (380) and 2 down (153); hover is unchanged (188 mNm, 63.2 W). The
  pitching moment the trim has to cancel is the wings' horizontal force times its height above the centre of mass.
- **Control.** The same lever arm is the controller's authority. The one-harmonic ARX LQR (`opt/mini/sysid.py`)
  holds an undisturbed hover for payload_drop 60, 40, 20, 5 mm and loses it at -5, -10, -15 mm (|K| max grows from
  250 to 5400). A stretched payload box with the same centre of mass and 1.5 to 2.2 times the original inertia does
  not help. Three harmonics per crank (24 inputs) hold the undisturbed hover at every height, -10 mm included.
- **Pushes.** With the cranks limited to 400 mNm only the 60 mm bird with its one-harmonic controller recovers from
  verify_hover's pushes. Three-harmonic controllers lose them at every height (their depths cost 30 and 45 mNm per 1%).
- **Torque cap.** The -10 mm bird with three-harmonic controllers at every trim (`opt/mini/msched.py`, 23 rows) is
  lost within 8 to 22 wingbeats of a speed command at 400, 600, 800, 1200 mNm and with no limit, and loses half
  pushes at all of them: it is limited by the controller, not by the cap.
- **Naive baseline.** The hand-scaled seed (`mkmini.py`, 100 x 50 mm wing, before any search) lifts 0.22 of its
  weight at 20 Hz and 0.49 at 33 Hz (176 W): it does not hover at any frequency tried.

- **Learned gain (the committed 60 mm bird).** `opt/mini/learn_memory_gain.py` from a zero gain, cranks limited to
  400 mNm in every flight (`--limit 0.4 --batch 8 --tchunk 128 --schedule 4:40 8:50 12:60 16:40`; the box stopped at
  step 131 of 190): on the 32 validation flights of 40 wingbeats the cost fell from 1040 (4 survive) to 19 at step
  115 (all 32 survive), against 580 and 22 of 32 for the ARX LQR. Saved as `designs/hummer/free-mini/
  hover_learned.npz` (flown like `hover_arx.npz`). On CPU with the cranks limited to 400 mNm and verify_hover's
  pushes it flies all 120 wingbeats with tilt max 8.6 deg (LQR 16.5), position max 57 mm (LQR 33), and is above
  200 mNm in 5.9% of steps (LQR 17.2%). Undisturbed it never exceeds 192 mNm, so it also hovers under a 200 mNm
  limit; it drifts 41 mm in 120 wingbeats (LQR 4 mm). Tuning from the LQR instead (`--init lqr --schedule 12:30`,
  step 0.02 of each gain column's rms) made it worse: validation cost 526 -> 1419 at best.
- **Sweep at 800 mNm** (battery 0, 5, 10, 15 mm down, one-harmonic ARX LQR, `opt/runs_mini/auto.sh` on a box): every
  height hovers 400 wingbeats undisturbed; full pushes are lost at every limit from 400 to 1200 mNm; half pushes are
  recovered at 10 and 15 mm with 600 mNm or more; every scheduled forward flight is lost within 16 to 38 wingbeats.

## Evidence
CPU, Euler, 0.02 ms. Forward ladders (peak mNm at 1 / 2 / 3 m/s, cheaper pattern): 60 mm: 629 / - / -; 20 mm:
342 / 659 / 715; 5 mm: 277 / 504 / 647; -5 mm: 230 / 315 / 491; -10 mm: 206 / 249 / 307; -15 mm: 188 / 203 / 198.
`opt/mini/pat.py`: per 1% of depth at hover, cos_t4 gives +0.072 mNm of pitching moment and +14.8 mNm of peak torque
in its nose-down sign; sin_t1 +0.029 mNm at no torque cost; the wingbeat stays periodic from 17.6 to 23.7 Hz.

## How to reproduce
`opt/mini/README.md`; the unattended per-height pipeline is `opt/runs_mini/auto.sh` on a box (scratch).

## Not done
Closed-loop forward flight at any height; the learned gain with memory (`opt/mini/learn_memory_gain.py`) and the
GPU co-design with a flapping gate and the battery height as a gene (`opt/codesign_flight.py --stroke-max-deg`,
`ADDITIVE`) were running, not finished.

## Status notes
Re-check since 2026-12-21 (`2026-12-21-mini-physics-audit`). The lever-arm argument is geometry and should hold. The
torques, speeds and survival counts are on the old physics, with wings that pass through each other.
