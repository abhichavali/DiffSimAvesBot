---
title: The free bird at the planned robot's size (free-mini) hovers at 19.4 Hz inside the 200 mNm cap, but needs a model with memory and has no torque left for pushes
date: 2026-11-29
status: re-check
tags: [free-flight, design, cpu, control, tendons, negative-result]
---

## Finding
`designs/hummer/free-mini` is the free bird at the size of the NSF project description: 22.2 g with an 11.1 g
battery box, 100 mm wings (48 mm maximum chord), 0.25 m tip to tip, flapping at 19.41 Hz through 139 deg. Tethered at
trim its peak crank torque is 189 mNm and it draws 63.2 W, 96% of it crank bearing damping. It hovers in closed loop on
the CPU model for 400 wingbeats (20.6 s). Four things had to change from the 0.70 m birds, and one limit remains.

1. **The first search found a rotor.** With an 85 mm wing, a search that maximises cradle lift under the torque
   cap (`opt/mini/es.py`) converged on a wing that turns a full revolution about the shoulder per crank revolution
   (stroke angle winds 360 deg per wingbeat, pitch never reverses). The model lets tendons pass through each other; a
   tendon net cannot do this. Two refinements started from that result were discarded with it (their strokes were
   not measured). By a blade-element estimate an 85 mm wing needs about 30 Hz to lift 20 g with a 120 deg stroke, and
   bearing damping alone is 188 mNm there. `opt/mini/es4.py` penalises a stroke above 160 deg and any net rotation,
   and its seed has a 100 x 50 mm wing.
2. **More damping made the wingbeat periodic** (measured on the rotor candidate, not repeated on the flapping one).
   With the scaled tendon damping it wandered (lift spread 2% beat to beat, body-rate spread 14 rad/s over 20
   wingbeats). Structural tendon damping x10 with pitch hinge damping x3 made it periodic (0.04%, 0.13 rad/s), as did
   most of the grid x5 to x20 by x2 to x4.5 around it. The flapping seed was built with those factors; its trimmed
   wingbeat repeats exactly.
3. **`hover.trim` does not carry over** (also seen on the rotor candidate). Its min-norm harmonic trim put up to 8%
   of depth on the second and third harmonics; against the rotor inertia (armature 1e-4 kg m^2) that gave 917 mNm
   of peak torque and an aperiodic wingbeat. Frequency was not a usable trim variable there either: lift against
   frequency had regular and irregular patches. `opt/mini/dtrim.py` trims at a fixed frequency by battery mass, body
   pitch and battery x, which leave the wingbeat alone; on free-mini it converged in three iterations to 0.4 mN and
   0.002 mNm.
4. **`hover.lqr`'s memoryless model does not carry over.** The four crank rotors carry 1e-4 kg m^2 each; the whole
   bird has 1.75e-5 kg m^2. A change of harmonic depth acts as a reaction wheel and part of it returns in the next
   wingbeat. Gains from `hover.lqr` (all depths, sine depths only, memoryless bases of two and three harmonics, input
   cost 0.005 to 0.2) all hold the symmetric hover for about 30 wingbeats and then lose roll and yaw (growth about
   1.5x per wingbeat, lost at wingbeats 60 to 95). An ARX fit with one wingbeat of memory (`opt/mini/sysid.py`, 400
   flights of 8 wingbeats, random kicks and inputs) has a held-out one-step error of 7.9% of the step against 35.9%
   memoryless (lateral states 7.2% against 38.8%). LQR on its stacked state is `hover_arx.npz`.
5. **Limit: no torque for disturbances.** The trim uses 189 of 200 mNm and 1% of first-harmonic depth costs about
   15 mNm. With the cranks limited to 200 mNm the undisturbed hover is unchanged, but pushes a quarter the size of
   verify_hover's are lost. The full pushes need a 400 mNm limit; 300 mNm fails.

## Evidence
CPU, Euler, 0.02 ms. Linux and macOS give the same flights.

| check | result |
|---|---|
| tethered trim (40 cradle beats, 20 scored) | 19.41 Hz, 22.21 g, stroke 139 deg (-29 to 110), pitch -19 to 20 deg, peak 189 mNm (cranks 150 / 189), 63.2 W motoring (60.5 W damping, 2.9 W aero), lift spread 0.00% |
| open loop | lost at wingbeat 59 |
| `hover.lqr` gain (`lqr.npz`), pushes | lost at wingbeat 64 |
| `hover_arx.npz`, no pushes, 400 wingbeats | tilt max 0.2 deg, position max 4 mm |
| `hover_arx.npz`, pushes at 30 / 60 / 90, 400 wingbeats | tilt max 14.0 deg, position max 37 mm, final 4 mm |
| stroke in that flight | 139 deg median, 151 deg max, net rotation 1 deg |
| crank torque in that flight, no limit | per-wingbeat peak median 389 mNm, 11.7% of steps above 200 mNm, one-step spikes at command updates |
| cranks limited to 200 mNm, no pushes, 120 wingbeats | tilt max 0.2 deg, position max 4 mm, per-wingbeat peak median 186 mNm |
| cranks limited to 200 mNm, pushes x0.25 and x1 | lost at wingbeats 43 and 41 |
| limited to 300 / 400 / 600 mNm, pushes x1 | lost at 44 / tilt max 16.5 deg, final 7 mm / tilt max 15.1 deg, final 22 mm |
| tethered trim at 0.02 / 0.01 / 0.005 ms | lift 22.17 / 22.15 / 22.13 g, peak 188.5 mNm and 63.21 W at all three |
| `hover_arx.npz` flown at 0.01 / 0.015 / 0.025 ms, 120 wingbeats | all fly; pushed tilt max 13.8 / 14.1 / 14.6 deg, unpushed 1.7 / 0.8 / 1.2 deg |
| sine-depth-only controller (`arx2s_r0.02`) limited to 200 mNm, no pushes | tilt max 0.6 deg, torque never above 189 mNm; loses the full pushes at any limit |

## How to reproduce
`opt/mini/README.md` (seed, search, trim, model and controller, flight checks). The flights of the table:
```bash
D=designs/hummer/free-mini
PYTHONPATH=src uv run python opt/verify_hover.py --tg $D/shoulder.tg --control $D/control.tg --ctrl $D/hover_arx.npz --beats 400 --dt-ms 0.02
PYTHONPATH=src uv run python opt/verify_hover.py --tg $D/shoulder.tg --control $D/control.tg --lqr $D/lqr.npz --dt-ms 0.02
```
`opt/mini/flychk.py` reads its controller by file name from a run dir (copy `hover_arx.npz` there).

## Not done
- No GPU co-design (`opt/codesign_flight.py`) and no forward flight at this size.
- No learned gain. `opt/learn_harmonic_policy.py` (static gain on the 12 states, from the sine-only memoryless LQR,
  `--dt-ms 0.02 --schedule 16:30`, one RTX 5090, about 3.5 min per step) was stopped after 17 steps: 13 of 16
  training flights survived 16 wingbeats, but at step 10 none of the 32 validation flights survived 40 (the starting
  gain: 3). A static gain has no memory either; the trainer would need the stacked state.
- The motor model is the 0.70 m bird's (bearing damping 0.001 N m s/rad, armature 1e-4 kg m^2, 2.5 g per crank
  unit). Both dominate at this size: the 63 W and the control problem are consequences of it. A motor model for the
  planned actuators would change both.
- The wingbeat puts nearly all lift in one fast half-stroke (peak 2.6 N, 12 times the weight). Nothing in the search
  asked for an even wingbeat.

## Status notes
Re-check since 2026-12-21 (`2026-12-21-mini-physics-audit`). free-mini's wings also pass through each other, by up to
25 mm. Its lift was not measured on the corrected physics. The rotor warning (point 1) stands. In point 4 the measured
model errors stand, but the reaction-wheel explanation is wrong: `armature` adds no momentum to the body. The disk's own
inertia does, and it is 1e-6 kg m^2, 1% of the value used there.
