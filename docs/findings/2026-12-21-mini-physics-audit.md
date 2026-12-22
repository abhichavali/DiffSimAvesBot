---
title: The mini birds' hover and 2 m/s flight rest on wrong physics; with it corrected, the same control lifts 54-59% of the bird's weight
date: 2026-12-21
status: current
tags: [aero, tendons, free-flight, cpu, design]
---

## Finding
An audit of `free-mini2` and `free-mini2-codesign` found four errors that hold the birds up or hide a collision, and
motor constants that make them look worse than they are. The committed files still fly as recorded, because the
default physics did not change. The flights do not describe a bird that can be built.

1. **The wings pass through each other.** Each wing goes past the body midplane in 34-35% of the beat, by up to
   37 mm (free-mini2) and 35 mm (codesign). free-mini does it too (25 mm). free-fast and free-hover stay more than
   40 mm clear. The model has no wing contact, and the gates of the searches that made these birds check only the
   stroke angle.
2. **The tendon range limits feed energy in.** The limit rows use MuJoCo's default 20 ms solref, which is slow against
   a 52 ms beat. Tendons overrun their limits by up to 80%. The rows add 0.54 / 0.87 W to the wingbeat. On free-fast
   they dissipate 0.48 W (finding `2026-11-28-free-fast-physics-audit`).
3. **About 70% of the lift comes from two rotational terms.** Rotational circulation and rotational drag give 160 of
   227 mN and 161 of 228 mN. On free-fast they give -8 of 231 mN. Circulation grows linearly with the pitch rate and
   has no stall, and these wings pitch at 80 rad/s rms.
4. **There is no induced velocity.** The wings always meet still air.

## Evidence
CPU, Euler, 0.02 ms, launch cradle, 24 wingbeats, last 8 averaged, committed hover control. Lift, and its share of the
bird's own weight (227 mN):

| physics | free-mini2 | free-mini2-codesign |
|---|---|---|
| as committed | 227.1 mN (100%) | 227.5 mN (100%) |
| `limited = false` | 201.9 mN (89%) | 176.9 mN (78%) |
| `rotation = chord34` | 184.2 mN (81%) | 181.1 mN (80%) |
| `induced = 0.5` | 195.9 mN (86%) | 197.8 mN (87%) |
| all three | 134.1 mN (59%) | 123.2 mN (54%) |

- The audit puts a real bird at about 28 g, with gearheads and a frame. The last row is 49% / 45% of that weight.
- A 35% faster flap does not close the gap. With all three keys free-mini2 lifts 84% of its weight at 26.2 Hz, and a
  pitching moment of 6.6 mNm is left over.
- At codesign's 2 m/s trim, all three keys cut the lift to 75% of weight and leave a pitching moment of 7 mNm.
- The step size is not the cause: codesign lifts 226.5 / 225.9 mN at 0.01 / 0.005 ms, and 227.8 mN with RK4.

Motor, tendons and mass:
- Crank damping 0.00016 and armature 0.000016 are 4-7x and 5-10x too high for a 2.5-3 g motor at 57:1 (three motors,
  datasheet no-load current and rotor inertia). With 3e-5 and 2.5e-6 and the three keys above, the same control draws
  6.9 / 5.8 W instead of 13.2 / 12.2 W.
- Structural tendons stretch by up to 92-93% of their rest length. That is an elastomer. A UHMWPE fiber breaks at a few
  percent, so the "fiber tendons" comment in the design files is wrong.
- The left and right crank pins come within 0.1 mm of each other. On free-mini2 the left and right crank disks overlap by
  3 mm all the time.
- The 23.1 g is a 12.0 g battery box, four 2.5 g crank units and 1.1 g of struts and wings. It has no gearheads and no
  frame.
- The crank disk's own inertia is a constant from the 0.70 m birds: 1e-6 kg m^2 about the hinge and up to 2e-6 across
  it. A 2.5 g disk of 7.2 mm radius has 6.5e-8 about its hinge, 15 times less. The four disks make up 22 / 36 / 56% of
  free-mini2's roll / pitch / yaw inertia, so the model has more rotational inertia than a real bird. With 6.5e-8 the
  tethered hover lift stays the same (227.0 mN). No free flight was flown with it.
- `armature` does not add angular momentum to the body in MuJoCo. It only slows the joint. Older notes that explain the
  mini bird's control problem by the momentum of the armature are wrong. Only the disk's own inertia reacts on the
  body, and for free-mini that is 1% of the value those notes used.

- `pull_only = true` does not make strings: MuJoCo's tendon damper also acts on a slack tendon and can push a taut one. In free-mini3's
  hover (same control, 0.02 ms) `slack_damping = false` changes 9.83 W to 8.71 W and 46 mNm to 54 mNm, and leaves -0.12 weights of forward
  force and -1.7 mNm of pitching moment: the trim and the policy have to be derived again. free-mini3 is committed without it.

## Consequences
- Do not quote free-mini2 or free-mini2-codesign numbers (lift, W/N, torque, 2 m/s) as predictions for a robot. The
  target-scale numbers in `paper/rss2026` came from these designs until 2026-12-22; they are now free-mini4's.
- The corrections are opt-in `.tg` keys, off by default: `limited`, `slack_damping`, `rotation`, `induced`, `body_cda`, wing `mass` and
  pitch `rest` (syntax: the `add-or-edit-design` skill). The motor constants are `disk { damping, armature, inertia }`.
  A design that turns them on needs a new trim and a new policy.
- No key stops the wings from crossing. The C step loop records the clearance to the midplane and to the battery box,
  and `opt/mini/vec.py` prints both (negative = crossing). `opt/mini/vec_search.py` charges for it and
  `opt/mini/realism.py` fails on it. `es4.py` and `codesign_flight.py` do not check it.
- The 0.70 m designs were not re-measured with the new keys.

## Status notes
Measured with session scripts, not committed. The table uses the code of 17:15 on 2026-12-21. Earlier that day the
corrected keys had errors. Until 17:15 `chord34` counted the pitching damping twice (that gave 71% / 70%, and 53% / 49% for
all three keys), the downwash faded too fast with speed, and body drag acted at the wrong point. Runs made before 16:48
with `induced` set had no downwash: `hover.launch.release` builds the simulation with gravity off, and the downwash was
computed from that gravity. `tests/test_aero.py::test_corrected_physics_against_hand_values` now checks the keys.
