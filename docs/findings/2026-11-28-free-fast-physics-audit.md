---
title: Audit of the free-fast hover physics: energy and momentum balance close, the step and strip count are converged, and four model choices need stating
date: 2026-11-28
status: current
tags: [aero, free-flight, cpu, tendons, design]
---

## Finding
A check of the free bird's physics on CPU found one behavior that contradicts the hardware concept (tendons
push: finding `2026-11-28-tendons-are-two-way-springs`) and no error in the aero, the drive or the free-flight
bookkeeping. Four model choices change how the numbers should be read.

## Evidence
free-fast, CPU, Euler, 0.13 ms unless said; tethered = launch cradle at the hover trim.
- Energy: net crank work 8.148 W = crank hinge damping 5.523 + aero 1.943 + tendon limit rows 0.478 + tendon
  dampers 0.207 + pitch limiter 0.002 W, to 5 mW. The designs table quotes motoring power (positive part per
  crank): 8.57 W. Net / motoring for the five free designs: 16.03 / 16.54, 11.70 / 12.77, 8.62 / 9.21,
  7.37 / 7.89, 8.15 / 8.57 W.
- Momentum in released flight: linear and angular impulse over one wingbeat equal the aero force plus weight
  and the aero moment about the COM, within 0.7% per step with the aero recomputed every step. Nothing else
  acts. With the default 4-step aero hold the pitch impulse differs by 2.7e-5 N m s per wingbeat (a 0.16 mNm
  mean moment, a 0.7 mm COM offset); the trim absorbs it.
- Aero: mean vertical force 230.2 mN = translational lift 211.7 + drag 26.2 + rotational circulation -10.4 +
  rotational drag 2.7. Force-weighted angle of attack 56-60 deg; 33 deg at the 1.08 N lift peak (strip 3 of 4).
  The pitch hinge moves only -10..14 deg: the mobile strut's twist supplies the rest. Sign checks of the lift,
  rotational and CoP terms by hand agree with the code for both edges leading.
- Convergence (tethered): dt 0.13 -> 0.065 -> 0.0325 ms: lift 230.3 / 230.7 / 231.0 mN, net power 8.148 /
  8.152 / 8.153 W, peak torque 122.5 / 122.9 / 123.1 mNm, stroke 88.1 / 88.4 / 88.5 deg. Aero hold 1 instead
  of 4: 230.9 mN. Strips 4 / 8 / 16: 230.3 / 228.5 / 228.1 mN. implicitfast reads the peak torque as 167 mNm at
  0.13 ms and 134 at 0.0325, RK4 144 at 0.13 (first-order error; lift and power agree).
- Closed-loop free hover (LQR, 60 wingbeats): 8.15 W net, 123 mNm excluding the two steps at each command
  update (223 mNm with them), tilt <= 0.28 deg.
- Stroke (peak-to-peak span azimuth in the body frame, tethered): free-hover 94 (R wing 91), free-le-hinge
  105, free-lowfreq 97, free-lowtorque 95, free-fast 88 deg.
- Snap-through re-measured: LE-hinge geometry on free-hover's net, plain drive, dt 0.065 ms, 1.5 Hz cradle: at
  7.0 and 6.5 Hz the mean stroke goes from +5..10 to -26 deg and the stroke from 104-122 to 33 deg after 7-10
  wingbeats, lift -10 mN; 7.5-8.5 Hz hold (100 deg). In 0.7 and 1.0 Hz cradles the 7 Hz case does not snap in
  24 wingbeats but flaps irregularly (per-beat lift -124..154 mN); the x1.5 net is steady there (225 mN,
  99 deg). At 0.13 ms the 1.5 Hz case hits a BADQACC reset instead.

## Consequences
Model choices a reader must be told (the paper now states the first three):
- `flying.BODY_INERTIA` adds 1.6e-4 kg m^2 to the airframe with no mass, 4x the body's own. The 23 g budget
  holds no battery or electronics.
- 68% of the net crank work is the hard-coded 0.001 N m s/rad crank hinge damping.
- The wing mesh mass is fixed at 0.12 g for every wing size (area grew 1.40x from free-hover to free-fast).
  Scaled by area (x1.4) the tethered lift moves +1%; at x4 it is +8% with a 100 deg stroke, at x7.4 (1.0 g)
  +16% with 107 deg: a heavier wing overshoots further and needs a new trim.
- Added mass is off. For this wing the air's virtual mass (pi rho (c/2)^2 R, about 1.7 g) is 12x the wing's.

## Status notes
Session scratch scripts, not committed. The `2026-10-26-le-hinge-free-bird` snap-through numbers reproduce in
the 1.5 Hz cradle only; the loss of a steady wingbeat below ~7.5 Hz does not depend on the cradle.
