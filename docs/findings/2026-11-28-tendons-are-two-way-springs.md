---
title: Every tendon is a two-way spring and pushes when short; as cables, free-fast needs 6.83 Hz, 11.2 W and 169 mNm to hover
date: 2026-11-28
status: current
tags: [tendons, free-flight, cpu, design]
---

## Finding
The compiler emits each structural and motor tendon with one `springlength`. MuJoCo (and MJX) treat that as a
spring about the rest length in both directions, so a tendon shorter than its rest length pushes its anchors
apart. A cable cannot do that. The structural `range="0 posed_length"` limit is also soft (default solref,
0.02 s): it does not stop a tendon at its posed length. Every committed design, flight policy and paper number
was derived with these two-way springs.

## Evidence
free-fast tethered in the launch cradle at its hover trim (CPU, Euler, 0.13 ms, 30 wingbeats, last 5 kept):
- Motor tendons (rest 58.84 mm, 1046 N/m) run 52.2-66.8 mm long: they push 33-37% of the wingbeat, up to
  6.9 N, against 6.6-8.4 N of peak tension. The crank drives the strut like a sprung push-pull rod.
- Structural tendons push 0-75% of the wingbeat, up to 1.1-1.9 N (peak tension 0.3-7.0 N). The two pairs with
  pretension > 1 (`t4_to_t3` 1.072, `t3_to_t4` 1.303) have a rest length above their range limit; `t3_to_t4`
  pushes 74% of the time.
- Lengths pass the range limit by up to 50% (`t4_to_t4`: limit 28.3 mm, reaches 42.7 mm). The limit rows carry
  0-2.2 N and dissipate 0.48 W of the 8.15 W net crank work.
- The other free designs behave the same way (free-hover, free-le-hinge, free-lowfreq, free-lowtorque: their
  first structural tendon pushes 18-25% of the wingbeat).

Pull-only tendons (`springlength="0 rest"`, the new `.tg` key `pull_only = true` under `tendons:`), same crank
command, no re-trim: both kinds pull-only: lift 192.5 mN (-16%), stroke 94 deg, cradle force 51 mN forward;
motor only: 185.0 mN; structural only: 244.0 mN (+6%). Re-derived (`hover.trim`, then
`hover.lqr --rigid-rotation`): hovers closed loop for 120 wingbeats (tilt <= 0.58 deg, position <= 13 mm) at
6.83 Hz (was 5.89), body pitched 10.6 deg further, 11.2 W motoring / 10.8 W net (was 8.57 / 8.15), smooth peak
crank torque 169 mNm (was 123), stroke 88 deg. LQR spectral radius 0.74 (open loop 1.17).

## Consequences
- The default stays two-way (changing it invalidates every policy, the cruise schedule, the learned gains and
  the co-design fronts). A design opts in with `pull_only = true`; its policy must then be re-derived.
- The paper states the two-way spring and gives the pull-only numbers for the final design.
- free-fast was optimized with tendons that push. It was not re-optimized as a cable design; 169 mNm and
  11.2 W are what the same geometry costs, not what a cable-aware search would find.
- With `pull_only` the tendon damper still acts when the cable is slack (motor tendon: up to 0.97 N at
  1.0 N s/m). MuJoCo has no one-sided damper; lower `tendon_damping` if that matters.
- The GUI's tension plots read the rest length from column 1 of `tendon_lengthspring` (the same number for a
  two-way spring). MJX's passive forces implement the same dead band, but no pull-only design was flown on MJX.

## Status notes
Measured with session scratch scripts (hooked `hover.launch.Drive.step`, as `paper/rss2026/make_data.py` does);
not committed. `tests/test_tendon_overrides.py::test_pull_only_tendons` covers the key.
