---
title: A harmonic feedback gain learned by forward-mode gradients through the exact MJX flight matches the LQR from zero and beats it from the LQR start
date: 2026-11-09
status: current
tags: [mjx, free-flight, harmonics]
---

## Finding
The free bird's hover feedback can be learned directly from the differentiable simulator. The policy is
u = clip(-G s, 0.15) on the 24 per-crank harmonic depths, the same form as hover.lqr's K. Training runs
gradient descent on the LQR's own cost (`hover.lqr.cost` Q, R) summed over 4-24 wingbeats of the CPU-exact
`hover.mjx_flight.fly` (full solver, float32), using forward-mode AD (one jvp tangent per gain entry).
- From G = 0 (the open loop tumbles): 190 Adam steps, 3.1 h on one RTX 5090. The result passes everything
  the LQR -> MLP policy passes: verify, and 19/19 sweep pushes on device and on CPU float64.
- From the LQR: 30 steps lower the nonlinear cost by 33% and beat the LQR on most pushes. The LQR is not
  a local optimum of its own cost on the real flight.
The multi-wingbeat gradients were accurate and tame. The earlier divergence
(`2026-09-24-bptt-diverges-past-one-wingbeat`) came from reverse mode on `hover.env` with `iterations=1`,
not from the dynamics.

## Evidence
`opt/learn_harmonic_policy.py` on `designs/hummer/free-fast`, dt 0.13 ms, batch 16 random rigid
perturbations (att 0.03 rad, vel 0.15 m/s, w 1 rad/s, yaw 2). Schedule (horizon:iters) 4:40 8:50 16:60 24:40
from zero; 16:30 from the LQR. Artifacts: `opt/runs_harm/` (logs, val.jsonl, score_*.json, cpu*.json).
- Gradient check (H = 4, against central differences along random directions): cosine 0.97-0.996. Each
  gradient takes ~18 s at H = 4, rising linearly to ~105 s at H = 24. Over 190 steps: 0 non-finite values;
  per-flight gradient norms within 30x of the batch median (clipped at 3x).
- Validation cost (32 fixed perturbations x 40 wingbeats; LQR 2.71): from zero, 2298 (0/32 survive) ->
  23 at it 20 (32/32) -> 2.61 at it 120 -> 2.21 at it 190. From the LQR: 1.81 at it 30.
- Device push sweep (19 pushes): recovered / mean peak tilt / mean peak excursion. LQR 19 / 6.36 deg / 60 mm;
  MLP 19 / 6.31 / 60; learned-from-zero 19 / 6.47 / 59; tuned-from-LQR 19 / 5.45 / 51. CPU float64 push_sweep:
  learned-from-zero and tuned both 19/19, matching the device to ~0.1 deg.
- Verify (120 wingbeats at dt 0.10 / 0.13 / 0.16, with and without pushes): every policy flies all 6 runs.
  Pushed tilt max / position max: LQR 4.2 deg / 41 mm; from zero 4.3 / 49; tuned 3.9 / 40. Steady hover
  tilt is 0.38 deg from zero and 0.30 tuned, vs 0.19 for the LQR. CPU verify (dt 0.13): from zero 4.2 deg /
  47 mm, tuned 3.8 / 40, LQR 4.0 / 40.
- Gain structure: the gain learned from zero points the way K does (cosine 0.75) but is softer (rms 0.079
  vs 0.176; position and attitude blocks ~0.4x). On the identified linear model it looks worse (|eig| 0.93
  vs 0.62, cost trace 51k vs 31k), yet it has lower cost on the nonlinear flight: the linear model
  over-rewards high gain. The tuned gain stays near K (cosine 0.985).

## Consequences
- A policy can be learned (or tuned) end to end through `mjx_flight` with forward mode when the parameter
  count is small (here 288). Reverse mode is still blocked by the solver while_loop.
- Fine-tuning the LQR gain on the nonlinear flight is a cheap upgrade (30 steps, ~40 min).
- Open: an MLP is too many parameters for forward mode (a parameter-shared or low-rank gain would fit), the
  learned gains are not yet in a `control.tg`, and the trim (open-loop depths) was not learned.

## Status notes
Current. The learned gains are `designs/hummer/free-fast/diffsim_gain_{zero,tune}.npz`; fly them with
`--lqr`.

Cruise: the same learner on all 41 free-fast cruise rows, finding `2026-11-10-diffsim-cruise-schedule`.
