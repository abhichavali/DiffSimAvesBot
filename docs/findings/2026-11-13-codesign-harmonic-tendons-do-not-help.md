---
title: Learning the tendon net by flight gradients alongside the harmonic hover policy never beat learning the policy alone
date: 2026-11-13
status: current
tags: [codesign, tendons, free-flight, mjx, harmonics]
---

## Finding
`opt/codesign_harmonic.py` trains two arms per geometry from the same start with the same random flights: `policy`
(gain G, 24 harmonic depths, crank speed) and `codesign` (the same + 26 tendon log-factors), by forward-mode
gradients through `hover.mjx_flight.fly`. With tracking + crank power + smooth peak torque in the loss and arms
compared on 64 held-out flights x 40 wingbeats, codesign lost on all three geometries that flew. With a tracking-only
loss (run r1) it was a coin flip (3 wins, 2 losses, +-7-15%) inside checkpoint noise. The policy arm alone does use
the torque term: 16 steps cut the in-flight smooth peak 3-6% with tracking no worse.

## Evidence
Run r3 (free-fast base, loss = hover.lqr cost + 5 P/8.57 W + 10 peak/123 mNm, 16 base + 16 arm steps at H=16,
terminal weight 16; `opt/runs_coh/r3/summary.jsonl`, generation 0 only). Test objective, start -> policy | codesign:
- g0_t0 (base geometry): 19.25 -> 18.81 | 19.26; smooth peak 155 -> 150 | 155 mNm; P 8.67 | 8.68 W
- g0_t1: 20.76 -> 19.07 | 19.17; peak 153 -> 144 | 146 mNm
- g0_t3: 19.99 -> 19.18 | 19.38; peak 159 -> 153 | 154 mNm
- g0_t2: never recovered in either arm (54/64 test flights survive); g0_t4 unstable in the cradle.
Crank speed moved < 0.2% and power < 0.5% in every arm. The codesign arm kept tendon changes of only 0-0.4%.
Run r1 (tracking-only loss, 32 steps per arm, best of 4 checkpoints on the 32 validation flights): policy | codesign
1.646 | 1.534, 2.362 | 1.998, 3.037 | 3.406, 1.599 | 1.375, 1.395 | 1.529.

What went wrong in the codesign arm, in the order found:
1. Horizon: training on 4-16 wingbeats lowered the training cost while the 40-beat validation rose (g0_t1 r1:
   2.36 -> 5.07). Fixed with a terminal weight and by rejecting checkpoints that validate worse.
2. A tendon (or crank speed) change applied to a bird released with the old values is a kick at release; the cost
   gradient then points back to the old values. Fixed by re-releasing after every step (10 s on an 80 s step).
3. Not fixed: after two tendon steps of < 1% one batch gave a gradient norm of 353,000 against ~700 (every flight,
   so the per-flight median clip does not catch it). Adam's momentum carried that sample for the rest of the stage:
   training cost 22 -> 35 -> 67 -> 350, flights lost, cradle moment 0.01 -> 0.38 mNm. Checkpoint rejection rolled the
   design back but not the momentum.
Gradient check (float32, H=4, AD vs central differences of the same loss): tendons cosine 0.98-0.99, crank speed
0.95-0.98, depths 0.82-0.90, gain 0.71-0.78.

## Consequences
- Do not expect the tendon net to improve hover by this route as it stands; the harmonic policy with crank speed is
  the part that learns. For tendons use `opt/codesign_flight.py` (implicit gradient through the cradle trim).
- Next thing to try (written, never run): drop a step whose gradient norm is > 10x the stage's median and restore
  Adam's moments on every rollback; log the per-step tendon gradient to see which tendon sits on the cliff
  (candidates: motor rest length, a tendon range limit).
- The per-geometry XLA recompile and a new individual starting from the base gain (no per-individual LQR) remain.

## Status notes
Stopped after generation 0 (5 individuals tried, 3 comparable); generation 1 was never run under the final code.
Float32 flights; nothing was confirmed on CPU. `crank_skip` was added to `hover.mjx_flight.fly` for the loss.
