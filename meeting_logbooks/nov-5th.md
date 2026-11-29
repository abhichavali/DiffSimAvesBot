# November 5th Logbook: how the free bird got a working design and policy

How the project got from the end-of-summer state (a bench rig and a hover held up by a fake force) to
`designs/hummer/free-fast`. Today that bird hovers on its own flapping and flies at 5 m/s. It also flies forward,
backward, up and down on the arrow keys. Each claim has a finding file in `docs/findings/` (named in brackets).

## 1. Then vs now

| | end of summer (July-Aug) | now (`free-fast`) |
|---|---|---|
| what flies | bench rig: wings on a fixed frame; the "free" bird was held up by an invented 6-axis force and torque, under gravity scaled to ~5 m/s^2 | free bird, 23 g (226 mN), real gravity; only its four crank motors act on it |
| hover | not possible without the invented force: open loop tumbled in ~15 wingbeats | hovers indefinitely in closed loop at 5.89 Hz, 8.57 W, smooth peak crank torque 123 mNm |
| speed | none | arrow keys: 5 m/s forward, 2 reverse, 2 up, 1.5 down; hover to 5 m/s and back in 28 s |
| pushes | — | recovers from 0.3 m/s and 2 rad/s pushes at 5 m/s |
| how the policy is made | gradient training through MJX (BPTT), which diverged | trim + one-wingbeat linear model + LQR, scheduled over speed |
| how the design is made | Adam on MJX for a bench objective (peak torque at a lift target) | NSGA-II over geometry + gradient tendon step + trimmed-flight objectives on the GPU, plus CPU evolution strategies |

**The two torque numbers are not directly comparable.** The summer figures (flagship it009p 156.5 mNm, seed
174.7 mNm) are bench numbers, at 345-360 mN of lift, under the old aero. That aero overpredicted lift by ~75%.
Re-certified with the fixed aero, the flagship is 170.5 mNm and the seed is 193.1 mNm.

The free bird's 123 mNm is the "smooth peak" in free hover at 226 mN. It leaves out the one-step impulses the
unlimited motor model produces when its command changes at each wingbeat boundary. With the cranks limited to
200 mNm, every flight in this log flies the same.
[2026-09-24-aero-overpredicted-lift, 2026-07-23-hover-body-wrench-july, 2026-11-01-free-fast-5mps]

## 2. Why the summer approach could not get there

The problem was not mainly the optimizer. The simulator and the metrics were wrong in ways that made good results
look bad and bad results look good.

- **Harmonics "overfit dt".** In fact the clock was never reset after the 2000-step settle. Each harmonic started
  rotated by k·ω·2000·dt (447 deg at 0.06 ms), so a different dt meant a different waveform. After the fix,
  harmonic designs are flat across dt (151.5-151.7 mNm, dt 0.03-0.09). [2026-09-23-harmonic-clock-offset]
- **Aero overpredicted lift by ~75%.** Causes: lift-sign errors when the far edge leads, aero geometry not taken
  from the wing mesh, and rotational terms scaled wrongly. Seed lift went from 362 to 189 mN. [2026-09-24-aero-overpredicted-lift]
- **"MJX designs fail on CPU".** In fact there was a metric mismatch: a smoothed Lp10 peak was compared with the
  exact peak, and a 3-cycle window sat on a 40-cycle torque beat. MJX and CPU agree within 1%. Once three
  step-order differences were fixed, they agree to 0.02%. [2026-07-09-smoothed-peak-metric-mismatch, 2026-09-24-cpu-mjx-parity-restored]
- **The July hover was not physical.** It added a body force and torque, scaled gravity down, and started from a
  PD controller. It was deleted, and "no fake forces" became a project rule. [2026-07-23-hover-body-wrench-july]
- **BPTT through the flapping bird diverges.** Gradient norms reached ~1e11 in July, 5e5 from scratch in
  September, and 7e8 when fine-tuning the LQR. This holds at every horizon longer than one wingbeat. The bird is
  unstable and the tendon dynamics are stiff. [2026-09-24-bptt-diverges-past-one-wingbeat]

Lesson: before any optimizer could help, the simulator had to be honest and cross-checked. A golden harness now
records every output, so any number that moves is noticed.

## 3. The policy recipe (Sept 24, still the core of everything)

Details are in the Sept 24 and Oct 1 logbooks. In short:

1. **Physical airframe.** Body inertia had to be added; without it the free bird made ~0 lift (−15 mN). The
   cranks are phase-locked like an encoder; without that the wing timing drifts and the bird slides out of trim.
   [2026-09-24-free-bird-weight-and-inertia, 2026-08-19-crank-phase-lag-drifts]
2. **Launch cradle.** It holds only the wingbeat-averaged pose while the flapping settles, then lets go. Whatever
   force the cradle still carries is exactly the trim error. [2026-09-24-cradle-launch]
3. **Trim.** Newton steps on the crank speed, the 24 harmonic depths and the tilt until the cradle carries
   nothing. The trimmed open loop is unstable (|eig| ≈ 1.08 per wingbeat, lost after 38-47 wingbeats). No
   waveform search fixes that; CMA-ES got to ~49 wingbeats. [2026-09-24-free-hover-open-loop-unstable]
4. **Per-wingbeat linear model + LQR.** The state is 12 numbers, sampled once per wingbeat at a fixed crank
   phase. Perturbing each state and input and flying one wingbeat gives A and B; the LQR on them gives
   |eig| ≤ 0.66. It was distilled into a small MLP for the viewer. [2026-09-24-free-hover-lqr-mlp]

Why this works when BPTT did not: over a single wingbeat the bird is close to linear and its Jacobians are
accurate (`jacfwd` vs finite differences: cosine 0.978). Over many wingbeats, an unstable flapper's gradients
explode. So the differentiable simulator is used for one-wingbeat sensitivities and batched simulation, and the
long horizon is handled by classical control.

Everything since reuses this recipe:
- **Sensors** (Sept 26): an LQG on mocap position plus IMU attitude and gyro hovers at datasheet noise; IMU-only
  walks.
- **Command flight** (Sept 30 / Oct 1): one trim, linear-programming feedforward tables refined by iterative
  learning control (ILC), and an LQR servo. It reached 0.75 / 0.65 / 0.5 / 0.45 m/s.
- **Cruise** (Nov 1-2): one trim and LQR per speed, interpolated.

## 4. How the GPU was used

The GPU never "learns a policy" end to end. It runs many exact copies of the CPU simulation at once, which turns
each finite-difference or search step into one batched call.

- **The MJX free-flight port** (`hover.mjx_flight`, `mjx_cradle`, `mjx_sensors`) matches the CPU reference step
  for step: 1e-11 in x64, 4e-8 after 120 wingbeats. The float32 GPU default gives the same verdict on every
  verify and push test.
- Settings that mattered: never `iterations=1`, which walks the trim off by 5-8x; contacts off. The older
  `hover.env` was abandoned for using `iterations=1`. [2026-09-26-mjx-free-flight-parity]
- **What gets batched.** Each step's finite-difference columns run as one batch: trim Jacobians, the 36-column
  linear model, ILC passes, Monte Carlo sensor noise and push sweeps. That is `opt/hover_gpu.py derive`
  (trim → LQR → MLP → verify) and `opt/hover_cmd.py learn` (the whole command policy in ~4 min on an RTX 5070 Ti).
  [2026-09-30-command-following-policy, 2026-10-01-command-flight-faster]
- **Co-design** (`opt/codesign_flight.py`, all candidates batched on the device):
  - *Outer loop:* NSGA-II over compiled geometry: placement, strut arrangement, motor attach point, crank lag and
    throws. Geometry is compiled on the host and is not differentiable.
  - *Tendons:* one shared vector of tendon stiffnesses and pretensions. Each generation takes one MGDA step (the
    common descent direction of both objectives) along an implicit gradient computed with `jax.jacfwd` through
    the cradle run. The step is checked against a finite difference before it is taken.
  - *Inner loop, per candidate:* min-power trims, first at hover and then up a forward speed ladder on a moving
    cradle.
  - *Objectives:* hover W/N (or hover peak crank torque) vs top trimmed speed.
- **Boxes.** Rented vast.ai GPUs (RTX 5070 Ti / 5090). The private repo is streamed over as a tarball, never
  cloned. Jobs run detached and results are fetched as they come, then the box is destroyed.
- **Runs.** r1 (Oct) moved the front from 71.8 to 34.7 W/N, through a bigger crank throw and lower frequency.
  pk4 (96 candidates; objective hover peak torque vs top speed) produced free-fast as its candidate #2.

**CPU stays the reference.** Every promoted design is confirmed on the CPU simulator. All of the 5 m/s and
arrow-key work ran on a laptop CPU: per-speed trims in parallel processes, 8-process linearization, roughly
10-20 min per ladder.

## 5. The design lineage (Sept → Nov)

| design | how it was found | hover f | hover power | W/N | smooth peak torque | speed |
|---|---|---|---|---|---|---|
| `free-hover` (Sept 24) | the seed made free-standing | 8.54 Hz | 16.7 W | 73.6 | 220-265 mNm | command 0.75 m/s |
| `free-le-hinge` (Oct 26) | hand-tuned after the power analysis: pitch hinge toward the leading edge, stiffer net | 7.00 Hz | 12.7 W | 56.3 | 201-208 mNm | — |
| `free-lowfreq` (Oct 27) | CPU evolution strategy, 19 genes (bigger wing, longer throw) | 5.87 Hz | 9.25 W | 40.7 | 154-160 mNm | 1.75 m/s |
| `free-lowtorque` (Oct 27) | two more ES stages: + tendon pairs (43 genes), then minimise peak torque | 5.43 Hz | 7.89 W | 34.3 | 125-136 mNm | command 0.35-0.6 m/s; cruise 2.25 m/s |
| `free-fast` (Nov 1) | GPU co-design pk4 candidate #2 (peak torque vs top speed) | 5.89 Hz | 8.57 W | 37.2 | 123 mNm | 5 m/s; arrow keys |

Two findings drove this lineage more than any optimizer did:

- **Power is mostly crank-hinge damping.** The disk hinges' damping, 0.001·ω², is ~3/4 of hover power; aero is
  ~1/5. Lower flap frequency with more lift per stroke is therefore the lever for power and for torque. Every
  successor flaps slower with a bigger throw or wing. [2026-10-26-crank-hinge-damping-dominates-power]
- **The launch cradle rings below ~7 Hz.** The default 1.5 Hz cradle resonates (period-5 lift), and its trim
  stops matching free flight. Setting `cradle_hz ≈ f / 5.5` fixed it. Without that, the slow birds looked
  untrimmable. [2026-10-26-launch-cradle-rings-slow-birds]

## 6. Getting to 5 m/s and to the arrow keys (Oct 27 → Nov 2)

- **Oct 27:** the CPU cruise ladder stopped at 2.25 m/s, and 5 m/s was declared unreachable.
  [2026-10-27-cruise-speed-cpu, now superseded]
- **Nov 1:** that limit was the trim solver, not the bird. Above ~3 m/s the 8-wingbeat average of the cradle
  force is noisy, so the finite-difference Newton wandered. With 16-wingbeat averages, 8 iterations and smaller
  pitch steps, free-fast trims to 5.5 m/s and flies closed loop at 3.5-5.0 m/s.
  - Speed comes from crank speed: 5.9 → 9.2 Hz, with the body ~90° nose-down.
  - Peak torque barely rises (123 → 170 mNm smooth). Power doubles to 18.4 W.
  - The device trims agree with the CPU within 1-2%. [2026-11-01-free-fast-5mps]
- **Nov 2, hover → 5 m/s → hover:**
  - The controller is a speed-scheduled table: a trim and LQR every 0.25 m/s (19 speeds). The trim, gain and
    reference orbit are interpolated each wingbeat at the commanded speed, which ramps at 0.5 m/s².
  - Result: 72 m in 28 s, attitude error ≤ 3°, the same with pushes and with the cranks capped at 200 mNm.
    [2026-11-02-free-fast-hover-to-cruise]
- **Nov 2, arrow keys:**
  - The same table, extended with ladders for reverse (to 2 m/s), climb (2 m/s) and descent (1.5 m/s): 41 trims,
    each with its own LQR.
  - Random key-mashing flights all stayed up (attitude error ≤ 11°).
  - It flies one axis at a time, passing through hover between directions. Blending two directions' trims
    tumbles the bird. [2026-11-02-free-fast-arrow-key-flight]

## 7. What did not work (Sept → Nov)

- Long-horizon BPTT for the policy, from scratch or from the LQR.
- Open-loop hover waveforms (best ~49 wingbeats).
- A soft spring cradle let the bird sag 17 cm; a welded cradle's trim did not carry over to free flight.
- **Sensor-noise tuning dead ends:** Kalman bias states, heavy noise augmentation, an LQG on attitude and rate
  only, and static output feedback without velocity (cannot recover an 8 rad/s yaw push). IMU-only hover always
  walks and sinks.
- **Command flight:** gain scheduling and a learned policy both lost to the LP + ILC + LQR servo.
- **Design search:** an ES score that ignored harmonics picked a stage-1 winner that was lost at wingbeat 12 once
  trimmed. Stroke-plane pre-tilt and stiffer or asymmetric pitch hinges did not help free-lowfreq above 2 m/s.
- **Arrow keys:** diagonal flight by adding trims; reverse ramps at 0.5 m/s² from > 1.5 m/s (cause unknown,
  flown at half rate); forward ramps at 2 m/s²; descent past 1.5 m/s (the flap frequency collapses).

## 8. Caveats and open items

- Everything above uses the true simulated state. The sensor-model results (Sept 26) are for hover and command
  flight, not yet for cruise.
- The cruise and arrow-key controller exists only on CPU at dt 0.065 ms. There is no MJX version and no turning.
- The 200 mNm crank cap is reached during every speed change and at a 2 m/s climb.
- The Oct 26 - Nov 2 designs, findings and `opt/cruise/` are not committed yet.
- **Next candidates:**
  - a 2-D trim grid (forward × vertical) for diagonals and turns;
  - cruise on the sensor model;
  - a co-design objective that includes the closed-loop envelope rather than only the trimmed top speed.
