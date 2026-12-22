# `opt/`: co-design and free-flight CLIs

Gradient and evolutionary co-design of the hummer rig on the differentiable MJX
simulation (library: `src/codesign/`), plus the free-flight hover tools (library:
`src/hover/`; workflow: the `free-flight-policy` skill).

| File | What it is |
|---|---|
| `optimize_control.py` | Gradient co-design CLI (argparse -> `codesign.train.run`) |
| `evolve_codesign.py` | EA over the same genome, optional `.tg` geometry genes (`--geom-genes`) |
| `run_gui.py` | Tk codesign launcher: GA -> Adam chain over the two CLIs above; each Adam run starts on its GA seed dir (`ga/seed_N/shoulder.tg` + `codesign_seed.json`) (not the design-inspector GUI, `plot_fixed_frequency_gui.py`) |
| `design_io.py` | Replay or certify a design dir (optimizer output or committed `designs/`) on MuJoCo CPU (`codesign.artifacts.validate`) |
| `tg_scalars.py` | `.tg` scalar flatten/substitute for the GUI and geometry genes |
| `diag_mjx_cpu_parity.py` | Per-step MJX<->CPU diff (aero, pitch, applied force, state): run after touching either aero |
| `verify_hover.py` | Fly a flight control `.tg` on CPU with and without pushes (`--open-loop`, `--lqr`, `--dt-ms` (several), sensor/observation flags of `hover.evaluate`, `--json`) |
| `push_sweep.py` | Largest push a flight control recovers from, per push direction (same flags; `--json`) |
| `hover_mc.py` | Noise Monte Carlo of a hover policy: seeds x dt x noise scale x push scenario over all cores (CPU), `--json` |
| `distill_hover.py` | LQR gain (`python -m hover.lqr`) -> the closed-loop MLP `.npz`; `--ctrl` distills a `hover.reduced` controller onto its own inputs (`--noise-aug`) |
| `train_hover.py` | MJX BPTT of the hover MLP. Kept as a negative result: reverse mode through `hover.env` (`iterations=1`) diverges past one wingbeat |
| `learn_harmonic_policy.py` | Learns the hover gain on the 24 harmonic depths (the LQR's form, flown with `--lqr`) by forward-mode gradients through the CPU-exact `hover.mjx_flight` over 4-24 wingbeats, on the LQR's cost, from zero or from the LQR (GPU; module docstring). From zero it matches the LQR -> MLP policy; from the LQR it beats it (finding `2026-11-09-diffsim-harmonic-gain-parity`) |
| `hover_gpu.py` | The hover tools on a GPU (MJX, vmapped flights): `parity` (vs CPU), `trim`, `linearize`, `verify`, `sweep`, `mc`, `derive` (the whole loop), `bench`; module docstring for commands |
| `codesign_flight.py` | Joint morphology + flight co-design of the free bird (GPU): NSGA-II over compiled `.tg` geometry (placement, arrangement, motor attach, crank lag / throws), an MJX implicit-gradient (`jax.jacfwd`) MGDA step on the shared tendon vector per generation, and min-power cradle trims (`hover.mjx_cradle`) at hover and up a forward speed ladder as the inner loop; Pareto front of hover W/N vs V_max (fastest trim under 1.5x the base hover peak torque); `--resume`; front designs' closed loop: `hover_gpu.py derive`. Added 2026-10-27 (defaults unchanged): `--objective peak` (hover peak crank torque instead of W/N), `--w-std-max` (periodicity gate on every trim: the cradle's per-wingbeat body-rate spread, `hover.mjx_cradle` stats[3]; 0.3 separates flyers from aperiodic birds), `--trim-dirs reduced` (finite differences only along crank speed, body pitch and the start control's harmonic pattern: 7 runs per candidate, needs `--tendon-lr 0`; lateral residuals get 10x the tolerance), `--scan-bucket` (coarser scan lengths = fewer ~30 s recompiles). Added 2026-11-01: `--objective envelope_peak` (the worst peak crank torque over hover and every feasible ladder speed), `--g-max` (crank-speed bound, default 0.2: fast cruise speeds the crank up, ~0.45 at 5 m/s, so the default caps the ladder near 4 m/s), and a tilt box above 90 deg for 4.5+ m/s (`--tilt-max-deg 100`: the trims nose down ~90 deg). The device trims (dt 0.08, 16-beat cradle) agree with the CPU `opt/cruise/` ones to 1-2% up to 5 m/s. With `--w-std-max 0.3` the ladder of free-fast-like birds stops in their marginally periodic 4.25-4.75 m/s band (finding `2026-11-01-free-fast-5mps`): loosen the gate to see 5 m/s. The device is latency-bound: a call of 168 or 672 rollouts takes ~1-1.5 min on a 5090, so run a large `--pop` |
| `codesign_harmonic.py` | Experiment (GPU): does learning the tendon net together with the harmonic hover policy beat learning the policy alone? A small geometry population (`codesign_flight.py`'s genes); per individual a cradle trim, a shared policy-only stage, then a `policy` arm (gain, harmonic depths, crank speed) and a `codesign` arm (the same + 26 tendon log-factors) from the same checkpoint, by `learn_harmonic_policy.py`'s forward-mode gradients. Loss = hover tracking cost + `--w-power` x crank power + `--w-torque` x smooth peak crank torque, measured in the perturbed flights; rejected checkpoints roll back; arms compared on held-out flights. `--out D` (rerun to resume); outputs `g<gen>_t<try>/<base\|policy\|codesign>/`, `summary.jsonl`. Result: codesign never beat policy-only (finding `2026-11-13-codesign-harmonic-tendons-do-not-help`) |
| `cruise/` | CPU cruise of the free bird on the moving launch cradle: `cruise.py` (trim ladder: crank speed, body pitch, harmonic-pattern scale; negative v = reverse, `AXIS=z` = vertical; env `DT_MS`, `N_CRADLE`, `N_AVG`, `ITERS`, `PITCH_STEP`: use `N_AVG=16 ITERS=8 PITCH_STEP=0.1` above 3 m/s, the default Newton wanders on the noisy residual), `cruise_fly.py` (per-wingbeat LQR around a ladder trim, 120-wingbeat flight with and without pushes, smooth peak crank torque), `evalw.py` (the CPU cradle scorer they share), `tipspeed.py` (wingtip speed -> advance ratio), `schedule.py` (build / fly / export the hover -> cruise speed-scheduled LQR, `hover.cruise`; `fly --limit` caps the crank torque, `fly --dt-ms` overrides the schedule's dt), `learn_schedule.py` (learn every schedule row's gain by forward-mode gradients through `hover.mjx_flight`, GPU: `learn --chain f+|f-|z+|z-`, `--from` refines, `merge` builds the schedule npz); findings `2026-11-01-free-fast-5mps`, `2026-11-02-free-fast-hover-to-cruise`, `2026-11-10-diffsim-cruise-schedule` |
| `vast_jx.py` | Shell commands and file transfer on a vast.ai box through its Jupyter API, for when both ssh endpoints are dead (`gpu-box` skill) |
| `hover_cmd.py` | Command flight of the free bird (HOVER / FWD / REV / UP / DOWN) on the GPU: `learn` (~208 s warm), `dt`, `sensors`, `cpu` (CPU reference), `all`, `export` (-> a flight control `.tg` the viewer / GUI steer), `trims` (re-measures the edge trims `designs/hummer/free-hover/command_trims.npz` that `--preset fast` reads; GPU x64, ~24 min), `torque` (crank actuator cost vs hover on CPU: peak over every step and smooth peak, `--limit` re-flies with limited cranks); `learn --preset fast` = the shipped `command.tg` config (V_op FWD 0.75 / REV 0.65 / UP 0.5 / DOWN 0.45, ~235 s warm), no preset = r18; findings `2026-09-30-command-following-policy`, `2026-10-01-command-flight-faster` |

`src/codesign/`: `rig.py` (compile + settle a `.tg`, integrator/dt variants, tendon
pairs), `genome.py` (the packed theta), `metrics.py` (theta -> `Metrics` rollout),
`loss.py` (robust reward, `--objective`), `cpu_check.py` (CPU replay, transfer gate),
`artifacts.py` (design dirs: the writer and the reader), `train.py` (the run).

## Run

Smoke test (CPU, ~15 s warm, up to a minute cold):
```sh
uv run python opt/optimize_control.py --tg designs/hummer/hover-soft-it009p/shoulder.tg \
    --warmup-periods 0.2 --sample-periods 0.2 --iters-per-stage 1 --harmonics 2 --out /tmp/oc
```
It only proves the pipeline runs: on 0.2-period windows the metrics are meaningless
(a ~37000 mNm `tau_hat` baseline, `best tau=inf`, `swing=nan` are expected).
The default `--tg` is the codesign seed, `designs/hummer/hover`. Real runs go on a GPU
box (the `gpu-box` skill; run with `.venv/bin/python`, never plain `uv run`). The `run-codesign`
skill is the step-by-step; the July campaign's exact commands are in
`docs/history/codesign_campaign_2026-07.md` section 6 (frozen, pre-aero-fix numbers).

Compile time is the number of distinct graphs: one `jacfwd` per loss (per rotating batch
with `--rotate-batch`, the slowest, and slower still with rk4 in it), one forward per
full-matrix cell (`--bank-integrators` x `--dt-bank`) and per holdout cell (3 x
`--holdout-dts`). On a GPU these took 30-50 min per run. `export
JAX_COMPILATION_CACHE_DIR=~/.cache/jax` keeps the compiled graphs across runs with
identical results (a repeated CPU smoke run: 17 s -> 9 s).

## The genome

theta packs the active groups in this fixed order (`codesign.genome.Genome`):

```
[control 2K+1: a0_log, a_1..a_K, b_1..b_K]  unless --freeze-control
[f_log 1]                                  --tune-frequency
[stiff n][pre n]                           --tune-tendons (n = 24, or 12 with --lock-wings)
[pitch 4]                                  --tune-pitch
[motor 2]                                  --tune-motor-tendons
[sp 10]                                    --tune-strokeplane
```

a0 and every tendon/pitch/motor gene are log-factors of the design base (seeded 0 = 1x).
The command is `u(t) = a0 * (1 + sum a_n cos(n w t) + b_n sin(n w t))` on the crank-locked
clock `w = omega*exp(f_log + a0_log)`, which `theta_best.json` and `control.tg` record: inside theta
a_n/b_n are modulation DEPTHS; `theta_best.json` stores them ABSOLUTE (x a0). With
`--wavelet` the 2K coefficients are dyadic Ricker atom amplitudes instead.
`--init-codesign` seeds from an `evolve_codesign` genome or a `theta_full.json`: each
records its `layout` (the Genome), so the groups are matched by name (a group the seed
lacks starts at its default; a different K or tendon count is an error). Older files
without a layout are read BY POSITION as `[control][tendons 2n][motor 2]...[sp 10 last]`.

## The reward

`make_loss` returns `jit(jacfwd(loss))`: forward-mode gradients (MJX's solver loop is not
reverse-mode differentiable, and the parameter count is small). The loss aggregates the
variant rollouts of one design with a soft max/min (`--softmax-beta-start/end`):

```
R = wL*PhiL(soft-min lift) - wtau*Ptau(soft-max tau_hat) - wK*Ckin(amp band) - ws*S
    - w_swing*(swing/tau_max)^2 - w_lc*C_lc - w_power*P_inactive - w_overlap*C_overlap
    - w_gap*((max-min tau_hat)/tau_max)^2 - w_drift*max|drift|/tau_max          (maximized)
```

- **Lift**: one-sided soft floor `--lift-floor` (default 300 mN, smoothing
  `--lift-smooth`); optional `--lift-cap`. With `--lift-torque-tradeoff N` the floor is
  replaced by an N:1 peak-torque:lift trade anchored at the floor.
- **Amplitude**: two-sided band of `--amp-band-pct` around the seed's stroke amplitude, or
  the one-sided absolute `--amp-floor`.
- **Peak torque**: `tau_hat` is the soft-max over cycles of each cycle's Lp10 peak (the
  gradient surrogate); `tau_peak` is the exact per-cycle max, the certification metric.
  Judge designs by `tau_peak` on the full MJX matrix and on CPU replay, never by
  `tau_hat`.
- **Curriculum**: `tau_max` 300 -> 250 -> 200 -> 150 -> 100 mNm, clamped at `--tau-min`,
  `--iters-per-stage` each. `--single-stage` runs one stage at the baseline `tau_hat` and
  selects on objective (+ `--score-swing` x swing, converted to the objective's units
  as swing / baseline `tau_hat` x baseline objective) inside the amplitude band.
- `--w-lc` defaults to 0 (the cross-cycle variance gradient does not help); `C_lc`,
  `C_valid` and the rest of `Metrics` are logged either way.

### `--objective`

- **`torque`** (default): robust peak motor torque.
- **`power`**: robust mean SUPPLIED motor power (an exact window mean, so it can't be
  narrowed by duty-cycle tricks), normalized by the baseline. Peak torque drops to a soft
  ceiling guard (`--tau-guard`, default 4).
- **`energy`**: robust specific power P/L [W/N], lift soft-min in the denominator floored
  at `--lift-floor`. A linear `P - lambda*L` credit fixes the exchange rate, so any knob
  that buys lift below lambda W/N is a score fountain (run 7 farmed exactly that); the
  ratio prices lift at the design's own average P/L and is self-limiting. Do not add
  `--lift-torque-tradeoff` on top (make_loss zeroes the linear credit off `torque`).
- **`swing`, `overlap`, `tau_rms`, `power_crest`, `lift_ripple`**: that `Metrics` field,
  robust, over its baseline. **`swing_rms`**: 50/50 swing + tau_rms.

Selection scores and the full-matrix / CPU gates follow the same objective, and under a
non-torque objective a power spread wider than the gap threshold rejects a candidate the
way a torque spread does. Self-check: `uv run pytest -q tests/test_reward.py`.

## Robustness and certification

- `--tri-integrator` (euler + implicitfast + rk4) and `--tri-timestep` (euler at dt x
  `--tri-timestep-factors`, default 0.5 2.0): every loss evaluation rolls those variants.
- `--rotate-batch K`: a bank of (`--bank-integrators` x `--dt-bank`) cells; each iteration
  draws one of `--n-batches` random K-cell mini-batches (with `--dt-jitter`,
  `--warmup-bank`, `--precision-perturb`). Every `--full-check-every` iterations the full
  bank is evaluated on `--full-sample-periods` (set >= one torque-beat period, ~24):
  candidates within `--full-gap` spread, stationary (`--drift-gate`) and holding lift
  become `robust_best/`. `--holdout-dts` are evaluated only at the end.
- `--cpu-every N`: the CPU transfer gate. The current design runs on MuJoCo CPU under the
  run integrator (+ implicitfast/rk4 in tri/rotate mode, + `--cpu-timestep-factors`);
  within `--cpu-gap` and stationary it can become `cpu_best/`.
- `--control-after N` freezes the control genes (all but a0 with `--a0-free`) and the
  stroke plane for the first N iterations of each stage and snapshots `preharmonics/`
  (and the `*_preharmonics` bests) at the first stage's unlock.
- `--lock-wings` geometric-means each L/R tendon pair at load and tunes 12 mirrored
  pairs instead of 24 independent tendons, so both wings stay one design. Check:
  `uv run pytest -q tests/test_wing_lock.py`.
- `--aero-substep` (default 4, the CPU runtime's cadence) recomputes aero every N steps
  and holds it in between; euler (the default `--integrator`) is the integrator where MJX
  and CPU MuJoCo agree per step. `--added-mass` turns on the unsteady aero term in both.

Winner priority at the end of a run: robust_best > cpu_best > mjx best; the holdout uses
the first one that exists.

## Outputs (`--out`, default `opt/runs/`)

Each design dir (the run root = running best, `stage_<N>mNm/`, `checkpoints/itNNN/`
every 3 iterations counted across stages, `cpu_best/`, `robust_best/`, `*preharmonics/`) holds `shoulder.tg`
(control repointed), `control.tg`, `theta_full.json` (the raw theta: an
`--init-codesign` seed), `theta_best.json`, `tendon_optimized.json`,
`motor_tendon_optimized.json`, `pitch_optimized.json`, `strokeplane_optimized.json` and
`log.json`; the run root also gets `cpu_validation.json`. The JSON thetas carry
`"time_origin": "settle_end_reset"`; harmonic ones from before 2026-09-24 lack it, warn
on load, and replay with `design_io --pre-clock-fix-dt` (AGENTS.md "Harmonic clock").
The layout is documented in
`src/codesign/artifacts.py`, which also reads it back:

```sh
uv run python opt/design_io.py opt/runs/cpu_best --integrator euler implicitfast --timestep 0.06
```

`design_io.py` also replays a committed design dir on its own `control.tg`; with
`--periods 24` it runs the certification doctrine (the `certify-design` skill). The seed
`designs/hummer/hover` certifies at 193.1 mNm worst case this way, at 187-210 mN lift: its
passive pitch settles into a ~190 mN or a ~210 mN mode depending on dt and integrator.
(The campaign log's 174.7 mNm / 358-364 mN predate the 2026-09 aero fixes.)

## Known issues (kept as-is for now; each fix changes outputs; keep in sync with AGENTS.md "Known bugs")

- `--lift-floor` (and `run_gui`'s `lift_floor`) default to 300 mN, picked when the aero
  assumed the hinge edge always leads and sat on the leading edge. The seed now makes
  187-210 mN, so the floor binds from the first step; pick a new one before the next run.
- MJX sizes its warmup/sample windows by the design period, not the crank-locked one
  (step counts are static, a0_log is not), so once a0 moves its window is not whole flap
  cycles while the CPU gate's is: at a0_log = 0.05, mean power reads 1.5% apart. (`C_lc`
  alone is resampled onto the crank's own cycles.)
- Tendons are two-way springs (one `springlength`): a tendon shorter than its rest length pushes, and the
  optimizer can use that. `pull_only = true` under a design's `tendons:` block emits cables instead; only
  the mini designs use it (AGENTS.md "Known bugs", finding `2026-11-28-tendons-are-two-way-springs`).
- Mini designs: wing against wing contact is not modelled, and neither `mini/es4.py` nor `codesign_flight.py` checks it;
  their physics overstates lift (finding `2026-12-21-mini-physics-audit`). Check a design with `mini/realism.py`.
- `--wavelet` writes a `control.tg` (`basis = wavelet`, `w_j = ...`) that no runtime tool
  loads (`load_control` rejects it), and `design_io` KeyErrors on its `theta_best.json`.
- The validity-penalized Adam stage (`--w-valid`, `--alpha-stall-deg`, `--k-max`, ...)
  and `--init-tendons` were removed with `opt/run_validity_codesign.sh`; `C_valid` is
  still computed and logged but no longer enters the loss. Restore from git history
  (before commit 0b4f12d) if that campaign is rerun.
- `hover_cmd.py learn` picks the flown tilt map by the smallest per-axis post-ILC envelope (ties -> the 5 deg map),
  not by V_op: one noisy envelope cell can pick the 5-deg map, which cannot fly above FWD ~0.35 m/s. `--ff-trims`
  (on in `--preset fast`) forces the trims' map. The per-wingbeat model's attitude columns carry an unlabelled
  velocity change unless `--lin-rigid-rotation` (on in `--preset fast`; AGENTS.md "Known bugs", free flight).
