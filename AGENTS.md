# Agent guide for DiffSimAvesBot

The canonical instructions for every coding agent (Claude, Codex, Cursor, Copilot, Gemini, ...)
working in this repo. `CLAUDE.md` imports this file; keep tool-specific notes out of here.

## What this is

A tensegrity flapping-wing robot in simulation. A `.tg` design (morphology + Fourier
crank-velocity control) compiles to MuJoCo XML and runs on a CPU reference simulator
(numpy quasi-steady blade-element aero), on a differentiable JAX/MJX port of it, and
under gradient and evolutionary co-design that tunes the control and the tendon net.

Pipeline: `designs/<bird>/<name>/{shoulder,control}.tg` -> `src/morphology` (parser +
compiler) -> MJCF -> `src/runtime` (CPU step; `mjx/` port) -> `src/codesign` + `opt/`.
Free flight: `src/flying.py` turns the bench rig into a free-standing bird and `src/hover/`
flies it (hover policy in `designs/hummer/free-hover/control.tg`).

## Documentation is part of the change

**Every decently sized change updates the docs in the same commit** (at the latest before
its branch merges). Decently sized = anything a new agent would otherwise get wrong:

- it adds, moves, renames or deletes a module, CLI, design, file format or workflow;
- it changes behavior, a default, a flag, or a design's numbers;
- it finds a gotcha, a known bug, or a result that overturns an earlier claim.

A result, decision or negative result (something tried that failed) gets its own
`docs/findings/` file (template: `docs/findings/README.md`). A finding that gets
overturned is not deleted: set its `status: superseded` and `superseded_by:`.

Update the one place that owns the fact (link to it elsewhere, don't copy it):

| doc | owns |
|---|---|
| `AGENTS.md` (this file) | the map: layout, commands, conventions, gotchas, known bugs. Keep it short |
| module docstrings | what the module does and the command that runs it |
| `.claude/skills/*/SKILL.md` | step-by-step workflows (see Skills) |
| `designs/README.md` | one row per design: what it is, lineage, certified numbers, which tools default to it |
| `opt/README.md` | optimizer genome, reward, flags, outputs; Known issues (synced with Known bugs here) |
| `docs/findings/` | one dated file per finding, decision or negative result, with a status (current / re-check / superseded) |
| `docs/flight_demos.org` | the free airframe, free-flight status and findings, the renders |
| `README.md` | the human quickstart |
| `docs/history/` | frozen campaign logs: never update them, never cite their numbers as current |

A doc claim that no longer matches the code is a bug: fix or delete it, don't annotate
around it. Run every command you document.

## Skills (step-by-step workflows)

Plain Markdown in `.claude/skills/<name>/SKILL.md`. Claude Code loads them by itself;
any other agent should read the matching one before starting that kind of task.

| skill | when |
|---|---|
| `certify-design` | trustworthy CPU numbers for a design or optimizer result, and why the rules are what they are |
| `run-codesign` | optimizer smoke test and real runs, reading outputs, promoting a result into `designs/` |
| `free-flight-policy` | the free-standing bird: how the hover policy works, re-deriving it after any change, verifying it |
| `delta-jobs` | GPU jobs on NCSA Delta: `opt/delta.sh` queues a snapshot of the checkout with Slurm, watches it, fetches results. Use it before renting |
| `gpu-box` | vast.ai boxes: rent, sync the private repo, CUDA jax, launch / monitor / fetch, destroy |
| `golden-harness` | check / capture rules, ADAPTER and `PATHS`, what a recapture commit says |
| `add-or-edit-design` | `.tg` dialect, strict parser, bird tags, overrides, flight-control keys, tool defaults |

`.claude/agents/librarian.md` is a read-only lookup subagent over all of the above plus
`docs/findings/` and git history: ask it instead of reading long docs into your own
context (any agent that can spawn subagents can use its prompt).

## Layout

| path | purpose | start at |
|---|---|---|
| `designs/` | committed designs: `shoulder.tg` = the whole morphology, `control.tg` = the crank command | `designs/README.md` (every design, lineage, certified numbers, which tool defaults to it) |
| `src/design_paths.py` | tool-default designs | `DEFAULT_HUMMER_TG` (hummer/hover), `FREE_HOVER_TG` (hummer/free-hover), `HOVER_BASE_TG`, `LEGACY_BASELINE_TG`, `EAGLE_TG` |
| `src/morphology/` | `.tg` -> MJCF compiler | `compile.compile_file`; `tg_parser.load_morphology` -> `model.py` dataclasses; `geometry.py`/`tendon_net.py` (strut poses, 12 sigma tendons); `motor_tendons.py`; `emit_mjcf.py`/`emit_eagle.py`/`mjcf_parts.py`; `wing_geometry.py` (posed wing mesh -> aero strips, hinge offset) |
| `src/compile_tg.py` | compile CLI | `compile_tg(tg, out)`, what every tool calls |
| `src/runtime/` | CPU runtime (the reference) | `sim.py` (`PlateWingSim`, `rest_state`: the canonical step and force order); `aero.py` (blade-element aero, the one home of aero coefficients and `set_unsteady_aero`); `control_signal.py`, `crank.py`, `wing_pitch.py`, `disk_orientation.py`, `eagle_*.py`, `wing_cables.py`, `realtime.py` |
| `src/runtime/mjx/` | JAX/MJX port (jit/vmap, differentiable) | `aero.py`, `aero_runtime.py` (`aero_wrench`), `rollout.py` (`physics_step`, `build_drive_config`, `simulate`) |
| `src/codesign/` | co-design library | `rig`, `genome`, `metrics` (`build_rollout`), `loss`, `train`, `cpu_check`, `artifacts` (design dirs: write + read back) |
| `src/hover/` | free-flight hover of the standalone bird | `launch` (phase-locked drive, which eases changes over a wingbeat for a vectored control only; launch cradle, strobed state, `fly`), `policy` (flight control `.tg` + MLP load/write), `trim` / `lqr` (CLIs), `sensors` (IMU + mocap sensor model), `reduced` (SOF / LQG on a channel subset; CLI), `evaluate` (policy/sensor flags shared by the opt tools), `cruise` (hover -> cruise speed-scheduled LQR, `cruise_schedule` key); device (MJX, GPU) port: `mjx_flight` (released flight, batched; CPU-exact in x64), `mjx_sensors` (sensor model + observers), `mjx_cradle` (cradle + trim); `env` (old MJX loop for BPTT, not CPU-exact); `fast` (`fast.c` + `fast.py`: the step loop in C, on with `HOVER_FAST=1`; Python stays the reference); `vector` (force-vectored flight: flap rate, ripple and phase offset per crank, `vector_schedule` key) and its device port `mjx_vector`; command flight (HOVER / FWD / REV / UP / DOWN): `command` (servo, tables, ILC, metrics; `LiveCommand` flies a live command), `mjx_command` (its batched device flights); the `free-flight-policy` skill |
| `opt/` | co-design and free-flight CLIs | `optimize_control.py`, `evolve_codesign.py`, `design_io.py` (CPU replay/certify), `run_gui.py`, `diag_mjx_cpu_parity.py`; hover: `hover_gpu.py` (the GPU path: parity / trim / linearize / verify / sweep / mc / derive / bench), `verify_hover.py`, `push_sweep.py`, `hover_mc.py`, `distill_hover.py`, `train_hover.py`; `hover_cmd.py` (command flight: learn / dt / sensors / cpu / export); `codesign_flight.py` (joint morphology + flight co-design: Pareto front of hover W/N, hover or envelope peak torque vs top trim speed); `codesign_harmonic.py` (experiment: harmonic hover policy with vs without learned tendons; codesign did not win, finding `2026-11-13-codesign-harmonic-tendons-do-not-help`); `cruise/` (CPU cruise trims and closed-loop cruise flights); `mini/` (tools for the target-size bird, see its README; `mini/vec.py` trims, identifies and flies force-vectored flight, `mini/vec_search.py` searches the shape, `mini/realism.py` checks if a design is physically credible); see `opt/README.md` |
| `src/*.py` | runners and viewers | `run_fixed_frequency.py`, `run_mjx_fixed_frequency.py`, `view_fixed_frequency.py`, `view_eagle.py`, `view_free_hover.py` (free flight under a flight control; steers a command control live); `flying.py` (bench scene -> free-flying airframe) |
| `src/demos/` | headless MP4 renders | `render_*.py` (`--self-check` asserts without rendering) |
| `plot_fixed_frequency_gui.py`, `src/gui/` | Tk design inspector and its simulations | |
| `tests/`, `tests/golden/` | pytest suite; golden behavior harness | `tests/golden/harness.py` docstring |
| `docs/` | `findings/` (dated findings, decisions, negative results); `flight_demos.org` (free airframe, free-flight status and findings, renders); `history/` (frozen campaign logs, pre-2026-09 numbers) | |
| `assets/wing.stl` | the wing mesh the aero strips are measured from | |
| `paper/rss2026/` | RSS 2026 long abstract (sections III-B, III-C, IV, V): `main.tex`, `references.bib`, figures | `make_data.py` (CPU sims -> `figs/data/`; env `DESIGN`, default `designs/hummer/free-mini4`, the only bird in the paper), `make_figures.py` (also reads `figs/data/{search,learning}.npz`, packed from `opt/runs_vec` logs; every figure shows the free-flying bird in its hummingbird skin, never the bench rig, and needs the rufous meshes, `flying.BIRD_ASSETS_DIR`), then `pdflatex` + `bibtex` |

Names that mislead:

| name | what it is |
|---|---|
| `shoulder.tg` | the whole morphology, not just the shoulder |
| `plot_fixed_frequency_gui.py` | the design-inspector GUI (`src/gui/` is its backend) |
| `opt/run_gui.py` | a second, unrelated Tk GUI: the codesign launcher |
| `opt/design_io.py` | CPU replay / certification of a design dir |
| `*_fixed_frequency` | run under the design's own control signal (harmonics included) |

## Commands

Python is managed with `uv`: `uv sync`, `uv run python <script>`, `uv add <pkg>`. No lint
suite is configured. Most CLIs take `--tg` (defaults live in `src/design_paths.py`) and `--help`;
exceptions: `opt/design_io.py` takes a design dir and `plot_fixed_frequency_gui.py`
parses no arguments (`--help` launches the GUI).

```bash
uv run python src/compile_tg.py --tg designs/hummer/hover/shoulder.tg --out scene.xml
uv run python src/run_fixed_frequency.py --tg designs/hummer/hover/shoulder.tg --periods 5   # CPU lift stats
uv run python src/run_mjx_fixed_frequency.py --tg designs/hummer/hover/shoulder.tg --periods 5  # same, on MJX
uv run python opt/design_io.py designs/hummer/hover --integrator euler   # CPU replay: lift / peak torque / power
uv run python plot_fixed_frequency_gui.py         # design inspector (Tk)
uv run python opt/optimize_control.py --help       # gradient co-design; see opt/README.md
uv run python opt/verify_hover.py                  # free-standing bird: fly its hover policy on CPU, with pushes
.venv/bin/python opt/hover_gpu.py derive --out D --dt-ms 0.10 0.13 0.16   # the same loop batched on a GPU box
opt/delta.sh help                                 # queue GPU jobs on NCSA Delta (the delta-jobs skill)
uv run pytest -q                                   # unit tests + the golden quick tier (~50 s)
uv run python -m tests.golden check [--quick]      # behavior check (see below)
```

- `compile_tg.py` with no `--tg` compiles `designs/hummer/legacy-baseline/` (the June
  demo baseline, not a hover design). Everything else defaults to `designs/hummer/hover`.
- **Certify** a design (CPU worst-case peak torque; the `certify-design` skill): run
  `opt/design_io.py <dir> --integrator euler implicitfast rk4 --periods 24` and the same
  with `--timestep 0.03 --integrator euler implicitfast`; the worst peak printed is the
  number. Compare lift per passive-pitch mode (see Gotchas).
- **Viewers** (`src/view_fixed_frequency.py`, `src/view_eagle.py`, `src/view_free_hover.py`) need `mjpython` on
  macOS; see Gotchas for the command. Headless alternatives:
  `view_eagle.py --gif out/eagle.gif`, `src/demos/render_*.py`.
- **Renders**: `src/demos/render_*.py --self-check`. `render_free_bird.py` films free-mini4 under its own controller, feathered (hover, 0-5-0 m/s, pushes, a look at the
  tensegrity shoulder in slow motion; `out/free_bird/*.mp4`). The free-flight clips
  (`render_configs`, `render_flight_phases`, `render_stroke_plane`) apply no assist
  forces and do not run the hover policy yet, so the bird falls (Known bugs). The `render_antiphase` and `render_bilateral_control` self-checks and
  `render_configs --config collision|ceiling --dry-run` already fail their asserts;
  compare before/after, do not expect PASS.
- Tools default `--scene` to the repo-root `scene.xml`: pass `--scene <tmp path>` when
  running tools concurrently, or they overwrite each other's scene.

## Conventions

- **Designs**: a design is a directory `designs/<bird>/<name>/` with `shoulder.tg` and the
  `control.tg` it names (`control = control.tg`, resolved beside it; a relative
  `meshdir = assets` resolves against the repo root). Add a design as a new dir and a row
  in `designs/README.md`; point tool defaults at it only through `src/design_paths.py`.
  Nothing reads a design from the environment: tools take `--tg` and pass the parsed
  `Morphology` down.
- **Bird tags**: every `.tg` starts with `bird = hummer` (plate wing) or `bird = eagle`
  (three-linkage bone wing). Tools refuse a design of the wrong bird and a control of
  another bird (`require_bird`).
- **Strict `.tg` parser**: unknown keys, unparseable lines, brace parts without `:` and
  overrides that name no tendon all raise. Literals carry their unit: `mm`, `cm`, `g`, `ms`
  are scaled to SI; an angle converts to radians when its literal says `deg` (station
  angles and `arrange.angle` stay degrees by design; see the `tg_parser.py` docstring).
  Keys old files carry that nothing reads (`force_scale`, `body_torque`, `cop`, disk
  `outboard`, ...) are accepted and ignored so old files still parse.
- **Tendons**: `M[station][face]` / `F[station][face]` anchors in `.tg` compile to legacy
  node names (`t1`, `t1_2`, ...). Six sigma-generators expand to 12 structural tendons; the
  R-side geometry mirrors L exactly, materials need not (`overrides:` are per tendon; the
  flagship's L and R differ). Structural rest lengths are **derived** from posed anchor
  distance x pretension, never hand-written. Every tendon is a two-way spring unless the
  `tendons:` block says `pull_only = true` (Known bugs).
- **Quaternions** are MuJoCo **w-first**: `[w, x, y, z]`.
- **Harmonic clock**: `data.time` is reset to 0 after the rest settle, so the control's
  harmonics start at rollout start. CPU replay and export use the MJX rollout's
  crank-locked clock (`Genes.clock_factor()` = exp(f_log + a0_log)). Old claims that
  "harmonics are dt-specialized" were this clock bug. Harmonic artifacts written before
  the reset (649cab1, 2026-09-24) drove from time 2000*dt: only the four committed
  harmonic designs were rotated. Replay any other (a run dir's `theta_best.json` or
  `control.tg`) with `opt/design_io.py <dir> --pre-clock-fix-dt <the run's --timestep>`,
  and rotate an old `theta_full.json` / `codesign_seed.json` before `--init-codesign`:
  a' = a cos(th_k) + b sin(th_k), b' = b cos(th_k) - a sin(th_k), th_k = k*w*2000*dt
  (w = the file's `omega`, or 2 pi f*exp(f_log + a0_log) for a genome). New JSON artifacts
  carry `"time_origin": "settle_end_reset"`; loading a harmonic one without it warns.
- **Aero** follows the mounted wing mesh (strips, per-strip hinge offset, root offset come
  from `wing_geometry.py`); lift follows the chordwise flow whichever edge leads; aero is
  recomputed every `aero_substep` (default 4) steps and its generalized force held in
  between: CPU `PlateWingSim`, the codesign MJX rollout and `run_mjx_fixed_frequency`
  hold the same way. MJX's `build_aero_config(substep=)` only sizes the added-mass
  finite-difference window; the hold is the caller's, and `rollout.simulate` recomputes
  every step. Keep the CPU (`runtime/aero.py`) and MJX (`runtime/mjx/aero.py`)
  implementations consistent: change both or neither, then run
  `uv run python opt/diag_mjx_cpu_parity.py --steps 40` (per-step CPU vs MJX diff).
- **No fake forces**: `qfrc_applied` holds only aero, the wing-pitch limiter and, with
  `slack_damping = false`, the correction that makes the tendons strings; free flight gets no assist wrench, weight cancel or scaled gravity. The
  bird is flown only through its four crank motors.
- Do not hand-edit a compiled `scene.xml`; edit the `.tg` and recompile.
- Commits: one change per commit, imperative subject in the repo's style (`git log`).

## Free flight: flight control files (`src/hover/`)

- `designs/hummer/free-le-hinge/` is the same bird re-tuned for efficiency (pitch hinge moved toward the wing's leading
  edge, stiffer symmetric net): hovers at 7.0 Hz for 12.7 W instead of 8.54 Hz / 16.7 W (finding `2026-10-26-le-hinge-free-bird`).
  `designs/hummer/free-lowfreq/` is it re-tuned by a CPU search (bigger wing, longer throw): 5.87 Hz, 9.25 W (finding
  `2026-10-27-free-lowfreq-search`; trimmed with `cradle_hz`, linearized with `hover.lqr --rigid-rotation`).
  `designs/hummer/free-lowtorque/` (its successor, tuned for peak torque): 5.43 Hz, 7.89 W, smooth peak crank torque
  125-136 mNm; `command.tg` steers it (FWD 0.5 / REV 0.6 / UP 0.35 / DOWN 0.6 m/s, `opt/hover_cmd.py learn --tilt-maps 15`).
  `designs/hummer/free-fast/` (GPU co-design of it): hovers at 5.89 Hz / 8.57 W / 123 mNm and cruises in closed loop on CPU
  at 3.5-5.0 m/s (5 m/s: 9.2 Hz, 18.4 W, smooth peak 170 mNm; finding `2026-11-01-free-fast-5mps`); `cruise.tg` flies it
  from hover to 5 m/s forward, 2 reverse, 2 up and 1.5 down, one axis at a time (speed-scheduled LQR, `hover.cruise`; cranks limited to
  200 mNm; arrow keys in the viewer; findings `2026-11-02-free-fast-hover-to-cruise`, `2026-11-02-free-fast-arrow-key-flight`). Cruise tools: `opt/cruise/` (fast flow needs dt <= 0.065 ms, and
  16-beat cradle averages above 3 m/s).
- `designs/hummer/free-hover/` is the free-standing bird (226 mN; `flying.to_airframe`). A **flight control**
  `.tg` carries its whole policy: per-crank harmonics `a_<n>.<crank>` / `b_<n>.<crank>` (absolute rad/s,
  cranks `L_t1 L_t4 R_t1 R_t4`), `hover_attitude = w x y z` (release attitude), `phase_lock` (crank encoder
  lock, 1/s), optionally `closed_loop = <mlp>.npz` (per-wingbeat MLP; omit = open loop) and `cradle_hz` (launch-cradle
  bandwidth, default 1.5; ~flap frequency / 5.5 below ~7 Hz, finding `2026-10-26-launch-cradle-rings-slow-birds`). Plain controls
  are unchanged; `drive_command` returns one command per crank only when a file has per-crank keys.
- Load/write with `hover.policy` (`load_flight_policy`, `write_flight_control`). `hover.launch` = the
  phase-locked drive, launch cradle (holds the mean pose while the flapping settles; removed at release)
  and strobed per-wingbeat state. No force of any kind acts after release.
- Tools: `PYTHONPATH=src uv run python -m hover.trim --out new.tg` (open-loop trim),
  `PYTHONPATH=src uv run python -m hover.lqr --out lqr.npz`, `opt/distill_hover.py` (LQR -> MLP),
  `opt/verify_hover.py` / `opt/push_sweep.py` (CPU checks), `mjpython src/view_free_hover.py`
  (P = push, O = toggle closed loop). The GUI's Viewer tab launches it for a flight control.
  `opt/train_hover.py` (reverse-mode BPTT through `hover.env`, `iterations=1`) is kept as a negative result:
  it diverged past one wingbeat. Forward-mode gradients through the exact `hover.mjx_flight` do work:
  `opt/learn_harmonic_policy.py` learns the harmonic gain from zero to LQR parity and tunes the LQR past it
  (finding `2026-11-09-diffsim-harmonic-gain-parity`; free-fast's `diffsim_gain_{zero,tune}.npz`).
  `hover.mjx_flight.fly(..., crank_skip=5)` also returns per-wingbeat crank motoring power and smooth peak torque (differentiable).
- **Sensors** (`hover.sensors`, `hover.reduced`): `fly(..., sensor=Sensors(...))` feeds the policy an
  18-channel reading (pos att vel w gyro acc; IMU noise + bias at the IMU rate, an on-board attitude filter,
  mocap noise/latency) instead of the true state; `hover.reduced` designs SOF / LQG controllers on any
  channel subset from the sensor model `hover.lqr` now saves in `lqr.npz`. Without sensor flags every tool
  flies the true state exactly as before. Workflow: the `free-flight-policy` skill, "Sensors".
  Result (datasheet noise): with mocap position, an LQG on `pos,att,w` designed with `--noise-scale 1`
  needs no velocity and hovers level; IMU-only holds attitude but walks, sinks and tilts with the accel
  bias (findings `2026-09-26-hover-minimal-inputs`, `2026-09-26-hover-imu-noise`).
- **GPU first, CPU as the reference**: `opt/hover_gpu.py` runs trim, linearize + LQR, distill, verify, push
  sweep and sensor-noise Monte Carlo as vmapped MJX flights (`hover.mjx_flight` / `mjx_sensors` / `mjx_cradle`).
  They are the CPU code step for step: in x64 they match `hover.launch` to ~1e-11; the float32 GPU default
  keeps every verify / sweep verdict and stays within a few % of a push (`mjx-free-flight-parity` finding).
  Device knobs that matter: never `iterations=1` (it walks the trim: 5-8x the error), line search 8 is enough,
  contacts off (the free bird has none). Confirm a promoted policy once with the CPU `opt/verify_hover.py`.
- **Command flight** (`designs/hummer/free-hover/command.tg`: `command_loop` + `command_observer` keys): a
  one-trim linear servo that follows HOVER / FWD / REV / UP / DOWN at FWD 0.75 / REV 0.65 / UP 0.5 / DOWN 0.45 m/s,
  learned on the GPU in ~4 min (`opt/hover_cmd.py learn --preset fast`, then `export` writes the `.tg`; no preset =
  the old 0.3 m/s r18 config; it reads the measured edge trims `command_trims.npz`, re-measured by `opt/hover_cmd.py trims`).
  Crank-cost flags (`opt/hover_cmd.py torque`): over every step the crank torque exceeds 1.5x hover at FWD 0.70 / 0.75,
  REV 0.70 / 0.75, UP 0.5 and DOWN 0.45 / 0.48, and 32-55x in random command flights. These are one-step impulses
  at wingbeat boundaries; with the cranks limited to 1.5x hover it flies the same. The smooth peak exceeds 1.5x only
  at DOWN 0.48, beyond the exported envelope (= the certified V_op: the viewer / LiveCommand clip to it).
  Steer it in `src/view_free_hover.py` (hold the arrow keys, like a game; `pynput` for key releases) or the GUI's Viewer tab buttons; `--sensors`
  flies it on mocap position + IMU (the minimal input set that follows every command; weaker at the new speeds: x1 noise
  89-99% survival). Reports: findings `2026-09-30-command-following-policy`, `2026-10-01-command-flight-faster`; workflow: the `free-flight-policy` skill, "Command flight".
- `designs/hummer/free-mini/` is the free bird at the planned robot's size (22.2 g with a battery box, 0.25 m tip to tip, 19.41 Hz, 189 mNm, 0.02 ms step;
  finding `2026-11-29-free-mini-redesign`; made with `opt/mini/`, see its README). It breaks three habits of the 0.70 m birds: `hover.trim` and `hover.lqr`
  do not work on it (trim it with `opt/mini/dtrim.py`, control it with `opt/mini/sysid.py`'s `--ctrl` file `hover_arx.npz`), the `opt/` tools need
  `--dt-ms 0.02` / `DT_MS=0.02`, and any search at this size must check the stroke angle: without that check it finds a rotor (the wing turning full
  revolutions, which the model allows because tendons pass through each other). Its two wings also pass through each other (Known bugs).
- `designs/hummer/free-mini2/` is `free-mini` at 0.21 m tip to tip with the crank motor sized for the bird (`disk { damping, armature, kv }` x0.16;
  finding `2026-12-02-free-mini2-sized-motor`): 23.1 g, 19.41 Hz, 87 mNm, 13.2 W; it recovers pushes inside 108 mNm and flies 2 m/s forward, reverse and up
  and 1 m/s down (`sched_fwd.npz`, `sched_axes.npz`, `opt/mini/msched.py fly`). With the light rotor, identify with `KICK_SCALE=0.1 U_STD=0.002` and 6-beat
  flights (`opt/mini/sysid.py`), and build a schedule from one trim pattern only. **These flights do not hold on corrected physics** (Known bugs;
  finding `2026-12-21-mini-physics-audit`).
- `designs/hummer/free-mini3/` is the target-size bird on corrected physics (finding `2026-12-21-free-mini3-force-vectored-flight`): 28.5 g, 0.23 m,
  27.7 Hz, 9.8 W, 46 mNm. Its `vector_schedule` flies hover to 5 m/s and back, sideways, up and down, and recovers 3x pushes
  (`opt/mini/vec.py fly`). It has only 9% spare lift, and a wing 10% off its modelled mass loses the 5 m/s flight.
- `designs/hummer/free-mini4/` is the one to start new target-size work from (finding `2026-12-22-free-mini4-naturally-steady-at-5-mps`): string tendons
  (`slack_damping = false`), 36.1 g, up to 0.27 m, 27.7 Hz, 8.1 W, 56 mNm, 24% spare lift; 7.5 W at 5 m/s. It flies 0-5-0 m/s, side/up/down moves and 3x pushes
  at 0, 3 and 5 m/s, and keeps 0.17 of each flap-rate correction in its trim (`keep`), which carries wings 20% too heavy and 2 g of extra payload
  through 0-5-0 (2.5 g sinks it). A stiffer shoulder net gives it more spare lift for more hover power (1.5 times: 1.87 times the weight, 9.9 W; not flown; finding `2026-12-23-free-mini4-tendon-stiffness-sets-spare-lift`). Its gain is the finite-difference LQR, tuned on random flights of birds with weight errors (finding `2026-12-22-tuning-on-random-flights`); gains learned from zero (`opt/mini/vec_learn.py`) take pushes with less
  tilt but lose long maneuvers (finding `2026-12-22-learned-vs-finite-difference-gain`).
- **Any change to the free bird or its physics invalidates its policy**: re-derive it
  (trim -> LQR -> distill -> verify, ~3 min on a laptop, or `opt/hover_gpu.py derive --trim` on a GPU) with the
  `free-flight-policy` skill. The command policy too (`opt/hover_cmd.py learn` + `export`).

## Behavior contract: the golden harness

`tests/golden/` recomputes every piece of repo behavior (parse, compile, CPU rollouts,
aero, MJX, the optimizer CLI) and compares it with `tests/golden/baseline.json`: exactly
for CPU/numpy, within `JAX_RTOL` for JAX/MJX. The harness docstring is the contract.

- `uv run python -m tests.golden check [--quick] [-k PATTERN]` diffs against the
  baseline; `--quick` skips the JIT-heavy full tier (`mjx/*`, `optimizer/cli`), and
  `uv run pytest -q` runs the quick tier. After any refactor, `check` (full) must be
  all-PASS.
- `capture [--quick] [-k PATTERN]` merges recomputed items into `baseline.json`. A
  recapture is legitimate only for a deliberate, reviewed behavior change (a physics fix,
  a design edit): recapture just the affected items with `-k`, in the commit that makes
  the change, and list which items moved and by how much in the commit body. Never
  recapture to make a refactor pass.
- When code or designs **move**, edit only the harness's ADAPTER section (imports, thin
  wrappers, and `PATHS`, which maps logical design names like `shoulder`, `baseline`,
  `eagle`, `soft_it009p` to their current `.tg` paths). Baseline keys are logical names,
  never paths.

## Gotchas

- **mjpython on macOS**: the MuJoCo viewers need `mjpython`, which lives in `.venv/bin`
  (so `uv run mjpython`), and with uv's standalone Python it cannot find `libpython`
  ("failed to dlopen ... libpython3.12.dylib") until you point it there:
  `DYLD_LIBRARY_PATH=$(uv run python -c 'import sys;print(sys.base_prefix)')/lib uv run mjpython src/view_fixed_frequency.py`.
  The GUI's Viewer tab sets the variable itself.
- **Tk (GUIs)**: if `tk.Tk()` fails with "Can't find a usable init.tcl" (sandboxed shells),
  export `TCL_LIBRARY=$B/lib/tcl8.6` and `TK_LIBRARY=$B/lib/tk8.6` with
  `B=$(uv run python -c 'import sys;print(sys.base_prefix)')`.
- **Parallel runs on one design**: `codesign.rig.setup` holds `opt/.compile.lock` (flock)
  across compile + load, but `opt/design_io.py` / `artifacts.reconstruct_design` write
  `_recon_scene.xml` inside the design dir with no lock. Two `design_io` processes on the
  same design dir (e.g. the two certification commands) race on that file: run them one
  after the other, or on a copy of the dir. Likewise pass distinct `--scene` paths.
- **Golden harness off the capture platform**: the CPU items compare exactly, so on Linux x86
  (Python 3.13, mujoco 3.10.0, jax 0.10.2) the quick tier already fails 23 of 32 items at a clean
  checkout (model/rest/cpu/drive/aero). There, compare `check --quick` output before and after a change
  (it must be identical) instead of expecting all-PASS.
- **Free-flight floor**: the free-flight scene has a floor 0.25 m below the release COM. The device flies
  contacts off (free air); on CPU a descending flight hits it (struts touch from ~13 wingbeats of DOWN), so CPU
  checks of command flight disable contacts (`opt/hover_cmd.py cpu`; the viewer moves the floor away).
  The committed `designs/hummer/free-hover/lqr.npz` is stale against today's code (A 15.6%, B 8.4% off):
  linearize afresh (in x64 on the device: float32 finite differences are 12-17% off) for new designs.
- **Free-bird crank power is mostly the crank disk hinges' damping** (`disk { damping }` in the `.tg`, 0.001 N m s/rad unless it is set):
  4 x 0.001 x w^2 = ~3/4 of hover power, aero ~1/5. W/N comparisons are mostly crank-speed comparisons; lower W/N
  means more lift per revolution (finding `2026-10-26-crank-hinge-damping-dominates-power`). Score a free-bird design
  with >= 30 cradle beats and check the beat-to-beat lift spread. Below ~7 Hz the default 1.5 Hz launch cradle rings
  (period-5 lift) and its trim stops matching free flight: set `cradle_hz` (finding `2026-10-26-launch-cradle-rings-slow-birds`).
- **Crank power has two definitions.** The designs table, the findings and the paper quote MOTORING power (the
  positive part of each crank's torque x speed; `mjx_flight.fly`'s number). The net work is about 5% lower
  (free-fast hover: 8.57 W motoring, 8.15 W net) and is the one an energy balance closes on: 68% crank hinge
  damping, 24% aero, 6% tendon limit rows, 2% tendon dampers (finding `2026-11-28-free-fast-physics-audit`).
- **Peak crank torque is integrator-sensitive at 0.13 ms.** Euler reads free-fast's tethered peak as 122.5 mNm
  and stays within 0.5% down to 0.0325 ms. implicitfast reads 167 mNm at 0.13 ms and 134 at 0.0325, RK4 144 at
  0.13: their error is first order in the step and converges to Euler's value. Quote free-bird peaks from Euler.
- **JIT cost**: every MJX entry point pays an XLA compile first (a few seconds for
  `run_mjx_fixed_frequency`, ~10-20 s per golden full-tier item on a laptop CPU, minutes
  for a tri-integrator / rotating-batch optimizer setup); a new shape, integrator, dt or
  `vmap` width recompiles. Iterate with CPU tools and `golden check --quick`.
- **Delta** (NCSA, Slurm; the `delta-jobs` skill): the first choice for GPU work. The user logs in (password + Duo), never the agent. `opt/delta.sh submit`
  sends the working tree as it is, so a queued job does not see later edits.
- **GPU box** (vast.ai; the `gpu-box` skill; the repo is private, never `git clone` it
  there): run `.venv/bin/python ...` (or `uv run --no-sync`), never plain `uv run`: it
  re-syncs and drops the CUDA jax. `pkill -f '[o]ptimize_control'`, not
  `pkill -f optimize_control` (that kills your own ssh session).
  **Always run jobs on the box detached** (`setsid nohup sh -c '... > run_X.log 2>&1; echo $? > run_X.done'`,
  the skill's launch recipe), never in a foreground ssh call: closing the local agent session or
  dropping the ssh connection must not end them. Poll with short ssh calls and fetch results as you go.
- **Reverse-mode autodiff**: `jax.jacfwd` works as-is; `jax.grad` cannot trace MJX's
  solver `while_loop` unless `model.opt.iterations == 1`.
  Geometry (radius / attach / offsets) is compiled host-side and is not differentiable.
- **Passive pitch is bistable** on the seed `designs/hummer/hover`: it settles into a
  ~190 mN or a ~210 mN lift mode depending on dt and integrator. Compare per-cycle lift
  or per mode, never one mean against another. At the viewer/GUI cadence (0.13 ms, aero
  substep 4) the seed's passive pitch is not periodic at all; 0.06 and 0.03 ms are fine.
- **Stale numbers**: the 2026-09 aero fixes cut the seed's lift from ~363 to ~187-210 mN
  and raised its certified peak from 174.7 to 193.1 mNm; `legacy-baseline` now has
  positive lift (~110 mN). Any older lift/peak (`docs/history/`, pre-fix rows of
  `designs/README.md`, "negative lift" claims) is history: re-run `design_io` first.

## Known bugs (left unfixed on purpose: each fix changes outputs)

Keep this list and `opt/README.md` "Known issues" in sync.

- Codesign (details in `opt/README.md` "Known issues"): the `--lift-floor` default
  (300 mN, also `run_gui`'s `lift_floor`) is unreachable now that the seed lifts 187-210 mN,
  so it binds from the first step; MJX sizes its warmup/sample windows by the design
  period, not the crank-locked one (1.5% mean-power gap at a0_log = 0.05); `--wavelet`
  writes a `control.tg` no runtime tool loads; the validity-penalized Adam stage was
  removed (`C_valid` is logged, not in the loss).
- GUI plot cache (`src/gui/sims.py` `cached_sim`): the `src/` mtime is read per call but
  the code is imported once, so editing physics with the GUI open and pressing Cmd-U
  stores old-code results under the new key. Restart the GUI after physics edits, or
  `rm -r .gui_plot_cache`.
- Morphology: the R fixed strut keeps the L site quats (cosmetic). The motor-tendon
  ranges are swept on the compile probe's post-sag pose, so they are L/R asymmetric
  (seed `L_motor_t1` [34.88, 80.01] vs `R_motor_t1` [34.33, 78.66] mm) and `R_motor_t4`'s
  lower limit (52.99 mm) sits above its qpos0 length (52.30 mm): every rest settle starts
  with that limit active (5 tendon-limit rows at qpos0).
- GUI: `run_gui`'s `RunConfig.loss` is never read; the design inspector leaks one
  `mkdtemp` scene dir per tab.
- Tendons push. Every tendon, motor tendons included, is emitted with one `springlength`, which MuJoCo treats
  as a two-way spring: shorter than its rest length, it pushes. In free-fast hover the motor tendons push 33-37%
  of the wingbeat (up to 6.9 N against 8.4 N of tension) and the structural ones up to 1.9 N; the structural
  `range` limit is soft (default solref) and is exceeded by up to 50%. Every committed design, policy and paper
  number was derived this way. `pull_only = true` under `tendons:` emits cables (slack below rest; the damper
  still acts): free-fast, re-trimmed with a new LQR, then hovers at 6.83 Hz, 11.2 W and 169 mNm instead of 5.89 Hz, 8.57 W and 123 mNm
  (finding `2026-11-28-tendons-are-two-way-springs`). The default stays two-way. Even then the damper pushes (1.4 N in a mini hover, and
  about 1 W of its power); `slack_damping = false` makes the tendons strings (finding `2026-12-21-mini-physics-audit`).
- Mini designs (`free-mini`, `free-mini2`, `free-mini2-codesign`; finding `2026-12-21-mini-physics-audit`):
  - The two wings pass through each other every beat, 25-37 mm past the midplane. There is no wing contact, and
    `es4.py` and `codesign_flight.py` check only the stroke angle (`opt/mini/realism.py` finds it).
  - On the last two, the soft tendon range limits feed 0.54 / 0.87 W into the wingbeat (20 ms solref, 52 ms beat).
  - With the limits off, the polar at the 3/4 chord and a downwash, the same control lifts 59% / 54% of their weight.
    The fixes are opt-in `.tg` keys (`add-or-edit-design` skill, "Corrected physics"); `free-mini3` uses them and its wings clear.
    Its tendons still pass through each other, and its struts clear by only 0.2 mm.
- Free flight: the free-flight renders (`render_configs`, `render_flight_phases`,
  `render_stroke_plane`) drive the plain control, not the hover policy, so the bird falls.
  `view_free_hover.py` and the GUI treat any `closed_loop` npz as a state MLP, so a `hover.reduced`
  controller (SOF / LQG, or its MLP) flies correctly only in `verify_hover`, `push_sweep`, `hover_mc`.
  `hover.launch.fly` applies a push (`kick`) without telling the sensor, so the simulated accelerometer
  reads the push as a one-sample impulse the identified model (`hover.lqr.one_beat_obs`) lacks; acc-reading
  LQGs designed at noise 0 tumble on it (finding `2026-09-26-hover-acc-reads-push-impulse`).
  `hover.launch.rotate_bird` / `mjx_flight.rotate` rotate positions but not the free joints' linear velocities by
  default, so every attitude column of the per-wingbeat model also carries an unlabelled velocity change (strobed
  vel moves (-0.58, 0, -0.93) m/s per rad of pitch at release): the committed `lqr.npz`, the Prompt-1 sensor
  models and the r18 command policy are built that way (`command.tg` since 2026-10-01 is not: `--preset fast`). `rotate_vel=True`
  (`hover.lqr --rigid-rotation`, `opt/hover_cmd.py learn --lin-rigid-rotation`) fixes it; the default keeps it.
  `opt/hover_cmd.py learn` picks the flown tilt map by the smallest per-axis envelope (ties -> map 0, 5 deg), not by
  V_op: one noisy envelope cell can pick the 5-deg map, which cannot fly V_op above FWD ~0.35 (x8_cg_b: 1.7% survival
  at FWD 0.75). `--ff-trims` forces the trims' (largest-tilt) map; the default rule is unchanged (`docs/history/command_flight_faster_notes_2026-10.md` X8).
