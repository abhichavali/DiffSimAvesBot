---
name: add-or-edit-design
description: Use when creating, copying or editing a .tg design (designs/<bird>/<name>/shoulder.tg + control.tg) - changing geometry, tendons, per-tendon overrides, motors, wing pitch or the control harmonics, adding a new design dir, fixing a .tg parse error, or changing which design a tool opens by default.
---

# Add or edit a design

A design is a dir `designs/<bird>/<name>/` with `shoulder.tg` (the WHOLE morphology; the
name is legacy) and `control.tg` (the Fourier crank-velocity command). The dir name is
the design name. `designs/README.md` lists every design, its lineage and certified
numbers. Never hand-edit a compiled `scene.xml`: edit the `.tg` and recompile.

## The .tg dialect (parser: `src/morphology/tg_parser.py`, docstring = the spec)

- Line-oriented; `#` comments; top-level `name =`, `bird =`, `strut ...` beside indented
  sections: `world:`, `archetype strut C:`, `arrange M relative_to F:`, `placement:`,
  `tendons:`, `motors:`, `wing on M.midpoint:` (with `pitch:` and `aero:` sub-blocks).
- **Units ride on the literal**: `mm`, `cm`, `g`, `ms` are scaled to SI; `m`, `s`, `kg`,
  `N/m`, `rad` are taken as written; an angle converts to radians only when its literal
  says `deg`. Exceptions by design: `stations = [...] deg` and `arrange.angle` stay in
  degrees. Write the unit every time (`crank_throw_t4 = 25 mm`, not `0.025`).
- **Strict**: unknown keys, unparseable lines, brace parts without `:` and overrides that
  name no tendon raise (`ValueError: Unrecognized motor line: crank_trow_t4 = 25 mm`).
  Only dead keys old files carry (`force_scale`, `body_torque`, `cop`, disk `outboard`,
  archetype `shape`/`symmetry`) are accepted and ignored: do not add them to new files.
- **Bird tag**: both files start with `bird = hummer` (plate wing) or `bird = eagle`
  (three-linkage bone wing) and must agree; tools refuse the wrong bird
  (`morphology.model.require_bird`).
- **Tendons**: `defaults { stiffness: 200 N/m, damping: 0.5, pretension: 0.827, width: 0.75 mm }`,
  `length = derived`, six `generators under sigma:` edges `M[1A] -- F[4B]` (station +
  face anchors) expand to 12 structural tendons; the R side mirrors L's geometry.
  Rest length = posed anchor distance x pretension: never write a length. `pull_only = true` (a line
  beside `length = derived`) makes every tendon, motor tendons included, a cable that is slack below its
  rest length. Without it each tendon is a two-way spring and pushes when short (AGENTS.md "Known bugs");
  a design's policy must be re-derived after switching. `limited = false` (same place) removes the `range` limit from
  every tendon, motor tendons included. The limits are soft and feed energy into a mini bird's wingbeat.
- **Overrides** are per tendon, by compiled name, L and R separately:
  `overrides:` then `L_t1_to_t1_2 { stiffness: 184.4553 N/m, pretension: 0.743129 }`.
  There are no per-sigma-family overrides. See `designs/hummer/hover-soft-it009p/shoulder.tg`.
- **Motors**: `tendon_rest_length` / `tendon_stiffness` (motor tendons), `crank_phase_lag`,
  `control = control.tg` (resolved beside the `.tg`); `meshdir = assets` resolves
  against the repo root.
- **Payload** (free bird): `placement.payload_mass` (`g`) adds a rigid box for the battery and electronics on the
  midline, its centre `payload_x` forward of the world origin and `payload_drop` below `mount_height`, sized
  `payload_lx/ly/lz`. With one, `flying.to_airframe` drops the massless stand-in inertia (`flying.BODY_INERTIA`) and
  the launch cradle sizes itself from the bird's own inertia (`flying.cradle_inertia`). Without one nothing changes.
- **Wing mesh placement**: `wing.attach_drop` (default 35 mm, not world-scaled) is how far past the mount arm the
  mesh origin sits along the chord; with `mount_arm` it sets where the pitch hinge crosses the chord. A rescaled
  wing needs its own value.
- **Timestep**: `hover.trim` and `hover.lqr` (`hover.launch.load_bird`) step at the design's `world.timestep`;
  the `opt/` tools and `hover.evaluate` keep their own `--dt-ms` / `DT_MS` (default 0.13 ms), so pass the design's
  value there.
- **Wing pitch**: `free_angle` (whole dead band) + `stiffness`, or the asymmetric
  `upstroke_pitch` / `downstroke_pitch` (half-bands) + `upstroke_stiffness` /
  `downstroke_stiffness`. `rest = 20 deg` (default 0) moves the middle of the free band relative to the strut.
- **Corrected physics** (opt-in; the defaults keep every committed design as it was; why: finding
  `2026-12-21-mini-physics-audit`). Turning any of these on needs a new trim and a new policy.

  | block | key | default | effect |
  |---|---|---|---|
  | `tendons:` | `limited = false` | `true` | no range limit on any tendon |
  | `tendons:` | `slack_damping = false` | `true` | with `pull_only = true`: a slack tendon carries no force and a taut one never pushes (MuJoCo's tendon damper does both). Applied by the step loops (`PlateWingSim`, `fast.c`, the MJX `physics_step`), not the MJCF: the rest settle and `hover.env` ignore it, and `opt/optimize_control.py` refuses it |
  | `wing on ...:` | `mass = 0.2 g` | 0.12 g | wing mesh mass; the default does not follow the wing's size |
  | `pitch:` | `rest = 20 deg` | 0 | hinge rest angle relative to the strut |
  | `aero:` | `rotation = chord34` | `hinge` | the polar reads the flow at the 3/4-chord point; the separate rotational lift and drag forces are off, and the pitching damping drops to what the polar does not cover |
  | `aero:` | `induced = 0.5` | 0 | uniform downwash, as a fraction of momentum theory's induced velocity at the current airspeed (Glauert) |
  | `aero:` | `body_cda = 0.0004` | 0 | body drag area in m^2 (write no unit); the drag acts at the airframe's center of mass |
  | `motors:` | `disk { ..., inertia: 6.5e-8 }` | 1e-6 | the crank disk's own inertia about its hinge in kg m^2 (write no unit): m r^2 / 2. Unset keeps the 0.70 m birds' constant, 15x too large for a 2.5 g disk of 7.2 mm radius |

  `motors: disk { ..., drop: 4 mm }` puts each motor (the disk's cylinder and mass) that far behind the plane its tendon pin turns in. At the
  default 0 the pin is in the middle of the disk's 4 mm and the motor tendon cuts through its own disk.

  `motors: attach_radius_t4`, `attach_along_edge_t4`, `disk_dx_t4`, `disk_dy_t4` (or `_t1`) give one motor its own tendon attachment and its own
  place (added to the disk's `disk_dx` / `disk_dy`). They keep the t4 motor tendon from passing through the shoulder's tendons.

  `placement: board_mass` (with `board_x`, `board_drop`, `board_lx/ly/lz`) adds a second payload box, the flight board; it needs a
  `payload_mass`.

  `induced` and `body_cda` act only on the free airframe, not on the bench rig. CPU, MJX and the C loop (`HOVER_FAST=1`)
  all read these keys. For a small motor also set `disk { damping, armature }`: 0.00003 and 0.0000025 fit a 3 g
  motor at 57:1.
- **control.tg**: `bird`, `harmonics = K`, `fundamental_frequency = <Hz> Hz` (must equal
  a0 / 2pi: the crank is a velocity servo), `a0` (rad/s), `a_n` / `b_n` absolute. A **flight control**
  (free-standing bird, `src/hover/policy.py`) adds per-crank `a_n.<crank>` / `b_n.<crank>`,
  `hover_attitude`, `phase_lock` and optional `closed_loop = <mlp>.npz` or `vector_schedule = <table>.npz` (force-vectored
  flight, `src/hover/vector.py`); see AGENTS.md "Free flight".
  Harmonics are phased on a clock that starts at rollout start (after the rest settle).

## Workflow

```bash
cp -r designs/hummer/hover designs/hummer/<name>          # start from the nearest design
# edit shoulder.tg / control.tg (_recon_scene.xml need not come along)
uv run python -c "import sys; sys.path.insert(0,'src'); from morphology.tg_parser import load_morphology as L; m=L('designs/hummer/<name>/shoulder.tg'); print(m.bird, m.name)"
uv run python src/compile_tg.py --tg designs/hummer/<name>/shoulder.tg --out /tmp/<name>.xml
uv run python src/run_fixed_frequency.py --tg designs/hummer/<name>/shoulder.tg --periods 5 --scene /tmp/<name>_ff.xml
uv run pytest -q tests/test_tg_parser.py tests/test_tendon_overrides.py tests/test_bird_tags.py
```

`compile_tg.py` with no `--tg` compiles `legacy-baseline`, not the seed: always pass `--tg`.
Every tool takes `--tg`; nothing reads a design from the environment. Then certify it
(the `certify-design` skill) and add a row to `designs/README.md` (what it is, lineage,
certified peak and lift with the date, what defaults to it).

## Tool defaults

Tool defaults live only in `src/design_paths.py`: `DEFAULT_HUMMER_TG` (`hummer/hover`:
optimizer, viewers, GUI, renders, runners), `HOVER_BASE_TG` (EA, run_gui),
`LEGACY_BASELINE_TG` (compile_tg), `EAGLE_TG`. Repoint a default there, never with a
literal path in a tool, and update the "default for" column of `designs/README.md`.

## Golden consequences

The golden harness parses/compiles designs by logical name (`PATHS` in
`tests/golden/harness.py`): `shoulder`, `tuned`, `it009p` -> `hummer/hover`; `baseline`
-> `legacy-baseline`; `soft_it009p`; `hovering` -> `hover-base`; `tuned_hacked`; `eagle`.
Adding a design touches none of them. Editing one of those files changes its items: that
is a behavior change, recaptured by the rules of the `golden-harness` skill. Moving one
means editing only its `PATHS` entry.
