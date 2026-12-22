"""Headless MJX lift statistics: run_fixed_frequency.py's printout from a jitted lax.scan.

    uv run python src/run_mjx_fixed_frequency.py [--tg designs/hummer/hover/shoulder.tg] [--periods 5]

Same default design, warmup ramp, windows, aero cadence (recompute every
DEFAULT_AERO_SUBSTEP steps, hold in between) and printout as the CPU runner, so the
two printouts differ only by CPU vs MJX.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np

from compile_tg import compile_tg
from design_paths import DEFAULT_HUMMER_TG
from morphology.model import require_bird
from morphology.tg_parser import load_morphology
from run_fixed_frequency import print_lift_stats
from runtime.aero import DEFAULT_AERO_SUBSTEP
from runtime.control_signal import load_control_for_morphology
from runtime.mjx import aero_runtime, rollout, wing_pitch
from runtime.sim import rest_state

ROOT = Path(__file__).resolve().parent.parent


def run(tg_path: Path, scene_path: Path, periods: float, warmup_periods: float) -> None:
    compile_tg(tg_path, scene_path)
    morph = load_morphology(tg_path)
    require_bird(morph, "hummer", tool="run_mjx_fixed_frequency")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = rest_state(model, morph)

    control = load_control_for_morphology(tg_path)
    period = control.period
    warmup_steps = math.ceil(warmup_periods * period / model.opt.timestep)
    sample_steps = math.ceil(periods * period / model.opt.timestep)

    mx = mjx.put_model(model)
    dx = mjx.put_data(model, data)
    drive = rollout.build_drive_config(model, morph, control, ramp_duration=warmup_periods * period)
    pitch = wing_pitch.build_wing_pitch_config(model, morph, data)
    substep = DEFAULT_AERO_SUBSTEP
    aero = aero_runtime.build_aero_config(model, morph, substep=substep)

    def step(carry, record):
        d, state, qfrc, lift, i = carry

        def aero_qfrc(dd):
            # Recompute every `substep` steps and hold the force (and its lift) in
            # between, as PlateWingSim does.
            def recompute(_):
                q, net_force_world, new_state, _, _ = aero_runtime.aero_wrench(mx, dd, aero, state)
                return q, net_force_world[2], new_state

            q, l, s = jax.lax.cond(i % substep == 0, recompute, lambda _: (qfrc, lift, state), None)
            return q, (q, l, s)

        d, (qfrc, lift, state) = rollout.physics_step(
            mx, d, rollout.drive_ctrl(d.ctrl, d.time, drive), pitch, aero_qfrc, not morph.tendons.slack_damping)
        return (d, state, qfrc, lift, i + 1), jnp.where(record, lift, 0.0)

    def scan(carry):
        records = jnp.concatenate([jnp.zeros(warmup_steps, dtype=bool), jnp.ones(sample_steps, dtype=bool)])
        return jax.lax.scan(step, carry, records)

    carry0 = (dx, aero_runtime.init_aero_state(aero), jnp.zeros_like(dx.qvel), jnp.zeros((), dx.qvel.dtype),
              jnp.int32(0))
    _, lifts_all = jax.jit(scan)(carry0)
    print_lift_stats(control, periods, np.asarray(lifts_all[warmup_steps:]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the compiled morphology in MJX with its design control signal.")
    parser.add_argument("--tg", type=Path, default=DEFAULT_HUMMER_TG)
    parser.add_argument("--scene", type=Path, default=ROOT / "scene.xml")
    parser.add_argument("--periods", type=float, default=5.0)
    parser.add_argument("--warmup-periods", type=float, default=2.0)
    args = parser.parse_args()
    run(args.tg, args.scene, args.periods, args.warmup_periods)


if __name__ == "__main__":
    main()
