"""designs/hummer/free-mini: the free bird at the planned robot's size.

Run: uv run pytest -q tests/test_free_mini.py
"""

from pathlib import Path

import mujoco
import numpy as np

import flying
from hover import reduced
from hover.policy import load_flight_policy
from morphology.compile import compile_file
from morphology.tg_parser import load_morphology
from morphology.wing_geometry import load_wing_geometry

DESIGN = Path(__file__).resolve().parents[1] / "designs/hummer/free-mini"


def test_free_mini_is_the_planned_size():
    """20-30 g with its battery, wings of 7-10 cm, flapping at 10-20 Hz; cables, a battery box, no harmonics."""
    morph = load_morphology(DESIGN / "shoulder.tg")
    model = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(DESIGN / "shoulder.tg")))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wing = load_wing_geometry(morph)
    hinges = [data.xpos[model.body(f"{s}_wing").id] for s in "LR"]
    span = np.linalg.norm(hinges[0] - hinges[1]) + 2 * (wing.root_offset + wing.length)
    assert 0.020 < model.body_mass.sum() < 0.030
    assert 0.07 <= wing.length <= 0.1005 and 0.20 < span < 0.26
    assert morph.tendons.pull_only and morph.placement.payload_mass > 0.005
    assert (model.tendon_lengthspring[:, 0] == 0).all()
    fp = load_flight_policy(DESIGN / "control.tg")
    assert 10 < fp.control.omega / (2 * np.pi) < 20 and fp.K == 1 and np.abs(fp.theta[1:]).max() == 0


def test_free_mini_controller_loads():
    """hover_arx.npz is a hover.reduced controller on the stacked state [x[k], x[k-1], u[k-1]] (12 + 12 + 8)."""
    ctl = reduced.load_controller(DESIGN / "hover_arx.npz")
    assert ctl["kind"] == "lqg" and ctl["K"].shape == (8, 32) and ctl["Az"].shape == (32, 32)
    assert np.abs(np.linalg.eigvals(ctl["Az"] - ctl["Bz"] @ ctl["K"])).max() < 1
    policy = reduced.LinearController(ctl)
    assert policy(np.zeros(12)).shape == (9,) and np.abs(policy(np.zeros(12))[1:]).max() < 1e-3


MINI2 = DESIGN.parent / "free-mini2"


def test_free_mini2_has_the_sized_motor_and_the_planned_span():
    """free-mini2: 0.2 m class span, crank bearing damping and rotor inertia x0.16, controller and schedules load."""
    morph = load_morphology(MINI2 / "shoulder.tg")
    assert morph.motors.disk.damping == 0.00016 and morph.motors.disk.armature == 0.000016
    model = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(MINI2 / "shoulder.tg")))
    j = model.joint("L_t1_disk_hinge")
    assert model.dof_damping[j.dofadr[0]] == 0.00016 and model.dof_armature[j.dofadr[0]] == 0.000016
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wing = load_wing_geometry(morph)
    hinges = [data.xpos[model.body(f"{s}_wing").id] for s in "LR"]
    span = np.linalg.norm(hinges[0] - hinges[1]) + 2 * (wing.root_offset + wing.length)
    assert 0.020 < model.body_mass.sum() < 0.030 and 0.19 < span < 0.22
    fp = load_flight_policy(MINI2 / "control.tg")
    assert 10 < fp.control.omega / (2 * np.pi) < 20
    ctl = reduced.load_controller(MINI2 / "hover_arx.npz")
    assert np.abs(np.linalg.eigvals(ctl["Az"] - ctl["Bz"] @ ctl["K"])).max() < 1
    for f in ("sched_fwd.npz", "sched_axes.npz"):
        assert (MINI2 / f).exists()
