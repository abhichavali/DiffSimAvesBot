"""designs/hummer/free-mini: the free bird at the planned robot's size.

Run: uv run pytest -q tests/test_free_mini.py
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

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


MINI3 = DESIGN.parent / "free-mini3"


def test_free_mini3_speeds_up_climbs_and_takes_a_push(monkeypatch):
    """free-mini3 (corrected physics, force-vectored): from hover to 1 m/s with a climb and a push, close to its command."""
    monkeypatch.syspath_prepend(str(DESIGN.parents[2] / "opt/mini")); monkeypatch.setenv("HOVER_FAST", "1")
    import vec
    monkeypatch.setattr(vec.L, "FAST", True)                          # the flight log comes from the C loop
    fp = load_flight_policy(MINI3 / "control.tg")
    ok, g = vec.fly(MINI3, fp.vector, [((1, 0, 0), 12), ((1, 0, .25), 35)], pushes=vec.pushes(1))
    assert ok and g["err"].max() < 0.4 and g["tilt"].max() < 15 and g["peak"].max() < 80
    assert abs(g["vel"][-5:, 0].mean() - 1) < 0.15 and g["vel"][-5:, 2].mean() > 0.15
    assert g["clear"].min() > 0                                     # [mm] the wings touch neither each other's half nor the payload


MINI4 = DESIGN.parent / "free-mini4"


def test_free_mini4_recovers_a_triple_push_at_5_mps(monkeypatch):
    """free-mini4 at 5 m/s takes three times the verify pushes, which the earlier shapes with string tendons lose."""
    monkeypatch.syspath_prepend(str(DESIGN.parents[2] / "opt/mini")); monkeypatch.setenv("HOVER_FAST", "1")
    import vec
    monkeypatch.setattr(vec.L, "FAST", True)
    fp = load_flight_policy(MINI4 / "control.tg")
    ok, g = vec.fly(MINI4, fp.vector, [((5, 0, 0), 60)], v0=5., pushes=vec.pushes(3))
    assert ok and g["err"].max() < 0.5 and g["tilt"].max() < 25 and g["peak"].max() < 100
    assert abs(g["vel"][-5:, 0].mean() - 5) < 0.3 and g["clear"].min() > 0


def test_tuning_a_learned_gain_scales_it(monkeypatch):
    """vec.tuned with K0 in the schedule: no change at the neutral vector; a state's factor scales its columns, now and a wingbeat ago."""
    monkeypatch.syspath_prepend(str(DESIGN.parents[2] / "opt/mini"))
    import vec
    S = dict(np.load(MINI4 / "vec_sched.npz")); S.update(K0=S["K"], keep0=S["keep"]); z = np.r_[np.zeros(24), 1., 0.]
    assert np.allclose(vec.tuned(S, z)["K"], S["K"]) and np.allclose(vec.tuned(S, z)["keep"], S["keep"])
    z[6] = np.log(2); r = vec.tuned(S, z)["K"] / S["K"]
    assert np.allclose(r[..., [6, 15]], 2) and np.allclose(np.delete(r, [6, 15], -1), 1)


def test_a_heavier_bird_knows_where_it_is(monkeypatch):
    """vec.fly's mass errors: the controller's center of mass stays the bird's own. With MuJoCo's stale mass sums the path error grew with the distance."""
    monkeypatch.syspath_prepend(str(DESIGN.parents[2] / "opt/mini")); monkeypatch.setenv("HOVER_FAST", "1")
    import vec
    monkeypatch.setattr(vec.L, "FAST", True)
    ok, g = vec.fly(MINI4, load_flight_policy(MINI4 / "control.tg").vector, [((3, 0, 0), 60)], v0=3., mass=[("payload", 1.03)])
    assert ok and g["err"].max() < 0.5 and g["tilt"].max() < 10


def test_a_board_without_a_battery_is_refused(tmp_path):
    """The board is a geom of the payload body: with no payload_mass it would vanish from the bird without a word."""
    text = (MINI4 / "shoulder.tg").read_text(); lines = [x for x in text.splitlines() if not x.strip().startswith("payload_mass")]
    assert len(lines) < len(text.splitlines()); (tmp_path / "shoulder.tg").write_text("\n".join(lines)); (tmp_path / "control.tg").write_text((MINI4 / "control.tg").read_text())
    with pytest.raises(ValueError, match="board_mass needs"):
        load_morphology(tmp_path / "shoulder.tg")


def test_tuning_starts_from_the_design_itself(monkeypatch):
    """vec.tuned(S, vec.tune_start(S)) is the schedule in the file, `keep` included: it was one number, and the search began from a worse bird."""
    monkeypatch.syspath_prepend(str(DESIGN.parents[2] / "opt/mini"))
    import vec
    S = dict(np.load(MINI4 / "vec_sched.npz")); T = vec.tuned(dict(S, K0=S["K"], keep0=S["keep"]), np.r_[np.zeros(24), 1., 0.])
    monkeypatch.setattr(vec, "reweight", lambda S, **_: S)                    # the file holds no identification flights
    for new in (vec.tuned(S, vec.tune_start(S)), T):
        assert np.allclose(new["keep"], S["keep"])
    assert all(np.allclose(vec.tuned(S, vec.tune_start(S))[k], S[k]) for k in ("p_max", "v_max", "lead", "kv"))


def test_the_tuner_never_sees_a_held_out_flight(monkeypatch):
    """vec.random_flights: the same for a seed, new for the next, other routes than vec._random_flight's, inside the schedule, with weight errors."""
    monkeypatch.syspath_prepend(str(DESIGN.parents[2] / "opt/mini"))
    import vec
    route = lambda e: np.array([v for v, _ in e["route"]])
    a, b, c = vec.random_flights(20, 0), vec.random_flights(20, 0), vec.random_flights(20, 1)
    held = [route(vec.random_route(np.random.default_rng([2024, i]))) for i in range(40)]
    assert all(np.array_equal(route(x[0]), route(y[0])) for x, y in zip(a, b))
    assert not any(np.array_equal(route(x[0]), h) for x in a + c for h in held + [route(y[0]) for y in (c if x in a else a)])
    assert all(0 <= route(x[0])[:, 0].min() and route(x[0])[:, 0].max() <= 5 and dict(x[0]["mass"])["payload"] != 1 for x in a)
