"""Flight control .tg files: per-crank harmonics, the flight keys, and a short closed-loop hover."""
import copy
import math

import mujoco
import numpy as np
import pytest

from design_paths import DEFAULT_HUMMER_TG, FREE_HOVER_TG
from hover import launch as L
from hover.policy import has_flight_policy, load_flight_policy, write_flight_control
from hover.vector import Vectored
from runtime.control_signal import CRANKS, drive_command, eval_control, load_control
from runtime.sim import PlateWingSim

FLIGHT = FREE_HOVER_TG.parent / "control.tg"
VECTORED_BIRD = FREE_HOVER_TG.parents[1] / "free-mini2-codesign"


def test_per_crank_harmonics_drive_each_crank():
    c = load_control(FLIGHT)
    assert c.per_crank is not None and len(c.per_crank) == len(CRANKS)
    cmd = drive_command(c, 1.0, 0.037)
    assert isinstance(cmd, list) and len(cmd) == 4 and len(set(np.round(cmd, 9))) == 4


def test_plain_controls_are_unchanged():
    c = load_control(DEFAULT_HUMMER_TG.parent / "control.tg")
    assert c.per_crank is None
    assert drive_command(c, -1.0, 0.05) == -1.0 * eval_control(c, 0.05)
    assert not has_flight_policy(DEFAULT_HUMMER_TG.parent / "control.tg")


def test_unknown_per_crank_key_is_rejected(tmp_path):
    p = tmp_path / "c.tg"
    p.write_text("bird = hummer\nharmonics = 1\nfundamental_frequency = 10 Hz\na0 = 62.83\na_2.L_t1 = 1\n")
    with pytest.raises(ValueError, match="per-crank"):
        load_control(p)


def test_write_then_load_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    da, db = rng.normal(0, 0.03, (4, 3)), rng.normal(0, 0.03, (4, 3))
    att = np.array([0.98, -0.02, 0.18, 0.0])
    write_flight_control(tmp_path / "c.tg", a0=53.7, depth_a=da, depth_b=db, attitude=att, phase_lock=15)
    fp = load_flight_policy(tmp_path / "c.tg")
    assert fp.mlp is None and fp.phase_lock == 15 and fp.theta[0] == 0.0
    np.testing.assert_allclose(fp.theta[1:], np.concatenate([da.ravel(), db.ravel()]), atol=1e-9)
    np.testing.assert_allclose(fp.attitude, att / np.linalg.norm(att), atol=1e-12)
    assert np.all(fp.correction(np.zeros(12)) == 0.0)


def test_closed_loop_hovers():
    fp = load_flight_policy(FLIGHT)
    assert fp.mlp is not None and has_flight_policy(FLIGHT)
    bird = L.load_bird(FREE_HOVER_TG, control=FLIGHT)
    rel = L.release(bird, fp.theta, fp.attitude, fp.K, k_phi=fp.phase_lock)
    tr = L.fly(bird, rel, fp.theta, 12, policy=fp.correction, kicks={2: np.r_[np.zeros(6), 0.2, 0, 0, 1.0, 0, 0]})
    assert len(tr) == 13                                           # not lost
    assert math.degrees(np.linalg.norm(tr[-1, 3:5])) < 2.0         # recovering from the push


def test_vector_schedule_round_trips_and_steps_to_the_same_beat_end(tmp_path):
    """The viewer steps a vectored drive one step at a time: ``beat_done`` must end the beat where ``Drive.beat`` does."""
    from view_free_hover import beat_done
    table = dict(v=np.array([0.0, 1.0]), u=np.array([[0, 0, .1, 0, 0, .05, 0], [.1, .1, .2, 0, .05, 0, 0]]),
                 q_ref=np.tile([1.0, 0, 0, 0], (2, 1)), x_orbit=np.zeros((2, 12)), K=np.zeros((2, 13, 34)),
                 ff=np.zeros((2, 22, 6)))
    np.savez(tmp_path / "vec_sched.npz", X=np.zeros(3), **table)
    fp0 = load_flight_policy(VECTORED_BIRD / "control.tg")
    write_flight_control(tmp_path / "vector.tg", a0=fp0.control.a0, depth_a=np.zeros((4, 1)), depth_b=np.zeros((4, 1)),
                         attitude=fp0.attitude, vector_schedule="vec_sched.npz")
    fp = load_flight_policy(tmp_path / "vector.tg")
    assert fp0.vector is None and set(fp.vector) == set(table)
    for k in table:
        np.testing.assert_array_equal(fp.vector[k], table[k])

    bird = L.load_bird(VECTORED_BIRD / "shoulder.tg", control=tmp_path / "vector.tg", dt_ms=0.02)
    law, sim = Vectored(fp.vector), PlateWingSim(bird.model, bird.morph)
    com, dt = sim.data.subtree_com[0].copy(), bird.model.opt.timestep
    drive, counts = L.Drive(bird, sim, law(bird, sim.data, com)[0], 1), []
    for v in (0.0, 1.0):                                           # steady flap rate, then a beat that speeds up by e^0.1
        law.vel[0] = v
        mujoco.mj_forward(sim.model, sim.data)
        drive.set_theta(law(bird, sim.data, com)[0])
        whole = copy.copy(drive); whole.sim, whole.L_des = copy.deepcopy(sim), drive.L_des.copy()
        t0, n = sim.data.time, 0
        whole.beat()
        while not beat_done(drive):
            drive.step(); n += 1
        assert n == round((whole.sim.data.time - t0) / dt) and drive.phi == whole.phi
        np.testing.assert_array_equal(sim.data.qpos, whole.sim.data.qpos)
        counts.append(n)
    nominal = 2 * math.pi / bird.omega / dt
    assert counts[0] == round(nominal) and nominal * math.exp(-0.1) + 10 < counts[1] < nominal - 10    # not a fixed step count
