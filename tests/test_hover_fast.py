"""hover.fast (the C step loop) against hover.launch's Python loop: cradle, release, three closed-over wingbeats."""
import copy

import numpy as np
import pytest

from design_paths import FREE_HOVER_TG
from hover import fast
from hover import launch as L
from hover.policy import load_flight_policy

DESIGNS = [FREE_HOVER_TG.parent, FREE_HOVER_TG.parents[1] / "free-mini2-codesign"]


def corrected(src, out):
    """``src`` with every opt-in physics key on: chord34 aero, downwash, body drag, tendons that are strings, without range limits."""
    t = (src / "shoulder.tg").read_text()
    t = t.replace("    pull_only = true\n", "    pull_only = true\n    limited = false\n    slack_damping = false\n")
    t = t.replace("        blades      = 4\n", "        blades = 4\n        rotation = chord34\n        induced = 0.5\n        body_cda = 0.0004\n")
    assert "chord34" in t and "limited" in t
    (out / "shoulder.tg").write_text(t)
    (out / "control.tg").write_text((src / "control.tg").read_text())
    return out


@pytest.mark.parametrize("d", [*DESIGNS, "corrected"], ids=lambda d: getattr(d, "name", d))
@pytest.mark.parametrize("v", [None, (1.0, 0.0, 0.2)])
@pytest.mark.parametrize("vectored", [False, True])
def test_fast_matches_python(d, v, vectored, monkeypatch, tmp_path):
    d = corrected(DESIGNS[1], tmp_path) if d == "corrected" else d
    fp = load_flight_policy(d / "control.tg")
    theta = np.r_[fp.theta, 0.0, 0.3, 0.05, 0.25] if vectored else fp.theta        # + 4 crank phase offsets
    step = np.r_[0.02 if vectored else 0.0, 0.01 * np.ones(len(theta) - 1)]        # a policy's correction
    out = {}
    for fast in (False, True):
        monkeypatch.setattr(L, "FAST", fast)
        bird = L.load_bird(d / "shoulder.tg", control=d / "control.tg", theta_g=fp.theta[0])
        rel = L.release(bird, theta, fp.attitude, fp.K, n_cradle=3, n_avg=1, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz, v=v)
        w0 = rel.cradle_wrench.copy()
        assert (rel.sim.aero.v_hover > 0.5) == ("induced" in (d / "shoulder.tg").read_text())
        drive = copy.copy(rel.drive)
        for k in (1, 2):
            drive.set_theta(theta + k * step)
            drive.beat()
        if vectored:                                                                # the beat ends on phase, offsets reached
            dphi = bird.omega * np.exp(drive.g) * bird.model.opt.timestep
            assert abs(drive.phi - 2 * np.pi * 5) < dphi
        out[fast] = np.concatenate([w0 / 1e-3, rel.sim.data.qpos, rel.sim.data.qvel / 100, drive.L_des, [drive.phi]])
    assert np.abs(out[True] - out[False]).max() < 1e-6


def test_harmonics_change_without_a_torque_spike(monkeypatch):
    """A new ripple is eased in over the wingbeat: a jump of 0.1 in ``a`` at its start took ~1 N m of crank torque. No crank gains angle."""
    monkeypatch.setattr(L, "FAST", True)
    d = DESIGNS[1]
    fp = load_flight_policy(d / "control.tg")
    bird = L.load_bird(d / "shoulder.tg", control=d / "control.tg", theta_g=fp.theta[0])
    th = np.r_[fp.theta, np.zeros(4)]
    rel = L.release(bird, th, fp.attitude, fp.K, n_cradle=6, n_avg=1, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz)
    peak = []
    for step in (0.0, 0.1):
        sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy(); rows = []
        monkeypatch.setattr(L, "SINKS", [rows.append])
        t = th.copy(); t[1:-4] += step; start = drive.L_des.copy()
        drive.set_theta(t); drive.beat()
        peak.append(np.abs(rows[0][:, fast.COLS.index("T_L1"):fast.COLS.index("T_R4") + 1]).max())
        assert np.allclose(np.abs(drive.L_des - start), 2 * np.pi, atol=0.02)
    assert peak[1] < 1.5 * peak[0]
