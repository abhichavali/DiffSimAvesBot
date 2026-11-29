"""hover.cruise: the velocity command stays on the table's axes, through hover."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hover.cruise import Cruise, load_schedule

DESIGN = Path(__file__).resolve().parents[1] / "designs/hummer/free-fast"


def _cruise():
    t = load_schedule(DESIGN / "cruise_schedule.npz")
    return Cruise(t, np.zeros(25), np.array([1.0, 0, 0, 0]))


def test_all_four_directions_in_table():
    e = _cruise().ends()
    assert e["FWD"] >= 5 and e["REV"] <= -1 and e["UP"] >= 1 and e["DOWN"] <= -1


def test_axis_change_goes_through_hover():
    c = _cruise()
    c.steer(1, 0)
    for _ in range(20):
        c.advance(0.1)
    assert c.vel[0] > 0 and c.vel[1] == 0
    c.steer(0, 1)                                     # Up while moving forward: slows to hover before climbing
    seen = []
    for _ in range(100):
        c.advance(0.1)
        assert c.vel[0] == 0 or c.vel[1] == 0
        seen.append(c.vel.copy())
    assert seen[-1][0] == 0 and seen[-1][1] > 0
    c.steer(1, 1)                                     # two arrows: the moving axis finishes first
    c.advance(0.1)
    assert c.vel[0] == 0


def test_table_is_exact_at_ladder_rows():
    c = _cruise()
    i = int(np.flatnonzero((c.t["axis"] == 1) & (c.t["v"] == 1.0))[0])
    assert abs(c.at((0.0, 1.0))["g"] - c.t["g"][i]) < 1e-12
    assert abs(c.at((0.0, 0.0))["g"] - c.t["g"][c.i_hover]) < 1e-12


def test_last_arrow_wins_in_cruise():
    from view_free_hover import Keys
    k = Keys(exclusive=True)
    k.viewer_press("right")
    k.viewer_press("up")                              # toggles: Up replaces forward instead of being ignored
    assert k.axes() == (0, 1)
    k.hold_mode, k.held, k.last = True, {"right", "up"}, 1
    assert k.axes() == (0, 1)
    k.last = 0
    assert k.axes() == (1, 0)
    free = Keys()                                     # command flight keeps diagonals
    free.viewer_press("right"); free.viewer_press("up")
    assert free.axes() == (1, 1)
