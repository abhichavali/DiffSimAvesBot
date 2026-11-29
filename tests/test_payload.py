"""The battery box (`placement.payload_*`) and `wing.attach_drop`.

Run: uv run pytest -q tests/test_payload.py
"""

import mujoco
import numpy as np

import flying
from design_paths import FREE_HOVER_TG
from morphology.compile import compile_file
from morphology.tg_parser import load_morphology
from morphology.wing_geometry import wing_mesh_pose


def variant(tmp_path, old, new):
    text = FREE_HOVER_TG.read_text()
    assert old in text
    tg = tmp_path / "shoulder.tg"
    tg.write_text(text.replace(old, new))
    (tmp_path / "control.tg").write_text((FREE_HOVER_TG.parent / "control.tg").read_text())
    return tg


def bird(tg):
    return mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(tg)))


def test_payload_box_replaces_the_massless_inertia(tmp_path):
    """A payload is a real box welded into the airframe: it adds its mass, the airframe's stand-in inertia goes
    away, and the launch cradle is sized from the bird's own inertia. Without one nothing changes."""
    plain = bird(FREE_HOVER_TG)
    assert mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_BODY, flying.PAYLOAD_BODY) < 0
    assert flying.cradle_inertia(plain) == 4e-5 + flying.BODY_INERTIA
    assert np.allclose(plain.body_inertia[plain.body(flying.AIRFRAME_BODY).id], flying.BODY_INERTIA)
    tg = variant(tmp_path, "    mount_height   = 258 mm",
                 "    mount_height   = 258 mm\n    payload_mass = 9 g\n    payload_x = 10 mm\n    payload_drop = 60 mm")
    loaded = bird(tg)
    box = loaded.body(flying.PAYLOAD_BODY)
    assert box.parentid[0] == loaded.body(flying.AIRFRAME_BODY).id
    assert abs(loaded.body_mass.sum() - plain.body_mass.sum() - 0.009) < 1e-9
    assert loaded.body_inertia[loaded.body(flying.AIRFRAME_BODY).id].max() < 1e-9
    data = mujoco.MjData(loaded)
    mujoco.mj_forward(loaded, data)
    assert abs(data.xpos[box.id][2] - (data.xpos[loaded.body(flying.AIRFRAME_BODY).id][2] + 0.258 - 0.060)) < 0.02
    assert 1e-6 < flying.cradle_inertia(loaded) < 1e-3


def test_wing_attach_drop(tmp_path):
    """`wing.attach_drop` moves the wing mesh along the chord; its default is the old constant (35 mm)."""
    base = load_morphology(FREE_HOVER_TG)
    assert base.wing.attach_drop == 0.035
    moved = load_morphology(variant(tmp_path, "    mount_arm  = 55.0 mm", "    mount_arm  = 55.0 mm\n    attach_drop = 20 mm"))
    assert np.isclose(wing_mesh_pose(base, "L")[0][1] - wing_mesh_pose(moved, "L")[0][1], 0.015)
