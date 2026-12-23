"""The hummingbird skin (flying.add_visual_bird): the body is widened to wrap the struts but still meets the head at the neck."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

import flying

pytestmark = pytest.mark.skipif(flying.BIRD_ASSETS_DIR is None, reason="the rufous meshes are not in this repo")


def _verts(path):
    return np.array([ln.split()[1:4] for ln in open(path) if ln.startswith("v ")], float)


def test_widened_body_meets_the_head(tmp_path, monkeypatch):
    monkeypatch.setattr(flying, "SKIN_CACHE", tmp_path)
    d = flying.BIRD_ASSETS_DIR
    old, new, head = _verts(f"{d}/rufous_body.obj"), _verts(flying._widened_body(d)), cKDTree(_verts(f"{d}/rufous_head.obj"))
    width = np.ptp(old[:, 2]); neck = head.query(old)[0] < 0.02 * width
    assert neck.any() and np.abs(new - old)[neck].max() < 0.01 * width
    assert np.ptp(new[:, 2]) == pytest.approx(flying.BODY_WIDEN * width, rel=0.02)
