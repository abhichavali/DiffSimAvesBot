"""hover.mjx_vector == the CPU loop of opt/mini/vec.py fly (free-mini3 with its tendons made strings, x64 on the CPU backend; ~minutes to compile).

Run: uv run pytest -q tests/test_mjx_vector.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
import copy, json, sys, numpy as np, mujoco, vec
from hover import launch as L, mjx_flight as F, mjx_vector as V
from hover.policy import load_flight_policy
from hover.vector import Vectored
F.enable_x64()
import jax, jax.numpy as jnp
D = sys.argv[1]; S = dict(load_flight_policy(D + "/control.tg").vector, keep=.05); fl = Vectored(S)
bird, rel = vec.release(D, 0.0, fl.t["u"][0]); dev, d0 = V.put(bird, rel)
n = 3; targets = np.tile([3.0, 0.5, 0.5], (n, 1)); kicks = np.zeros((n, 12)); kicks[1, 6:] = [.1, .05, 0, .3, 0, 0]
o = jax.jit(lambda: V.fly(dev.static, dev.arrays, d0, V.table(S), jnp.asarray(targets), jnp.asarray(kicks)))()
sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim, drive.L_des = sim, rel.drive.L_des.copy(); m, d = sim.model, sim.data
m.actuator_forcelimited[sim.crank_ids] = 1; m.actuator_forcerange[sim.crank_ids] = [-.15, .15]; rows = []; L.SINKS.append(rows.append); e = {}
for k in range(n):
    L.kick(m, d, kicks[k]); th, x = fl(bird, d, rel.com_ref); t0 = d.time; drive.set_theta(th); rows.clear(); drive.beat()
    fl.target = targets[k]; fl.advance(d.time - t0); tq = np.abs(rows[0][:, vec.C["T_L1"]:vec.C["T_R4"] + 1]).max()
    for key, a, b in (("x", x, o["x"][k]), ("u", fl.up, o["u"][k]), ("n", (d.time - t0) / m.opt.timestep, o["n"][k]), ("peak", tq, o["peak"][k])):
        e[key] = max(e.get(key, 0.0), float(np.abs(np.asarray(a) - np.asarray(b)).max()))
print(json.dumps(dict(e, alive=bool(o["alive"].all()), moved=float(np.abs(o["u"]).max()), n1=[int(i) for i in o["n"]])))
"""


def test_device_flight_matches_the_cpu_flight(tmp_path):
    """Three wingbeats that speed up, climb, turn and take a push: same steps per wingbeat, states and inputs."""
    pytest.importorskip("jax")
    d = shutil.copytree(ROOT / "designs/hummer/free-mini3", tmp_path / "bird"); t = (d / "shoulder.tg").read_text()
    assert t.count("    limited = false\n") == 1 and "slack_damping" not in t
    (d / "shoulder.tg").write_text(t.replace("    limited = false\n", "    limited = false\n    slack_damping = false\n"))
    env = dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'opt/mini'}", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(d)], capture_output=True, text=True, cwd=ROOT, env=env, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    e = json.loads(r.stdout.strip().splitlines()[-1]); print(e)
    assert e["alive"] and e["moved"] > 1e-3 and e["n"] < 1e-6, e
    assert e["x"] < 1e-7 and e["u"] < 1e-7 and e["peak"] < 1e-6, e


def test_a_table_of_one_speed_works_on_the_device():
    """vec_learn.py on a ladder of one speed: the device's interpolation has no neighbour to use, as the CPU's."""
    pytest.importorskip("jax")
    import numpy as np
    from hover import mjx_vector as V
    from hover.vector import Vectored
    S = dict(np.load(Path(__file__).parents[1] / "designs/hummer/free-mini4/vec_sched.npz"))
    one = {k: x[:1] if k in ("v", *V.KEYS) else x for k, x in S.items()}
    for v in (0.0, 1.0):
        dev, cpu = V.at(V.table(one), v), Vectored(one).at(v)
        for k in V.KEYS:
            np.testing.assert_allclose(dev[k], cpu[k], rtol=1e-5, atol=1e-6)
