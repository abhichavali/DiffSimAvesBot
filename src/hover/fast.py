"""The C step loop (``fast.c``) behind ``hover.launch``: opt in with the environment variable ``HOVER_FAST=1``.

Same model, same step order, ~6x faster on CPU: ``Drive.advance`` and ``release`` call ``run`` instead of stepping in
Python. The Python path stays the default and the reference (tests/test_hover_fast.py compares the two). The library is
compiled with the system C compiler against the installed mujoco package on first use, into ``build/hover_fast/``.
Only the default quasi-steady aero is ported (``set_unsteady_aero(True)`` raises).
"""
import ctypes as C
import functools
import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from runtime import aero as A

NB, NK, NCOL = 16, 8, 23
COLS = ("P_net", "P_mot", "peak", "P_damp", "P_applied", "lift", "wx", "wy", "wz", "stroke", "pitch_L", "pitch_R",
        "T_L1", "T_L4", "T_R1", "T_R4", "w_L1", "w_L4", "w_R1", "w_R4", "tension", "clear_mid", "clear_box")
_i, _d = C.c_int, C.c_double


class Fast(C.Structure):
    _fields_ = [("nb", _i), ("substep", _i), ("K", _i), ("af", _i), ("qadr", _i), ("vadr", _i), ("lwing", _i), ("chord34", _i), ("strings", _i), ("box", _i * 2),
                ("root", _i * 2), ("wbody", _i * 2), ("blade", _i * (2 * NB)), ("pq", _i * 2), ("pd", _i * 2), ("crank", _i * 4),
                ("cda", _d), ("v_hover", _d), ("induced", _d), ("clear", _d * 2), ("len", _d), ("root_off", _d), ("rho", _d), ("chord", _d * NB), ("xrot", _d * NB), ("par", _d * 13), ("pc", _d * 2),
                ("up", _d), ("dn", _d), ("kup", _d), ("kdn", _d), ("pdamp", _d),
                ("w0", _d), ("om", _d), ("kphi", _d), ("a", _d * (4 * NK)), ("b", _d * (4 * NK)), ("phi", _d), ("Ldes", _d * 4),
                ("G0", _d), ("G1", _d), ("dd", _d * 4), ("da", _d * (4 * NK)), ("db", _d * (4 * NK)), ("phi0", _d), ("phi_end", _d),
                ("counter", C.c_longlong), ("lift", _d * 2),
                ("on", _i), ("nbuf", _i), ("acc_from", _i), ("bad", _i),
                ("kp", _d), ("kd", _d), ("ki", _d), ("kr", _d), ("krd", _d), ("kri", _d), ("com0", _d * 3), ("q0", _d * 4), ("v", _d * 3),
                ("wrench", _d * 6)]


@functools.lru_cache(1)
def lib():
    src, pkg = Path(__file__).with_name("fast.c"), Path(mujoco.__file__).parent
    so = next(iter(sorted(pkg.glob("libmujoco*.dylib")) + sorted(pkg.glob("libmujoco.so*"))))
    tag = hashlib.sha1(src.read_bytes() + mujoco.__version__.encode() + str(so).encode()).hexdigest()[:12]
    out = Path(__file__).resolve().parents[2] / "build" / "hover_fast" / f"fast_{tag}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}")                    # parallel workers may build at once: atomic rename
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-shared", "-fPIC", "-Wno-pointer-sign", f"-I{pkg / 'include'}", str(src), str(so),
                        f"-Wl,-rpath,{pkg}", *(["-Wl,-headerpad_max_install_names"] if sys.platform == "darwin" else []), "-lm", "-o", str(tmp)],
                       check=True)
        if sys.platform == "darwin":                               # the wheel's install name points into a framework
            name = subprocess.run(["otool", "-D", str(so)], capture_output=True, text=True, check=True).stdout.split()[-1]
            subprocess.run(["install_name_tool", "-change", name, str(so), str(tmp)], check=True, capture_output=True)
            subprocess.run(["codesign", "-f", "-s", "-", str(tmp)], check=True, capture_output=True)
        os.replace(tmp, out)
    dll = C.CDLL(str(out))
    dll.fast_run.restype = C.c_int
    dll.fast_run.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Fast), C.c_int] + [np.ctypeslib.ndpointer(float, flags="C")] * 3
    return dll


def _struct(drive) -> Fast:
    bird, sim, m, ae, pj = drive.bird, drive.sim, drive.sim.model, drive.sim.aero, drive.sim.pitch
    assert A.OMEGA_DOT_CAP == 0 and A.LIN_ACC_CAP == 0 and A.AERO_PARAMS.Cadd2 == 0, "fast.c has no unsteady aero"
    assert len(sim.crank_ids) == 4 and ae.num_blades <= NB and drive.K <= NK and len(pj.joints) == 2
    f = Fast()
    f.nb, f.substep, f.K, f.af, f.qadr, f.vadr, f.lwing = ae.num_blades, ae.substep, drive.K, bird.af, bird.qadr, bird.vadr, m.body("L_wing").id
    f.chord34, f.strings = ae.chord34, sim.strings
    f.box[:] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("payload_box", "payload_box_top")]
    f.cda, f.v_hover, f.induced = ae.cda, ae.v_hover, ae.induced
    for s, w in enumerate(ae.wings):
        f.root[s], f.wbody[s], f.lift[s] = w.root_site_id, w.wing_body_id, w.cached_lift
        for i, b in enumerate(w.blade_site_ids):
            f.blade[s * NB + i] = b
    for s, j in enumerate(pj.joints):
        f.pq[s], f.pd[s], f.pc[s] = j.qpos_adr, j.dof_adr, j.center
    f.crank[:] = sim.crank_ids
    f.len, f.root_off, f.rho = ae.geometry.length, ae.geometry.root_offset, A.RHO_AIR
    f.chord[:ae.num_blades], f.xrot[:ae.num_blades] = [float(x) for x in ae.geometry.chords], [float(x) for x in ae.geometry.x_rot]
    f.par[:] = A.AERO_PARAMS
    if ae.chord34:
        f.par[A.AERO_PARAMS._fields.index("Crd")] = A.CRD_CHORD34
    f.up, f.dn, f.kup, f.kdn, f.pdamp = pj.upstroke_pitch, pj.downstroke_pitch, pj.upstroke_stiffness, pj.downstroke_stiffness, pj.damping
    f.w0, f.om, f.kphi, f.phi = bird.a0, bird.omega, drive.k_phi, drive.phi
    f.G0 = f.G1 = math.exp(drive.g)
    if drive.delta is not None:
        f.G0, f.phi0, f.dd[:] = drive.rate0, drive.phi0, [float(x) for x in drive.d_delta]
        for j in range(4):
            f.da[j * NK:j * NK + drive.K], f.db[j * NK:j * NK + drive.K] = [float(x) for x in drive.da[j]], [float(x) for x in drive.db[j]]
    for j in range(4):
        f.a[j * NK:j * NK + drive.K], f.b[j * NK:j * NK + drive.K] = [float(x) for x in drive.a[j]], [float(x) for x in drive.b[j]]
    f.Ldes[:], f.counter = [float(x) for x in drive.L_des], ae._step_counter
    return f


def run(drive, n: int, cradle: dict | None = None, phi_end: float = 0.0):
    """Advance ``drive`` n steps (or to phase ``phi_end`` if given) in place. ``cradle``: gains kp kd ki kr krd kri, com0, q0, v, nbuf, acc_from.
    Returns (records (n, NCOL) in ``COLS`` order, summed cradle wrench)."""
    f, sim, ae = _struct(drive), drive.sim, drive.sim.aero
    f.phi_end = phi_end
    if cradle:
        f.on = 1
        for k, x in cradle.items():
            if np.ndim(x):
                getattr(f, k)[:] = [float(y) for y in x]
            else:
                setattr(f, k, x)
    buf, rec = np.empty((max(1, f.nbuf), 12)), np.empty((n, NCOL))
    done = lib().fast_run(sim.model._address, sim.data._address, C.byref(f), n, ae._qfrc, buf, rec)
    drive.phi, drive.L_des, ae._step_counter = f.phi, np.array(f.Ldes[:]), int(f.counter)
    for s, w in enumerate(ae.wings):
        w.cached_lift = f.lift[s]
    if f.bad:
        raise FloatingPointError("unstable" + (" in the cradle" if cradle else ""))
    return rec[:done], np.array(f.wrench[:])
