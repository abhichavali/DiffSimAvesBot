"""Write a scaled-down copy of free-fast: joint and drive x lam, a short broad wing, a battery box, cable tendons."""
import re, struct, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
SRC = ROOT / "designs/hummer/free-fast"


def scale_stl(src: Path, dst: Path, s_span: float, s_chord: float, s_thick: float):
    from morphology.geometry import quat_rotate
    from morphology.wing_geometry import _MESH_QUAT, _read_stl_triangles
    tri = _read_stl_triangles(src)
    R = quat_rotate(np.array(_MESH_QUAT["L"]), np.eye(3))          # body = R @ file
    f = np.ones(3)
    for body_axis, s in ((0, s_thick), (1, s_chord), (2, s_span)):
        f[int(np.argmax(np.abs(R[body_axis])))] = s
    tri = tri * f
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fh:
        fh.write(b"scaled wing".ljust(80, b" ")); fh.write(struct.pack("<I", len(tri)))
        for nn, t in zip(n, tri):
            fh.write(struct.pack("<12fH", *nn, *t.ravel(), 0))


def _centroids():
    """free-fast's L strut centroids: world (mobile, fixed), rotated body-frame ones, and the hinge's lateral
    offset from the mobile centroid at world scale 0.4 (all metres)."""
    from morphology.compile import compile_morphology
    from morphology.geometry import quat_rotate, world_node
    from morphology.tg_parser import load_morphology
    L = compile_morphology(load_morphology(SRC / "shoulder.tg")).shoulders[0]
    cen = lambda g: np.mean([v for k, v in g.nodes.items() if k[0] in "ct"], axis=0)
    cm, cf = cen(L.mobile_geom), cen(L.fixed_geom)
    Rcm, Rcf = quat_rotate(L.mobile_quat, cm), quat_rotate(L.fixed_quat, cf)
    mid = world_node(L.mobile_geom.midpoint, L.mobile_pos, L.mobile_quat)[1] - (L.mobile_pos + Rcm)[1]
    return L.mobile_pos + Rcm, L.fixed_pos + Rcf, Rcm, Rcf, mid


def num(text, key, fn, unit=r"\s*mm"):
    pat = re.compile(rf"(^\s*{re.escape(key)}\s*=\s*)(-?[0-9.eE+-]+)({unit})", re.M)
    m = pat.search(text); assert m, key
    return text[:m.start()] + m.group(1) + f"{fn(float(m.group(2))):.10g}" + m.group(3) + text[m.end():]


def make(out: Path, *, lam=0.4, wing_len=0.085, chord=0.042, hinge_sep=46.0, kf=2.0, motor_kf=2.0, pitch_stiff=None,
         free_angle=None, total_mass=0.020, payload_drop=60.0, payload_x=None, throw_f=1.0, dt_ms=0.0325, pull_only=True,
         disk_dy=-3.0, pret_f=1.0, rest_f=1.0, mount_dz=0.0, attach_radius=None, phase_lag=None, thick=0.4,
         tendon_damping=None, struct_damping=None):
    out.mkdir(parents=True, exist_ok=True)
    t = (SRC / "shoulder.tg").read_text()
    s_span, s_chord = wing_len / 0.2802, chord / 0.0860
    scale_stl(ROOT / "assets/free-lowtorque/wing.stl", out / "assets/wing.stl", s_span, s_chord, thick)
    t = re.sub(r"^(\s*meshdir\s*=\s*)\S+.*$", rf"\g<1>{out / 'assets'}", t, flags=re.M)
    t = re.sub(r"^(\s*scale\s*=\s*)0\.4\s*$", rf"\g<1>{0.4 * lam:.6g}", t, flags=re.M)
    t = re.sub(r"^(\s*timestep\s*=\s*)0\.13 ms", rf"\g<1>{dt_ms} ms", t, flags=re.M)
    # Struts are scaled about their own node centroids (geometry.build_strut), so the body positions must carry
    # the unscaled centroid offsets: world centroid = pos + R c. Keep (C_mobile - C_fixed) x lam.
    Cm, Cf, Rcm, Rcf, mid = _centroids()
    d, rc = (Cm - Cf) * 1e3, (Rcm - Rcf) * 1e3
    t = num(t, "gap", lambda v: rc[1] - lam * d[1]); t = num(t, "mobile_dx", lambda v: lam * d[0] - rc[0])
    t = num(t, "mount_height", lambda v: 220.0 + (v - 220.0) * lam + mount_dz)
    t = num(t, "lateral_offset", lambda v: hinge_sep / 2 - mid * 1e3 * lam - Rcm[1] * 1e3)
    t = re.sub(r"ctrl: \[-120, 120\]", "ctrl: [-400, 400]", t)
    t = num(t, "crank_throw_t4", lambda v: v * lam * throw_f); t = num(t, "tendon_rest_length", lambda v: v * lam * rest_f)
    t = num(t, "tendon_stiffness ", lambda v: v * motor_kf, unit=r"\s*N/m")
    if tendon_damping is not None:
        t = re.sub(r"^(\s*tendon_damping\s*=\s*)\S+", rf"\g<1>{tendon_damping}", t, flags=re.M)
    if struct_damping is not None:
        t = re.sub(r"(defaults \{ stiffness: 200 N/m, damping: )0\.05", rf"\g<1>{struct_damping}", t)
    if attach_radius is not None:
        t = re.sub(r"^(\s*attach_radius\s*=\s*)\S+", rf"\g<1>{attach_radius}", t, flags=re.M)
    if phase_lag is not None:
        t = re.sub(r"^(\s*crank_phase_lag\s*=\s*)\S+", rf"\g<1>{phase_lag}", t, flags=re.M)
    def disk(m):
        s = m.group(0)
        s = re.sub(r"radius: [0-9.]+ mm", f"radius: {18.0 * lam:.6g} mm", s)
        s = re.sub(r"crank_throw: ([0-9.]+) mm", lambda q: f"crank_throw: {float(q.group(1)) * lam * throw_f:.10g} mm", s)
        s = re.sub(r"foot_outset: ([0-9.]+) mm", lambda q: f"foot_outset: {float(q.group(1)) * lam:.6g} mm", s)
        s = re.sub(r"disk_dy: (-?[0-9.]+) mm", lambda q: f"disk_dy: {float(q.group(1)) * lam if disk_dy is None else disk_dy:.6g} mm", s)
        return s
    t = re.sub(r"disk \{.*?\}", disk, t, flags=re.S)
    t = re.sub(r"\{ stiffness: ([0-9.]+) N/m, pretension: ([0-9.]+) \}",
               lambda q: f"{{ stiffness: {float(q.group(1)) * kf:.10g} N/m, pretension: {float(q.group(2)) * pret_f:.10g} }}", t)
    if pull_only:
        t = t.replace("    length = derived", "    length = derived\n    pull_only = true")
    drop = s_chord * 64.79 - 74.47159795 * 0.4 * lam               # mesh chord offset = s_chord x free-fast's
    t = t.replace("    mesh       = wing.stl", f"    attach_drop = {drop:.6g} mm\n    mesh       = wing.stl")
    if pitch_stiff is not None:
        t = re.sub(r"^(\s*stiffness\s*=\s*)[0-9.eE+-]+\s*$", rf"\g<1>{pitch_stiff}", t, flags=re.M)
    if free_angle is not None:
        t = re.sub(r"^(\s*free_angle\s*=\s*)[0-9.]+ deg", rf"\g<1>{free_angle} deg", t, flags=re.M)
    t = t.replace("range      = [-0.7, 0.7] rad", "range      = [-1.4, 1.4] rad")
    (out / "shoulder.tg").write_text(t)
    # payload: bring the total to total_mass, on the rest of the bird's COM x unless told
    import mujoco, flying
    from morphology.compile import compile_file
    m = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(out / "shoulder.tg")))
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    rest = float(m.body_mass.sum()); comx = float((m.body_mass * d.xipos[:, 0]).sum() / rest)
    pm = total_mass - rest; assert pm > 0, f"bird already weighs {rest * 1e3:.1f} g"
    px = comx * 1e3 if payload_x is None else payload_x
    t = t.replace("placement:\n", f"placement:\n    payload_mass   = {pm * 1e3:.6g} g\n    payload_x      = {px:.6g} mm\n    payload_drop   = {payload_drop:.6g} mm\n"
                  f"    payload_lx     = 20 mm\n    payload_ly     = 25 mm\n    payload_lz     = 40 mm\n", 1)
    (out / "shoulder.tg").write_text(t)
    return out / "shoulder.tg"


def control(path: Path, f_hz: float, att=(1.0, 0.0, 0.0, 0.0), cradle_hz=None, K=3):
    w = 2 * np.pi * f_hz
    lines = ["bird = hummer", f"harmonics = {K}", f"fundamental_frequency = {f_hz:.10g} Hz", f"a0 = {w:.10g}"]
    lines += [f"{c}_{k} = 0" for c in "ab" for k in range(1, K + 1)]
    lines += [f"{c}_{k}.{m} = 0" for m in ("L_t1", "L_t4", "R_t1", "R_t4") for c in "ab" for k in range(1, K + 1)]
    lines += ["hover_attitude = " + " ".join(f"{x:.12g}" for x in att), "phase_lock = 20", f"cradle_hz = {f_hz / 5.5 if cradle_hz is None else cradle_hz:.6g}"]
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    import mujoco, flying
    from morphology.compile import compile_file
    from morphology.tg_parser import load_morphology
    from morphology.wing_geometry import load_wing_geometry
    out = Path(sys.argv[1]); tg = make(out)
    m = mujoco.MjModel.from_xml_string(flying.to_airframe(compile_file(tg))); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    g = load_wing_geometry(load_morphology(tg))
    hinge = [d.xpos[m.body(f"{s}_wing").id] for s in "LR"]
    print(f"mass {m.body_mass.sum() * 1e3:.2f} g | wing {g.length * 1e3:.1f} mm root {g.root_offset * 1e3:.1f} chords {np.round(g.chords * 1e3, 1)} x_rot {np.round(g.x_rot, 3)} | "
          f"hinge sep {np.linalg.norm(hinge[0] - hinge[1]) * 1e3:.1f} mm span {(np.linalg.norm(hinge[0] - hinge[1]) + 2 * (g.root_offset + g.length)) * 1e3:.0f} mm | cradle inertia {flying.cradle_inertia(m):.3e}")
    for b in range(1, m.nbody):
        print(f"   {m.body(b).name:14s} {m.body_mass[b] * 1e3:7.3f} g  pos {np.round(d.xipos[b] * 1e3, 1)}")
    ymin = min(d.geom_xpos[gi][1] - m.geom_rbound[gi] for gi in range(m.ngeom) if m.body(m.geom_bodyid[gi]).name.startswith("L_") and "wing" not in m.body(m.geom_bodyid[gi]).name)
    print("   innermost L geom reach y (mm, by bounding sphere):", round(ymin * 1e3, 1), "| L site y min", round(min(d.site_xpos[s][1] for s in range(m.nsite) if m.site(s).name.startswith(("L_", "crank_disks_L"))) * 1e3, 1))
    print("   tendons: len0 / rest (mm):", [(m.tendon(i).name, round(float(d.ten_length[i]) * 1e3, 1), round(float(m.tendon_lengthspring[i, 1]) * 1e3, 1)) for i in (0, 12, 13)])
