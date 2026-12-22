"""Flat-plate symmetry of the strip aero, CPU and MJX: a symmetric plate does not care
which edge leads, so mirroring the chordwise flow (vz -> -vz) mirrors the force, moves
the CoP to its mirror point about mid-chord, and moves the rotational lift's 3/4-chord
point to 1/4 chord from the leading edge. The strip geometry is the compiled wing mesh's."""

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np
import pytest

from morphology.compile import ROOT, compile_file
from morphology.tg_parser import load_morphology
from morphology.wing_geometry import _section_values, load_wing_geometry
from runtime.aero import _SIDE_SIGNS, AERO_PARAMS, RHO_AIR, AeroBladeRuntime, aerodynamics
from runtime.mjx.aero import aero_wing
from runtime.mjx.aero_runtime import aero_wrench, build_aero_config, init_aero_state

CHORD, LENGTH, DT = 0.05, 0.2, 5e-4
X_ROT, ROOT_OFFSET = 0.2, 0.007  # hinge 0.2 chord behind the leading edge; wing starts 7 mm out
MIRROR = np.array([1.0, 1.0, -1.0])
# A pitch rate adds the rotational drag (all a strip feels on still air, and the same
# whichever edge leads) and the rotational lift. The strip velocity is v either way
# (omega_y x the spanwise lever = 0).


def cpu_strip(side, v, omega=(0.0, 0.0, 0.0)):
    zero = np.zeros(3)
    return aerodynamics(side, np.array(omega), zero, v, zero, 0.5, DT, LENGTH, 1,
                        RHO_AIR, CHORD, x_rot=X_ROT, root=ROOT_OFFSET)


def mjx_strip(side, v, omega=(0.0, 0.0, 0.0)):
    zero, v = jnp.zeros(3), jnp.asarray(v)
    f, t = aero_wing(jnp.array(omega), zero, v, zero, v, side=side,
                     chords=jnp.array([CHORD]), x_rot=jnp.array([X_ROT]),
                     length=LENGTH, root=ROOT_OFFSET, num_blade=1, dt=DT)[:2]
    return np.asarray(f[0], dtype=float), np.asarray(t[0], dtype=float)


@pytest.mark.parametrize("side", "LR")
@pytest.mark.parametrize("alpha_deg", [20.0, 45.0, 70.0])
@pytest.mark.parametrize("vx_sign", [1.0, -1.0])
def test_reversed_chordwise_flow_mirrors_the_plate(side, alpha_deg, vx_sign):
    a = np.radians(alpha_deg)
    v = 3.0 * np.array([vx_sign * np.sin(a), 0.0, np.cos(a)])  # vz > 0: the far edge leads on L
    pitch = (0.0, 5.0, 0.0)
    for strip in (cpu_strip, mjx_strip):
        (fa, ta), (fb, tb) = strip(side, v), strip(side, MIRROR * v)
        np.testing.assert_allclose(fb, MIRROR * fa, rtol=1e-5, atol=1e-9)
        # tau_y = z_cop * F_x; the plate spans z in [-X_ROT, 1 - X_ROT] chords on L, mirrored on R.
        mid = (1.0 - 2.0 * X_ROT) * CHORD
        assert ta[1] / fa[0] + tb[1] / fb[0] == pytest.approx(mid if side == "L" else -mid, rel=1e-4)
        drag = strip(side, np.zeros(3), pitch)[0][0]
        rot_a = strip(side, v, pitch)[0][0] - fa[0] - drag
        rot_b = strip(side, MIRROR * v, pitch)[0][0] - fb[0] - drag
        hinge, far = (rot_b, rot_a) if side == "L" else (rot_a, rot_b)
        assert hinge == pytest.approx((0.75 - X_ROT) / (0.25 - X_ROT) * far, rel=1e-4)
    # A general rotation puts the root offset in the strip velocity too.
    for omega in (pitch, (4.0, 5.0, -3.0)):
        for x, y in zip(mjx_strip(side, v, omega), cpu_strip(side, v, omega)):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-9)


def test_aero_strips_sit_on_the_compiled_wing_mesh():
    """Blade sites, chords and hinge offsets match MuJoCo's own posed wing mesh."""
    tg = ROOT / "designs" / "hummer" / "hover" / "shoulder.tg"
    g = load_wing_geometry(load_morphology(tg))
    model = mujoco.MjModel.from_xml_string(compile_file(tg))
    n = len(g.chords)
    for side, chordwise in (("L", 1.0), ("R", -1.0)):  # hinge-side edge -> far edge is +y on L, -y on R
        body = model.body(f"{side}_wing").id
        gid = next(i for i in range(model.ngeom)
                   if model.geom_bodyid[i] == body and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH)
        mesh = model.geom_dataid[gid]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
        va, fa = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        verts = model.mesh_vert[va:va + model.mesh_vertnum[mesh]] @ rot.reshape(3, 3).T + model.geom_pos[gid]
        tris = verts[model.mesh_face[fa:fa + model.mesh_facenum[mesh]]]
        assert verts[:, 2].min() == pytest.approx(g.root_offset, abs=1e-6)
        assert verts[:, 2].max() == pytest.approx(g.root_offset + g.length, abs=1e-6)
        for j in range(n):
            z = model.site(f"{side}_wing_aero_blade_{j + 1:02d}").pos[2]
            assert z == pytest.approx(g.root_offset + (j + 0.5) * g.length / n, abs=1e-9)
            s = chordwise * _section_values(tris, 2, z, 1)
            assert s.max() - s.min() == pytest.approx(g.chords[j], abs=1e-6)
            assert s.min() == pytest.approx(-g.x_rot[j] * g.chords[j], abs=1e-6)


def test_uniform_flow_loads_every_strip_alike():
    """Uniform flow plus a pitch rate (omega_y adds no strip velocity): every strip of a
    uniform-chord wing sees the same flow, so gets the same force, rotational lift included."""
    v, omega, zero = np.array([1.0, 0.0, 2.0]), np.array([0.0, 5.0, 0.0]), np.zeros(3)
    f_in, f_out = (aerodynamics("L", omega, zero, v, zero, i, DT, LENGTH, 2, RHO_AIR, CHORD,
                                x_rot=X_ROT, root=ROOT_OFFSET)[0] for i in (0.25, 0.75))
    np.testing.assert_allclose(f_in, f_out, rtol=1e-12)
    f = aero_wing(jnp.asarray(omega), jnp.zeros(3), jnp.asarray(v), jnp.zeros(3), jnp.asarray(v), side="L",
                  chords=jnp.full(2, CHORD), x_rot=jnp.full(2, X_ROT),
                  length=LENGTH, root=ROOT_OFFSET, num_blade=2, dt=DT)[0]
    np.testing.assert_allclose(f[0], f[1], rtol=1e-6)
    np.testing.assert_allclose(f[0], f_in, rtol=1e-5)


@pytest.mark.parametrize("side", "LR")
def test_rotational_drag_is_the_chordwise_integral(side):
    """A pitch rate on still air loads a strip with the rotational drag alone: the integral
    over the chord of Crd*rho/2*w|w| * u|u| (force) and u^2|u| (moment), u the distance ahead
    of the hinge. (It was a span-gated right-endpoint sum over NumBlade elements.)"""
    w = 5.0
    u = CHORD * (X_ROT - (np.arange(10_000) + 0.5) / 10_000)  # midpoint rule, leading -> far edge
    k0 = 0.5 * RHO_AIR * w * abs(w) * LENGTH * AERO_PARAMS.Crd * CHORD / u.size
    for strip in (cpu_strip, mjx_strip):
        f, t = strip(side, np.zeros(3), (0.0, w, 0.0))
        assert f[0] == pytest.approx(_SIDE_SIGNS[side][0] * k0 * np.sum(u * np.abs(u)), rel=1e-5)
        assert t[1] == pytest.approx(-k0 * np.sum(u**2 * np.abs(u)), rel=1e-5)


def hover_moving():
    """The hover design's morphology, model and an MjData at rest with a brisk qvel."""
    tg = ROOT / "designs" / "hummer" / "hover" / "shoulder.tg"
    model = mujoco.MjModel.from_xml_string(compile_file(tg))
    data = mujoco.MjData(model)
    data.qvel[:] = 30.0 * np.sin(np.arange(model.nv) + 1.0)
    return load_morphology(tg), model, data


def test_aero_reads_the_pose_it_moved_to():
    """Straight out of mj_step the kinematics still hold the pre-step pose; the aero must
    see the stepped pose, i.e. act as if mj_forward had run (CPU and MJX)."""
    morph, model, stepped = hover_moving()
    mujoco.mj_step(model, stepped)
    forwarded = mujoco.MjData(model)
    forwarded.qpos[:], forwarded.qvel[:] = stepped.qpos, stepped.qvel
    mujoco.mj_forward(model, forwarded)

    mx, cfg = mjx.put_model(model), build_aero_config(model, morph)
    f = jax.jit(lambda d: aero_wrench(mx, d, cfg, init_aero_state(cfg))[0])
    a, b = (np.asarray(f(mjx.put_data(model, d))) for d in (stepped, forwarded))
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6 * np.abs(b).max())

    def cpu(data):  # after the MJX half: the CPU runtime refreshes ``data`` in place
        data.qfrc_applied[:] = 0.0
        AeroBladeRuntime(model, morph, substep=1).apply(model, data)
        return data.qfrc_applied.copy()

    np.testing.assert_array_equal(cpu(stepped), cpu(forwarded))


def test_aero_hold_keeps_the_generalized_force():
    """Between recomputes the CPU runtime adds the last recompute's generalized force
    unchanged, as the MJX rollout's hold does, however far the wing has moved."""
    morph, model, data = hover_moving()
    rt = AeroBladeRuntime(model, morph, substep=4)
    qfrc = []
    for _ in range(5):
        data.qfrc_applied[:] = 0.0
        rt.apply(model, data)
        qfrc.append(data.qfrc_applied.copy())
        mujoco.mj_step(model, data)
    for held in qfrc[1:4]:
        np.testing.assert_array_equal(held, qfrc[0])
    assert np.abs(qfrc[4] - qfrc[0]).max() > 1e-3 * np.abs(qfrc[0]).max()  # step 4 recomputes


@pytest.mark.parametrize("omega", [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0)])
def test_mjx_aero_tangents_are_finite_at_zero_strip_velocity(omega):
    """Still air, or a pure pitch rate (omega_y moves no strip): zero strip velocity. Every
    force term is at least quadratic in it, so jacfwd and grad are finite there (were NaN)."""
    def out(x):
        f, t, alpha, speed = aero_wing(x[:3], jnp.zeros(3), x[3:], jnp.zeros(3), x[3:], side="L",
                                       chords=jnp.array([CHORD]), x_rot=jnp.array([X_ROT]),
                                       length=LENGTH, root=ROOT_OFFSET, num_blade=1, dt=DT)
        return jnp.concatenate([f.ravel(), t.ravel(), alpha, speed])
    x = jnp.array([*omega, 0.0, 0.0, 0.0])
    assert np.isfinite(jax.jacfwd(out)(x)).all()
    assert np.isfinite(jax.grad(lambda y: out(y).sum())(x)).all()


def test_corrected_physics_matches_on_cpu_and_mjx(tmp_path):
    """The opt-in keys (chord34 polar, downwash, body drag, hinge rest angle, no tendon limits) on a free bird moving at 3 m/s:
    CPU and MJX give the same generalized force, and each key does what it says."""
    from hover import launch as L
    src = ROOT / "designs/hummer/free-mini2-codesign"
    text = (src / "shoulder.tg").read_text()
    for a, b in (("    pull_only = true\n", "    pull_only = true\n    limited = false\n"),
                 ("        initial    = 0.0 rad\n", "        initial    = 0.0 rad\n        rest = 20 deg\n"),
                 ("        blades      = 4\n", "        blades = 4\n        rotation = chord34\n        induced = 0.5\n        body_cda = 0.0004\n")):
        assert text.count(a) == 1
        text = text.replace(a, b)
    tg = tmp_path / "shoulder.tg"; tg.write_text(text)
    bird = L.load_bird(tg, control=src / "control.tg")
    m, d = bird.model, mujoco.MjData(bird.model)
    assert not m.tendon_limited.any()
    np.testing.assert_allclose(m.qpos_spring[m.joint("L_wing_pitch").qposadr], np.radians(20))
    rng = np.random.default_rng(0)
    d.qvel[:] = rng.normal(size=m.nv)
    for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        d.qvel[m.jnt_dofadr[j]] += 3.0
    mujoco.mj_forward(m, d)
    cpu = AeroBladeRuntime(m, bird.morph)
    assert cpu.chord34 and cpu.v_hover > 0 and cpu.cda == 0.0004
    cpu.apply(m, d)
    cfg = build_aero_config(m, bird.morph)
    q = np.asarray(aero_wrench(mjx.put_model(m), mjx.put_data(m, d), cfg, init_aero_state(cfg))[0])
    np.testing.assert_allclose(q, d.qfrc_applied, atol=2e-5 * np.abs(d.qfrc_applied).max())


def test_corrected_physics_against_hand_values(tmp_path):
    """Values worked out here and not in the code: the parity tests cannot see a mistake that CPU, C and MJX share."""
    from hover import launch as L
    from runtime.aero import RHO_AIR, STROKE_AREA, aerodynamics
    src = ROOT / "designs/hummer/free-mini2-codesign"
    text = (src / "shoulder.tg").read_text()
    a = "        blades      = 4\n"

    def runtime(keys, speed):
        tg = tmp_path / "shoulder.tg"; tg.write_text(text.replace(a, a + keys))
        bird = L.load_bird(tg, control=src / "control.tg"); m, d = bird.model, mujoco.MjData(bird.model)
        for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            d.qvel[m.jnt_dofadr[j]] = speed
        mujoco.mj_forward(m, d); r = AeroBladeRuntime(m, bird.morph); r.apply(m, d)
        return m, d, r

    # Body drag: 1/2 rho CdA V^2 backward through the center of mass of the airframe and what is bolted to it, so no moment about it.
    (m, d, _), (_, bare, _) = runtime("        body_cda = 0.0004\n", 3.0), runtime("", 3.0)
    af = m.body("airframe").id
    own = [b for b in range(m.nbody) if m.body_rootid[b] == af]
    com = np.average(d.xipos[own], axis=0, weights=m.body_mass[own])
    assert np.linalg.norm(com - d.xpos[af]) > 0.05                       # the airframe's own origin is somewhere else
    jacp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jacp, None, com, af)
    np.testing.assert_allclose(d.qfrc_applied - bare.qfrc_applied, jacp.T @ [-0.5 * RHO_AIR * 0.0004 * 9.0, 0, 0], atol=1e-12)

    # Downwash: half of Glauert's v, which solves v = v_h^2 / sqrt(V^2 + v^2).
    for speed in (0.0, 1.0, 5.0):
        m, _, r = runtime("        induced = 0.5\n", speed)
        vh2 = m.body_mass.sum() * 9.81 / (2 * RHO_AIR * STROKE_AREA * (r.geometry.root_offset + r.geometry.length) ** 2)
        v = r.w_air / 0.5
        np.testing.assert_allclose(v * np.hypot(speed, v), vh2, rtol=1e-9)

    # A wing pitching about its hinge in still air: the drag of a flat plate normal to the flow, integrated along the chord.
    c, xr, w, still = 0.05, 0.25, 80.0, np.zeros(3)
    _, torque = aerodynamics("L", np.array([0, w, 0]), still, still, still, 0, 1e-3, 0.09, 1, RHO_AIR, c, x_rot=xr, root=0.0, chord34=True)
    cd90 = 1.92 - 1.55 * np.cos(np.radians(2.04 * 90 - 9.82))
    plate = -0.5 * RHO_AIR * cd90 * w ** 2 * 0.09 * c ** 4 * (xr ** 4 + (1 - xr) ** 4) / 4
    assert 0.85 < torque[1] / plate < 1.15                                # 2.1 when the damping was counted twice
