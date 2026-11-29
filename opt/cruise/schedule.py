"""Hover -> any direction -> hover on CPU: the speed-scheduled per-wingbeat LQR of hover.cruise along trim ladders.

build: every ladder speed (forward, reverse = negative, vertical: cruise.py AXIS) -> its flight control (cruise_fly.write_trim) + per-wingbeat LQR around its moving-cradle
    release (cruise_fly.linearize) + that orbit's strobed state; one npz table (resumes an existing --out).
fly: release in hover, then every --route leg (forward,up m/s; default --v,0 then 0,0): ramp the velocity command to
    it at --accel and hold --hold wingbeats (--tail on the last); --keys N instead presses random arrow keys for N
    wingbeats, every 5-40 beats, mid-ramp too (hover.cruise.Cruise: trim and gain interpolated at the
    commanded velocity every wingbeat). Nothing but the four cranks acts after release.
export: the table -> <design>/cruise_schedule.npz and <design>/cruise.tg (the control with cruise_schedule instead
    of closed_loop), flown live by src/view_free_hover.py.
Env DT_MS (build; 0.065: fast flow needs <= 0.065).

    python schedule.py build <shoulder.tg> <control.tg> <ladder.json>... [--v-max 5] --out sched.npz
    python schedule.py fly <shoulder.tg> <control.tg> sched.npz [--v 5 | --route "5,0 -1,0 0,1 0,0"]
        [--keys 400 --seed 0] [--accel 0.5] [--hold 40] [--pushes] [--limit 0.2] [--dt-ms 0.04]
    python schedule.py export <control.tg> sched.npz <design dir>
"""
import argparse, copy, json, math, os, sys
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalw, cruise, cruise_fly
from evalw import L
from hover import lqr as Q
from hover.cruise import Cruise, beat_steps, load_schedule
from hover.policy import load_flight_policy

DT = float(os.environ.get("DT_MS", 0.065))
cruise_fly.DT = DT
PUSHES = cruise_fly.PUSHES


def build(a):
    lad = {}
    for p in a.ladder:
        for e in json.loads(Path(p).read_text()):
            if e["ok"] and abs(e["v"]) <= a.v_max + 1e-9:
                lad.setdefault((int(e.get("axis", "f") == "z"), round(e["v"], 4)), e)
    axes = cruise.axes(a.tg, a.control)
    rows = []                                                      # resume: keep the speeds an existing --out has
    if a.out.exists():
        z = np.load(a.out); rows = [{"axis": 0, **{k: z[k][i] for k in z.files if k not in ("e_f", "dt_ms")}} for i in range(len(z["v"]))]
    for ax, v in sorted(set(lad) - {(int(r["axis"]), round(float(r["v"]), 4)) for r in rows}):
        e = lad[ax, v]
        ctl = a.out.parent / f"{a.out.stem}_tg" / f"cruise_{'fz'[ax]}{v:.2f}.tg"
        v_vec, f = cruise_fly.write_trim(a.tg, a.control, e, ctl, axes)
        (A, B, drift), (q_ref, x_orbit) = cruise_fly.linearize(a.tg, ctl, v_vec, f)
        Kg = Q.lqr(A, B)
        rho = np.abs(np.linalg.eigvals(A - B @ Kg)).max()
        print(f"{'fz'[ax]} {v:.2f} m/s f {f:.2f} Hz pitch {e['pitch_deg']:.1f} deg: closed-loop |eig| {rho:.3f}", flush=True)
        rows.append(dict(axis=ax, v=v, g=e["g"], alpha=e["alpha"], pitch=e["pitch_deg"], f=f, q_ref=q_ref, x_orbit=x_orbit,
                         A=A, B=B, K=Kg, drift=drift))
        rows.sort(key=lambda r: (int(r["axis"]), float(r["v"])))
        np.savez(a.out, e_f=axes[0], dt_ms=DT, **{k: np.array([r[k] for r in rows]) for k in rows[0]})


def fly(a):
    fp = load_flight_policy(a.control)
    cr = Cruise(load_schedule(a.sched), fp.theta, fp.attitude, a.accel)
    bird = L.load_bird(a.tg, control=a.control, dt_ms=a.dt_ms or cr.dt_ms)
    bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)       # free air: a descent reaches the floor
    rel = L.release(bird, cr.theta0(), cr.attitude0, fp.K, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz)
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim = sim; drive.L_des = rel.drive.L_des.copy()
    m, d = sim.model, sim.data
    if a.limit:                                                    # cranks torque-limited after release
        m.actuator_forcelimited[sim.crank_ids] = 1; m.actuator_forcerange[sim.crank_ids] = [-a.limit, a.limit]
    dt, phi = m.opt.timestep, drive.phi
    route = [np.array(r.split(","), float) for r in a.route.split()] if a.route else [np.array([a.v, 0.0]), np.zeros(2)]
    leg, held, n_stage, lost, log = 0, False, 0, False, []         # stage = 2 leg + held
    cr.target = route[0]
    rng, press = np.random.default_rng(a.seed), 0
    if a.keys:
        route, a.tail = [np.zeros(2)], a.keys
    for k in range(100000):
        if a.keys and k == press:
            f_z = rng.integers(-1, 2, 2); cr.steer(*f_z); press = k + int(rng.integers(5, 40))
            print(f"  beat {k}: keys {f_z}, velocity command {np.round(cr.vel, 2)}", flush=True)
        if a.pushes and held and cr.target.any() and n_stage in (10, 25):
            L.kick(m, d, PUSHES[30 if n_stage == 10 else 60]); print(f"  push at beat {k}, {cr.vel} m/s", flush=True)
        mujoco.mj_forward(m, d)
        theta, x = cr(bird, d, rel.com_ref)
        err = math.degrees(np.linalg.norm(x[3:6]))
        if not np.isfinite(x).all() or err > 60:
            print(f"LOST at beat {k}: velocity command {cr.vel} m/s, attitude error {err:.0f} deg", flush=True); lost = True; break
        drive.set_theta(theta)
        phi += 2 * math.pi; n = beat_steps(drive, phi)
        evalw.REC.clear(); c0 = d.subtree_com[0].copy()
        for _ in range(n):
            drive.step()
        r = np.array(evalw.REC); T = n * dt; v_mean = (d.subtree_com[0] - c0) / T
        log.append((k, 2 * leg + held, cr.vel[0], v_mean @ cr.e_f, v_mean[2], np.linalg.norm(x[:3]), err, 1 / T, T,
                    r[:, 1].mean(), r[10:n - 2, 2].max(), r[:, 2].max()))
        cr.advance(T)
        n_stage += 1
        if not held and (cr.vel == cr.target).all():
            held, n_stage = True, 0
        if held and n_stage >= (a.tail if leg == len(route) - 1 else a.hold):
            leg += 1
            if leg == len(route):
                break
            held, n_stage, cr.target = False, 0, route[leg]
    g = np.array(log)
    for st in np.unique(g[:, 1]).astype(int):
        h = g[g[:, 1] == st]
        print(f"{'hold' if st % 2 else 'ramp'} {route[st // 2]}: {len(h):3d} beats | fwd {h[:, 3].min():+.2f}..{h[:, 3].max():+.2f}, up "
              f"{h[:, 4].min():+.2f}..{h[:, 4].max():+.2f} m/s | track err max {h[:, 5].max() * 1e3:.0f} mm | att err max {h[:, 6].max():.1f} deg"
              f" | f {h[:, 7].min():.2f}..{h[:, 7].max():.2f} Hz | P max {h[:, 9].max():.1f} W | smooth peak max "
              f"{h[:, 10].max() * 1e3:.0f} mNm (all steps {h[:, 11].max() * 1e3:.0f})", flush=True)
    print(f"{'LOST' if lost else 'flew'}: {len(g)} wingbeats, {g[:, 8].sum():.1f} s, {np.sum(g[:, 3] * g[:, 8]):.1f} m forward, "
          f"{np.sum(g[:, 4] * g[:, 8]):.1f} m up, top mean speed {g[:, 3].max():.2f} m/s", flush=True)
    if a.log:
        np.save(a.log, g)


def export(a):
    a.dir.mkdir(parents=True, exist_ok=True)
    z = np.load(a.sched); np.savez(a.dir / "cruise_schedule.npz", **{k: z[k] for k in z.files})
    lines = [ln for ln in a.control.read_text().splitlines() if not ln.split("#", 1)[0].strip().startswith("closed_loop")]
    head = (f"# CRUISE: {a.control.name} + a speed-scheduled LQR from hover to {float(z['v'][-1]):g} m/s "
            f"(opt/cruise/schedule.py; dt {float(z['dt_ms']):g} ms). Flown by hover.cruise / src/view_free_hover.py.")
    (a.dir / "cruise.tg").write_text("\n".join([head] + lines + ["cruise_schedule = cruise_schedule.npz"]) + "\n")
    print(f"wrote {a.dir / 'cruise.tg'} and cruise_schedule.npz ({len(z['v'])} speeds)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("tg", type=Path); b.add_argument("control", type=Path)
    b.add_argument("ladder", nargs="+", type=Path); b.add_argument("--v-max", type=float, default=5.0)
    b.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fly"); f.add_argument("tg", type=Path); f.add_argument("control", type=Path); f.add_argument("sched", type=Path)
    f.add_argument("--v", type=float, default=5.0)
    f.add_argument("--route", help='legs "forward,up forward,up ..." (m/s); default: --v,0 then 0,0')
    f.add_argument("--keys", type=int, help="random arrow keys for this many wingbeats"); f.add_argument("--seed", type=int, default=0)
    f.add_argument("--accel", type=float, default=0.5, help="m/s^2")
    f.add_argument("--hold", type=int, default=40, help="wingbeats per leg"); f.add_argument("--tail", type=int, default=20,
                                                                                             help="hover wingbeats at the end")
    f.add_argument("--pushes", action="store_true", help="0.3 m/s side+fwd, then 2 rad/s roll+pitch (beats 10, 25 of every moving hold)")
    f.add_argument("--limit", type=float, help="crank torque limit after release [N m] (default: none, as compiled)")
    f.add_argument("--log", type=Path, help="per-wingbeat log (.npy)")
    f.add_argument("--dt-ms", type=float, help="timestep to fly at (default: the table's, where its gains were made)")
    x = sub.add_parser("export"); x.add_argument("control", type=Path); x.add_argument("sched", type=Path)
    x.add_argument("dir", type=Path)
    a = ap.parse_args()
    {"build": build, "fly": fly, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
