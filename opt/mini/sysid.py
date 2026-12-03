"""sysid.py <dir> [trials] [beats]: a per-wingbeat model WITH MEMORY for the mini bird, and controllers on it.

The one-wingbeat map hover.lqr identifies (x' = A x + B u on the 12 strobed states) mispredicts the mini bird's lateral
motion by ~60% of each step: its closed loops hold the symmetric hover and lose roll/yaw (traj.py). Here the model is an
ARX fit, x[k+1] = sum_i A_i x[k-i] + sum_i B_i u[k-i] + c for p lags, to open-loop flights from the released trim with a
random rigid kick and a fresh random harmonic input every wingbeat (all 8K depths: with u[k-1] in the model a cosine
depth's rotor momentum is accounted for). Held-out one-step error is printed for p = 1, 2, 3, split into the
longitudinal and lateral states. The controller is LQR on the stacked state z = [x[k].., u[k-1]..], written in
hover.reduced's "lqg" format (the observer gain copies the measured state in), so opt/verify_hover.py --ctrl flies it.
Writes <dir>/sysid.npz and <dir>/arx<p>_r<r>.npz."""
import copy, os, sys
from multiprocessing import Pool
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hover import launch as L
from hover import lqr as Q
from hover import reduced as Rd

# KICK_SCALE / U_STD env: a bird with a light crank rotor is faster open loop and needs smaller excitation to stay linear
KICK = float(os.environ.get("KICK_SCALE", 1.0)) * np.r_[np.zeros(3), [0.02] * 3, [0.03] * 3, [0.3] * 3]   # att (rad), vel (m/s), w (rad/s) std
U_STD = float(os.environ.get("U_STD", 0.008))
R_LIST = [float(x) for x in os.environ.get("R_LIST", "0.05,0.02,0.01,0.005").split(",")]   # LQR input tolerances (hover.lqr.cost)
LAT = np.array([1, 3, 5, 7, 9, 11]); LON = np.array([0, 2, 4, 6, 8, 10])   # y, roll, yaw, vy, wx, wz | x, z, pitch, vx, vz, wy


def trial(args):
    seed, beats = args
    rng = np.random.default_rng(seed)
    bird, theta, rel = Q._W["bird"], Q._W["theta"], Q._W["rel"]
    sim = copy.deepcopy(rel.sim); drive = copy.copy(rel.drive); drive.sim = sim; drive.L_des = rel.drive.L_des.copy()
    m, d = sim.model, sim.data
    d12 = KICK * rng.normal(size=12)
    a = np.linalg.norm(d12[3:6]); q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, d12[3:6] / a, a)
    L.rotate_bird(m, d, q, rotate_vel=True)
    L.kick(m, d, d12)
    mujoco.mj_forward(m, d)
    vT = np.concatenate([Q._W.get("v_T", np.zeros(3)), np.zeros(9)])     # a cruise release: the reference moves v T per wingbeat
    X, U = [L.strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit], []
    try:
        for k in range(beats):
            u = U_STD * rng.normal(size=len(theta) - 1)
            drive.set_theta(theta + np.concatenate([[0.0], u])); drive.beat(); mujoco.mj_forward(m, d)
            X.append(L.strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit - (k + 1) * vT); U.append(u)
    except FloatingPointError:
        return None
    return np.array(X), np.array(U)


def regress(data, p):
    """Rows: [x[k], .., x[k-p+1], u[k], .., u[k-p+1], 1] -> x[k+1]."""
    Phi, Y = [], []
    for X, U in data:
        for k in range(p - 1, len(U)):
            Phi.append(np.concatenate([*(X[k - i] for i in range(p)), *(U[k - i] for i in range(p)), [1.0]])); Y.append(X[k + 1])
    return np.array(Phi), np.array(Y)


def fit(data, p):
    Phi, Y = regress(data, p)
    s = Phi.std(0); s[-1] = 1.0; s[s == 0] = 1.0
    W = np.linalg.lstsq(Phi / s, Y, rcond=1e-8)[0].T / s           # (12, 12p + nu p + 1)
    return W


def controller(W, p, nu, r, sine_only=False):
    nx = 12; n = nx * p + nu * (p - 1)
    As = [W[:, i * nx:(i + 1) * nx] for i in range(p)]; Bs = [W[:, nx * p + i * nu:nx * p + (i + 1) * nu] for i in range(p)]
    Az, Bz, cz = np.zeros((n, n)), np.zeros((n, nu)), np.zeros(n)
    for i in range(p):
        Az[:nx, i * nx:(i + 1) * nx] = As[i]
    for i in range(1, p):
        Az[:nx, nx * p + (i - 1) * nu:nx * p + i * nu] = Bs[i]
        Az[i * nx:(i + 1) * nx, (i - 1) * nx:i * nx] = np.eye(nx)                       # x history shifts down
    for i in range(1, p - 1):
        Az[nx * p + i * nu:nx * p + (i + 1) * nu, nx * p + (i - 1) * nu:nx * p + i * nu] = np.eye(nu)   # u history shifts down
    Bz[:nx] = Bs[0]
    if p > 1:
        Bz[nx * p:nx * p + nu] = np.eye(nu)
    cz[:nx] = W[:, -1]
    Qx, R = Q.cost(nu, r=r)
    Qz = np.eye(n) * 1e-6; Qz[:nx, :nx] = Qx
    Bd = Bz.copy()
    if sine_only:                                # the cosine depths step the crank speed at each update: torque impulses
        Bd[:, :nu // 2] = 0.0
    K = Q.lqr(Az, Bd, Q=Qz, R=R)
    Lg = np.zeros((n, nx)); Lg[:nx] = np.eye(nx)
    Cz = np.zeros((nx, n)); Cz[:, :nx] = np.eye(nx)
    rho = np.abs(np.linalg.eigvals(Az - Bd @ K)).max()
    return {"kind": "lqg", "obs": np.arange(12), "xs": np.arange(n), "J": np.zeros((nx, nu)), "u_max": Rd.U_MAX, "Az": Az, "Bz": Bz,
            "Cz": Cz, "cz": cz, "L": Lg, "K": K, "info": {"arx_lags": p, "r": r, "rho_closed_loop": float(rho)}}, rho


if __name__ == "__main__":
    d = Path(sys.argv[1]); n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 400; beats = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    ctl = sys.argv[4] if len(sys.argv) > 4 else "control.tg"
    if (d / "sysid.npz").exists():
        z = np.load(d / "sysid.npz"); data = list(zip(z["X"], z["U"]))
    else:
        with Pool(min(n_trials, os.cpu_count() - 4), initializer=Q._init, initargs=(d / "shoulder.tg", d / ctl, True)) as pool:
            data = [r for r in pool.map(trial, [(s, beats) for s in range(n_trials)], chunksize=1) if r is not None]
        np.savez(d / "sysid.npz", X=np.array([x for x, _ in data]), U=np.array([u for _, u in data]))
    nu = data[0][1].shape[1]; cut = int(0.8 * len(data)); train, test = data[:cut], data[cut:]
    print(f"{len(data)} flights of {beats} wingbeats; |x| at the end: median {np.median([np.linalg.norm(x[-1][3:]) for x, _ in data]):.3f}")
    for p in (1, 2, 3):
        W = fit(train, p); Phi, Y = regress(test, p)
        step = Y - Phi[:, :12]; err = Y - Phi @ W.T
        rel = lambda idx: np.sqrt((err[:, idx] ** 2).mean() / (step[:, idx] ** 2).mean())
        print(f"ARX({p}): held-out one-step error / step: all {rel(np.arange(3, 12)):.3f}, longitudinal {rel(LON[2:]):.3f}, lateral {rel(LAT[1:]):.3f}; "
              f"|eig| of the x block {np.round(np.sort(np.abs(np.linalg.eigvals(W[:, :12])))[::-1][:4], 3)}")
        if p == 2:
            W = fit(data, p)
            for sine in (False, True):
                for r in R_LIST:
                    c, rho = controller(W, p, nu, r, sine)
                    Rd.save_controller(d / f"arx{p}{'s' if sine else ''}_r{r}.npz", c)
                    print(f"   ARX({p}) LQR {'sine depths only' if sine else 'all depths'} r {r}: closed-loop |eig| max {rho:.3f}, |K| max {np.abs(c['K']).max():.3f}")
