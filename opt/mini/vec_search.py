"""Search a mini bird's shape for its whole speed range: CMA-ES over the strut, crank, hinge, wing-size and tendon genes.

Every candidate is trimmed at each speed on the launch cradle (vec.measure) in two unknowns: g, the log-factor on the
control's crank speed, and the body pitch. The trim zeroes the net force only. The pitching moment is the battery's job:
`balance` puts the battery where it best cancels the moments of all speeds at once. The cost adds power, torque, clearances
and the moments left over, summed over the speeds. Trims start from the previous generation's best candidate.

    python opt/mini/vec_search.py --base D --out OUT --procs 4 [--start OLD/best/info.json] [--speeds 0 2.5 5]
    python opt/mini/vec_search.py --base D --self-check          # balance, write and the CMA-ES; a few seconds

D holds a control.tg with hover_attitude and a shoulder.tg that spells out every scalar in GENES, wing.mass,
wing.pitch.armature and the payload_* keys (a battery box). Use the corrected physics keys (add-or-edit-design skill).
Out: log.jsonl, one line per candidate: g (generation), f (cost), z (genes), rows (one per speed), pay (the battery position
it flew with: x forward, drop below the mount [mm]), pay2 (the one that balances it). best/: shoulder.tg, control.tg,
wing.stl and info.json (the same fields, genes by name), which --start reads.
"""
import argparse
import dataclasses
import json
import math
import re
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import vec                                              # first: sets HOVER_FAST, OMP_NUM_THREADS and the path to src
import mujoco
import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, str(vec.ROOT / "opt"))
from codesign_flight import Space
from hover.policy import load_flight_policy
from hover.trim import attitude
from morphology.tg_parser import load_morphology
from morphology.wing_geometry import _STL_RECORD, wing_mesh_path

# gene: (kind, lo, hi, first step). "mul": the .tg scalar times exp(gene). "add": plus the gene, in the scalar's own unit.
GENES = {
    "placement.mount_height": ("add", -12, 20, 1.5),
    "placement.lateral_offset": ("add", -8, 4, .6),
    "arrange.gap": ("mul", -.3, .6, .08),
    "arrange.mobile_dx": ("add", -8, 8, .6),
    "arrange.inplane_offset": ("add", -8, 8, .6),
    "strut.radius": ("mul", -.25, .5, .05),
    "motors.disk.crank_throw": ("mul", -.6, .6, .06),
    "motors.crank_throw_t4": ("mul", -.9, .3, .06),
    "motors.disk.disk_dx": ("add", -15, 15, 1.),
    "motors.disk.disk_dy": ("add", -1, 14, .8),
    "motors.disk.pitch": ("add", -40, 40, 4),
    "motors.disk.tilt": ("add", -.6, .6, .06),
    "motors.crank_phase_lag": ("add", -70, 70, 5),
    "motors.attach_radius": ("add", -.35, .08, .03),
    "motors.attach_along_edge": ("add", -.3, .3, .03),
    "motors.attach_radius_t4": ("add", -.6, .08, .04),
    "motors.attach_along_edge_t4": ("add", 0., 1.2, .06),
    "motors.disk_dx_t4": ("add", -12, 12, 1.),
    "motors.disk_dy_t4": ("add", -8, 12, 1.),
    "motors.tendon_rest_length": ("mul", -.35, .35, .03),
    "motors.tendon_stiffness": ("mul", -1.2, 1., .1),
    "motors.tendon_damping": ("mul", -1.5, 1., .1),
    "wing.attach_drop": ("add", -4, 16, 1.),
    "wing.pitch.free_angle": ("add", -11, 90, 6),
    "wing.pitch.stiffness": ("mul", -4.5, 1., .3),
    "wing.pitch.damping": ("mul", -1.5, 1.5, .2),
    "wing.pitch.rest": ("add", -60, 60, 5),
    "span": ("mul", -.1, .22, .03),                     # these two stretch the wing mesh, not a scalar
    "chord": ("mul", -.3, .25, .04),
}
STIFFNESS, PRETENSION = ("mul", -1.2, 1.2, .1), ("mul", -.35, .3, .025)     # genes k:<tendon>, p:<tendon>, each for L and R

# Limits and scales of the cost. All are soft: a design pays for what it is beyond them (speed_cost).
MOTOR_RMS = 18.0        # mN m, crank torque of one motor. In a lumped thermal estimate of a 1103-class motor geared 16:1 the winding
                        # is then at about 65 C (100 C at 29 mN m)
PEAK_TORQUE = 60.0      # mN m, a scale and not a wall: about the hover peak of free-mini2-codesign (62)
TENSION = 17.0          # N, largest tendon tension. Chosen by hand, no source recorded
CLEARANCE = 3.0         # mm, wing to the body midplane and to the battery box. realism.py fails below 2
STRUT_CLEARANCE = 1.0   # mm, between rigid parts that move against each other (struts, crank disks and arms): realism.py's limit
CROSSING = 6.0          # mm, a scale: how deep the left tendons pass through others, summed (24 on free-mini3, over a dozen pairs). Chosen by hand
FLAP_RATE = 27.0        # Hz. Chosen by hand, no source recorded
STROKE = 165.0          # deg peak to peak. Beyond about 160 the wing is on its way to a rotor (es4.py, realism.py)
DRIFT = 2.0             # deg per wingbeat of net stroke rotation, realism.py's limit: more is a rotor
LIFT_SPREAD = 0.004     # beat-to-beat lift std / weight. realism.py's limit is 0.005
LIFT = 1.2              # weights: the lift the hover trim should reach when it flaps FASTER (log) faster. free-mini3 reaches 1.09, at any rate
FASTER = 0.1
SLIP = 0.5              # m/s: the forward trims are also flown slipping this fast to the left. Roll and yaw moment [mN m per N of weight]:
SLIP_ROLL = 2.5         # free-mini3 rolls 2.3 and yaws +0.4 to +0.5 (into the slip) at 3-5 m/s. The shape that was lost there rolls 4.2-4.7, yaws -1.8 to -2.6
GROWTH = 1.15           # per wingbeat: how fast the bird tips over by itself at the top speed (vec.growth). A 36 g shape at 1.57 lost its pushes at 5 m/s
                        # under a tuned gain. Others there swing back by themselves: 1.10 to 1.16
BODY_PITCH = 75.0       # deg nose down. Chosen by hand, no source recorded
BATTERY_X = (12.0, 72.0)                                # mm forward of the world origin
BATTERY_DROP_MAX = 95.0                                 # mm below the mount; the least is --drop-min
BOARD_X, BOARD_DROP = (0.0, 45.0), (-45.0, -18.0)       # mm: the flight board (placement.board_*, optional) lies above the wings
SPEED_COST_MAX = 20.0                                   # cost of one speed, and of a speed that does not trim

FORCE_TOL = 0.015                                       # weights: the trim stops here
WARM_ITERS, COLD_ITERS = 3, 6                           # flights per trim, with and without a start
MAX_STEP = np.array([.12, .35])                         # largest trim step in (g, body pitch [rad])
JACOBIAN = [[0., 1.], [2., 0.]]                         # first guess of d(Fx, Fz) / d(g, body pitch) [weights]
HOVER_BEATS, FORWARD_BEATS = (13, 3), (22, 6)            # wingbeats on the cradle, the last ones averaged: 13 leave up to 0.2 weights at 2.5 m/s


def over(x, limit, scale):
    return max(0.0, x - limit) / scale


def force_trim(d, v, u, J, iters):
    """Broyden iterations to zero net force in u = (g, body pitch [rad]). Returns the best measurement with its trim "u" and
    Jacobian "J", or None if the first flight blows up."""
    u, J = np.array(u, float), np.array(J, float)
    best = last = None                                  # (worst force, u, J, measurement); (force, step) of the last flight
    for _ in range(iters):
        e = vec.measure(d, v, (u[0], u[1], 0.0), *(FORWARD_BEATS if v else HOVER_BEATS))
        if e is None:                                   # blew up: go halfway back to the best trim
            if best is None:
                return None
            u, last = 0.5 * (u + best[1]), None
            continue
        force = np.array([e["F"][0], e["F"][2]])
        if last is not None:
            force_before, step = last
            J = J + np.outer(force - force_before - J @ step, step) / (step @ step)
        worst = np.abs(force).max()
        if best is None or worst < best[0]:
            best = worst, u, J, e
        if best[0] < FORCE_TOL:
            break
        step = np.clip(-np.linalg.lstsq(J, force, rcond=.05)[0], -MAX_STEP, MAX_STEP)
        u, last = u + step, (force, step)
    _, u, J, e = best
    return dict(e, u=[float(u[0]), float(u[1]), 0.0], J=J.tolist())           # the 0: vec.py's third trim unknown


def balance(pitch, moment, places, weights, low, high):
    """The places of the payload's boxes that best cancel the pitching moments, and the moments [mN m] they leave.

    pitch [rad, nose down] and moment [mN m] are per speed, measured with the boxes (weights [N]) at places = (x forward, drop
    below the mount, x, drop, ...) [mm]. Moving a box by dx forward and dz up along the body adds weight (dx cos + dz sin) at
    each speed. low and high bound the places.
    """
    A = np.concatenate([w * np.c_[np.cos(pitch), -np.sin(pitch)] for w in weights], 1)
    places, n = np.array(places, float), len(places)    # the 1e-3 rows pick the smallest of equally good moves
    move = lsq_linear(np.r_[A, 1e-3 * np.eye(n)], np.r_[-moment, np.zeros(n)], bounds=(low - places - 1e-9, high - places + 1e-9)).x
    return tuple(float(x) for x in places + move), moment + A @ move


def speed_cost(e):
    """Cost of one trimmed speed and its terms. e = the measurement."""
    force = max(abs(e["F"][0]), abs(e["F"][2]))
    lift_power = math.exp(-1.5 * min(0.0, e["F"][2]))   # power ~ lift^1.5: charge for the lift still missing
    terms = dict(
        P=lift_power * e["P"] / 6,                                            # crank motoring power, all motors [W]
        mot=.4 * lift_power * e["P_motor"] / 1.5,                             # the hardest-working motor [W]
        pk=.4 * e["peak"] / PEAK_TORQUE,
        rms=over(max(e["rms"]), MOTOR_RMS, 6),
        res=10 * over(force, FORCE_TOL, 1),                                   # net force the trim left
        mid=over(CLEARANCE, e["clear_mid"], 3),
        box=over(CLEARANCE, e["clear_box"], 3),
        strut=over(STRUT_CLEARANCE, e["clear_strut"], .75),
        own=over(STRUT_CLEARANCE, e["clear_own"], 1.5),
        x=e["cross"] / CROSSING,
        lift=over(LIFT, e.get("lift", LIFT), .05),
        roll=over(abs(e.get("slip", (0, 0))[0]), SLIP_ROLL, 1.5),
        yaw=over(0.0, e.get("slip", (0, 0))[1], 1.0),                       # turned away from the slip: no weathervane
        grow=over(e.get("growth", 0.0), GROWTH, .1),
        cvd=60 * over(e["cvd"], LIFT_SPREAD, 1),
        net=over(e["net"], DRIFT, 5),
        str=over(e["stroke"], STROKE, 10),
        T=over(e["tension"], TENSION, 5),
        f=over(e["f"], FLAP_RATE, 3),
        pit=over(math.degrees(e["u"][1]), BODY_PITCH, 10))
    return min(SPEED_COST_MAX, sum(terms.values())), {k: round(float(c), 2) for k, c in terms.items() if c > .005}


def moment_cost(moment):
    """Cost of a pitching moment [mN m] the battery cannot cancel: the control has to, and it runs out of authority."""
    return abs(moment) + min(6.0, 1.5 * over(abs(moment), 1, 1))       # vec.py's trims stall with 2-3 mN m left at 5 m/s


class Problem:
    """The base design with its genes, and the speeds a candidate is judged at."""

    def __init__(self, base, speeds, speed_weights, drop_min):
        self.base, self.speeds, self.speed_weights, self.drop_min = Path(base), speeds, speed_weights, drop_min
        self.space = Space(self.base / "shoulder.tg", [])
        self.genes = dict(GENES)
        for tendon in self.space.pairs:
            self.genes["k:" + tendon], self.genes["p:" + tendon] = STIFFNESS, PRETENSION
        self.scalars = {n: p.number for n, p in self.space.by.items() if p.tunable}
        needed = [s for n in self.genes for s in self.scalars_of(n)] + ["wing.mass", "wing.pitch.armature", "placement.payload_x",
                                                                        "placement.payload_drop", "placement.payload_mass"]
        if missing := [s for s in needed if s not in self.scalars]:
            raise ValueError(f"{self.base / 'shoulder.tg'} has to spell out {', '.join(missing)}")
        morph = load_morphology(self.base / "shoulder.tg")
        self.mesh, self.mesh_name = wing_mesh_path(morph.wing.mesh_file, morph.world.meshdir).read_bytes(), morph.wing.mesh_file
        # The payload's boxes: the .tg keys of their places (x, drop), their weights [N] and the bounds of the places [mm]
        boxes = [("payload", BATTERY_X, (drop_min, BATTERY_DROP_MAX))] + [("board", BOARD_X, BOARD_DROP)] * (morph.placement.board_mass > 0)
        self.place_keys = [f"placement.{b}_{k}" for b, *_ in boxes for k in ("x", "drop")]
        self.weights = [getattr(morph.placement, b + "_mass") * 9.81 for b, *_ in boxes]
        self.low, self.high = np.array([r for _, x, drop in boxes for r in (x, drop)]).T
        self.attitude = load_flight_policy(self.base / "control.tg").attitude

    @staticmethod
    def scalars_of(gene):
        """The .tg scalars a gene moves."""
        if gene in ("span", "chord"):
            return []
        if gene[:2] in ("k:", "p:"):
            return [f"tendons.overrides.{side}_{gene[2:]}.{'stiffness' if gene[0] == 'k' else 'pretension'}" for side in "LR"]
        return [gene]

    def write(self, z, d, battery):
        """Write the design with genes z and the battery at (x, drop) [mm] into d. Returns the .tg scalars it changed."""
        d = Path(d).resolve()
        d.mkdir(parents=True, exist_ok=True)
        gene, base, tg = dict(zip(self.genes, z)), self.scalars, {}
        for name, x in gene.items():
            for s in self.scalars_of(name):
                tg[s] = base[s] * math.exp(x) if self.genes[name][0] == "mul" else base[s] + x
        span, chord = math.exp(gene["span"]), math.exp(gene["chord"])
        tg["wing.mass"] = base["wing.mass"] * span * chord                    # the same sheet, more area
        tg["wing.pitch.armature"] = base["wing.pitch.armature"] * span * chord ** 4        # added inertia of the air in pitch
        tg.update(zip(self.place_keys, battery, strict=True))
        text = self.space.ts.substitute(self.space.src, self.space.params, tg)
        text, n = re.subn(r"(?m)^(\s*meshdir\s*=\s*).*$", lambda m: m[1] + str(d), text)
        assert n == 1, "shoulder.tg needs one meshdir line"
        (d / "shoulder.tg").write_text(text)
        (d / self.mesh_name).write_bytes(self.stretched_mesh(span, chord))
        shutil.copy(self.base / "control.tg", d / "control.tg")
        return tg

    def stretched_mesh(self, span, chord):
        """The base wing's binary STL, its longest axis (span) and second longest (chord) scaled."""
        head, n = self.mesh[:84], int.from_bytes(self.mesh[80:84], "little")
        triangles = np.frombuffer(self.mesh, _STL_RECORD, n, 84).copy()
        axes = np.argsort(-np.ptp(triangles["vertices"].reshape(-1, 3), 0))
        factor = np.ones(3)
        factor[axes[0]], factor[axes[1]] = span, chord
        triangles["vertices"] = triangles["vertices"] * factor
        return head + triangles.tobytes()

    def body_pitch(self, tilt):
        """Angle [rad] of the body's x axis below the horizon, for a trim that tilts the hover attitude by tilt [rad]."""
        x = np.zeros(3)
        mujoco.mju_rotVecQuat(x, np.array([1., 0, 0]), attitude(self.attitude, (0., float(tilt))))
        return math.atan2(-x[2], x[0])

    def evaluate(self, z, d, start, battery):
        """Trim a candidate up the speeds. start = per speed a dict(u, J) to start from, or None.
        Returns (cost, one row per speed reached, the battery position that balances them)."""
        try:
            tg = self.write(z, d, battery)
        except Exception as err:                                              # genes no .tg can hold
            return 99.0, [dict(err=repr(err)[:90])], battery
        cost, rows, shift = 0.0, [], 0.0                                      # shift: what the trim below moved from its start
        for k, (v, weight) in enumerate(zip(self.speeds, self.speed_weights)):
            if start[k]:
                u, J, iters = np.array(start[k]["u"][:2]) + shift, start[k]["J"], WARM_ITERS
            else:                                                             # faster: 0.15 rad more nose down per m/s
                u = np.array(rows[-1]["u"][:2]) + [0., .15 * (v - self.speeds[k - 1])] if rows else np.zeros(2)
                J, iters = JACOBIAN, COLD_ITERS
            try:
                e, err = force_trim(d, v, u, J, iters), "blew up"
            except Exception as x:                                            # a shape that does not compile
                e, err = None, repr(x)[:90]
            if e is None:
                rows.append(dict(v=v, err=err))
                return cost + SPEED_COST_MAX * sum(self.speed_weights[k:]) + 5, rows, battery
            if not v:
                s = vec.measure(d, v, (e["u"][0] + FASTER, e["u"][1], 0.0), *HOVER_BEATS)
                e["lift"] = 0.8 if s is None else 1 + s["F"][2]
            elif max(abs(e["F"][0]), abs(e["F"][2])) < .1:
                s = vec.measure(d, np.array([v, SLIP, 0.]), e["u"], *FORWARD_BEATS)
                e["slip"] = (9., -9.) if s is None else (s["M"][0] / s["W"], s["M"][2] / s["W"])
                if v == self.speeds[-1]:
                    e["growth"] = vec.growth(d, v, e["u"])
            c, terms = speed_cost(e)
            cost += weight * c
            shift = .7 * (np.array(e["u"][:2]) - start[k]["u"][:2]) if start[k] else 0.0
            rows.append(dict(v=v, ok=max(abs(e["F"][0]), abs(e["F"][2])) < 2 * FORCE_TOL, c=terms, cost=c, **e))
            if c >= SPEED_COST_MAX:
                return cost + SPEED_COST_MAX * sum(self.speed_weights[k + 1:]) + 5, rows, battery
        pitch, moment = np.array([self.body_pitch(r["u"][1]) for r in rows]), np.array([r["M"][1] for r in rows])
        balanced, left = balance(pitch, moment, battery, self.weights, self.low, self.high)
        for row, m, weight in zip(rows, left, self.speed_weights):
            row["Mleft"], c = float(m), moment_cost(m)
            row["cost"] += c
            cost += weight * c
        return cost, rows, balanced


class CMAES:
    """Minimise over a box with the separable (mu/mu_w, lambda)-CMA-ES (Ros & Hansen 2008): only the variances adapt, (n + 2) / 3
    times faster than the full matrix, which would need ~200 generations for 49 genes.

    ask() gives a population, tell() takes its costs. Genes must be scaled to a first step of about 1. Points outside the box
    are clipped to it and pay `penalty`, which the caller adds to their cost.
    """

    def __init__(self, mean, lo, hi, sigma, pop, rng):
        n, mu = len(mean), pop // 2
        self.mean, self.lo, self.hi, self.sigma, self.sigma_max, self.rng = mean, lo, hi, sigma, 2 * sigma, rng
        self.n, self.pop, self.gen = n, pop, 0
        self.C, self.path_c, self.path_s = np.ones(n), np.zeros(n), np.zeros(n)
        w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mu_eff = m = 1 / (self.w @ self.w)
        self.c_s = (m + 2) / (n + m + 5)
        self.damp = 1 + 2 * max(0, math.sqrt((m - 1) / (n + 1)) - 1) + self.c_s
        self.c_c = (4 + m / n) / (n + 4 + 2 * m / n)
        self.c_1 = (n + 2) / 3 * 2 / ((n + 1.3) ** 2 + m)
        self.c_mu = min(1 - self.c_1, (n + 2) / 3 * 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.chi = math.sqrt(n) * (1 - 1 / 4 / n + 1 / 21 / n / n)            # expected length of a standard normal vector

    def ask(self):
        self.D = np.sqrt(self.C)
        self.steps = self.rng.normal(size=(self.pop, self.n)) * self.D
        if self.gen == 0:
            self.steps[0] = 0.0                                               # the start itself
        x = self.mean + self.sigma * self.steps
        inside = np.clip(x, self.lo, self.hi)
        self.penalty = .02 * ((x - inside) ** 2).sum(1)
        return inside

    def tell(self, cost):
        best = self.steps[np.argsort(cost)[:len(self.w)]]
        step, c_s, c_c, m = self.w @ best, self.c_s, self.c_c, self.mu_eff
        self.mean = np.clip(self.mean + self.sigma * step, self.lo, self.hi)
        self.path_s = (1 - c_s) * self.path_s + math.sqrt(c_s * (2 - c_s) * m) * step / self.D
        length = np.linalg.norm(self.path_s)
        settled = length / math.sqrt(1 - (1 - c_s) ** (2 * self.gen + 2)) < (1.4 + 2 / (self.n + 1)) * self.chi
        self.path_c = (1 - c_c) * self.path_c + settled * math.sqrt(c_c * (2 - c_c) * m) * step
        self.C = ((1 - self.c_1 - self.c_mu) * self.C + self.c_1 * self.path_c ** 2 + self.c_mu * self.w @ best ** 2)
        self.sigma = min(self.sigma_max, self.sigma * math.exp(c_s / self.damp * (length / self.chi - 1)))
        self.gen += 1


def show(r):
    """One speed of the progress line. ! = the net force is over 3% of the weight."""
    if "f" not in r:
        return f"[{r.get('v')}: failed]"
    force = max(abs(r["F"][0]), abs(r["F"][2]))
    return (f"[{r['v']:.1f}{'' if r['ok'] else '!'} {r['f']:.0f}Hz pit{math.degrees(r['u'][1]):+.0f} {r['P']:.1f}W/{r['P_motor']:.1f} "
            f"{r['peak']:.0f}mNm str{r['stroke']:.0f} clr{r['clear_mid']:.0f}/{r['clear_box']:.0f}/{r['clear_strut']:.1f}/{r['clear_own']:.1f} x{r['cross']:.0f} "
            + (f"slip{r['slip'][0]:+.1f}/{r['slip'][1]:+.1f} " if "slip" in r else f"lift{r['lift']:.2f} " if "lift" in r else "") +
            (f"grow{r['growth']:.2f} " if "growth" in r else "") +
            f"F{force:.2f} M{r.get('Mleft', 9):+.1f} c{r['cost']:.1f}]")


def start_worker(*problem):
    global PROBLEM
    PROBLEM = Problem(*problem)


def evaluate(job):
    return PROBLEM.evaluate(*job)


def search(problem, a):
    names = list(problem.genes)
    lo, hi, unit = (np.array([problem.genes[n][i] for n in names]) for i in (1, 2, 3))        # the CMA-ES works in first steps
    z0, start, battery = {}, [None] * len(a.speeds), tuple(problem.scalars[k] for k in problem.place_keys)
    if a.start:
        info = json.loads(a.start.read_text())
        trims = {r["v"]: dict(u=r["u"], J=r["J"]) for r in info["rows"] if "J" in r}
        z0, start, battery = info["z"], [trims.get(v) for v in a.speeds], (*info["pay2"], *battery[len(info["pay2"]):])
    es = CMAES(np.clip([z0.get(n, 0.) for n in names], lo, hi) / unit, lo / unit, hi / unit, a.sigma, a.pop, np.random.default_rng(a.seed))
    a.out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    with Pool(a.procs, start_worker, (a.base, a.speeds, a.speed_weights, a.drop_min)) as pool, (a.out / "log.jsonl").open("a") as log:
        for gen in range(a.gens):
            t0, Z = time.time(), es.ask() * unit
            res = pool.map(evaluate, [(z, a.out / f"c{i:02d}", start, battery) for i, z in enumerate(Z)], chunksize=1)
            f = np.array([cost for cost, _, _ in res]) + es.penalty
            order = np.argsort(f)
            for z, fi, (_, rows, balanced) in zip(Z, f, res):
                log.write(json.dumps(dict(g=gen, f=fi, z=z.round(6).tolist(), rows=rows, pay=battery, pay2=balanced)) + "\n")
            log.flush()
            top = order[0]
            rows = res[top][1]
            if f[top] < best:
                best = f[top]
                problem.write(Z[top], a.out / "best", battery)
                info = dict(f=best, z=dict(zip(names, Z[top].tolist())), rows=rows, pay=battery, pay2=res[top][2])
                (a.out / "best/info.json").write_text(json.dumps(info, indent=1))
            for k, r in enumerate(rows):
                if "J" in r and r["cost"] < 24:
                    start[k] = dict(u=r["u"], J=r["J"])
            wanted = [res[i][2] for i in order[:a.pop // 2] if "Mleft" in res[i][1][-1]]
            if wanted:                                                        # move the battery toward what the better half wants
                battery = tuple(float(x) for x in .6 * np.array(battery) + .4 * np.median(wanted, 0))
            es.tell(f)
            print(f"g{gen} {time.time() - t0:.0f}s best {best:.2f} now {f[top]:.2f} med {np.median(f):.2f} s {es.sigma:.2f} "
                  f"pay {','.join(f'{b:.0f}' for b in battery)} | " + " ".join(show(r) for r in rows), flush=True)


def same(a, b):
    """Equal up to the 10 digits a .tg scalar is written with."""
    if dataclasses.is_dataclass(a):
        a, b = vars(a), vars(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(map(same, a, b))
    return math.isclose(a, b, rel_tol=1e-9) if isinstance(a, float) else a == b


def self_check(problem):
    # A battery hung 6 mm behind and 5 mm above its balanced place: its torque about y from the rotated lever arm
    tilt, home, off = np.array([.2, .6, .9]), np.array([45., 60.]), np.array([-6., 0., 5.])
    lever = np.zeros((3, 3))
    for r, t in zip(lever, tilt):
        mujoco.mju_rotVecQuat(r, off, attitude(problem.attitude, (0., t)))
    moment = np.cross(lever, [0., 0., -problem.weights[0]])[:, 1]
    found, left = balance(np.array([problem.body_pitch(t) for t in tilt]), moment, home + [off[0], -off[2]], problem.weights[:1], [12., 30.], [72., 95.])
    print(f"balance: battery back at {np.round(found, 3)} mm (true {home}), moments {moment.round(2)} -> {left.round(4)} mN m")
    assert np.allclose(found, home, atol=.01) and np.abs(left).max() < 1e-3

    with tempfile.TemporaryDirectory() as d:
        problem.write(np.zeros(len(problem.genes)), d, [problem.scalars[k] for k in problem.place_keys])
        old, new = load_morphology(problem.base / "shoulder.tg"), load_morphology(Path(d) / "shoulder.tg")
        assert new.world.meshdir == str(Path(d).resolve()) and (Path(d) / new.wing.mesh_file).read_bytes() == problem.mesh
    assert same(old, dataclasses.replace(new, world=dataclasses.replace(new.world, meshdir=old.world.meshdir)))
    print(f"write: {len(problem.genes)} zero genes give back the base design and its wing mesh")

    target = np.linspace(-2, 2, 6)
    es = CMAES(np.zeros(6), np.full(6, -3.), np.full(6, 3.), .6, 12, np.random.default_rng(0))
    for _ in range(150):
        x = es.ask()
        es.tell((np.logspace(0, 3, 6) * (x - target) ** 2).sum(1) + es.penalty)
    print(f"CMA-ES: {np.abs(es.mean - target).max():.1e} from the minimum of a 1000:1 ellipsoid")
    assert np.allclose(es.mean, target, atol=1e-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="design dir the genes start from")
    ap.add_argument("--out", type=Path, help="output dir")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0., 2.5, 5.], help="forward speeds [m/s], rising")
    ap.add_argument("--speed-weights", type=float, nargs="+", default=[1.5, 1., 1.], help="weight of each speed in the cost")
    ap.add_argument("--start", type=Path, help="best/info.json of an earlier search: its genes, trims and battery position")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--pop", type=int, default=24, help="candidates per generation")
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--sigma", type=float, default=.6, help="first step size, x each gene's first step")
    ap.add_argument("--drop-min", type=float, default=30., help="least battery drop below the mount [mm]")
    ap.add_argument("--self-check", action="store_true", help="check balance, write and the CMA-ES on --base, then stop")
    a = ap.parse_args()
    if len(a.speeds) != len(a.speed_weights):
        ap.error("--speeds and --speed-weights need the same length")
    problem = Problem(a.base, a.speeds, a.speed_weights, a.drop_min)
    if a.self_check:
        return self_check(problem)
    if not a.out:
        ap.error("--out is required")
    search(problem, a)


if __name__ == "__main__":
    main()
