"""Videos of the feathered target-size bird under its own flight controller (designs/hummer/free-mini4): real flights, recorded and then filmed.

    PYTHONPATH=src .venv/bin/python src/demos/render_free_bird.py [hover] [cruise] [pushes] [tensegrity] [--still] [--self-check]

Writes out/free_bird/<name>.mp4 (and the recorded flights, <flight>.npz, reused on the next run; delete them after a change to the design).
  hover       real time, then 1/25 speed
  cruise      hover -> 5 m/s -> hover beside the bird, then 5 m/s at 1/25 speed
  pushes      hover with pushes of 0.6 m/s and 3 rad/s, at half speed
  tensegrity  the skin fades and the camera goes round the left shoulder at 1/60 speed; the structural tendons go from white to red with their tension, slack ones are dark
Real-time shots average the poses over each frame (the wings beat 28 times a second). --still writes one frame per shot. Needs the rufous meshes
(flying.BIRD_ASSETS_DIR). No force acts on the bird but gravity, the air and, in ``pushes``, the pushes."""
import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("src", "src/demos", "opt/mini", "paper/rss2026")]

import vec                                              # first: it sets the step loop up
import mujoco
import numpy as np

import common
import make_figures as F

OUT, FPS, W, H, EVERY = ROOT / "out/free_bird", 60, 1280, 720, 20
FLIGHTS = {"hover": dict(route=[((0, 0, 0), 40)]), "cruise": dict(route=[((5, 0, 0), 60), ((0, 0, 0), 20)]), "pushes": dict(route=[((0, 0, 0), 125)], pushes=vec.pushes(3))}


def record(name, **kw):
    """(times, qpos every EVERY steps, start time of each wingbeat) of a flight under the design's controller."""
    path = OUT / f"{name}.npz"
    if path.exists():
        z = np.load(path); return z["t"], z["q"], z["beats"]
    kw = kw or FLIGHTS[name]; S = dict(np.load(F.DESIGN / "vec_sched.npz")); legs, held, hits = list(kw["route"]), 0, kw.get("pushes") or {}
    law = vec.Vectored(S); bird, rel = vec.release(F.DESIGN, 0.0, S["u"][0]); sim, drive = copy.deepcopy(rel.sim), copy.copy(rel.drive)
    drive.sim, drive.L_des = sim, rel.drive.L_des.copy(); m, d, L, step, rows, beats = sim.model, sim.data, vec.L, vec.L.Drive.step, [], []

    def spy(self):
        lift = step(self); spy.n += 1
        if spy.n % EVERY == 0:
            rows.append(np.r_[d.time, d.qpos])
        return lift
    spy.n = 0
    try:                                                # vec.fly's loop with the Python step loop, where every step can be seen
        L.Drive.step, L.FAST = spy, False
        while legs:
            if len(beats) in hits:
                L.kick(m, d, hits[len(beats)])
            mujoco.mj_forward(m, d); th, x = law(bird, d, rel.com_ref); beats.append(d.time); assert np.degrees(np.linalg.norm(x[3:6])) < 70 and np.linalg.norm(x[:3]) < 3, f"{name}: the bird was lost"
            drive.set_theta(th); drive.beat(); law.target = np.array(legs[0][0], float); there = np.array_equal(law.vel, law.target); law.advance(d.time - beats[-1])
            held = held + 1 if there else 0
            if held > legs[0][1]:
                legs.pop(0); held = 0
    finally:
        L.Drive.step, L.FAST = step, True
    r, beats = np.array(rows), np.array(beats); print(f"{name}: {len(beats)} wingbeats, {r[-1, 0] - r[0, 0]:.1f} s", flush=True)
    if name in FLIGHTS:
        np.savez(path, t=r[:, 0], q=r[:, 1:], beats=beats)
    return r[:, 0], r[:, 1:], beats


class Film:
    """An mp4 of the bird: ``shoot`` adds one frame, the mean over the poses it is given."""
    def __init__(self, name, still):
        self.m, self.d, *_ = F.feathered(outdoors=True); m = self.m
        m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.global_.fovy = W, H, 40; m.stat.extent, m.vis.map.zfar, m.vis.map.znear = 1, 400, .004
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = .45, .45
        self.r, self.opt, self.cam, self.stamp = mujoco.Renderer(m, H, W), common.scene_option(), mujoco.MjvCamera(), common.captioner(H, False)
        self.skin = [m.material(n).id for n in ("bird_body_mat", "bird_mat", "bird_wing_mat")]
        m.mat_rgba[self.skin, 3] = 1
        self.name, self.still, self.n, self.pipe = name, still, 0, None if still else common.ffmpeg_pipe(OUT / f"{name}.mp4", W, H, FPS)

    def com(self, q):
        self.d.qpos[:] = q; mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d); return self.d.subtree_com[0].copy()

    def shoot(self, poses, look, dist, az, el, text, draw=None, over=None):
        self.cam.distance, self.cam.azimuth, self.cam.elevation = dist, az, el; total = 0.0
        for q, self.cam.lookat[:] in zip(poses, np.broadcast_to(look, (len(poses), 3))):        # one place to look at, or one per pose
            self.d.qpos[:] = q; mujoco.mj_forward(self.m, self.d); self.r.update_scene(self.d, self.cam, self.opt)
            self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            if draw:
                draw(self.r.scene)
            total = total + self.r.render().astype(np.float32)
        px = self.stamp((total / len(poses)).astype(np.uint8), text); px = over(px) if over else px
        if self.still:
            common.save_still(OUT / f"{self.name}_{self.n}.png", px)
        else:
            self.pipe.stdin.write(px.tobytes())
        self.n += 1

    def times(self, a, b, speed):
        """The times of the frames that show a..b [s of flight] at ``speed``; with --still only the middle one."""
        t = np.arange(a, b, speed / FPS); return t[[len(t) // 2]] if self.still else t

    def done(self):
        if self.pipe:
            self.pipe.stdin.close(); assert self.pipe.wait() == 0; print(f"{OUT / self.name}.mp4: {self.n / FPS:.1f} s", flush=True)
        self.r.close()


def shutter(t, q, at, speed, n=10):
    """(poses, their times) seen while a frame at time ``at`` is exposed: n of them over the frame in real time, one in slow motion."""
    i = np.searchsorted(t, at + (np.arange(n) / n * speed / FPS if speed > .3 else np.zeros(1))).clip(0, len(t) - 1); return q[i], t[i]


def smooth_path(film, t, q, width=.06):
    """The bird's center of mass over time without its bobbing, as a function."""
    from scipy.ndimage import gaussian_filter1d
    k = 25; c = np.array([film.com(x) for x in q[::k]]); return lambda at: np.array([np.interp(at, t[::k], x) for x in gaussian_filter1d(c, width / np.diff(t[::k]).mean(), axis=0, mode="nearest").T])


def hover(film):
    t, q, _ = record("hover"); c = smooth_path(film, t, q)
    for speed, a, b, text in ((1.0, t[0], t[0] + 1.3, "Hovering, real time (28 wingbeats per second)"), (.04, t[0] + .3, t[0] + .3 + .29, "Hovering, 1/25 speed")):
        for at in film.times(a, b, speed):
            x, when = shutter(t, q, at, speed); film.shoot(x, [c(s) for s in when], .42, 150 - 35 * (at - a) / (b - a), -10, text)


def cruise(film):
    t, q, _ = record("cruise"); c = smooth_path(film, t, q); v = lambda at: (c(at + .05)[0] - c(at - .05)[0]) / .1
    for at in film.times(t[0] + .05, t[-1] - .06, 1.0):
        s = (at - t[0]) / (t[-1] - t[0]); x, when = shutter(t, q, at, 1.0); film.shoot(x, [c(y) for y in when], .50, 115 - 50 * s, -9, f"Real time, {max(0, v(at)):.1f} m/s")
    mid = t[0] + .47 * (t[-1] - t[0])
    for at in film.times(mid, mid + .24, .04):
        film.shoot(shutter(t, q, at, .04)[0], c(at), .45, 105, -8, f"{v(at):.1f} m/s, 1/25 speed")


def pushes(film):
    t, q, beats = record("pushes"); c0 = film.com(q[0]) + [.05, .05, .01]
    kicks = [(beats[k], x) for k, x in vec.pushes(3).items()]; what = ["Push: 0.6 m/s forward", "Push: 3 rad/s of roll", "Push: 0.6 m/s sideways, 0.3 up, 1.5 rad/s of pitch"]
    for at in film.times(beats[24], t[-1], .5) if not film.still else [beats[31]]:
        hit = [(x, s) for (t0, x), s in zip(kicks, what) if 0 <= at - t0 < .45]

        def arrow(scene):
            for x, _ in hit:
                dv = x[6:9] if np.linalg.norm(x[6:9]) else None
                if dv is not None:
                    c = film.d.subtree_com[0]; e = dv / np.linalg.norm(dv); common._arrow(scene, c - .27 * e, c - .12 * e, np.array([.9, .1, .1, 1], np.float32), .007)
        film.shoot(shutter(t, q, at, .5)[0], c0, .68, 125, -10, hit[0][1] if hit else "Hovering with pushes, 1/2 speed", arrow)


def tensegrity(film):
    from PIL import Image, ImageDraw, ImageFont
    m, d = film.m, film.d; t, q, beats = record("hover"); one = (t >= beats[20]) & (t < beats[21]); q1 = q[one]; T1 = beats[21] - beats[20]
    left = [i for i in range(m.ntendon) if m.tendon(i).name.startswith("L_")]; motor = {m.tendon(i).name: i for i in range(m.ntendon) if "motor" in m.tendon(i).name}

    def tension(x):
        d.qpos[:] = x; mujoco.mj_forward(m, d); return m.tendon_stiffness * np.maximum(0, d.ten_length - m.tendon_lengthspring[:, 1])
    pull = np.array([tension(x) for x in q1]); pect, supra = pull[:, motor["L_motor_t4"]], pull[:, motor["L_motor_t1"]]; top = 1.15 * max(pect.max(), supra.max())
    font = ImageFont.truetype(str(common.MAC_FONT), 19) if common.MAC_FONT.exists() else ImageFont.load_default(); X0, Y0, w, h = W - 400, 60, 370, 120

    def chart(phase):
        def over(px):
            im = Image.fromarray(px); g = ImageDraw.Draw(im, "RGBA"); g.rectangle([X0 - 14, Y0 - 42, X0 + w + 14, Y0 + h + 32], fill=(255, 255, 255, 205))
            g.text((X0, Y0 - 36), "motor tendon tension", font=font, fill=(40, 40, 40)); g.text((X0 + 200, Y0 - 36), "PECT", font=font, fill=(215, 130, 0)); g.text((X0 + 270, Y0 - 36), "SUPRA", font=font, fill=(0, 100, 180))
            for y, col in ((pect, (215, 130, 0)), (supra, (0, 100, 180))):
                g.line([(X0 + w * i / (len(y) - 1), Y0 + h * (1 - v / top)) for i, v in enumerate(y)], fill=col, width=3)
            g.line([(X0 + w * phase, Y0 - 6), (X0 + w * phase, Y0 + h)], fill=(40, 40, 40), width=2); g.text((X0, Y0 + h + 5), f"one wingbeat (36 ms), peak {max(pect.max(), supra.max()):.0f} N", font=font, fill=(40, 40, 40))
            return np.asarray(im)
        return over

    on = lambda *names: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in names]; right = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("R_")]; group = m.geom_group[right].copy()
    com = film.com(q1[0]); joint = np.mean([(film.com(x), d.geom_xpos[on("L_part_1", "L_part_2", "L_t1_disk", "L_t4_disk")].mean(0))[1] for x in q1[::50]], 0)
    for g in on("L_part_1", "R_part_1"):                # the humerus
        m.geom_matid[g] = -1; m.geom_rgba[g] = (.05, .55, .50, 1)
    m.tendon_width[:] *= 1.5; frames, ease = np.arange(24 * FPS), lambda a, b, s: common.smoothstep((s - a) / (b - a))
    for f in frames if not film.still else [60, 420, 760, 1100, 1400]:
        s = f / FPS; phase = (s / 60 / T1) % 1; i = int(phase * len(q1)); near = ease(3, 7, s) - ease(21.5, 24, s); bare = ease(2, 5, s) - ease(21.5, 23.5, s)
        for mat, low in zip(film.skin, (.05, .05, .30)):
            m.mat_rgba[mat, 3] = 1 - (1 - low) * bare
        for k in range(m.ntendon):
            x = min(1, pull[i, k] / 10) ** .7; m.tendon_rgba[k] = (.35, .35, .38, .45) if pull[i, k] <= 0 else (1 - .15 * x, .92 * (1 - x), .88 * (1 - x), 1)
        for n, rgb in (("t4", (.90, .55, 0)), ("t1", (0, .45, .70))):
            for side in "LR":
                m.tendon_rgba[motor[f"{side}_motor_{n}"]] = (*rgb, 1)
        m.geom_group[right] = 4 if near > .5 else group             # group 4 is not drawn: the right shoulder would stand behind the left one
        for k in range(m.ntendon):
            if near > .5 and m.tendon(k).name.startswith("R_"):
                m.tendon_rgba[k, 3] = 0
        look = com + (joint - com) * near; dist = .40 + (.080 - .40) * near; az = 150 + 86 * ease(3, 7, s) + 100 * ease(8, 20, s) + 174 * ease(20.5, 24, s)
        slack = sum(pull[i, k] <= 0 for k in left if "motor" not in m.tendon(k).name)
        text = "Hovering, 1/60 speed" if s < 3.5 or s > 22 else "Left shoulder: only tendons connect the wing's strut (teal) to the body's (grey)" if s < 9 else "The two motor tendons take turns: PECT down, SUPRA up" if s < 15 else f"White to red: tension, up to 10 N. Dark: slack ({slack} of 12 now)"
        film.shoot(q1[[i]], look, dist, az, -14 + 6 * near, text, over=chart(phase) if near > .5 else None)


def self_check():
    """The recorded flight is the controller's: the bird stays in place, and the poses are one wingbeat apart after a wingbeat."""
    t, q, beats = record("check", route=[((0, 0, 0), 6)]); i, j = np.searchsorted(t, beats[[4, 5]]); assert len(q) > 500 and np.abs(q[i, :3] - q[j, :3]).max() < 2e-3, np.abs(q[i, :3] - q[j, :3])
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("shots", nargs="*", default=[]); ap.add_argument("--still", action="store_true"); ap.add_argument("--self-check", action="store_true"); ap.add_argument("--record", action="store_true", help="only fly and store the flights")
    a = ap.parse_args(); SHOTS = {"hover": hover, "cruise": cruise, "pushes": pushes, "tensegrity": tensegrity}; OUT.mkdir(parents=True, exist_ok=True)
    if a.self_check:
        self_check()
    else:
        for name in a.shots or SHOTS:
            if a.record:
                record(name)
            else:
                film = Film(name, a.still); SHOTS[name](film); film.done()
