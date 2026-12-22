"""Watch the free-standing bird fly under a flight control .tg: cradle launch, release, real-time flight.

    mjpython src/view_free_hover.py [--tg designs/hummer/free-hover/shoulder.tg]
        [--control designs/hummer/free-hover/control.tg] [--speed 0.25] [--open-loop]
    mjpython src/view_free_hover.py --control designs/hummer/free-hover/command.tg [--sensors] [--stdin]
    mjpython src/view_free_hover.py --tg designs/hummer/free-fast/shoulder.tg --control designs/hummer/free-fast/cruise.tg

The control's open loop (per-crank Fourier drive, phase-locked cranks) flies the bird; its closed loop (the
per-wingbeat MLP, if the file names one) corrects the harmonics once per wingbeat. Nothing else acts on the
bird after release. In the viewer window: P = push the bird (random 0.3 m/s + 1.5 rad/s kick),
O = toggle closed / open loop. The GUI's Viewer tab launches this for flight controls.

A command-following control (``command_loop``, hover.command.LiveCommand) is driven like a game character,
seen side-on (screen right = the bird's forward): HOLD Right / Left = fly forward / back, HOLD Up / Down = climb /
descend (two keys combine, e.g. forward + up), release = hover in place; Home = hover, + / - = faster / slower
(clipped to the policy's measured envelope). Held keys need key-release events, which MuJoCo's viewer does not
report: they come from ``pynput`` (a global keyboard listener; on macOS allow Input Monitoring for the terminal
that runs mjpython). Without it (or without that permission) each tap toggles a direction on / off instead.
``--stdin`` also reads one command per line (``FWD``, ``UP 0.2``, ``HOVER``, ``PUSH``, ``LOOP``): the GUI's
Viewer tab drives the bird through it. ``--sensors`` flies the servo on its observer (``command_observer``:
mocap position with 5 ms latency + the IMU attitude filter and gyro, datasheet noise x ``--noise-scale``)
instead of the true state. Command flight is free air, as the policy was evaluated: contacts off; the floor is only a
visual reference, 5 m below the release and sinking to stay 3 m below the bird.

A cruise control (``cruise_schedule``, hover.cruise.Cruise) flies the same keys up to the ends of its trim ladders
(free-fast: forward 5, reverse 2, climb 2, descent 1.5 m/s): HOLD an arrow = accelerate that way (0.5 m/s^2, reverse
0.25), release = slow down to hover; + / - = top forward speed +-0.5 m/s, Home = hover. One direction at a time: the
last-pressed arrow wins, and a change of axis slows to hover first (the overlay says so). Free air, its table's timestep (0.065
ms) and the cranks limited to 200 mNm, as checked by ``opt/cruise/schedule.py fly``. Without held keys (no pynput),
arrows toggle a direction on / off.

A force-vectored control (``vector_schedule``, hover.vector.Vectored) flies the arrows the same way (1.5 m/s^2; forward /
back up to the ends of its schedule) plus sideways: HOLD [ / ] = left / right (away from / toward the camera). Climb,
descent and sideways flight run at 0.5 m/s, and the axes combine. Free air, true state, the schedule's timestep (``dt_ms``,
default 0.02 ms) and the cranks limited to 150 mNm, as flown by ``opt/mini/vec.py fly``.
"""

from __future__ import annotations

import argparse
import copy
import math
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import mujoco.viewer
import numpy as np

from design_paths import FREE_HOVER_TG
from hover import launch as L
from hover.cruise import CRANK_LIMIT, Cruise, beat_steps
from hover.policy import load_flight_policy
from hover.trim import attitude as rot_att
from hover.vector import Vectored, theta

# GLFW key codes (mujoco.viewer passes key PRESSES only to key_callback)
KEY_ARROWS = {262: "right", 263: "left", 265: "up", 264: "down"}
KEY_SIDE = {ord("["): "[", ord("]"): "]"}     # left / right; the viewer binds them to its camera list, which is empty here
KEY_HOME, KEY_PLUS, KEY_MINUS, KEY_KP_ADD, KEY_KP_SUB = 268, 61, 45, 334, 333


class Keys:
    """Arrow-key driving: held keys (pynput press / release, if it delivers events) or, as a fallback, toggles
    from the viewer's key presses. ``axes()`` -> (forward -1/0/+1, up -1/0/+1), ``side()`` -> left -1/0/+1; a latched
    command (GUI / stdin / toggles) applies while no arrow is held. ``exclusive`` (cruise: one axis at a time): the last-pressed axis wins,
    so Up / Down while moving forward slows to hover and climbs instead of being ignored."""

    def __init__(self, exclusive=False):
        self.held, self.lock = set(), threading.Lock()
        self.hold_mode = False               # True once pynput has delivered an arrow event
        self.latch = [0, 0, 0]               # forward, up, left
        self.exclusive, self.last = exclusive, 0     # last = axis of the latest arrow press (0 fwd/back, 1 up/down)

    def start_listener(self, side=False) -> str:
        try:
            from pynput import keyboard
        except Exception as e:                       # noqa: BLE001 (not installed / no display backend)
            return f"hold-to-move unavailable ({type(e).__name__}: {e}); arrows toggle a direction instead"
        names = {keyboard.Key.right: "right", keyboard.Key.left: "left", keyboard.Key.up: "up", keyboard.Key.down: "down"}
        if side:
            names |= {keyboard.KeyCode.from_char(k): k for k in "[]"}

        def press(k):
            if k in names:
                with self.lock:
                    if not self.hold_mode:
                        self.hold_mode, self.latch = True, [0, 0, 0]
                    self.held.add(names[k])
                    self.last = int(names[k] in ("up", "down"))

        def release(k):
            if k in names:
                with self.lock:
                    self.held.discard(names[k])
        try:
            keyboard.Listener(on_press=press, on_release=release, daemon=True).start()
        except Exception as e:                       # noqa: BLE001
            return f"hold-to-move unavailable ({type(e).__name__}: {e}); arrows toggle a direction instead"
        return "hold the arrows to move (release = hover); if nothing moves, arrows toggle instead"

    def viewer_press(self, name: str) -> None:
        """An arrow press from the viewer: ignored when held keys work, else toggles that direction."""
        with self.lock:
            if self.hold_mode:
                return
            i, sgn = {"right": (0, 1), "left": (0, -1), "up": (1, 1), "down": (1, -1), "[": (2, 1), "]": (2, -1)}[name]
            self.latch[i] = 0 if self.latch[i] == sgn else sgn
            if self.exclusive:
                self.latch[1 - i] = 0

    def set_latch(self, f: int, z: int) -> None:
        with self.lock:
            self.latch = [f, z, 0]

    def axes(self) -> tuple[int, int]:
        with self.lock:
            h = self.held
            f = ("right" in h) - ("left" in h)
            z = ("up" in h) - ("down" in h)
            if not h:
                return tuple(self.latch[:2])
            if self.exclusive and f and z:
                return (0, z) if self.last else (f, 0)
            return f, z

    def side(self) -> int:
        with self.lock:
            return ("[" in self.held) - ("]" in self.held) if self.held else self.latch[2]


def beat_done(drive) -> bool:
    """Has a vectored drive finished its wingbeat? The phase test of ``hover.launch.Drive.beat``, for one step at a time."""
    return drive.phi >= drive.phi0 + 2 * math.pi - 0.5 * drive.bird.omega * math.exp(drive.g) * drive.bird.model.opt.timestep


def read_stdin(q: queue.Queue) -> None:
    for line in sys.stdin:
        if line.strip():
            q.put(line.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tg", type=Path, default=FREE_HOVER_TG)
    ap.add_argument("--control", type=Path, default=None, help="flight control .tg (default: the design's)")
    ap.add_argument("--speed", type=float, default=0.25, help="playback speed (1 = real time)")
    ap.add_argument("--open-loop", action="store_true", help="start with the closed loop off")
    ap.add_argument("--sensors", action="store_true", help="command control: fly on the command_observer (sensor model)")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="--sensors: datasheet noise x this")
    ap.add_argument("--stdin", action="store_true", help="command control: also read commands from stdin (the GUI)")
    args = ap.parse_args()
    control = args.control or args.tg.parent / "control.tg"

    fp = load_flight_policy(control)
    live = sensor = None
    if fp.command is not None:
        from hover.command import LiveCommand
        if args.sensors and fp.observer is None:
            raise SystemExit(f"{control} names no command_observer: fly without --sensors")
        live = LiveCommand(fp.command, fp.observer if args.sensors else None)
        if args.sensors:
            from hover import sensors as Sn
            noise = Sn.SensorNoise(pos_latency_ms=float(fp.command.get("sensor_pos_latency_ms", 5.0))).scaled(args.noise_scale)
            sensor = Sn.Sensors(noise, att_mode="filter", seed=int(time.time()))
    vec = fp.vector is not None                  # flown as a cruise, with a sideways axis and beats that end on phase
    cruise = Vectored(fp.vector) if vec else Cruise(fp.cruise, fp.theta, fp.attitude) if fp.cruise is not None else None
    has_loop = fp.mlp is not None or live is not None or cruise is not None
    if vec:
        u0 = cruise.at(0.0)["u"]                 # the hover trim, launched as opt/mini/vec.py release
        bird = L.load_bird(args.tg, control=control, dt_ms=float(fp.vector.get("dt_ms", 0.02)), theta_g=u0[0])
    else:
        bird = L.load_bird(args.tg, control=control, **({"dt_ms": cruise.dt_ms} if cruise else {}))
    planes = bird.model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    if live is not None or cruise is not None:   # free air, as evaluated (the floor is 0.25 m below the release)
        bird.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        bird.model.geom_sameframe[planes] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE     # else geom_pos is ignored
        bird.model.geom_pos[planes, 2] -= 4.75
    print(f"launching {control.name}: settling the bird in the launch cradle...", flush=True)
    rel = (L.release(bird, theta(u0), rot_att(fp.attitude, (0.0, u0[1])), 1, n_cradle=22, k_phi=fp.phase_lock,
                     cradle_hz=bird.omega * math.exp(u0[0]) / 2 / math.pi / 5.5) if vec
           else L.release(bird, cruise.theta0(), cruise.attitude0, fp.K, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz) if cruise
           else L.release(bird, fp.theta, fp.attitude, fp.K, k_phi=fp.phase_lock, cradle_hz=fp.cradle_hz))
    sim = copy.deepcopy(rel.sim)
    drive = copy.copy(rel.drive); drive.sim = sim; drive.L_des = rel.drive.L_des.copy()
    m, d = sim.model, sim.data
    if cruise is not None:
        m.actuator_forcelimited[sim.crank_ids] = 1
        limit = 0.15 if vec else CRANK_LIMIT     # N m
        m.actuator_forcerange[sim.crank_ids] = [-limit, limit]
    n_beat = round(2 * math.pi / bird.omega / m.opt.timestep)
    if sensor is not None:
        sensor.start(bird, rel, sim, fp.theta)
    state = {"closed": has_loop and not args.open_loop, "push": False}
    cmds: queue.Queue = queue.Queue()
    rng = np.random.default_rng()
    keys = Keys(exclusive=cruise is not None and not vec)
    if live is not None:
        drive_speed = [live.default_speed("FWD"), live.default_speed("UP")]     # m/s: forward/back, up/down
        v_top = max(live.envelope.values()) if live.envelope else 1.0
    if vec:
        v_top = float(cruise.v[-1])
        drive_speed = [v_top, 0.5]                   # m/s: forward/back, up/down and sideways
    elif cruise is not None:
        drive_speed, v_top = [cruise.v_max, 0.0], cruise.v_max
    steer = live is not None or cruise is not None

    def key(code: int) -> None:
        if code == ord("P"):
            state["push"] = True
        elif code == ord("O") and has_loop:
            cmds.put("LOOP")
        elif steer and code in KEY_ARROWS:
            keys.viewer_press(KEY_ARROWS[code])
        elif vec and code in KEY_SIDE:
            keys.viewer_press(KEY_SIDE[code])
        elif steer and code == KEY_HOME:
            keys.set_latch(0, 0)
        elif cruise is not None and code in (KEY_PLUS, KEY_MINUS, KEY_KP_ADD, KEY_KP_SUB):
            drive_speed[0] = float(np.clip(drive_speed[0] + (0.5 if code in (KEY_PLUS, KEY_KP_ADD) else -0.5), 0.5, v_top))
            print(f"cruise speed {drive_speed[0]:.1f} m/s", flush=True)
        elif live is not None and code in (KEY_PLUS, KEY_MINUS, KEY_KP_ADD, KEY_KP_SUB):
            d = 0.05 if code in (KEY_PLUS, KEY_KP_ADD) else -0.05
            drive_speed[:] = [float(np.clip(v + d, 0.05, v_top)) for v in drive_speed]
            print(f"drive speed {drive_speed[0]:.2f} m/s (clipped per axis to the envelope)", flush=True)

    def handle(line: str, s) -> None:
        word, *rest = line.split()
        word = word.upper()
        if word == "PUSH":
            state["push"] = True
        elif word == "LOOP" and has_loop:
            state["closed"] = not state["closed"]
            if live is not None and state["closed"]:      # re-engage from where the bird is now
                live.reset()
                live.refs.p = s[:3].copy()
            if cruise is not None and state["closed"]:
                cruise.p_ref = cruise.p_ref + s[:3]
            print(f"closed loop {'ON' if state['closed'] else 'OFF'}", flush=True)
        elif steer and word in ("HOVER", "FWD", "REV", "UP", "DOWN"):
            f, z = {"HOVER": (0, 0), "FWD": (1, 0), "REV": (-1, 0), "UP": (0, 1), "DOWN": (0, -1)}[word]
            if rest:
                drive_speed[0 if f else 1] = abs(float(rest[0]))
            keys.set_latch(f, z)
            print(f"command {word}" + (f" {float(rest[0]):.2f} m/s" if rest else ""), flush=True)
        else:
            print(f"ignored: {line!r}", flush=True)

    if args.stdin:
        threading.Thread(target=read_stdin, args=(cmds,), daemon=True).start()
    help_keys = "P = push, O = toggle closed/open loop"
    if cruise is not None:
        help_keys += ", Right/Left = forward/back, Up/Down = climb/descend, +/- = top forward speed, Home = hover" + (", [/] = left/right" if vec else "")
        ends = {"forward from": cruise.v[0], "to": v_top, "up/down/sideways": drive_speed[1]} if vec else {k: abs(v) for k, v in cruise.ends().items()}
        print(f"{'vectored' if vec else 'cruise'} control: " + ", ".join(f"{k} {v:g}" for k, v in ends.items()) + " m/s; " + keys.start_listener(side=vec), flush=True)
    if live is not None:
        help_keys += ", Right/Left = forward/back, Up/Down = climb/descend, Home = hover, +/- = speed"
        print(f"command control ({'sensors: ' + 'pos,att,w observer' if sensor else 'true state'}); envelope "
              + ", ".join(f"{k} {v:g}" for k, v in live.envelope.items()) + " m/s; " + keys.start_listener(), flush=True)
    print(f"released; {'closed' if state['closed'] else 'open'} loop. Keys: {help_keys}.", flush=True)
    sync_every = max(1, round(args.speed / 60.0 / m.opt.timestep))
    e_f = np.asarray(fp.command["e_f"]) if live is not None else np.array([1.0, 0, 0]) if vec else cruise.e_f if cruise is not None else None
    s = np.zeros(12)
    beat_s, next_beat, beat, phi, step0 = n_beat * m.opt.timestep, 0, 0, drive.phi, 0
    com_prev = d.subtree_com[0].copy()
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = bird.af
        viewer.cam.distance = 0.7
        if steer:                            # side-on: +x (the bird's forward) is screen right, as the arrows
            viewer.cam.azimuth, viewer.cam.elevation = 90.0, -12.0
        wall0, sim0, step = time.time(), d.time, 0
        while viewer.is_running():
            if beat_done(drive) if vec else step == next_beat:
                if vec and beat:
                    beat_s = (step - step0) * m.opt.timestep
                while not cmds.empty():
                    handle(cmds.get(), s)
                if state["push"]:
                    state["push"] = False
                    L.kick(m, d, np.r_[np.zeros(6), rng.uniform(-0.3, 0.3, 3), rng.uniform(-1.5, 1.5, 3)])
                    print("push!", flush=True)
                if steer:                    # the floor is only a motion cue: never closer than 3 m below the bird
                    m.geom_pos[planes, 2] = np.minimum(m.geom_pos[planes, 2], d.subtree_com[0][2] - 3.0)
                mujoco.mj_forward(m, d)
                v_mean = (d.subtree_com[0] - com_prev) / beat_s   # mean motion over the last wingbeat
                com_prev = d.subtree_com[0].copy()
                if cruise is not None:
                    if beat:
                        cruise.advance(beat_s)
                    f, z = keys.axes()
                    if vec:
                        cruise.target = np.array([np.clip(f * drive_speed[0], cruise.v[0], v_top), keys.side() * drive_speed[1], z * drive_speed[1]])
                    else:
                        cruise.steer(f, z, drive_speed[0])
                    th, s = cruise(bird, d, rel.com_ref, closed=state["closed"])
                    drive.set_theta(th)
                    phi += 2 * math.pi
                    n = beat_steps(drive, phi)
                else:
                    s = L.strobe(bird, d, rel.com_ref, rel.q_ref) - rel.x_orbit
                    n = n_beat
                    obs = s if sensor is None else sensor.read(d, s)
                    if live is not None:
                        f, z = keys.axes()
                        k = math.sqrt(0.5) if f and z else 1.0      # a diagonal keeps the single-axis total speed
                        live.set_velocity(k * f * drive_speed[0], k * z * drive_speed[1])
                        corr = live(obs) if state["closed"] else 0.0
                    else:
                        corr = fp.correction(s) if state["closed"] else 0.0
                    drive.set_theta(fp.theta + corr)
                tilt = math.degrees(np.linalg.norm(s[3:5]))
                if cruise is not None:
                    pitch = math.degrees(cruise.at(cruise.vel[0])["u"][1]) if vec else cruise.at(cruise.vel)["pitch"]
                    text = (f"target fwd {cruise.target[0]:+.1f} up {cruise.target[-1]:+.1f} m/s  commanded fwd {cruise.vel[0]:+.2f} up {cruise.vel[-1]:+.2f} m/s"
                            f"{'' if state['closed'] else '  LOOP OFF'}\n"
                            f"fwd {v_mean @ e_f:+.2f} m/s  up {v_mean[2]:+.2f} m/s  (mean over the last wingbeat)\n"
                            f"flap {1 / (n * m.opt.timestep):.2f} Hz  body pitch {pitch:.0f} deg  "
                            f"att err {math.degrees(np.linalg.norm(s[3:6])):.1f} deg  pos err {np.linalg.norm(s[:3]) * 100:.1f} cm")
                    if vec:
                        text += f"\nleft: target {cruise.target[1]:+.1f}  commanded {cruise.vel[1]:+.2f}  flown {v_mean[1]:+.2f} m/s  ([ / ] = left / right)"
                    elif (cruise.target[1] and cruise.vel[0]) or (cruise.target[0] and cruise.vel[1]):
                        text += "\nslowing to hover before changing direction"
                    text += ("\nhold arrows: right/left fwd/back, up/down climb/descend, +/- top speed" if keys.hold_mode else
                             "\narrows toggle: right/left fwd/back, up/down climb/descend, +/- top speed, Home hover")
                    viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Cruise", text))
                if live is not None:
                    text = (f"{live.command} {live.speed:.2f} m/s{'  (sensors)' if sensor else ''}"
                            f"{'' if state['closed'] else '  LOOP OFF'}\n"
                            f"fwd {v_mean @ e_f:+.2f} m/s  up {v_mean[2]:+.2f} m/s  (mean over the last wingbeat)\n"
                            f"pos err {np.linalg.norm(s[:3] - live.x_ref[:3]) * 100 if live.x_ref is not None else 0:.1f} cm"
                            f"  tilt {tilt:.1f} deg  alt {s[2]:+.2f} m")
                    text += ("\nhold arrows: right/left fwd/back, up/down climb/descend" if keys.hold_mode else
                             "\narrows toggle: right/left fwd/back, up/down climb/descend, Home hover")
                    viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Command", text))
                if beat % 10 == 0:
                    print(f"t {d.time - sim0:6.2f} s  tilt {tilt:5.1f} deg  "
                          f"offset {np.linalg.norm(s[:3]) * 1e3:6.0f} mm  speed {np.linalg.norm(s[6:9]) * 1e3:5.0f} mm/s"
                          + (f"  [{live.command}]" if live is not None else "")
                          + (f"  [command {cruise.vel[0]:+.2f} fwd {cruise.vel[-1]:+.2f} up, fwd {v_mean @ e_f:+.2f} up {v_mean[2]:+.2f}]" if cruise is not None else ""), flush=True)
                beat, next_beat, beat_s, step0 = beat + 1, step + n, n * m.opt.timestep, step
            drive.step()
            if sensor is not None:
                sensor.step(d)
            step += 1
            if step % sync_every == 0:
                viewer.sync()
                lag = (d.time - sim0) / args.speed - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)


if __name__ == "__main__":
    main()
