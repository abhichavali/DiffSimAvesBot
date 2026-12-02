"""mkseed2.py <out dir>: the seed of free-mini2 = free-mini brought to 0.2 m tip to tip (wing x0.86 in span and x54/48 in
chord, hinges 16 mm closer) with a crank motor sized for the bird: bearing damping, rotor inertia and servo gain x 0.16
(the crank radius scale squared). Search it with es4.py."""
import re, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import mkmini
ROOT = Path(__file__).resolve().parents[2]
SRC, out = ROOT / "designs/hummer/free-mini", Path(sys.argv[1]).resolve()
S_SPAN, S_CHORD, D_SEP = 0.86, 54 / 48, -16.0
out.mkdir(parents=True, exist_ok=True)
mkmini.scale_stl(ROOT / "assets/free-mini/wing.stl", out / "assets/wing.stl", S_SPAN, S_CHORD, 1.0)
t = (SRC / "shoulder.tg").read_text()
t, n = re.subn(r"meshdir\s*=\s*\S+", f"meshdir    = {out / 'assets'}", t); assert n == 1
t = mkmini.num(t, "lateral_offset", lambda v: v + D_SEP / 2)
t = mkmini.num(t, "attach_drop", lambda v: v + (S_CHORD - 1) * 48 / 86 * 64.79)       # the mesh's chord offset grows with the chord
t, n = re.subn(r"kv: [0-9.]+,", "kv: 0.16, damping: 0.00016, armature: 0.000016,", t, count=1); assert n == 1
(out / "shoulder.tg").write_text(t)
shutil.copy(SRC / "control.tg", out / "control.tg")
print(out / "shoulder.tg")
