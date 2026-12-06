"""Per-frame motion-blur plan.

A 180-degree shutter is right for most of the film. Where a wing crosses a large part of the picture in one
frame it would break into stepped copies, so those frames get a shorter shutter (the wing stays a drawn
shape, with a streak) and finer time steps."""
import math
import numpy as np

from anim import timeline as T
from geo import bat as BT, rig
from geo.common import norm

QUIET = 90.0        # px of travel during the shutter that the default 8 steps resolve cleanly
STREAK = dict(flight=100.0)                     # longest streak allowed on the faster frames, in pixels
STREAK_DEFAULT = 130.0
PER_STEP = 8.5      # px per time step on those frames


def _project(c, P):
    pos, tgt = np.array(c["pos"]), np.array(c["target"])
    f = norm(tgt - pos)
    r = norm(np.cross(f, (0, 0, 1.0)))
    u = np.cross(r, f)
    ro = c.get("roll", 0.0)
    r, u = r * math.cos(ro) + u * math.sin(ro), u * math.cos(ro) - r * math.sin(ro)
    v = P - pos
    z = v @ f
    k = c["lens"] / 36.0 * 2048
    return np.stack([1024 + (v @ r) / np.maximum(z, 0.2) * k, 429 - (v @ u) / np.maximum(z, 0.2) * k], 1), z


def _wing_points(s):
    b = s["bat"]
    out = []
    for side in (1, -1):
        J, _ = BT.wing_joints(side, b.get("wing_L" if side > 0 else "wing_R", b.get("wing")))
        out += [rig.bat_point(b, v) for v in J.values()]
    return np.array(out)


def travel(f, shutter):
    """fastest on-screen wing joint of the bat during frame f's shutter, in full-resolution pixels"""
    a, b = T.evaluate(f - shutter / 2, f), T.evaluate(f + shutter / 2, f)
    if not (a.get("bat") and a["bat"].get("visible", True)):
        return 0.0
    pa, _ = _project(a["cam"], _wing_points(a))
    pb, z = _project(b["cam"], _wing_points(b))
    on = (z > 0.3) & (pb[:, 0] > -250) & (pb[:, 0] < 2300) & (pb[:, 1] > -450) & (pb[:, 1] < 1100)
    return float(np.linalg.norm(pb - pa, axis=1)[on].max()) if on.any() else 0.0


# the shots with a close, fast bat; the others were checked frame by frame and hold up at the default
FAST_SHOTS = ("hunter", "dive", "flight")


def plan(f, state, steps=8):
    """-> (shutter, time steps) for integer frame f"""
    base = state.get("shutter", 0.5)
    name = T.shot_of(f)[0]
    if name == "snap":
        return base, 12
    if name not in FAST_SHOTS or not state.get("bat"):
        return base, steps
    d = travel(f, base)
    if d <= QUIET:
        return base, steps
    sh = max(base * min(1.0, STREAK.get(name, STREAK_DEFAULT) / d), 0.10)
    n = int(math.ceil(d * sh / base / PER_STEP))
    return sh, min(max(n, 10), 16)
