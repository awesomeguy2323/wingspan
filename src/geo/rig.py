"""Rig maths shared by the animation and the Blender builder."""
import numpy as np
from .common import norm, rot_x, rot_y, rot_z

NECK = np.array([0.30, 0.0, 0.09])
MOUTH = np.array([0.76, 0.0, 0.02])


def bat_basis(p):
    fwd = norm(np.asarray(p["fwd"], float))
    up = np.asarray(p.get("up", (0, 0, 1)), float)
    left = norm(np.cross(up, fwd))
    upv = np.cross(fwd, left)
    R = np.stack([fwd, left, upv], 1)
    R = R @ rot_y(-p.get("pitch", 0.0)) @ rot_x(p.get("roll", 0.0))
    s = p.get("scale", 1.0)
    pos = np.asarray(p["pos"], float) + R @ np.array([0, 0, p.get("bob", 0.0) * s])
    return R, pos, s


def head_rot(p):
    hy, hp, hr = p.get("head", (0.0, 0.0, 0.0))
    return rot_z(hy) @ rot_y(-hp) @ rot_x(hr)


def bat_point(p, local, on_head=False):
    R, pos, s = bat_basis(p)
    q = np.asarray(local, float)
    if on_head:
        q = NECK + head_rot(p) @ (q - NECK)
    return pos + R @ (q * s)


def mouth_world(p):
    return bat_point(p, MOUTH, True)
