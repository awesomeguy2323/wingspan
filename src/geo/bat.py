"""The bat: a long-eared hunter. Parametric wing rig (bones + membrane rebuilt every instant),
sculpted head, ears, jaw. Bat-local frame: +X nose, +Y left, +Z up."""
import numpy as np
from .common import Mesh, tube, uv_sphere, grid_mesh, catmull, resample_arclen, norm, rot_x, rot_y, rot_z, rot_axis, fbm3
from .moth import fur_strands, surface_samples

D = np.pi / 180
SHOULDER = np.array([0.05, 0.20, 0.07])
HIP = np.array([-0.52, 0.13, -0.07])

# in-plane angles (from the outward axis toward the nose): extended -> folded
ANG = dict(hum=(8, -48), rad=(27, 66), d2=(13, -50), d3=(-6, -100), d3b=(-17, -128),
           d4=(-43, -113), d4b=(-56, -137), d5=(-80, -118), d5b=(-93, -140), thumb=(62, 80))
LEN = dict(hum=0.58, rad=0.98, d2=1.02, d3=1.05, d3b=1.02, d4=0.92, d4b=0.78, d5=0.80, d5b=0.55, thumb=0.17)


def flap(phi, amp=1.0, bias=0.0):
    """one wingbeat of a bat: phi 0 = top of the upstroke. Downstroke extended and forward,
    upstroke folded and swept back; the hand lags behind the arm."""
    p = phi * 2 * np.pi
    c, s = np.cos(p), np.sin(p)
    up = max(0.0, -s)
    return dict(elev=bias + amp * (0.16 + 0.80 * c),
                hand=amp * 0.46 * np.cos(p - 1.0),
                sweep=0.24 * s * amp,
                fold=0.05 + 0.70 * up ** 1.1 * amp,
                twist=-0.30 * s * amp,
                billow=0.12 * s + 0.045,
                droop=0.14 + 0.16 * max(0.0, s),
                ripple=up)


def wing_params(p):
    d = dict(elev=0.2, hand=0.0, sweep=0.0, fold=0.1, twist=0.0, billow=0.08, droop=0.18, ripple=0.0, spread=0.0)
    d.update(p or {})
    return d


def wing_joints(side, p):
    p = wing_params(p)
    f = float(np.clip(p["fold"], 0, 1))
    sp = p["spread"]

    def ang(k):
        a, b = ANG[k]
        base = a + (b - a) * f
        if k.startswith("d5"):
            base -= sp * 6
        if k.startswith("d3") or k.startswith("d2"):
            base += sp * 5
        return base * D

    def v2(k, scale=1.0):
        a = ang(k)
        return np.array([np.cos(a), np.sin(a), 0.0]) * LEN[k] * scale

    S = np.zeros(3)
    E = S + v2("hum")
    E[2] -= 0.02
    Wr = E + v2("rad")
    J = {"S": S, "E": E, "W": Wr}
    drp = p["droop"]
    for k, tip in (("d2", None), ("d3", "d3b"), ("d4", "d4b"), ("d5", "d5b")):
        m = Wr + v2(k) + (0, 0, -drp * 0.16)
        J[k] = m
        if tip:
            J[tip] = m + v2(tip) + (0, 0, -drp * 0.52)
    J["thumb"] = Wr + v2("thumb") + (0, 0, 0.055)
    # hand lags the arm: rotate everything beyond the wrist about the forward axis
    th = p["hand"]

    def rot_uw(q, a, o):
        r = q - o
        c, s = np.cos(a), np.sin(a)
        return o + np.array([r[0] * c - r[2] * s, r[1], r[0] * s + r[2] * c])

    for k in ("d2", "d3", "d3b", "d4", "d4b", "d5", "d5b", "thumb"):
        J[k] = rot_uw(J[k], th, Wr)
    # whole-wing: twist about the span, sweep about vertical, elevation about the body axis
    el, sw, tw = p["elev"], p["sweep"], p["twist"]
    out = {}
    for k, q in J.items():
        r = q.copy()
        a = tw * np.clip(r[0] / 2.6, 0, 1)
        c, s = np.cos(a), np.sin(a)
        v, w = r[1], r[2]
        r[1], r[2] = v * c - w * s, v * s + w * c
        c, s = np.cos(sw), np.sin(sw)
        u, v = r[0], r[1]
        r[0], r[1] = u * c - v * s, u * s + v * c
        c, s = np.cos(el), np.sin(el)
        u, w = r[0], r[2]
        r[0], r[2] = u * c - w * s, u * s + w * c
        out[k] = np.array([SHOULDER[0] + r[1], side * (SHOULDER[1] + r[0]), SHOULDER[2] + r[2]])
    # wing-plane normal (up when level)
    c, s = np.cos(el), np.sin(el)
    out["n"] = np.array([0.0, -side * s, c])
    return out, p


def leg_joints(side, spread=0.0, tuck=0.0):
    h = HIP * (1, side, 1)
    knee = h + np.array([-0.24 + 0.2 * tuck, side * (0.16 + 0.10 * spread), -0.05 - 0.14 * tuck])
    ankle = knee + np.array([-0.27 + 0.22 * tuck, side * (0.03 + 0.05 * spread), -0.03 - 0.07 * tuck])
    return h, knee, ankle


def tail_tip(tuck=0.0):
    return np.array([-1.17 + 0.25 * tuck, 0.0, -0.13 - 0.22 * tuck])


def _finger(J, a, b=None, n=30):
    W = J["W"]
    if b is None:
        mid = (W + J[a]) * 0.5 + J["n"] * 0.03
        return catmull([W, mid, J[a]], n)
    m1 = (W + J[a]) * 0.5 + J["n"] * 0.035
    m2 = (J[a] + J[b]) * 0.5 + J["n"] * 0.04
    return catmull([W, m1, J[a], m2, J[b]], n)


def _at(path, r):
    r = np.clip(np.asarray(r, float), 0, 1) * (len(path) - 1)
    i = np.minimum(r.astype(int), len(path) - 2)
    f = (r - i)[..., None]
    return path[i] * (1 - f) + path[i + 1] * f


ATLAS = dict(p34=(0.0, 0.5, 0.5, 1.0), p45=(0.5, 0.5, 1.0, 1.0), pla=(0.0, 0.0, 0.55, 0.5),
             p23=(0.55, 0.25, 0.80, 0.5), pro=(0.80, 0.25, 1.0, 0.5), uro=(0.55, 0.0, 1.0, 0.25))


def _uv(name, t, r):
    x0, y0, x1, y1 = ATLAS[name]
    m = 0.006
    return np.stack([x0 + m + (x1 - x0 - 2 * m) * t, y0 + m + (y1 - y0 - 2 * m) * r], -1)


NR, NT = 26, 20


def membrane(side, J, p, legs, phase=0.0):
    """-> list of (verts grid, uv grid) panels for one wing"""
    n = J["n"]
    bil = p["billow"]
    rip = p["ripple"]
    R, T = np.meshgrid(np.linspace(0, 1, NR), np.linspace(0, 1, NT), indexing="ij")
    F2 = _finger(J, "d2", None)
    F3 = _finger(J, "d3", "d3b")
    F4 = _finger(J, "d4", "d4b")
    F5 = _finger(J, "d5", "d5b")
    arm = resample_arclen(catmull([J["S"], (J["S"] + J["E"]) * 0.5, J["E"], (J["E"] + J["W"]) * 0.5, J["W"]], 30), 30)
    panels = []

    def billow(P, weight, amp):
        flutter = rip * 0.035 * np.sin(R * 13 + T * 9 - phase * 31) * R ** 2
        return P + n * (weight * amp + flutter * weight)[..., None]

    for name, A, B, sc, ka, kb in (("p34", F3, F4, 0.24, 1.0, 1.0), ("p45", F4, F5, 0.22, 1.0, 1.0),
                                   ("p23", F2, F3, 0.10, 1.0, 0.60)):
        r = R * (1 - sc * np.sin(np.pi * T) ** 0.85 * R ** 3)
        P = _at(A, r * ka) * (1 - T[..., None]) + _at(B, r * kb) * T[..., None]
        P = billow(P, np.sin(np.pi * T) * np.sin(np.pi * np.clip(r * 0.82, 0, 1)), bil * 1.15)
        panels.append((name, P, _uv(name, T, R)))
    # plagiopatagium (Coons patch: arm / flank / fifth finger / scalloped trailing edge)
    ankle = legs[2]
    S, W = J["S"], J["W"]
    body_s = np.array([0.0, side * 0.19, -0.02])
    flank = catmull([body_s, np.array([-0.28, side * 0.20, -0.05]), np.array([-0.52, side * 0.15, -0.07]), ankle], 24)
    T5 = F5[-1]
    mid = (ankle + T5) * 0.5
    pull = (S + W) * 0.5 - mid
    c1 = catmull([ankle, mid + pull * 0.17 + n * 0.02, T5], 30)
    c1 += (pull * 0.045)[None] * np.abs(np.sin(np.linspace(0, 2 * np.pi, 30)))[:, None]
    U, V = R, T          # u: arm side -> trailing edge, v: body -> fifth finger
    c0v = _at(arm, V)
    c1v = _at(c1, V)
    d0u = _at(flank, U)
    d1u = _at(F5, U)
    P00, P10, P01, P11 = arm[0], flank[-1], arm[-1], F5[-1]
    P = ((1 - U)[..., None] * c0v + U[..., None] * c1v + (1 - V)[..., None] * d0u + V[..., None] * d1u
         - (((1 - U) * (1 - V))[..., None] * P00 + (U * (1 - V))[..., None] * P10
            + ((1 - U) * V)[..., None] * P01 + (U * V)[..., None] * P11))
    P += (arm[0] - flank[0]) * ((1 - U) * (1 - V))[..., None]
    P = billow(P, np.sin(np.pi * U) * np.sin(np.pi * np.clip(V * 0.9 + 0.05, 0, 1)), bil)
    panels.append(("pla", P, _uv("pla", V, 1 - U)))
    front = catmull([J["S"], (J["S"] + J["W"]) * 0.5 + np.array([0.13 * (1 - p["fold"] * 0.5), 0, 0.01]), J["W"]], 30)
    P = _at(front, R) * (1 - T[..., None]) + _at(arm, R) * T[..., None]
    P = billow(P, np.sin(np.pi * T) * np.sin(np.pi * R), bil * 0.4)
    panels.append(("pro", P, _uv("pro", T, R)))
    return panels


def uro_membrane(legsL, legsR, tuck, bil):
    R, T = np.meshgrid(np.linspace(0, 1, 16), np.linspace(0, 1, 28), indexing="ij")
    tip = tail_tip(tuck)
    top = catmull([legsL[0], np.array([-0.55, 0, -0.05]), legsR[0]], 30)
    trail = catmull([legsL[2], (legsL[2] + tip) * 0.5 + (0.07, 0, 0), tip, (legsR[2] + tip) * 0.5 + (0.07, 0, 0), legsR[2]], 40)
    P = _at(top, T) * (1 - R[..., None]) + _at(trail, T) * R[..., None]
    side_l = _at(catmull([legsL[0], legsL[1], legsL[2]], 20), R)
    side_r = _at(catmull([legsR[0], legsR[1], legsR[2]], 20), R)
    cl = np.clip(1 - T * 4, 0, 1)[..., None]
    cr = np.clip(1 - (1 - T) * 4, 0, 1)[..., None]
    P = P * (1 - cl) + side_l * cl
    P = P * (1 - cr) + side_r * cr
    P[..., 2] -= bil * 0.8 * np.sin(np.pi * T) * np.sin(np.pi * R)
    return ("uro", P, _uv("uro", T, R))


def wing_bones(side, J):
    m = Mesh()

    def seg(path, r0, r1, ns=8):
        m.add(tube(path, np.linspace(r0, r1, len(path)), ns, cap=True))

    S, E, W = J["S"], J["E"], J["W"]
    seg(catmull([S, (S + E) / 2 + J["n"] * 0.015, E], 10), 0.082, 0.055)
    seg(catmull([E, (E + W) / 2 + J["n"] * 0.018, W], 12), 0.054, 0.040)
    seg(catmull([S, (S + W) * 0.5 + (0.13, 0, 0.01), W], 14), 0.012, 0.011, 5)
    F = [("d2", None, 0.022, 0.006), ("d3", "d3b", 0.030, 0.005), ("d4", "d4b", 0.026, 0.005), ("d5", "d5b", 0.026, 0.005)]
    for a, b, r0, r1 in F:
        p = _finger(J, a, b, 26)
        rad = np.linspace(r0, r1, 26)
        if b:
            rad[12:15] *= 1.35
        m.add(tube(p, rad, 6, cap=True))
    for q, r in ((E, 0.062), (W, 0.054)):
        m.add(uv_sphere(q, (r, r, r), 10, 8))
    t = J["thumb"]
    seg(catmull([W, (W + t) / 2 + J["n"] * 0.03, t], 8), 0.028, 0.017, 6)
    claw_end = t + norm(t - W) * 0.07 - J["n"] * 0.05
    seg(catmull([t, t + norm(t - W) * 0.06 + J["n"] * 0.015, claw_end], 8), 0.016, 0.002, 6)
    return m


def leg_mesh(side, legs, tuck=0.0):
    h, k, a = legs
    m = tube(catmull([h, k, a], 16), np.linspace(0.055, 0.020, 16), 8)
    fwd = norm(a - k)
    for i in range(5):
        off = np.array([0.0, side * (i - 2) * 0.022, (i - 2) * 0.004])
        toe = a + fwd * 0.075 + off
        tipp = toe + fwd * 0.035 + np.array([0.015, 0, -0.038])
        m.add(tube(catmull([a, toe, tipp], 8), np.linspace(0.012, 0.002, 8), 5))
    return m


def tail_mesh(tuck=0.0):
    tip = tail_tip(tuck)
    return tube(catmull([(-0.55, 0, -0.04), (-0.85, 0, -0.06 - 0.1 * tuck), tip], 14), np.linspace(0.045, 0.006, 14), 8)


# ------------------------------------------------------------------ body & head
def torso_mesh():
    xs = np.linspace(-0.66, 0.34, 40)
    t = (xs + 0.66) / 1.0
    rad = np.interp(t, [0, 0.08, 0.25, 0.5, 0.72, 0.86, 1.0], [0.045, 0.13, 0.215, 0.29, 0.30, 0.22, 0.16])
    path = np.stack([xs, np.zeros_like(xs), -0.025 + 0.095 * t ** 2], 1)
    return tube(path, rad, 30, cap=True, radius_fn=lambda s, th: 1.0 - 0.08 * np.abs(np.cos(th)) + 0.05 * np.sin(th))


HEAD_C = np.array([0.45, 0.0, 0.15])


def skull_mesh():
    def disp(d):
        m = np.ones(len(d))
        front = np.clip((d[:, 0] - 0.35) / 0.65, 0, 1)
        low = np.clip(0.35 - d[:, 2], 0, 1)
        m += 0.20 * front ** 2 * np.clip(low * 1.4, 0, 1)
        m -= 0.16 * np.clip((d[:, 0] - 0.45) / 0.5, 0, 1) * np.clip((np.abs(d[:, 1]) - 0.35) * 2, 0, 1)
        brow = np.exp(-((d[:, 2] - 0.42) / 0.14) ** 2 - ((np.abs(d[:, 1]) - 0.42) / 0.24) ** 2) * np.clip(d[:, 0] * 1.6, 0, 1)
        m += 0.15 * brow
        socket = np.exp(-((d[:, 2] - 0.14) / 0.15) ** 2 - ((np.abs(d[:, 1]) - 0.50) / 0.16) ** 2) * np.clip((d[:, 0] - 0.4) * 3, 0, 1)
        m -= 0.11 * socket
        return m

    return uv_sphere(HEAD_C, (0.245, 0.225, 0.205), 56, 40, disp=disp)


def muzzle_mesh():
    def disp(d):
        return 1 + 0.12 * np.exp(-((d[:, 2] - 0.4) / 0.3) ** 2) * (d[:, 0] > 0.4) - 0.10 * np.exp(-(d[:, 1] / 0.16) ** 2) * np.clip(d[:, 0] - 0.5, 0, 1) * (d[:, 2] < 0.3)

    return uv_sphere((0.645, 0.0, 0.105), (0.128, 0.118, 0.070), 36, 26, disp=disp)


def noseleaf_mesh():
    v = np.linspace(0, 1, 12)
    u = np.linspace(-1, 1, 9)
    P = np.zeros((12, 9, 3))
    for i, vv in enumerate(v):
        w = 0.030 * np.sin(np.pi * min(vv * 0.72 + 0.24, 1.0)) * (1 - vv ** 3 * 0.55)
        for j, uu in enumerate(u):
            P[i, j] = (0.760 - 0.012 * vv + 0.016 * uu * uu - 0.012 * vv * vv, uu * w, 0.126 + vv * 0.070)
    return grid_mesh(P)


def eye_pos(side):
    return np.array([0.646, 0.108 * side, 0.180])


def brow_mesh(side, angry=1.0):
    """heavy upper lid + brow: slanted low at the nose for the hunter, flung high in terror"""
    c = eye_pos(side)
    nu, nv = 18, 8
    P = np.zeros((nv, nu, 3))
    open_ = 0.55 + (1 - angry) * 0.75
    tilt = 0.55 * angry * side
    R = rot_x(tilt)
    for i in range(nv):
        t = i / (nv - 1)
        lat = open_ * 0.62 + t * (1.55 - open_ * 0.62)
        for j in range(nu):
            a = -1.9 + 3.8 * j / (nu - 1)
            r = 0.0445 + 0.004 * np.sin(np.pi * min(t * 1.2, 1.0))
            d = np.array([np.cos(lat) * np.cos(a), np.cos(lat) * np.sin(a), np.sin(lat)])
            P[i, j] = c + R @ d * r
    m = grid_mesh(P)
    edge = P[0]
    tb = tube(edge, np.interp(np.linspace(0, 1, nu), [0, 0.5, 1], [0.004, 0.011, 0.004]), 6)
    tb.uvs = [u * 0.1 for u in tb.uvs]
    m.add(tb)
    lift = np.array([0.0, 0.0, (1 - angry) * 0.045])
    br = catmull([c + (0.030, -0.040 * side, 0.030 - 0.022 * angry), c + (0.036, 0.004 * side, 0.058 - 0.006 * angry),
                  c + (0.004, 0.052 * side, 0.050 + 0.014 * angry)], 14) + lift
    bm = tube(br, np.interp(np.linspace(0, 1, 14), [0, 0.4, 1], [0.009, 0.019, 0.006]), 8)
    bm.uvs = [u * 0.15 for u in bm.uvs]
    m.add(bm)
    return m


def eye_mesh(side):
    return uv_sphere(eye_pos(side), (0.040, 0.040, 0.040), 22, 16)


def nostril_mesh(side):
    return uv_sphere((0.760, 0.035 * side, 0.118), (0.016, 0.021, 0.015), 12, 8, R=rot_x(0.5 * side))


def ear_base(side):
    return np.array([0.435, 0.130 * side, 0.285])


def ear_mesh(side, back=0.0, out=0.0, tragus=False):
    """cupped blade: grid across (-1..1) and along (0..1)"""
    nv, nu = (22, 15) if not tragus else (12, 7)
    v = np.linspace(0, 1, nv)
    u = np.linspace(-1, 1, nu)
    up = norm(np.array([0.10 - back * 1.05, side * (0.34 + out), 1.0 - back * 0.55]))
    fwd = norm(np.array([1.0, side * 0.55, 0.12 + back * 0.8]))
    fwd = norm(fwd - up * np.dot(fwd, up))
    lat = norm(np.cross(up, fwd))
    Ln = 0.66 if not tragus else 0.27
    base = ear_base(side) if not tragus else ear_base(side) + fwd * 0.055 + up * 0.035
    front = np.zeros((nv, nu, 3))
    uvf = np.zeros((nv, nu, 2))
    for i, vv in enumerate(v):
        if not tragus:
            w = np.interp(vv, [0, 0.12, 0.32, 0.55, 0.76, 0.90, 1.0], [0.095, 0.150, 0.168, 0.138, 0.092, 0.052, 0.006])
            cup = 0.105 * (1 - vv * 0.72)
            curl = -0.085 * vv ** 2.6
        else:
            w = np.interp(vv, [0, 0.35, 0.8, 1.0], [0.024, 0.038, 0.016, 0.002])
            cup = 0.012
            curl = 0.03 * vv ** 2
        for j, uu in enumerate(u):
            edge_roll = 0.022 * max(abs(uu) - 0.7, 0) / 0.3 * (1 - vv)
            front[i, j] = base + up * vv * Ln + lat * uu * w + fwd * (cup * (uu * uu - 0.55) + curl + edge_roll)
            uvf[i, j] = (0.5 + 0.5 * uu, vv)
    m = grid_mesh(front, uvf * (1, 1))
    back_ = grid_mesh(front - fwd * 0.014, uvf)
    back_.faces = [tuple(reversed(f)) for f in back_.faces]
    back_.uvs = [u_[::-1] for u_ in back_.uvs]
    m.add(back_)
    rim = np.concatenate([front[:, 0], front[-1, 1:-1], front[::-1, -1]]) - fwd * 0.007
    rm = tube(rim, 0.0105 if not tragus else 0.005, 6, cap=True)
    rm.uvs = [np.full((len(f), 2), 0.02) for f in rm.faces]
    m.add(rm)
    return m


JAW_PIVOT = np.array([0.505, 0.0, 0.045])


def jaw_mesh():
    n = 24
    xs = np.linspace(0, 0.245, n)
    t = xs / 0.245
    path = JAW_PIVOT + np.stack([xs, np.zeros(n), -0.045 * np.sin(t * np.pi * 0.7) + 0.012 * t * t], 1)
    wid = np.interp(t, [0, 0.4, 0.75, 1], [0.135, 0.100, 0.070, 0.030])
    m = Mesh()
    P = np.zeros((n, 17, 3))
    for i in range(n):
        for j in range(17):
            a = np.pi + j / 16 * np.pi
            P[i, j] = path[i] + (0, np.cos(a) * wid[i], np.sin(a) * wid[i] * 0.52)
    low = grid_mesh(P)
    low.faces = [tuple(reversed(f)) for f in low.faces]
    low.uvs = [u[::-1] for u in low.uvs]
    m.add(low)
    return m, path, wid


def mouth_inside(path, wid, upper=False):
    n = len(path)
    P = np.zeros((n, 9, 3))
    for i in range(n):
        for j in range(9):
            s = j / 8 * 2 - 1
            P[i, j] = path[i] + (0, s * wid[i] * 0.97, (-0.016 * (1 - s * s)) if not upper else 0.012 * (1 - s * s))
    return grid_mesh(P)


def cone(base, tip, r, bend=(0, 0, 0), n=10):
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    mid = (base + tip) / 2 + np.asarray(bend, float)
    return tube(catmull([base, mid, tip], n), np.linspace(r, 0.0008, n), 8)


def upper_teeth():
    m = Mesh()
    for s in (-1, 1):
        m.add(cone((0.725, 0.052 * s, 0.062), (0.742, 0.050 * s, -0.030), 0.0145, (0.012, 0, 0)))
        m.add(cone((0.690, 0.072 * s, 0.058), (0.695, 0.073 * s, 0.018), 0.008))
        m.add(cone((0.655, 0.088 * s, 0.058), (0.657, 0.090 * s, 0.026), 0.007))
        m.add(cone((0.752, 0.016 * s, 0.062), (0.757, 0.015 * s, 0.035), 0.006))
    return m


def lower_teeth(path, wid):
    m = Mesh()
    tip = path[-1]
    for s in (-1, 1):
        a = path[int(len(path) * 0.88)]
        m.add(cone(a + (0, 0.030 * s, -0.004), a + (0.018, 0.034 * s, 0.062), 0.0105, (0.006, 0, 0)))
        for k, h in ((0.66, 0.028), (0.5, 0.022)):
            b = path[int(len(path) * k)]
            w = wid[int(len(path) * k)]
            m.add(cone(b + (0, 0.8 * w * s, -0.006), b + (0.004, 0.8 * w * s, h), 0.0068))
        m.add(cone(tip + (0, 0.010 * s, -0.004), tip + (0.006, 0.010 * s, 0.022), 0.0055))
    return m


def tongue_mesh(path):
    p = path[2:-5] + (0, 0, 0.008)
    r = np.interp(np.linspace(0, 1, len(p)), [0, 0.5, 1], [0.03, 0.045, 0.012])
    m = tube(p, r, 10)
    z = p[:, 2].mean()
    m.verts[:, 2] = z + (m.verts[:, 2] - z) * 0.55 + 0
    return m


def body_fur():
    to = torso_mesh()
    P, N = surface_samples(to, 6500, 101)
    dark, mid, warm, grey = (np.array(v) / 255 for v in ((38, 24, 34), (70, 46, 52), (112, 74, 66), (118, 100, 108)))

    def col(p, n, r):
        if n[2] < -0.2:
            c = grey if r.random() < 0.55 else mid
        elif p[0] > 0.08:
            c = warm if r.random() < 0.4 else mid
        else:
            c = dark if r.random() < 0.6 else mid
        return c * r.uniform(0.85, 1.2)

    fur = fur_strands(len(P), 102, P, N, lambda p, n: np.array([-1.0, 0.0, -0.1]),
                      lambda p: 0.115 if p[0] > 0.05 else 0.085, 0.0062, col, 0.4, 0.45)
    hd = skull_mesh()
    P, N = surface_samples(hd, 3400, 103)
    keep = np.ones(len(P), bool)
    for s in (-1, 1):
        keep &= np.linalg.norm(P - eye_pos(s), axis=1) > 0.062
        keep &= np.linalg.norm(P - ear_base(s), axis=1) > 0.055
    keep &= ~((P[:, 0] > 0.60) & (P[:, 2] < 0.12))
    P, N = P[keep], N[keep]
    fur.add(fur_strands(len(P), 104, P, N, lambda p, n: np.array([-1.0, p[1] * 1.5, 0.15]),
                        lambda p: 0.050 if p[0] > 0.55 else 0.078, 0.0042, col, 0.35, 0.45))
    mz = muzzle_mesh()
    P, N = surface_samples(mz, 700, 105)
    keep = (P[:, 0] < 0.735) & (P[:, 2] > 0.075)
    P, N = P[keep], N[keep]
    fur.add(fur_strands(len(P), 106, P, N, lambda p, n: np.array([-1.0, p[1] * 2.0, 0.1]),
                        lambda p: 0.024, 0.0028, lambda p, n, r: mid * r.uniform(0.8, 1.15), 0.4, 0.4))
    return fur


def whiskers():
    m = Mesh()
    rng = np.random.default_rng(8)
    for s in (-1, 1):
        for i in range(9):
            a = np.array([0.68 + rng.normal(0, 0.025), 0.095 * s, 0.085 + rng.normal(0, 0.018)])
            e = a + np.array([rng.uniform(-0.02, 0.10), s * rng.uniform(0.10, 0.21), rng.uniform(-0.09, 0.06)])
            m.add(tube(catmull([a, (a + e) / 2 + (0.025, 0, 0.018), e], 7), np.linspace(0.0022, 0.0004, 7), 3, cap=False))
    return m
