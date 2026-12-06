"""WINGSPAN: the whole film as a function of time. 528 frames at 24 fps.

evaluate(t, f): state at continuous time t (frames) while rendering integer frame f (the shot is
chosen from f so motion-blur sub-frames never leak across a cut).
meta(state, stage): everything the compositor needs for that frame."""
import math
import numpy as np

from geo import moth as M
from geo import bat as BT
from geo import world as W
from geo import rig
from geo.common import norm

FPS = W.FPS
D = math.pi / 180

SHOTS = [("alone", 1, 96), ("listening", 97, 156), ("hunter", 157, 204), ("dive", 205, 256),
         ("last", 257, 288), ("snap", 289, 294), ("eyes", 295, 390), ("flight", 391, 432),
         ("fold", 433, 468), ("small", 469, 528)]
LAST = 528

MOTH_C = np.array([0.0, -0.12, 0.06])       # centre of the resting moth
MOTH_HEAD = np.array([0.01, -0.14, -0.26])


def shot_of(f):
    for name, a, b in SHOTS:
        if a <= f <= b:
            return name, a, b
    return SHOTS[-1] if f > LAST else SHOTS[0]


# ------------------------------------------------------------------ curves
def clamp01(x):
    return min(max(x, 0.0), 1.0)


def smooth(a, b, t):
    x = clamp01((t - a) / (b - a))
    return x * x * (3 - 2 * x)


def smoother(a, b, t):
    x = clamp01((t - a) / (b - a))
    return x * x * x * (x * (x * 6 - 15) + 10)


def ease_out(a, b, t, p=3.0):
    x = clamp01((t - a) / (b - a))
    return 1 - (1 - x) ** p


def ease_in(a, b, t, p=2.0):
    x = clamp01((t - a) / (b - a))
    return x ** p


def spring(x, z=0.45, w=0.9):
    """critically-ish damped overshoot: 0 -> 1, x in frames"""
    if x <= 0:
        return 0.0
    return 1 - math.exp(-z * x) * (math.cos(w * x) + z / w * math.sin(w * x))


def pulse(t, t0, attack=1.2, decay=5.0):
    x = t - t0
    if x <= 0:
        return 0.0
    return (1 - math.exp(-x / attack * 2)) * math.exp(-x / decay)


def curve(t, keys, tangent=1.0):
    """smooth (catmull-rom, non-uniform) interpolation of scalar or vector keys [(frame, value)]"""
    ks = [k[0] for k in keys]
    vs = [np.asarray(k[1], float) for k in keys]
    if t <= ks[0]:
        return vs[0]
    if t >= ks[-1]:
        return vs[-1]
    i = max(j for j in range(len(ks)) if ks[j] <= t)
    i = min(i, len(ks) - 2)
    h = ks[i + 1] - ks[i]
    s = (t - ks[i]) / h

    def tan(j):
        if j == 0 or j == len(ks) - 1:
            a, b = (0, 1) if j == 0 else (len(ks) - 2, len(ks) - 1)
            return (vs[b] - vs[a]) / (ks[b] - ks[a]) * 0.5
        d0 = (vs[j] - vs[j - 1]) / (ks[j] - ks[j - 1])
        d1 = (vs[j + 1] - vs[j]) / (ks[j + 1] - ks[j])
        m = (vs[j + 1] - vs[j - 1]) / (ks[j + 1] - ks[j - 1])
        return np.where(d0 * d1 <= 0, 0.0, m)

    m0, m1 = tan(i) * tangent, tan(i + 1) * tangent
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * vs[i] + (s3 - 2 * s2 + s) * h * m0 + (-2 * s3 + 3 * s2) * vs[i + 1] + (s3 - s2) * h * m1


def tup(v):
    return tuple(float(x) for x in np.atleast_1d(v))


def lerp(a, b, s):
    return np.asarray(a, float) * (1 - s) + np.asarray(b, float) * s


# ------------------------------------------------------------------ the moth
def antennae(t, base=(0, 0, 0, 0, 0), live=1.0):
    s = t / FPS
    az = base[0] + live * (0.055 * math.sin(s * 2.1) + 0.02 * math.sin(s * 5.3 + 1))
    el = base[1] + live * (0.065 * math.sin(s * 1.6 + 1.7) + 0.018 * math.sin(s * 4.1))
    return (az, el, base[2] + live * 0.03 * math.sin(s * 2.7 + 2), base[3], base[4] + live * 0.5 * math.sin(s * 1.2))


def mix5(a, b, s):
    return tuple(a[i] * (1 - s) + b[i] * s for i in range(5))


ANT_REST = (0.0, -0.02, 0.0, 0.0, 0.0)
ANT_ALERT = (0.20, 0.52, 0.18, 0.35, 0.0)
ANT_FLAT = (-0.42, -0.06, -0.05, -0.15, 0.0)
ANT_SHOW = (0.50, 0.46, 0.22, 0.65, 0.0)


def wing_state(pf, ph, flex_f=0.0, flex_h=0.0):
    fore = M.mix_pose(M.REST_FORE, M.SHOW_FORE, pf)
    hind = M.mix_pose(M.REST_HIND, M.SHOW_HIND, ph)
    hind["fold"] = min(max(1.0 - ph * 1.35, 0.0), 1.0)
    hind["scale"] = 0.80 + (1.04 - 0.80) * min(max(ph * 1.2, 0), 1.05)
    fore["flex"] = flex_f
    hind["flex"] = flex_h
    return fore, hind


def moth_base(t, ant=ANT_REST, live=1.0, crouch=0.0, **kw):
    fore, hind = wing_state(0.0, 0.0)
    if crouch:
        fore = dict(fore)
        hind = dict(hind)
        fore["yaw"] = fore["yaw"] - 5.0 * D * crouch
        fore["roll"] = fore["roll"] + 5.0 * D * crouch
        hind["yaw"] = hind["yaw"] - 3.0 * D * crouch
    s = dict(fore=fore, hind=hind, ant=antennae(t, ant, live),
             abd_breathe=0.016 * math.sin(t / FPS * 5.2) * live, abd_curl=0.0,
             body_dz=-0.030 * crouch, body_pitch=0.035 * crouch, emit=0.0)
    s.update(kw)
    return s


# ------------------------------------------------------------------ cameras
def cam(pos, target, lens, fstop=None, focus=None, roll=0.0, **kw):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    if focus is None:
        focus = float(np.linalg.norm(target - pos))
    c = dict(pos=tup(pos), target=tup(target), lens=float(lens), fstop=fstop, focus=float(focus), roll=float(roll))
    c.update(kw)
    return c


def cam_basis(pos, target):
    f = norm(np.asarray(target, float) - np.asarray(pos, float))
    r = norm(np.cross(f, (0, 0, 1.0)))
    u = np.cross(r, f)
    return r, u, f


def shake(t, amp, seed=0.0):
    return np.array([math.sin(t * 2.31 + seed) + 0.5 * math.sin(t * 4.17 + seed * 2),
                     0.0,
                     math.sin(t * 2.89 + seed * 3) + 0.5 * math.sin(t * 3.73 + 1)]) * amp


# ------------------------------------------------------------------ sonar
def ping(t, t0, origin, aim, speed, color="#8fe6ff", life=13.0, strength=1.0, cone=0.80, seed=1, grow=0.34, surf=True):
    """-> (rings, waves) for one echolocation pulse at frame t0"""
    age = t - t0
    if age <= 0 or age > life:
        return [], []
    o = np.asarray(origin, float)
    d = norm(np.asarray(aim, float) - o)
    dist = speed * age
    fade = (1 - age / life) ** 1.3 * min(age / 1.2, 1.0) * strength
    rings = []
    for k, (lag, wmul) in enumerate(((0.0, 1.0), (0.75, 0.55), (1.6, 0.3))):
        dd = speed * (age - lag)
        if dd <= 0.1:
            continue
        rings.append(dict(c=tup(o + d * dd * 0.94), n=tup(d), r=float(0.10 + dd * grow), width=float(0.016 + dd * 0.0018) * wmul,
                          alpha=float(0.62 * fade * wmul), color=color, seed=int(seed * 31 + k), arcs=4, span=1.0))
    waves = []
    if surf:
        waves.append(dict(origin=tup(o), radius=float(dist), width=float(0.28 + dist * 0.03), color=color,
                          amt=float(0.55 * fade), dir=tup(d), cone=float(cone), fill=0.035, edge=1.25, detail=0.65))
    return rings, waves


# ------------------------------------------------------------------ particles
def _rs(seed, n, k):
    return np.random.default_rng(seed).random((n, k))


def motes(t, centre, spread, n, seed, color="#9fd8ff", a=0.5, size=0.012, fall=0.0):
    r = _rs(seed, n, 8)
    out = []
    s = t / FPS
    for i in range(n):
        p = np.asarray(centre) + (r[i, :3] - 0.5) * 2 * np.asarray(spread)
        ph = r[i, 3] * 6.28
        p = p + np.array([0.22 * math.sin(s * (0.4 + r[i, 4]) + ph), 0.18 * math.sin(s * 0.5 + ph * 2),
                          0.16 * math.sin(s * (0.7 + r[i, 5] * 0.6) + ph * 3) - fall * s * (0.3 + r[i, 5])])
        tw = 0.55 + 0.45 * math.sin(s * (1.5 + 3 * r[i, 6]) + ph)
        out.append(dict(p=tup(p), size=float(size * (0.5 + 1.2 * r[i, 7] ** 2)), color=color, a=float(a * tw), seed=i))
    return out


EMBER_COLS = ["#ffd477", "#ff9a34", "#ff4a62", "#ffefc4", "#46e8dc", "#ff6a2a"]


def burst(t, t0, origin, n, seed, speed=(3.0, 17.0), life=(1.2, 4.2), size=(0.018, 0.085), drag=1.7, up=0.4, gain=1.6):
    age = (t - t0) / FPS
    if age <= 0:
        return []
    r = _rs(seed, n, 9)
    out = []
    o = np.asarray(origin, float)
    for i in range(n):
        L = life[0] + (life[1] - life[0]) * r[i, 0]
        if age > L:
            continue
        th = r[i, 1] * 6.283
        ph = math.acos(1 - 2 * r[i, 2])
        d = np.array([math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th) * 0.55 - 0.18, math.cos(ph) * 0.8 + up * 0.5])
        v0 = speed[0] + (speed[1] - speed[0]) * r[i, 3] ** 2
        k = drag * (0.7 + 0.6 * r[i, 4])
        reach = v0 * (1 - math.exp(-k * age)) / k
        swirl = np.array([math.sin(age * 3 + r[i, 5] * 6), math.cos(age * 2.3 + r[i, 6] * 6), math.sin(age * 2.7 + r[i, 7] * 6)])
        p = o + d * (0.35 + reach) + swirl * 0.16 * min(age, 1.5) + np.array([0, 0, 0.22 * age - 0.16 * age * age])
        v = d * v0 * math.exp(-k * age) / FPS * 0.75
        a = min(1.0, (L - age) / 0.6) * (0.65 + 0.35 * math.sin(age * 14 + r[i, 8] * 20)) * min(1.0, 0.30 + age * 4.5)
        sz = size[0] + (size[1] - size[0]) * r[i, 6] ** 3
        out.append(dict(p=tup(p), v=tup(v), size=float(sz), color=EMBER_COLS[int(r[i, 8] * len(EMBER_COLS)) % len(EMBER_COLS)],
                        a=float(max(a, 0)), gain=gain, seed=i, ang=float(r[i, 7] * 3.14)))
    return out


def risers(t, t0, centre, n, seed, a=1.0):
    """sparks that keep lifting off the wings of light"""
    r = _rs(seed, n, 8)
    out = []
    for i in range(n):
        period = 38 + 50 * r[i, 0]
        age = ((t - t0) + r[i, 1] * period) % period
        u = age / period
        p = np.asarray(centre) + np.array([(r[i, 2] - 0.5) * 17, (r[i, 3] - 0.35) * 13, -2.6 + r[i, 4] * 4.2 + u * 6.5])
        p[0] += 0.45 * math.sin(u * 7 + i)
        al = a * math.sin(math.pi * u) ** 0.8
        out.append(dict(p=tup(p), v=(0.008 * math.cos(u * 7 + i), 0, 0.048), size=float(0.012 + 0.030 * r[i, 5] ** 3),
                        color=EMBER_COLS[int(r[i, 6] * 6) % 6], a=float(al * 0.9), gain=1.5, seed=i, ang=1.4))
    return out


# ------------------------------------------------------------------ shared defaults
def eyes_off():
    return dict(amt=0.0, light=0.0, rays=0.0, warm_bg=0.0)


def state(t, **kw):
    s = dict(time=t / FPS, motion_blur=True, shutter=0.5, water=True, reflect=True, bat=None,
             lights=dict(moon=1.0, rim_dir=(0.55, 0.65, 0.5), eyes=0.0),
             eyes=eyes_off(), comp=dict(rings=[], waves=[], particles=[], ripples=[], grade={}))
    s.update(kw)
    return s


DRIP = dict(x=2.3, y=-9.5, t0=41 / FPS, amp=0.012, speed=2.2, width=0.6, k=9.0, decay=0.7, life=4.0)
DRIP2 = dict(x=-5.5, y=3.0, t0=14 / FPS, amp=0.010, speed=2.0, width=0.7, k=8.0, decay=0.6, life=5.0)


# ================================================================== S1  alone
def s_alone(t, f):
    p0 = np.array([1.2, -31.0, 1.9])
    p1 = np.array([0.55, -21.5, 0.85])
    p2 = np.array([0.36, -16.2, 0.60])
    pos = curve(t, [(1, p0), (22, lerp(p0, p1, 0.10)), (74, p1), (96, p2)])
    md = W.moon_dir()
    look0 = pos + norm(lerp(md, (0.05, 1.0, 0.18), 0.30)) * 30
    look1 = np.array([0.05, 0.0, 0.42])
    s = smoother(5, 92, t)
    d0 = norm(look0 - pos)
    d1 = norm(look1 - pos)
    d = norm(lerp(d0, d1, s))
    dist = np.linalg.norm(look1 - pos)
    c = cam(pos, pos + d * dist, 33 + 6 * smooth(40, 96, t), fstop=0.85, focus=dist)
    moth = moth_base(t, live=0.6)
    st = state(t, cam=c, moth=moth, lights=dict(moon=1.0, rim_dir=(0.55, 0.65, 0.5), eyes=0.0,
                                                  moth_cold=0.34 * smooth(30, 76, t)))
    st["shutter"] = 0.34
    cp = st["comp"]
    cp["glows"] = [dict(pos=tup(MOTH_C + (-0.1, -0.35, 0.2)), color="#4f8fd0", amt=0.006 * smooth(30, 76, t), eps=0.16)]
    cp["ripples"] = [DRIP, DRIP2]
    cp["particles"] = motes(t, (0.6, -2.5, 1.2), (3.6, 3.5, 2.6), 70, 11, a=0.42, size=0.016)
    cp["particles"] += motes(t, (0, -9, 3.0), (11, 6, 5), 60, 12, a=0.22, size=0.014)
    cp["beam"] = dict(to=tup(MOTH_C), amt=0.85 * smooth(28, 70, t), width=0.95)
    cp["grade"] = dict(fade=smooth(0.0, 18.0, t), sat=0.96, vignette=0.34, exposure=0.06)
    cp["bloom"] = 0.9
    return st


# ================================================================== S2  listening
def s_listening(t, f):
    u = smooth(97, 156, t) * 0.7 + 0.3 * clamp01((t - 97) / 59)
    pos = lerp((1.72, -3.95, -0.96), (1.16, -3.42, -0.72), u)
    tgt = lerp((0.06, -0.14, -0.05), (0.02, -0.14, -0.12), u)
    c = cam(pos, tgt, 52, fstop=0.42, focus=float(np.linalg.norm(MOTH_HEAD + (0.05, -0.02, 0.07) - pos)))
    # hears it: antennae whip up, body flattens, then complete stillness
    alert = spring(t - 129.0, 0.34, 0.75)
    ant = mix5(ANT_REST, ANT_ALERT, alert)
    freeze = 1 - 0.9 * smooth(129, 137, t)
    alert2 = pulse(t, 148, 1.0, 4.0)
    crouch = 0.55 * smooth(130, 140, t) + 0.45 * smooth(148, 153, t)
    moth = moth_base(t, ant, live=freeze, crouch=crouch)
    moth["ant"] = (moth["ant"][0] + 0.10 * alert2, moth["ant"][1] + 0.08 * alert2) + moth["ant"][2:]
    moth["abd_breathe"] = 0.016 * math.sin(t / FPS * 5.2) * freeze
    st = state(t, cam=c, moth=moth, lights=dict(moon=1.0, rim_dir=(0.75, 0.45, 0.45), eyes=0.0, moth_cold=0.10))
    cp = st["comp"]
    src = (7.4, -3.4, 3.7)
    for t0, k, sd in ((124.5, 0.8, 3), (145.0, 1.0, 5)):
        r, w = ping(t, t0, src, MOTH_C, 1.65, life=15, strength=k, cone=0.55, seed=sd, grow=0.30)
        reach = float(np.linalg.norm(MOTH_C - np.array(src)))
        for w_ in w:      # on the bark itself the call slows and broadens, so it is seen to sweep across
            w_.update(radius=reach + (w_["radius"] - reach) * 0.55, amt=w_["amt"] * 0.68, width=w_["width"] * 2.9,
                      lead=1.1, detail=0.5, edge=1.2)
        cp["rings"] += r
        cp["waves"] += w
    cp["particles"] = motes(t, (0.2, -0.9, 0.2), (1.9, 1.2, 1.1), 55, 21, a=0.55, size=0.0065)
    # something passes high between the moth and the moon
    flick = math.exp(-((t - 139) / 3.4) ** 2)
    st["lights"]["moon"] = 1.0 - 0.55 * flick
    cp["beam"] = dict(to=tup(MOTH_C), amt=0.28 * (1 - flick), width=0.55)
    cp["grade"] = dict(sat=0.98, vignette=0.36, exposure=0.10)
    cp["bloom"] = 0.8
    return st


# ================================================================== S3  hunter
S3_POS = np.array([-1.5, -21.0, -1.9])


def s3_cam(t):
    md = W.moon_dir()
    s = smooth(176, 204, t)
    d = norm(lerp(md + (0.0, 0.0, -0.02), md + (0.10, 0.02, -0.17), s))
    pos = S3_POS + np.array([0.0, 0.9, 0.15]) * smooth(157, 204, t)
    return pos, pos + d * 30, 74 - 29 * smooth(180, 203, t)


def s3_bat(t):
    pos0, tgt0, _ = s3_cam(172)
    r, u, fw = cam_basis(pos0, tgt0)

    def P(a, b, d):
        return pos0 + r * a + u * b + fw * d

    keys = [(150, P(-13.0, 5.6, 23)), (160, P(-5.0, 2.0, 20)), (170, P(-0.7, -0.1, 18.5)), (178, P(1.45, -0.2, 15.0)),
            (186, P(0.85, -0.55, 10.3)), (194, P(0.55, -0.55, 6.6)), (200, P(0.15, -1.35, 4.6)), (206, P(0.5, -3.9, 2.6)),
            (212, P(1.0, -6.0, 1.0))]
    p = curve(t, keys)
    v = curve(t + 0.8, keys) - curve(t - 0.8, keys)
    toward = norm(pos0 - p)
    s = smooth(176, 187, t)
    fwd = norm(lerp(norm(v), toward + (0.06, 0.0, -0.08), s))
    roll = float(curve(t, [(150, 0.30), (165, 0.12), (174, -0.55), (181, -0.80), (188, -0.18), (196, 0.10), (206, 0.55)]))
    pitch = float(curve(t, [(150, 0.10), (170, 0.22), (182, 0.40), (192, 0.52), (200, 0.30), (208, -0.10)]))
    ph = float(curve(t, [(150, -1.05), (165, 0.38), (172, 0.99), (181, 2.04), (189, 3.0), (197, 3.92), (206, 5.1)]))
    wing = BT.flap(ph % 1.0, 1.0)
    wing["elev"] += 0.05
    jaw = float(curve(t, [(160, 0.06), (182, 0.12), (187, 0.80), (191, 0.30), (195, 0.92), (201, 0.45), (206, 0.6)]))
    look = norm(pos0 - p)
    return dict(visible=True, pos=tup(p), fwd=tup(fwd), roll=roll, pitch=pitch, wing=wing, phase=ph, jaw=jaw,
                bob=-0.14 * math.cos(2 * math.pi * ph - 0.4), head=(0.0, -pitch * 0.55, -roll * 0.35), scale=1.0,
                ears=(0.02 * math.sin(t * 0.9), 0.02), angry=1.0, leg_spread=0.2, tuck=0.15)


def s_hunter(t, f):
    pos, tgt, lens = s3_cam(t)
    bat = s3_bat(t)
    dist = float(np.linalg.norm(np.array(bat["pos"]) - pos))
    focus = float(curve(t, [(157, 18.0), (172, 18.0), (186, max(dist, 6)), (204, max(dist, 3.0))]))
    focus = dist if t > 180 else focus
    c = cam(pos, tgt, lens, fstop=0.8, focus=max(focus, 2.5), roll=float(curve(t, [(157, -0.05), (180, 0.0), (204, 0.09)])))
    moth = moth_base(t, ANT_ALERT, live=0.2, crouch=0.8)
    md = W.moon_dir()
    st = state(t, cam=c, moth=moth, bat=bat, clear_moon=True,
               lights=dict(moon=1.0, rim_dir=tup(norm(md + (0.25, 0.1, 0.25))), eyes=0.0), reflect=False)
    cp = st["comp"]
    mouth = rig.mouth_world(bat)
    for t0, sd, k in ((187.0, 7, 0.85), (194.8, 9, 1.0), (200.4, 11, 0.8)):
        b0 = s3_bat(t0)
        m0 = rig.mouth_world(b0)
        r, w = ping(t, t0, m0, S3_POS + (0.4, 0.6, -0.7), 0.62, life=11, strength=k, seed=sd, grow=0.40, surf=False)
        cp["rings"] += r
    cp["particles"] = motes(t, tup(pos + norm(tgt - pos) * 8), (4, 4, 2.6), 45, 31, a=0.35, size=0.014)
    # moonlit mist gathers behind the hunter as it charges, so its shape never sinks into the trees
    bp = np.array(bat["pos"])
    cp["glows"] = [dict(pos=tup(bp + norm(bp - pos) * 2.2), color="#4f8cc8", amt=0.060 * smooth(171, 184, t), eps=1.3)]
    cp["grade"] = dict(sat=0.98, vignette=0.34, exposure=0.10, contrast=0.38)
    cp["bloom"] = 1.05
    return st


# ================================================================== S4  dive
DIVE_KEYS = [(198, (11.8, -21.5, 8.6)), (205, (10.0, -18.0, 7.2)), (220, (7.4, -13.4, 4.9)), (234, (5.4, -9.6, 3.5)),
             (246, (3.9, -6.6, 2.55)), (256, (3.05, -4.9, 2.0)), (263, (2.6, -4.0, 1.7))]


def s4_bat(t):
    p = curve(t, DIVE_KEYS)
    v = curve(t + 1.0, DIVE_KEYS) - curve(t - 1.0, DIVE_KEYS)
    fwd = norm(lerp(norm(v), norm(MOTH_C - p), smooth(234, 256, t) * 0.7))
    ph = float(curve(t, [(198, 0.0), (205, 0.75), (212, 1.72), (219, 2.6), (226, 3.22), (240, 3.34), (248, 3.8), (256, 4.5)]))
    wing = BT.flap(ph % 1.0, 1.0)
    tuck = smooth(220, 230, t) * (1 - smooth(240, 249, t))
    dive = dict(elev=0.50, hand=0.10, sweep=-0.30, fold=0.56, twist=-0.1, billow=0.05, droop=0.10, ripple=1.0)
    for k in dive:
        wing[k] = wing.get(k, 0) * (1 - tuck) + dive[k] * tuck
    roll = float(curve(t, [(205, 0.42), (216, -0.30), (228, 0.34), (240, -0.12), (256, 0.0)]))
    jaw = 0.16 + 0.25 * max(math.sin(t * 1.3), 0) * smooth(224, 236, t) + 0.72 * smooth(244, 256, t)
    return dict(visible=True, pos=tup(p), fwd=tup(fwd), roll=roll, pitch=0.10 + 0.25 * smooth(246, 256, t), wing=wing,
                phase=ph, jaw=jaw, bob=-0.12 * math.cos(2 * math.pi * ph - 0.4) * (1 - tuck), head=(0, 0.06, -roll * 0.5),
                ears=(0.30 * tuck, 0.0), angry=1.0, tuck=0.35 * tuck, leg_spread=0.25 * smooth(244, 256, t))


def s_dive(t, f):
    bat = s4_bat(t)
    bp = np.array(bat["pos"])
    lag = s4_bat(t - 2.2)
    lp = np.array(lag["pos"])
    toward = norm(MOTH_C - lp)
    r = norm(np.cross(toward, (0, 0, 1.0)))
    back = float(curve(t, [(205, 7.4), (222, 6.2), (240, 5.4), (256, 4.7)]))
    side = float(curve(t, [(205, 3.1), (220, 2.5), (236, 2.15), (256, 2.0)]))
    high = float(curve(t, [(205, 0.9), (222, 1.85), (240, 1.7), (256, 1.05)]))
    pos = lp - toward * back + r * side + np.array([0, 0, high])
    pos = pos + shake(t, 0.035 * smooth(215, 240, t), 2.0)
    tgt = lerp(bp, MOTH_C, float(curve(t, [(205, 0.30), (225, 0.48), (245, 0.52), (256, 0.50)])))
    lens = float(curve(t, [(205, 37), (230, 31), (256, 35)]))
    c = cam(pos, tgt, lens, fstop=0.8, focus=float(np.linalg.norm(bp - pos)), roll=float(curve(t, [(205, 0.17), (222, -0.12), (240, -0.20), (256, -0.06)])))
    moth = moth_base(t, ANT_FLAT, live=0.0, crouch=0.9)
    st = state(t, cam=c, moth=moth, bat=bat, lights=dict(moon=1.05, rim_dir=(-0.35, 0.60, 0.72), eyes=0.0, moth_cold=0.22))
    st["shutter"] = 0.45
    cp = st["comp"]
    # one shaft of moonlight marks the quarry
    cp["beam"] = dict(to=tup(MOTH_C), amt=0.55, width=0.55)
    cp["glows"] = [dict(pos=tup(MOTH_C + (-0.05, -0.35, 0.15)), color="#6fb4ee", amt=0.007, eps=0.15)]
    for k, t0 in enumerate((206.0, 214.0, 221.0, 227.0, 232.5, 237.5, 241.8, 245.6, 248.8, 251.6, 254.2, 256.4)):
        b0 = s4_bat(t0)
        m0 = rig.mouth_world(b0)
        d = np.linalg.norm(MOTH_C - m0)
        r_, w_ = ping(t, t0, m0, MOTH_C, max(d / 7.5, 0.55), life=11, strength=0.95, seed=40 + k, grow=0.26, cone=0.84)
        cp["rings"] += r_
        cp["waves"] += w_
    cp["speed"] = dict(amt=0.46 * smooth(208, 222, t), seed=int(f // 2), focus=tup(MOTH_C), n=44, len=0.9)
    cp["particles"] = motes(t, (3.5, -8, 3.0), (5, 6, 2.6), 130, 41, a=0.42, size=0.017)
    cp["grade"] = dict(sat=1.0, vignette=0.40, exposure=0.12, contrast=0.40)
    cp["bloom"] = 0.95
    return st


# ================================================================== S5  the last instant
def s5_bat(t):
    # time dilates: the strike creeps
    u = float(curve(t, [(257, 0.0), (264, 0.44), (272, 0.70), (280, 0.86), (288, 1.0)]))
    keys = [(0.0, (3.90, -0.40, 1.46)), (0.44, (2.72, -0.55, 0.96)), (0.70, (2.18, -0.66, 0.66)), (1.0, (1.68, -0.76, 0.38))]
    p = curve(u, keys)
    fwd = norm((-0.86, -0.34, -0.38))
    ph = float(curve(t, [(257, 0.62), (266, 1.02), (276, 1.13), (288, 1.20)]))
    wing = BT.flap(ph % 1.0, 0.95)
    wing["sweep"] += 0.30
    wing["elev"] += 0.06
    wing["billow"] = 0.11
    jaw = float(curve(t, [(257, 0.55), (270, 0.86), (288, 1.08)]))
    return dict(visible=True, pos=tup(p), fwd=tup(fwd), roll=-0.10, pitch=0.16, wing=wing, phase=ph, jaw=jaw,
                head=(float(curve(t, [(257, 0.30), (288, 0.46)])), 0.02, -0.14), ears=(0.10, 0.03), angry=1.0,
                leg_spread=0.5, tuck=0.2, bob=0.0)


def s_last(t, f):
    u = smooth(257, 288, t)
    pos = lerp((0.05, -5.35, -0.42), (0.10, -4.55, -0.34), u)
    tgt = lerp((0.82, -0.3, 0.38), (0.66, -0.25, 0.27), u)
    pos = pos + shake(t, 0.006 + 0.012 * smooth(278, 288, t), 5.0)
    c = cam(pos, tgt, 45, fstop=0.55, focus=float(np.linalg.norm(MOTH_C + (0.35, -0.15, 0.1) - pos)),
            roll=float(lerp(-0.05, -0.11, u)))
    bat = s5_bat(t)
    crouch = 1.0 + 0.55 * smooth(272, 287, t)
    moth = moth_base(t, ANT_FLAT, live=0.0, crouch=crouch)
    tremble = smooth(262, 270, t) * (1 - smooth(283, 287, t))
    wob = math.sin(t * 2 * math.pi / 3.1)
    moth["body_roll"] = 0.010 * wob * tremble
    moth["fore"] = dict(moth["fore"])
    leak = 0.62 * smooth(270, 280, t) + 0.38 * smooth(283, 288, t)
    moth["fore"]["elev"] = moth["fore"]["elev"] + 8.0 * D * leak
    moth["fore"]["yaw"] = moth["fore"]["yaw"] + 12.0 * D * leak
    moth["hind"] = dict(moth["hind"])
    moth["hind"]["fold"] = 1.0 - 0.56 * leak
    moth["hind"]["elev"] = moth["hind"]["elev"] + 4.0 * D * leak
    moth["emit"] = 1.1 * smooth(269, 277, t)
    st = state(t, cam=c, moth=moth, bat=bat,
               lights=dict(moon=1.0 - 0.50 * smooth(272, 288, t), rim_dir=(-0.55, 0.55, 0.62), eyes=0.0,
                           glow=0.045 * leak ** 2, moth_self=0.06 * leak, eye_amt=1.0, fill=0.0, moth_cold=0.24 * (1 - leak)),
               reflect=False)
    cp = st["comp"]
    for k, t0 in enumerate((256.4, 259.2, 262.0, 264.8, 267.4)):
        b0 = s5_bat(t0)
        m0 = rig.mouth_world(b0)
        r_, w_ = ping(t, t0, m0, MOTH_C, 0.34, life=8, strength=0.7, seed=70 + k, grow=0.46, cone=0.5)
        # turned a little to the lens, so the calls read as closing circles and not as rain
        for ring in r_:
            ring["n"] = tup(norm(norm(np.array(ring["n"])) + 1.5 * norm(pos - np.array(ring["c"]))))
            ring.update(arcs=3, span=1.15)
        cp["rings"] += r_
        cp["waves"] += w_
    cp["particles"] = motes(257 + (t - 257) * 0.12, (0.7, -1.0, 0.5), (2.2, 1.4, 1.3), 60, 51, a=0.6, size=0.007)
    cp["moth_glow"] = 0.30 * leak ** 2
    cp["grade"] = dict(sat=0.96, vignette=0.40 + 0.28 * smooth(276, 288, t), exposure=0.08 - 0.30 * smooth(280, 288, t),
                       contrast=0.42)
    cp["bloom"] = 0.9
    return st


# ================================================================== S6  snap
def snap_moth(t):
    pf = spring(t - 288.22, 0.40, 1.05)
    ph = spring(t - 288.50, 0.38, 1.00)
    dpf = spring(t - 288.02, 0.40, 1.05) - spring(t - 288.42, 0.40, 1.05)
    fore, hind = wing_state(pf, ph, flex_f=max(-0.30, dpf * 0.55), flex_h=max(-0.22, dpf * 0.4))
    k = min(pf, 1.0)
    return dict(fore=fore, hind=hind, ant=mix5(ANT_FLAT, ANT_SHOW, min(spring(t - 289.2, 0.30, 0.8), 1.2)),
                body_dz=-0.045 * (1 - k) + 0.045 * k, body_pitch=0.05 * (1 - k) - 0.02 * k, emit=1.0 * min(pf * 1.4, 1.0),
                abd_curl=-0.12 * k, abd_breathe=0.0)


def closeup_cam(dist, lens, lift=0.02, fstop=0.7):
    pos = MOTH_C + np.array([0.0, -dist, lift])
    return cam(pos, MOTH_C + (0.0, 0.0, lift * 0.5), lens, fstop=fstop)


def reveal_cam(t):
    s = ease_out(295, 326, t, 3.6)
    drift = smooth(318, 392, t)
    p0, p1, p2 = np.array((0.0, -6.4, -0.20)), np.array((0.0, -14.2, 0.05)), np.array((0.0, -16.0, 0.20))
    g0, g1, g2 = np.array((0.0, 0.0, 0.55)), np.array((0.0, 0.0, 2.50)), np.array((0.0, 0.0, 2.72))
    pos = lerp(lerp(p0, p1, s), p2, drift)
    tgt = lerp(lerp(g0, g1, s), g2, drift)
    lens = 24 + (20 - 24) * s
    return cam(pos, tgt, lens, fstop=1.15, focus=float(np.linalg.norm(MOTH_C - pos)))


def s_snap(t, f):
    moth = snap_moth(t)
    if f <= 290:
        c = closeup_cam(3.7, 50)
    elif f <= 292:
        c = closeup_cam(3.45, 46, 0.03)
    else:
        c = reveal_cam(295)
    k = smooth(288.6, 290.4, t)
    st = state(t, cam=c, moth=moth,
               lights=dict(moon=0.6, rim_dir=(0.55, 0.65, 0.5), eyes=0.06 * k, glow=0.11 * k, moth_self=0.17 * k,
                           flash=0.03 * k, eye_amt=1.0, fill=0.03 * k), reflect=False, water=True)
    st["shutter"] = 0.13
    cp = st["comp"]
    cp["moth_glow"] = 0.24 * k
    if f <= 290:
        cp["flash2d"] = {289: 0.0, 290: 0.035}[f]
        cp["particles"] = burst(t, 289.15, MOTH_C, 120, 61, speed=(2, 9), size=(0.008, 0.030))
        cp["grade"] = dict(exposure=0.05, sat=1.08, vignette=0.34)
    else:
        st["motion_blur"] = False
        cp["impact"] = dict(mode="ink" if f <= 292 else "dark", seed=100 + f)
        cp["grade"] = dict(exposure=0.0, sat=1.06, vignette=0.20, contrast=0.22)
    cp["bloom"] = 0.6
    return st


# ================================================================== S6d  THE EYES
PULSES = (343.0, 359.0, 375.0)


def pulse_env(t):
    return sum(pulse(t, p, 1.4, 4.6) for p in PULSES)


def eyes_state(t):
    grow = 0.16 + 0.84 * spring(t - 293.8, 0.29, 0.56)
    wsx = 0.12 + 0.88 * spring(t - 294.6, 0.22, 0.40)
    wsz = 0.20 + 0.80 * spring(t - 294.0, 0.25, 0.46)
    lid = float(curve(t, [(294, 0.10), (296.5, 0.52), (299, 0.70), (302.5, 1.55), (306, 2.0), (318.5, 2.0), (321, 0.07),
                          (322.2, 0.05), (325.5, 1.25), (328, 2.0)]))
    look = smoother(329.0, 332.2, t)
    px = 0.105 * look + 0.006 * math.sin(t * 0.21)
    pz = 0.070 * look + 0.004 * math.sin(t * 0.33)
    ps = float(curve(t, [(295, 1.16), (303, 1.07), (326, 1.08), (329, 1.10), (334, 0.74), (345, 0.78), (390, 0.76)]))
    e = pulse_env(t)
    return dict(amt=1.0, draw=int((t - 294) // 2), grow=grow, wing=1.0, wing_sx=wsx, wing_sz=wsz, lid=lid, px=px, pz=pz,
                ps=ps - 0.05 * e, pulse=0.052 * e, light=0.74 + 0.22 * e + 0.5 * pulse(t, 294.4, 0.6, 5.0),
                rays=0.20 + 0.16 * e + 0.45 * pulse(t, 294.4, 0.6, 7.0), warm_bg=0.60,
                gain=1.10 + 0.18 * e + 0.45 * pulse(t, 294.4, 0.7, 4.0), catch_gain=2.1, wing_gain=1.05 + 0.2 * e)


def display_moth(t):
    e = pulse_env(t)
    pf = spring(t - 288.22, 0.40, 1.05) + 0.055 * e
    ph = spring(t - 288.50, 0.38, 1.00) + 0.030 * e
    fore, hind = wing_state(pf, ph)
    fore["elev"] += 6.0 * D * e + 1.2 * D * math.sin(t * 0.23)
    hind["elev"] += 4.0 * D * e + 0.8 * D * math.sin(t * 0.23 + 0.8)
    hind["scale"] = 1.04 + 0.055 * e
    return dict(fore=fore, hind=hind, ant=antennae(t, mix5(ANT_SHOW, (0.55, 0.62, 0.25, 0.8, 0), min(e, 1)), 0.35),
                body_dz=0.045 + 0.030 * e, body_pitch=-0.02 - 0.10 * e, body_dy=-0.022 * e, emit=1.0 + 0.45 * e,
                abd_curl=-0.12 - 0.16 * e, abd_breathe=0.02 * e)


def reveal_lights(t):
    e = pulse_env(t)
    return dict(moon=0.52, rim_dir=(0.55, 0.65, 0.5), eyes=0.70 + 0.20 * e + 0.22 * pulse(t, 294.4, 0.6, 5.0),
                eye_amt=1.0, fill=0.24 + 0.10 * e, glow=1.0 + 0.4 * e, moth_self=0.60 + 0.25 * e,
                flash=0.20 * math.exp(-max(t - 295, 0) / 2.4))


BAT_REVEAL = [(293, (2.0, -0.9, 0.95)), (296, (2.8, -1.35, 1.9)), (301, (4.5, -1.55, 3.9)), (310, (5.3, -0.75, 5.25)),
              (330, (4.95, 0.35, 5.55)), (356, (5.2, 0.9, 5.75)), (392, (5.15, 1.5, 5.55)), (402, (4.7, 0.9, 5.65)),
              (412, (2.9, 1.1, 5.35)), (421, (0.6, 1.9, 5.45)), (432, (-2.7, 3.4, 6.05))]


def reveal_bat(t):
    p = curve(t, BAT_REVEAL)
    hit = 1 - smooth(300, 322, t)
    turn = smoother(394, 407, t)
    face_moth = norm((-0.88, -0.28, -0.20))
    face_flee = norm((-0.78, -0.45, 0.42))
    fwd = norm(lerp(face_moth, face_flee, turn))
    ph = float(curve(t, [(293, 1.2), (296, 1.34), (303, 1.5), (312, 2.5), (320, 3.75), (328, 5.05), (336, 6.4), (350, 8.55),
                         (370, 11.5), (392, 14.7), (404, 17.0), (418, 20.0), (432, 23.1)]))
    if t > 392.0:                                                   # fleeing: longer, readable strokes
        ph = 14.7 + (ph - 14.7) * (1.0 - 0.28 * smooth(392, 410, t))
    wing = BT.flap(ph % 1.0, 1.05, 0.12)
    open_ = smooth(392, 408, t)          # keep the low half of the stroke spread, so the wing never hangs like a cloth
    wing["elev"] += 0.34 * open_ * max(0.0, -math.cos(2 * math.pi * ph))
    if wing["hand"] < 0:
        wing["hand"] *= 1.0 - 0.65 * open_
    stun = dict(elev=1.02, hand=0.38, sweep=-0.34, fold=0.06, twist=0.22, billow=-0.09, droop=0.30, ripple=1.0)
    s = math.exp(-max(t - 301, 0) / 5.5) if t > 293 else 0.0
    for k in stun:
        wing[k] = wing.get(k, 0) * (1 - s) + stun[k] * s
    wl = dict(wing)
    wr = dict(wing)
    wl["elev"] += 0.22 * s + 0.09 * math.sin(t * 0.7) * (1 - turn)
    wr["elev"] -= 0.16 * s + 0.09 * math.sin(t * 0.7) * (1 - turn)
    pitch = float(curve(t, [(293, 0.15), (298, 1.15), (306, 0.95), (320, 0.72), (356, 0.66), (394, 0.62), (406, 0.20), (432, 0.12)]))
    roll = float(curve(t, [(293, -0.1), (299, 0.75), (308, 0.20), (322, -0.14), (340, 0.10), (360, -0.10), (394, 0.05), (404, -0.80), (416, -0.35), (432, -0.1)]))
    roll += 0.55 * smooth(402, 412, t)       # banked to the lens as it flees: both wings read against the eyes
    scream = float(curve(t, [(293, 1.05), (300, 0.50), (322, 0.35), (330, 0.45), (334, 1.12), (344, 0.95), (352, 0.55), (396, 0.60),
                             (400, 1.15), (412, 0.90), (432, 0.5)]))
    # wide eyes, ears flat to the skull
    fear = smooth(294, 298, t)
    head = (float(curve(t, [(293, 0.3), (300, -0.1), (330, 0.16), (394, 0.18), (402, -0.35), (414, 0.0)])),
            -pitch * 0.55 + 0.1, float(curve(t, [(293, -0.1), (300, 0.35), (330, -0.15), (432, 0.0)])))
    return dict(visible=True, pos=tup(p), fwd=tup(fwd), roll=roll, pitch=pitch, wing=wing, wing_L=wl, wing_R=wr, phase=ph,
                jaw=scream, head=head, ears=(0.62 * fear - 0.15 * smooth(398, 420, t), 0.10), angry=1.0 - fear * 1.0,
                leg_spread=0.9 * hit + 0.3, tuck=0.45 * hit, bob=-0.16 * math.cos(2 * math.pi * ph - 0.4), scale=1.15,
                eye_dim=float(curve(t, [(293, 0.9), (306, 0.34), (386, 0.34), (396, 0.46), (410, 0.28), (432, 0.24)])))


def reveal_fx(t, cp):
    # shockwave of light sweeping the whole forest, and the pool answering it
    age = (t - 294.3) / FPS
    if 0 < age < 1.5:
        rad = 52 * (1 - math.exp(-age * 2.0))
        cp["waves"].append(dict(origin=tup(MOTH_C), radius=float(rad), width=float(0.5 + rad * 0.07), color="#ffd08a",
                                amt=float(1.5 * math.exp(-age * 2.6)), fill=0.10, edge=1.3, detail=0.9))
    cp["ripples"] += [dict(x=0.0, y=-0.2, t0=294.6 / FPS, amp=0.055, speed=10.0, width=2.2, k=2.6, decay=0.75, life=4.5),
                      dict(x=0.0, y=-0.2, t0=297.5 / FPS, amp=0.022, speed=6.5, width=1.4, k=4.2, decay=0.8, life=4.0)]
    for i, p in enumerate(PULSES):
        a = (t - p) / FPS
        if 0 < a < 1.2:
            rad = 30 * (1 - math.exp(-a * 1.8))
            cp["waves"].append(dict(origin=tup(MOTH_C), radius=float(rad), width=float(0.35 + rad * 0.05), color="#ff9a6a",
                                    amt=float(0.62 * math.exp(-a * 2.8)), fill=0.05, edge=1.1, detail=0.8))
        cp["ripples"].append(dict(x=0.0, y=-0.2, t0=(p + 0.6) / FPS, amp=0.016, speed=7.0, width=1.1, k=5.0, decay=1.1, life=2.5))
    cp["particles"] += burst(t, 294.2, MOTH_C, 430, 61)
    cp["particles"] += burst(t, 294.2, MOTH_C, 120, 62, speed=(14, 34), life=(0.5, 1.4), size=(0.02, 0.07), drag=2.4)
    cp["particles"] += risers(t, 300, (0.0, -1.0, 0.0), 120, 63, a=smooth(300, 330, t))


def s_eyes(t, f):
    c = reveal_cam(t)
    k = math.exp(-max(t - 295, 0) / 6.0)
    c["pos"] = tup(np.array(c["pos"]) + shake(t, 0.07 * k, 9.0))
    st = state(t, cam=c, moth=display_moth(t), bat=reveal_bat(t), eyes=eyes_state(t), lights=reveal_lights(t))
    cp = st["comp"]
    reveal_fx(t, cp)
    cp["flash2d"] = 0.11 * math.exp(-max(t - 294.6, 0) / 2.0)
    cp["moth_glow"] = 0.55 + 0.4 * pulse_env(t)
    b = st["bat"]
    if 333 < t < 352:
        for j, t0 in enumerate((333.5, 336.5, 340.0, 344.0)):
            m0 = rig.mouth_world(reveal_bat(t0))
            r_, _ = ping(t, t0, m0, m0 + np.array((-3.0, -1.0, -0.6)), 0.42, color="#ffd9b0", life=7, strength=0.6, seed=90 + j,
                         grow=0.55, surf=False)
            cp["rings"] += r_
    cp["grade"] = dict(exposure=-0.04 + 0.08 * pulse(t, 294.4, 0.6, 5.0), sat=1.10, vignette=0.30, contrast=0.40,
                       lift=(0.010, 0.004, 0.024))
    cp["bloom"] = 0.62 + 0.22 * pulse(t, 294.4, 0.7, 6.0) + 0.14 * pulse_env(t)
    cp["fog"] = dict(density=0.008, height=6.0, uniform=0.0016)
    return st


# ================================================================== S7  flight
def s_flight(t, f):
    bat = reveal_bat(t)
    bp = np.array(bat["pos"])
    pos = curve(t, [(391, (3.35, -7.6, 2.05)), (404, (3.55, -7.45, 2.10)), (432, (3.15, -7.9, 2.25))])
    follow = curve(t - 2.5, [(380, (5.4, 1.2, 4.95)), (398, (5.4, 1.2, 4.95)), (408, (4.1, 0.9, 4.95)), (418, (2.1, 1.0, 4.85)),
                             (432, (-0.1, 1.6, 4.95)), (440, (-0.1, 1.6, 4.95))])
    c = cam(pos, follow, 37, fstop=0.75, focus=float(np.linalg.norm(bp - pos)),
            roll=float(curve(t, [(391, 0.09), (404, 0.05), (420, -0.14), (432, -0.18)])))
    c["pos"] = tup(np.array(c["pos"]) + shake(t, 0.025 * math.exp(-abs(t - 400) / 6), 4.0))
    e = eyes_state(t)
    track = smoother(401, 424, t)
    e["px"] = float(lerp(e["px"], -0.115, track))
    e["pz"] = float(lerp(e["pz"], 0.060, track))
    e["ps"] = 0.70 + 0.05 * math.sin(t * 0.18)
    e["lid"] = float(curve(t, [(391, 2.0), (406, 1.42), (420, 1.30), (432, 1.45)]))
    lt = reveal_lights(t)
    lt["fill_pos"] = ((0.9, -4.8, 4.0), (10.5, -3.4, 0.2))
    lt["fill"] = 0.34
    lt["glow"] = 0.8
    st = state(t, cam=c, moth=display_moth(t), bat=bat, eyes=e, lights=lt)
    st["shutter"] = 0.30
    cp = st["comp"]
    reveal_fx(t, cp)
    for j, t0 in enumerate((398.5, 401.0, 403.8, 407.0)):
        m0 = rig.mouth_world(reveal_bat(t0))
        r_, _ = ping(t, t0, m0, m0 + np.array((-2.0, -1.8, 0.3 * (j % 2))), 0.40, color="#ffe2c0", life=7, strength=0.7,
                     seed=110 + j, grow=0.55, surf=False)
        cp["rings"] += r_
    # light tears after the fleeing wings
    tail = []
    if t > 403:
        for side in (1, -1):
            pts = []
            for k in range(40):
                bb = reveal_bat(t - k * 0.22)
                # a point just inside each wing, free of the beat, so the ribbon streams smoothly
                swing = 0.16 * math.sin((t - k * 0.22) * 0.75 + side)
                pts.append(tup(rig.bat_point(bb, (-0.35 - k * 0.012, 1.65 * side, 0.15 + swing))))
            a_ = smooth(403, 410, t)
            col = "#ff8a4a" if side > 0 else "#ff3a78"
            tail.append(dict(pts=pts, width=0.17, color=col, alpha=0.20 * a_, seed=side + 3, dry=0.55, taper=(0.12, 0.85)))
            tail.append(dict(pts=pts, width=0.045, color=col, alpha=0.50 * a_, seed=side + 9, dry=0.30, taper=(0.10, 0.85)))
            tail.append(dict(pts=pts[:24], width=0.014, color="#fff0d8", alpha=0.65 * a_, seed=side + 15, dry=0.10,
                             taper=(0.15, 0.85)))
    cp["strokes"] = tail
    sp = smooth(402, 412, t)
    if sp > 0:
        cp["speed"] = dict(amt=0.30 * sp, seed=int(f // 2), focus=tup(bp), n=46, color="#ffbe86", len=0.8)
    cp["moth_glow"] = 0.5
    cp["grade"] = dict(exposure=-0.06, sat=1.10, vignette=0.34, contrast=0.40, lift=(0.010, 0.004, 0.024))
    cp["bloom"] = 0.70
    cp["fog"] = dict(density=0.008, height=6.0, uniform=0.0016)
    return st


# ================================================================== S8  fold
def fold_amounts(t):
    pf = float(curve(t, [(431, 1.0), (437, 1.07), (442, 0.92), (449, 0.38), (455, 0.03), (458, -0.012), (463, 0.004), (468, 0.0)]))
    ph = float(curve(t, [(431, 1.0), (438, 1.05), (445, 0.90), (452, 0.40), (459, 0.02), (462, -0.008), (468, 0.0)]))
    return pf, ph


def s_fold(t, f):
    pf, ph = fold_amounts(t)
    a, b = fold_amounts(t - 0.8), fold_amounts(t + 0.2)
    vel = b[0] - a[0]
    fore, hind = wing_state(pf, ph, flex_f=float(np.clip(-vel * 0.9, -0.16, 0.16)), flex_h=float(np.clip(-vel * 0.6, -0.1, 0.1)))
    fore["elev"] += 7.0 * D * math.sin(math.pi * clamp01(pf))
    out = 1 - clamp01(ph)
    moth = dict(fore=fore, hind=hind, ant=antennae(t, mix5(ANT_SHOW, ANT_REST, smooth(444, 462, t)), 0.45),
                body_dz=0.045 * (1 - out) - 0.010 * pulse(t, 456, 1.2, 4.0) * 2, body_pitch=-0.02 * (1 - out),
                emit=float(np.clip(1.15 * (1 - smooth(450, 459, t)), 0, 1.2)),
                abd_curl=-0.12 * (1 - out), abd_breathe=0.012 * math.sin(t * 0.3) * out)
    pos = curve(t, [(433, (0.37, -5.45, 0.42)), (468, (0.24, -4.95, 0.30))])
    c = cam(pos, MOTH_C + (0.0, 0.0, 0.13), 51, fstop=0.62, focus=float(np.linalg.norm(MOTH_C - pos)))
    close = smoother(437, 456, t)
    e = eyes_state(380)
    e.update(draw=int((t - 294) // 2), lid=float(curve(t, [(433, 2.0), (437, 2.0), (443, 1.25), (449, 0.62), (454, 0.20), (457, 0.0)])),
             grow=1.0 - 0.34 * ease_in(444, 460, t), wing=1.0 - smooth(440, 454, t), wing_sx=1.0 - 0.72 * ease_in(437, 458, t),
             wing_sz=1.0 - 0.55 * ease_in(437, 458, t), pulse=0.0, px=0.0, pz=float(-0.03 * (1 - close)),
             ps=0.78 + 0.30 * close, light=0.74 * (1 - close), rays=0.2 * (1 - close), warm_bg=0.6 * (1 - close),
             amt=1.0 - smooth(455.5, 459.5, t), gain=1.10, wing_gain=1.05)
    k = 1 - smoother(438, 458, t)
    st = state(t, cam=c, moth=moth, eyes=e,
               lights=dict(moon=1.0 - 0.48 * k, rim_dir=(0.65, 0.55, 0.5), eyes=0.62 * k, eye_amt=1.0, fill=0.22 * k,
                           glow=0.95 * k + 0.12 * (1 - k) * (1 - smooth(456, 466, t)), moth_self=0.55 * k, flash=0.0,
                           moth_cold=0.30 * smooth(452, 468, t)))
    cp = st["comp"]
    cp["moth_glow"] = 0.55 * k
    cp["particles"] = burst(t, 294.2, MOTH_C, 430, 61) + risers(t, 300, (0.0, -1.0, 0.0), 120, 63, a=k)
    cp["particles"] += falling(t)
    cp["particles"] += motes(t, (0.2, -0.9, 0.3), (2.2, 1.2, 1.3), 40, 81, a=0.45 * (1 - k), size=0.0065)
    cp["ripples"] = []
    cp["beam"] = dict(to=tup(MOTH_C), amt=0.42 * smooth(452, 468, t), width=0.6)
    cp["grade"] = dict(exposure=-0.06 * k + 0.10 * (1 - k), sat=1.10 * k + 0.97 * (1 - k), vignette=0.34 + 0.06 * (1 - k),
                       contrast=0.38)
    cp["bloom"] = 0.7 + 0.2 * (1 - k)
    if k > 0.2:
        cp["fog"] = dict(density=0.008 + 0.0025 * (1 - k), height=6.0, uniform=0.0016 + 0.0006 * (1 - k))
    return st


def falling(t, n=75):
    """the last warm things in the film: shed motes of light settling"""
    if t < 446:
        return []
    r = _rs(91, n, 8)
    out = []
    for i in range(n):
        t0 = 446 + r[i, 0] * 20
        age = (t - t0) / FPS
        if age <= 0:
            continue
        life = 1.4 + 2.0 * r[i, 1]
        if age > life:
            continue
        p = MOTH_C + np.array([(r[i, 2] - 0.5) * 2.6, (r[i, 3] - 0.65) * 1.4, (r[i, 4] - 0.25) * 1.5])
        p = p + np.array([0.12 * math.sin(age * 2.4 + i), 0.0, -age * (0.18 + 0.3 * r[i, 5])])
        a = min(1.0, age / 0.25) * (1 - age / life) ** 0.8 * (0.7 + 0.3 * math.sin(age * 9 + i))
        out.append(dict(p=tup(p), v=(0, 0, -0.012), size=float(0.0055 + 0.011 * r[i, 6] ** 3),
                        color=EMBER_COLS[int(r[i, 7] * 4) % 4], a=float(max(a, 0)), gain=1.7, seed=i, ang=1.57))
    return out


# ================================================================== S9  small again
def s_small(t, f):
    pos = curve(t, [(469, (0.12, -8.8, 0.24)), (498, (0.38, -13.4, 0.54)), (528, (0.48, -15.8, 0.70))])
    tgt = curve(t, [(469, (0.0, -0.05, 0.08)), (498, (0.03, 0.0, 0.30)), (528, (0.04, 0.0, 0.40))])
    c = cam(pos, tgt, 37, fstop=0.85, focus=float(np.linalg.norm(MOTH_C - pos)))
    moth = moth_base(t, live=0.7)
    shiver = math.exp(-((t - 479) / 3.2) ** 2)
    moth["body_roll"] = 0.075 * math.sin((t - 479) * 1.9) * shiver
    moth["abd_breathe"] = 0.016 * math.sin(t / FPS * 5.2) + 0.09 * shiver
    tw = pulse(t, 486, 1.0, 4.5) + 0.8 * pulse(t, 509, 1.0, 5.0)
    a = list(moth["ant"])
    a[1] += 0.42 * tw
    a[0] += 0.14 * tw
    moth["ant"] = tuple(a)
    # one small wink of gold from under the wing
    wink = math.exp(-((t - 514.5) / 2.0) ** 2)
    moth["fore"] = dict(moth["fore"])
    moth["fore"]["elev"] += 7.0 * D * wink
    moth["fore"]["yaw"] += 9.0 * D * wink
    moth["hind"] = dict(moth["hind"])
    moth["hind"]["fold"] = 1.0 - 0.50 * wink
    moth["emit"] = 1.1 * wink
    st = state(t, cam=c, moth=moth, lights=dict(moon=1.0, rim_dir=(0.6, 0.6, 0.5), eyes=0.0, glow=0.07 * wink, eye_amt=1.0,
                                                  fill=0.0, moth_self=0.05 * wink, moth_cold=0.36))
    cp = st["comp"]
    cp["particles"] = falling(t) + motes(t, (0.6, -2.5, 1.2), (3.6, 3.5, 2.6), 70, 11, a=0.40, size=0.015)
    cp["particles"] += motes(t, (0, -7, 2.6), (9, 5, 4), 45, 12, a=0.2, size=0.013)
    cp["ripples"] = [dict(x=-1.6, y=-4.0, t0=476 / FPS, amp=0.011, speed=2.0, width=0.55, k=9.0, decay=0.7, life=4.0)]
    cp["beam"] = dict(to=tup(MOTH_C), amt=0.80, width=0.85)
    cp["glows"] = [dict(pos=tup(MOTH_C + (-0.1, -0.35, 0.2)), color="#4f8fd0", amt=0.006, eps=0.16),
                   dict(pos=tup(MOTH_C + (-0.15, -0.3, 0.2)), color="#ffb347", amt=0.007 * wink, eps=0.14)]
    cp["title"] = dict(a=smooth(492, 497, t), reveal=smooth(492, 511, t), y=0.80, width=0.34)
    cp["grade"] = dict(sat=0.96, vignette=0.36, exposure=0.07, fade=1.0 - smooth(519.0, 528.0, t))
    cp["bloom"] = 0.9
    return st


SHOT_FN = dict(alone=s_alone, listening=s_listening, hunter=s_hunter, dive=s_dive, last=s_last, snap=s_snap,
               eyes=s_eyes, flight=s_flight, fold=s_fold, small=s_small)


def evaluate(t, f=None):
    if f is None:
        f = int(round(t))
    name, a, b = shot_of(f)
    return SHOT_FN[name](float(t), f)


def meta(s, stage):
    m = dict(s.get("comp", {}))
    m["time"] = s["time"]
    m["water"] = s.get("water", True)
    m["eyes"] = s["eyes"]
    m["moon_amt"] = s["lights"].get("moon", 1.0)
    p = stage.moth.world((0.0, -0.12, 0.12))
    m["points"] = {"moth": [p.x, p.y, p.z]}
    c = s["cam"]
    # soften the painted distance to agree with the lens on the 3-D foreground
    if c.get("fstop"):
        ap = c["lens"] / 1000.0 / c["fstop"]
        far = 105.0
        r = ap * 0.5 * abs(far - c["focus"]) / (far * c["focus"]) * (c["lens"] / 36.0 * 2048)
        m["bg_blur"] = float(min(r * 0.8, 26.0))
    return m
