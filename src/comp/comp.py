"""WINGSPAN compositor: painted backdrop, eyes of light, water, lit air, 2-D effects, grade.

usage: python comp.py RENDERDIR OUTDIR [first last] [--jobs N]"""
import sys, os, json, math, time
import numpy as np
import cv2
import OpenEXR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo import world as W
from geo.common import norm
from geo.common import fbm3
from comp import fx as FX

ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "assets")
cv2.setNumThreads(2)


def s2l(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.clip(c, 0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def l2s(c):
    c = np.clip(c, 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def hexl(h):
    h = h.lstrip("#")
    return s2l(np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32))


_cache = {}


def load_rgba(rel, premul=True):
    """-> linear premultiplied float32, row 0 = top"""
    if rel not in _cache:
        im = cv2.imread(os.path.join(ASSETS, rel), cv2.IMREAD_UNCHANGED)
        assert im is not None, rel
        im = im.astype(np.float32) / 255.0
        if im.shape[2] == 3:
            im = np.dstack([im, np.ones(im.shape[:2], np.float32)])
        rgb = s2l(im[..., 2::-1])
        a = im[..., 3:4]
        if premul:
            rgb = rgb * a
        _cache[rel] = np.concatenate([rgb, a], -1).astype(np.float32)
    return _cache[rel]


_mips = {}


def mip(rel, level):
    if level <= 0:
        return load_rgba(rel)
    key = (rel, level)
    if key not in _mips:
        base = mip(rel, level - 1)
        _mips[key] = cv2.resize(base, (max(base.shape[1] // 2, 1), max(base.shape[0] // 2, 1)), interpolation=cv2.INTER_AREA)
    return _mips[key]


# ------------------------------------------------------------------ camera
class Camera:
    def __init__(self, meta, res, mirror=False):
        self.W, self.H = res
        M = np.array(meta["matrix"], float)
        o = M[:3, 3].copy()
        R = M[:3, :3].copy()
        if mirror:
            o[2] = 2 * W.WATER_Z - o[2]
            F = np.diag([1.0, 1.0, -1.0])
            R = F @ R
        self.o, self.R = o, R
        self.f = meta["lens"] / meta["sensor"] * self.W
        self.cx = self.W / 2 - meta.get("shift_x", 0.0) * self.W
        self.cy = self.H / 2 + meta.get("shift_y", 0.0) * self.W
        self._rays = None

    def rays(self):
        if self._rays is None:
            i = np.arange(self.W, dtype=np.float32) + 0.5
            j = np.arange(self.H, dtype=np.float32) + 0.5
            x, y = np.meshgrid((i - self.cx) / self.f, (self.cy - j) / self.f)
            d = np.stack([x, y, -np.ones_like(x)], -1) @ self.R.T.astype(np.float32)
            n = np.linalg.norm(d, axis=-1, keepdims=True)
            self._rays = (d / n).astype(np.float32), n[..., 0]
        return self._rays

    def project(self, P):
        """world (N,3) -> (N,2) pixels, (N,) depth along view axis"""
        q = (np.atleast_2d(P) - self.o) @ np.linalg.inv(self.R).T
        z = -q[:, 2]
        zz = np.where(np.abs(z) < 1e-5, 1e-5, z)
        u = self.cx + q[:, 0] / zz * self.f
        v = self.cy - q[:, 1] / zz * self.f
        return np.stack([u, v], 1), z


def plane_warp(cam, rel, x0, x1, z0, z1, y, tex=None):
    """warp a vertical card (constant y) into the camera. tex: premultiplied linear RGBA (row0=top)"""
    corners = np.array([(x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0)], float)
    px, z = cam.project(corners)
    if np.any(z < 0.2):
        return None
    scr = max(np.linalg.norm(px[1] - px[0]), np.linalg.norm(px[2] - px[3]))
    if tex is None:
        full = load_rgba(rel)
        lvl = max(0, int(math.floor(math.log2(max(full.shape[1] / max(scr, 1.0), 1.0)) + 0.25)))
        tex = mip(rel, min(lvl, 5))
    h, w = tex.shape[:2]
    src = np.array([(0, 0), (w, 0), (w, h), (0, h)], np.float32)
    Hm = cv2.getPerspectiveTransform(src, (px - 0.5).astype(np.float32))
    return cv2.warpPerspective(tex, Hm, (cam.W, cam.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)


def sky_layer(cam):
    d, _ = cam.rays()
    az = np.degrees(np.arctan2(d[..., 0], d[..., 1]))
    el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    tex = load_rgba("bg/sky.png")
    h, w = tex.shape[:2]
    scr_ppd = cam.f * math.pi / 180
    lvl = max(0, int(math.floor(math.log2(max((w / (W.AZ1 - W.AZ0)) / scr_ppd, 1.0)) + 0.35)))
    tex = mip("bg/sky.png", lvl)
    h, w = tex.shape[:2]
    mx = ((az - W.AZ0) / (W.AZ1 - W.AZ0) * w - 0.5).astype(np.float32)
    my = ((W.EL1 - el) / (W.EL1 - W.EL0) * h - 0.5).astype(np.float32)
    return cv2.remap(tex, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[..., :3].copy()


def over(base, layer, mask=None, gain=1.0):
    """base rgb; layer premultiplied rgba"""
    if layer is None:
        return base
    if mask is not None:
        layer = layer * mask[..., None]
    base *= (1.0 - layer[..., 3:4])
    base += layer[..., :3] * gain
    return base


# ------------------------------------------------------------------ the eyes
_closed = {}


def closed_lid(U, V, draw):
    """the shut eye, as a drawing: one heavy lid line and a fringe of lashes thrown down from it"""
    key = (U.shape, int(draw) % 4)
    if key not in _closed:
        rng = np.random.default_rng(300 + key[1])
        wob = 0.008 * np.sin(U * 17 + key[1] * 2)
        cr = -0.13 + 0.22 * U ** 2 + wob
        taper = np.clip(1.0 - (np.abs(U) / 1.22) ** 4, 0, 1)
        line = np.exp(-((V - cr) / (0.012 + 0.046 * taper)) ** 2) * (np.abs(U) < 1.22) * taper ** 0.35
        shade = np.exp(-((V - cr - 0.11) / 0.022) ** 2) * (np.abs(U) < 1.1) * taper
        col = line[..., None] * hexl("#fff0c4") * 0.95 + shade[..., None] * hexl("#ff4a6a") * 0.55
        for i in range(13):
            u0 = -1.02 + i * 0.17 + rng.normal(0, 0.018)
            p0 = np.array([u0, -0.13 + 0.22 * u0 ** 2])
            length = (0.50 - 0.15 * abs(u0)) * rng.uniform(0.8, 1.2)
            direction = norm(np.array([u0 * 0.62 + rng.normal(0, 0.06), -1.0]))
            bend = np.array([np.sign(u0 + 1e-6) * 0.07, 0.045])
            prev = p0
            for j in range(1, 7):
                t = j / 6.0
                cur = p0 + direction * length * t + bend * t * t
                seg = cur - prev
                h = np.clip(((U - prev[0]) * seg[0] + (V - prev[1]) * seg[1]) / max(float(seg @ seg), 1e-9), 0, 1)
                dist = np.hypot(U - prev[0] - seg[0] * h, V - prev[1] - seg[1] * h)
                w = 0.050 * (1 - t) + 0.009
                m = np.clip((w - dist) / 0.010 + 0.5, 0, 1)
                c = hexl("#ffd27a") * (1 - t) + hexl("#ff3a6e") * t
                col = np.maximum(col, m[..., None] * c * 0.92)
                prev = cur
        mark = np.clip(col.max(-1) * 2.0, 0, 1).astype(np.float32)
        px = U.shape[0] / (2 * W.EHALF)                         # texels per unit
        k = int(0.05 * px) | 1
        back = cv2.GaussianBlur(cv2.dilate(mark, np.ones((k, k), np.uint8)), (0, 0), 0.022 * px)
        _closed[key] = (col.astype(np.float32), np.clip(back, 0, 1).astype(np.float32), mark)
    return _closed[key]


def eye_textures(E):
    """build this frame's eye cards in texture space (lids, gaze) -> list of (tex, x0,x1,z0,z1, y, gain)"""
    out = []
    if E["amt"] <= 0.001:
        return out
    d = int(E["draw"]) % W.NDRAW
    root = np.array([0.0, W.ROOT_Z])
    # wings
    wa = E.get("wing", 1.0)
    if wa > 0.001:
        gx, gz = E.get("wing_sx", 1.0), E.get("wing_sz", 1.0)
        tex = load_rgba(f"eyes/wing_{(d + 7) % W.NDRAW:02d}.png")
        out.append(("wing", tex * (wa * E["amt"]), root[0] + (W.WX0 - root[0]) * gx, root[0] + (W.WX1 - root[0]) * gx,
                    root[1] + (W.WZ0 - root[1]) * gz, root[1] + (W.WZ1 - root[1]) * gz, W.EYE_Y + 0.5,
                    E.get("wing_gain", 1.35)))
    grow = E.get("grow", 1.0)
    if grow <= 0.001:
        return out
    ring = mip(f"eyes/eye_{d:02d}.png", 1)
    n = ring.shape[0]
    g = ((np.arange(n) + 0.5) / n - 0.5) * 2 * W.EHALF
    U, V = np.meshgrid(g, -g)            # v up
    lid = E.get("lid", 2.0)
    mask = None
    edge = None
    drawn = None
    if lid < 1.9:
        # almond lids: upper opens a little faster than lower
        wob = 0.022 * np.sin(U * 11 + d) + 0.014 * np.sin(U * 27 - d * 2)
        shut = float(np.clip((0.55 - lid) / 0.5, 0.0, 1.0))
        crease = shut * (-0.13 + 0.22 * U ** 2)                 # closing lids settle into one curved line
        up = lid * (1.08 - 0.30 * U ** 2) + wob + crease
        lo = -lid * (0.92 - 0.34 * U ** 2) + wob + crease
        soft = 0.018
        mask = (np.clip((up - V) / soft + 0.5, 0, 1) * np.clip((V - lo) / soft + 0.5, 0, 1)).astype(np.float32)
        r = np.hypot(U, V)
        env = np.clip((1.45 - r) / 0.35, 0, 1)
        k = np.exp(-((V - up) / 0.030) ** 2) + 0.7 * np.exp(-((V - lo) / 0.022) ** 2)
        k2 = np.exp(-((V - up - 0.07) / 0.016) ** 2) * 0.6
        fade = np.clip(lid * 6, 0, 1) * np.clip((1.9 - lid) * 1.6, 0, 1)
        edge = (np.clip(k, 0, 1)[..., None] * hexl("#fff0c0") + k2[..., None] * hexl("#ff4a6a"))
        edge = (edge * (env * fade)[..., None]).astype(np.float32)
        drawn = (closed_lid(U, V, d), shut) if shut > 0.01 else None
    root3 = np.array([0.0, W.ROOT_Z])
    R = W.EYE_R * grow * (1.0 + E.get("pulse", 0.0))
    for side in (-1, 1):
        c = root3 + (np.array([W.EYE_X * side, W.EYE_Z]) - root3) * grow
        t = ring if side > 0 else ring[:, ::-1]
        t = t.copy()
        # pupil and catch-light painted into the ring card so lids cut all of them together
        px, pz = E.get("px", 0.0), E.get("pz", 0.0)
        ps = E.get("ps", 1.0)
        for rel, gain, off, sc, flip in (("eyes/pupil.png", E.get("pupil_gain", 1.0), (px, pz), ps, False),
                                         ("eyes/catch.png", E.get("catch_gain", 2.6), (px * 0.35, pz * 0.35), 1.0, side < 0)):
            src = mip(rel, 0)
            if flip:
                src = src[:, ::-1]
            m = src.shape[0]
            # map source px -> ring-card px
            k = (W.PHALF * 2 * sc) / m / (W.EHALF * 2) * n
            tx = (off[0] / (W.EHALF * 2) + 0.5) * n - k * m / 2
            ty = (-off[1] / (W.EHALF * 2) + 0.5) * n - k * m / 2
            A = np.array([[k, 0, tx], [0, k, ty]], np.float32)
            lay = cv2.warpAffine(np.ascontiguousarray(src), A, (n, n), flags=cv2.INTER_LINEAR if k > 0.7 else cv2.INTER_AREA)
            if rel.endswith("catch.png"):
                t[..., :3] += lay[..., :3] * gain
                t[..., 3] = np.maximum(t[..., 3], lay[..., 3])
            else:
                t *= (1 - lay[..., 3:4])
                t[..., :3] += lay[..., :3] * gain
                t[..., 3] += lay[..., 3]
        if mask is not None:
            t *= mask[..., None]
            t[..., :3] += edge * 1.25
            t[..., 3] = np.clip(t[..., 3] + edge.max(-1) * 0.9, 0, 1)
        if drawn is not None:
            # the shut eye is drawn over a dark violet ground so it reads against its own blaze
            (col, back, mark), k_ = drawn
            b = back * 0.86 * k_
            t[..., :3] = t[..., :3] * (1 - b[..., None]) + hexl("#2a0630") * b[..., None]
            t[..., 3] = t[..., 3] * (1 - b) + b
            m = mark * k_
            t[..., :3] = t[..., :3] * (1 - m[..., None]) + col * k_
            t[..., 3] = np.maximum(t[..., 3], m)
        t *= E["amt"]
        h = R * W.EHALF
        out.append(("eye", t, c[0] - h, c[0] + h, c[1] - h, c[1] + h, W.EYE_Y, E.get("gain", 1.45)))
    return out


def backdrop(cam, meta, cards, water_clip=True):
    """sky + painted forest + eyes as seen by cam. returns rgb (linear) and eye-light layer."""
    d, _ = cam.rays()
    base = sky_layer(cam) * meta.get("sky_gain", 1.0)
    E = meta["eyes"]
    eyelight = np.zeros((cam.H, cam.W, 3), np.float32)
    items = [("layer", name, y) for name, y in W.LAYERS] + [("card", c, c[6]) for c in cards]
    items.sort(key=lambda t: -t[2])
    warm = E.get("warm_bg", 0.0)
    for kind, obj, y in items:
        mask = None
        if water_clip:
            dy = np.where(d[..., 1] > 1e-4, d[..., 1], 1e-4)
            hz = cam.o[2] + (y - cam.o[1]) / dy * d[..., 2]
            mask = np.clip((hz - W.WATER_Z) / 0.04 + 0.5, 0, 1).astype(np.float32)
        if kind == "layer":
            lay = plane_warp(cam, f"bg/{obj}.png", W.LX0, W.LX1, W.LZ0, W.LZ1, y)
            if lay is None:
                continue
            if mask is not None:
                lay = lay * mask[..., None]
            a = lay[..., 3:4]
            col = lay[..., :3] * meta.get("bg_gain", 1.0)
            if warm > 0:
                # the distant forest catches the eyes' light
                lum = col @ np.array([0.25, 0.6, 0.15], np.float32)
                fall = np.exp(-((150.0 - y) / 95.0) * 0.3)
                tint = lum[..., None] * hexl("#ff5a6a") * 3.4 + a * hexl("#22062c") * 0.35
                col = col * (1 - 0.65 * warm) + tint * warm * fall
            base *= (1 - a)
            base += col
            eyelight *= (1 - a)
        else:
            _, tex, x0, x1, z0, z1, yy, gain = obj
            scr = plane_warp(cam, None, x0, x1, z0, z1, yy, tex=_downfit(cam, tex, x0, x1, z0, z1, yy))
            if scr is None:
                continue
            if mask is not None:
                scr = scr * mask[..., None]
            over(base, scr, None, gain)
            eyelight *= (1 - scr[..., 3:4])
            eyelight += scr[..., :3] * gain
    return base, eyelight


def _downfit(cam, tex, x0, x1, z0, z1, y):
    px, z = cam.project(np.array([(x0, y, z1), (x1, y, z1)]))
    scr = max(np.linalg.norm(px[1] - px[0]), 1.0)
    while tex.shape[1] > scr * 1.8 and tex.shape[1] > 128:
        tex = cv2.resize(tex, (tex.shape[1] // 2, tex.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return tex


# ------------------------------------------------------------------ water
def water_normals(cam, meta, tmap, hit):
    """gradient (dh/dx, dh/dy) of the painted pool at world hit points"""
    x, y = hit[..., 0], hit[..., 1]
    t = meta["time"]
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    for fx_, fy_, sp, amp, ph in ((0.55, 1.9, 0.9, 0.010, 0.0), (1.3, 2.8, 1.4, 0.006, 2.1), (-0.35, 1.2, 0.6, 0.009, 4.4),
                                  (2.2, -4.1, 2.1, 0.0035, 1.2)):
        arg = x * fx_ + y * fy_ + t * sp + ph + 1.7 * np.sin(x * 0.17 + y * 0.23 + ph)
        c = np.cos(arg)
        gx += amp * c * fx_
        gy += amp * c * fy_
    for r in meta.get("ripples", []):
        age = t - r["t0"]
        if age <= 0 or age > r.get("life", 4.0):
            continue
        dx, dy = x - r["x"], y - r["y"]
        rad = np.sqrt(dx * dx + dy * dy) + 1e-3
        s = rad - r.get("speed", 6.0) * age
        win = np.exp(-(s / r.get("width", 1.6)) ** 2)
        k = r.get("k", 4.0)
        amp = r["amp"] * math.exp(-age * r.get("decay", 0.8)) / (1 + rad * 0.03)
        dh = amp * k * np.cos(s * k) * win
        gx += dh * dx / rad
        gy += dh * dy / rad
    return gx, gy


def water_layer(cam, meta, refl_bg, refl_fg):
    """returns colour for pool pixels and the mask where rays meet water"""
    d, nlen = cam.rays()
    below = d[..., 2] < -1e-4
    t = np.where(below, (W.WATER_Z - cam.o[2]) / np.minimum(d[..., 2], -1e-4), 1e6).astype(np.float32)
    hit = cam.o.astype(np.float32) + d * t[..., None]
    gx, gy = water_normals(cam, meta, t, hit)
    refl = refl_bg.copy()
    if refl_fg is not None:
        fg = refl_fg
        if fg.shape[:2] != refl.shape[:2]:
            fg = cv2.resize(fg, (cam.W, cam.H), interpolation=cv2.INTER_LINEAR)
        refl = refl * (1 - fg[..., 3:4]) + fg[..., :3]
    # displace the mirror image: slopes toward the camera stretch it vertically
    ii, jj = np.meshgrid(np.arange(cam.W, dtype=np.float32), np.arange(cam.H, dtype=np.float32))
    k = cam.f
    fall = 1.0 / (1.0 + t * 0.012)
    stroke = load_rgba("bg/water.png")
    sx0, sx1, sy0, sy1 = -70.0, 70.0, -30.0, 90.0
    mx = ((hit[..., 0] - sx0) / (sx1 - sx0) * stroke.shape[1]).astype(np.float32)
    my = ((sy1 - hit[..., 1]) / (sy1 - sy0) * stroke.shape[0]).astype(np.float32)
    st = cv2.remap(stroke, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    brush_dx = (st[..., 0] - 0.214) * 1.0
    brush_dy = (st[..., 1] - 0.214) * 1.0
    du = np.clip((gx + brush_dx * 0.020) * k * 0.20 * fall, -60, 60).astype(np.float32)
    dv = np.clip((gy + brush_dy * 0.085) * k * 0.55 * fall, -90, 90).astype(np.float32)
    du[~below] = 0
    dv[~below] = 0
    r = cv2.remap(refl, ii + du, jj + dv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    r = (r + cv2.remap(refl, ii + du * 0.6, jj + dv * 1.5 + 2.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)) * 0.5
    cos = np.clip(-d[..., 2], 0, 1)
    F = (0.30 + 0.62 * (1 - cos) ** 3)[..., None]
    deep = hexl("#030b16")
    col = deep * (1 - F) + r * F
    shade = 0.80 + 0.9 * st[..., 2:3]
    col *= shade.astype(np.float32)
    # thin lit edges riding the ripple slopes
    slope = np.clip((np.abs(gy) - 0.028) * 14, 0, 1)[..., None]
    lum = r.max(-1)[..., None]
    col += slope * (r * 0.55 + hexl("#1e4a6a") * 0.06) * np.clip(lum * 6 + 0.3, 0, 1)
    return col.astype(np.float32), below, t


# ------------------------------------------------------------------ air
def ray_light(cam, d, D, L, eps=2.5):
    """closed-form single scattering of a point light along each ray up to distance D"""
    v = (np.asarray(L, np.float32) - cam.o.astype(np.float32))
    tc = d @ v
    h = np.sqrt(np.maximum(v @ v - tc * tc, 0) + eps * eps)
    return (np.arctan((D - tc) / h) - np.arctan(-tc / h)) / h


def fog_params(meta):
    return meta.get("fog", {"density": 0.0105, "height": 6.0})


def apply_fog(cam, meta, rgb, alpha, D):
    """rgb premultiplied by alpha; D distance along the ray"""
    d, _ = cam.rays()
    fp = fog_params(meta)
    H = fp["height"]
    z0 = cam.o[2] - W.WATER_Z
    dz = d[..., 2]
    base = fp["density"] * math.exp(-max(z0, 0) / H)
    k = dz / H
    k = np.where(np.abs(k) < 1e-4, 1e-4, k)
    Dc = np.minimum(D, 400)
    tau = base * (1 - np.exp(-np.clip(Dc * k, -6, 30))) / k + fp.get("uniform", 0.0022) * Dc
    T = np.exp(-np.maximum(tau, 0))[..., None].astype(np.float32)
    md = W.moon_dir().astype(np.float32)
    m = np.clip(d @ md, 0, 1)[..., None]
    col = hexl("#0d2036") + hexl("#2c5a80") * (m ** 6) * 0.9
    col = col * meta.get("moon_amt", 1.0)
    E = meta["eyes"]
    if E.get("light", 0) > 0:
        col = col + hexl("#3c0a30") * (0.30 * E["light"])
    return rgb * T + col * (1 - T) * alpha[..., None]


def scatter(cam, meta, D):
    d, _ = cam.rays()
    E = meta["eyes"]
    add = np.zeros((cam.H, cam.W, 3), np.float32)
    lt = E.get("light", 0.0)
    grow = max(E.get("grow", 1.0), 0.05)
    if lt > 0.001:
        for side, col in ((-1, hexl("#ff5a28")), (1, hexl("#ff2e6e"))):
            c = np.array([W.EYE_X * side * grow, W.EYE_Y - 3, W.ROOT_Z + (W.EYE_Z - W.ROOT_Z) * grow])
            add += col * (ray_light(cam, d, D, c, 7.0) * 0.055 * lt)[..., None]
    mg = meta.get("moth_glow", 0.0)
    if mg > 0.001:
        p = np.array(meta["points"]["moth"])
        add += hexl("#ffb050") * (ray_light(cam, d, D, p, 0.55) * 0.045 * mg)[..., None]
    for g in meta.get("glows", []):
        add += hexl(g["color"]) * (ray_light(cam, d, D, g["pos"], g.get("eps", 1.0)) * g["amt"])[..., None]
    return add.astype(np.float32)


def god_rays(cam, meta, source):
    """radial streaming of whatever eye light is not hidden by trunks"""
    E = meta["eyes"]
    amt = E.get("rays", 0.0)
    if amt <= 0.001:
        return None
    s = cv2.resize(source, (cam.W // 4, cam.H // 4), interpolation=cv2.INTER_AREA)
    s = np.maximum(s - 0.28, 0)
    grow = max(E.get("grow", 1.0), 0.05)
    total = np.zeros_like(s)
    for side in (-1, 1):
        c = np.array([W.EYE_X * side * grow, W.EYE_Y, W.ROOT_Z + (W.EYE_Z - W.ROOT_Z) * grow])
        p, z = cam.project(c[None])
        cx, cy = p[0] / 4
        gx = np.arange(s.shape[1], dtype=np.float32)
        half = np.clip(((gx - s.shape[1] / 2) * side) / (s.shape[1] * 0.12) + 0.5, 0, 1)[None, :, None]
        acc = s * half.astype(np.float32)
        for k in range(5):
            sc = 1.0 + 0.032 * (2 ** k)
            A = np.array([[sc, 0, cx * (1 - sc)], [0, sc, cy * (1 - sc)]], np.float32)
            acc = (acc + cv2.warpAffine(acc, A, (s.shape[1], s.shape[0]), flags=cv2.INTER_LINEAR)) * 0.5
        total += acc
    total = cv2.GaussianBlur(total, (0, 0), 1.2)
    return cv2.resize(total, (cam.W, cam.H), interpolation=cv2.INTER_CUBIC) * amt


def bloom(img, extra, meta):
    b = meta.get("bloom", 1.0)
    lum = img @ np.array([0.25, 0.6, 0.15], np.float32)
    k = np.clip((lum - 0.55) / 0.9, 0, 1)[..., None]
    src = img * k
    if extra is not None:
        src = src + extra
    acc = np.zeros_like(img)
    cur = src
    sizes = []
    for lvl, wt in enumerate((0.06, 0.09, 0.11, 0.13, 0.12, 0.10)):
        cur = cv2.resize(cur, (max(cur.shape[1] // 2, 2), max(cur.shape[0] // 2, 2)), interpolation=cv2.INTER_AREA)
        bl = cv2.GaussianBlur(cur, (0, 0), 1.6)
        acc += cv2.resize(bl, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR) * wt
    return img + acc * b


def disk_blur(img, r):
    if r < 0.6:
        return img
    f = 1
    while r / f > 9:
        f *= 2
    s = cv2.resize(img, (img.shape[1] // f, img.shape[0] // f), interpolation=cv2.INTER_AREA) if f > 1 else img
    rr = r / f
    n = int(math.ceil(rr)) * 2 + 1
    y, x = np.mgrid[-(n // 2):n // 2 + 1, -(n // 2):n // 2 + 1]
    k = np.clip(rr + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    k /= k.sum()
    s = cv2.filter2D(s, -1, k, borderType=cv2.BORDER_REPLICATE)
    if f > 1:
        s = cv2.GaussianBlur(s, (0, 0), 0.7)
        s = cv2.resize(s, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.maximum(s, 0)


def tonemap(x):
    k = 0.72
    over_ = np.maximum(x - k, 0)
    y = np.where(x < k, x, k + (1 - k) * (1 - np.exp(-over_ / (1 - k) * 0.85)))
    # hot cores bleach toward warm white, the way paint can't but light can
    peak = np.max(x, axis=-1, keepdims=True)
    w = np.clip((peak - 1.6) / 4.0, 0, 1) * 0.65
    return y * (1 - w) + np.minimum(peak, 1.0) * w


def air_depth(D, Z):
    """the depth pass is hard-edged while the lens softens alpha, so the soft fringe of anything out of
    focus would read as open sky and take a hard-edged coat of fog. Give the fringe its neighbour's depth."""
    valid = (Z < 900.0).astype(np.float32)
    if valid.all() or not valid.any():
        return cv2.GaussianBlur(D, (0, 0), 1.5)
    Dv = D * valid
    filled = D.copy()
    todo = valid < 0.5
    for s in (3.0, 9.0, 27.0):
        w = cv2.GaussianBlur(valid, (0, 0), s)
        n = cv2.GaussianBlur(Dv, (0, 0), s) / np.maximum(w, 1e-6)
        take = todo & (w > 0.004)
        filled[take] = n[take]
        todo &= ~take
    return cv2.GaussianBlur(filled.astype(np.float32), (0, 0), 2.5)


def read_exr(path):
    f = OpenEXR.File(path)
    ch = {}
    for p in f.parts:
        for name, c in p.channels.items():
            ch[name] = c.pixels
    out = {}
    for name, px in ch.items():
        key = name.replace("ViewLayer.", "")
        out[key] = np.asarray(px, np.float32)
    return out


def frame(rdir, odir, f):
    meta = json.load(open(os.path.join(rdir, "meta", f"{f:04d}.json")))
    ex = read_exr(os.path.join(rdir, "fg", f"{f:04d}.exr"))
    fg = ex["Combined"].copy()
    H, Wd = fg.shape[:2]
    res = (Wd, H)
    cam = Camera(meta["cam"], res)
    Z = ex.get("Depth.Z", ex.get("Depth"))
    d, nlen = cam.rays()
    D = np.minimum(Z * nlen, 1000.0).astype(np.float32)
    cards = eye_textures(meta["eyes"])
    base, eyelight = backdrop(cam, meta, cards)
    # pool
    if meta.get("water", True) and (d[..., 2] < 0).any():
        mcam = Camera(meta["cam"], res, mirror=True)
        refl_bg, _ = backdrop(mcam, meta, cards, water_clip=False)
        rpath = os.path.join(rdir, "rf", f"{f:04d}.exr")
        refl_fg = None
        if os.path.exists(rpath):
            rx = read_exr(rpath)
            rf = rx["Combined"][::-1].copy()
            if "Depth.Z" in rx:
                zz = rx["Depth.Z"][::-1]
                rcam = Camera(meta["cam"], (rf.shape[1], rf.shape[0]), mirror=True)
                _, nl = rcam.rays()
                rf = apply_fog(rcam, meta, rf[..., :3], rf[..., 3], np.minimum(zz * nl, 1000)).astype(np.float32), rf[..., 3]
                rf = np.dstack(rf).astype(np.float32)
            refl_fg = rf
        wcol, below, tw = water_layer(cam, meta, refl_bg, refl_fg)
        wcol = apply_fog(cam, meta, wcol, np.ones((H, Wd), np.float32), tw)
        # painted layers standing in front of the far shore keep covering the water
        wm = below.astype(np.float32)
        hz = cv2.GaussianBlur(wm, (0, 0), 0.8)
        cover = np.zeros((H, Wd), np.float32)
        for name, y in W.LAYERS:
            dy = np.where(d[..., 1] > 1e-4, d[..., 1], 1e-4)
            z_at = cam.o[2] + (y - cam.o[1]) / dy * d[..., 2]
            lay = plane_warp(cam, f"bg/{name}.png", W.LX0, W.LX1, W.LZ0, W.LZ1, y)
            if lay is not None:
                cover = np.maximum(cover, lay[..., 3] * np.clip((z_at - W.WATER_Z) / 0.05 + 0.5, 0, 1))
        for c in cards:
            _, tex, x0, x1, z0, z1, yy, gain = c
            scr = plane_warp(cam, None, x0, x1, z0, z1, yy, tex=_downfit(cam, tex, x0, x1, z0, z1, yy))
            if scr is not None:
                dy = np.where(d[..., 1] > 1e-4, d[..., 1], 1e-4)
                z_at = cam.o[2] + (yy - cam.o[1]) / dy * d[..., 2]
                cover = np.maximum(cover, scr[..., 3] * np.clip((z_at - W.WATER_Z) / 0.05 + 0.5, 0, 1))
        m = (hz * (1 - cover))[..., None]
        base = base * (1 - m) + wcol * m
        eyelight *= (1 - m)
    # lens: soften the painted distance to match the foreground's depth of field
    coc = meta.get("bg_blur", 0.0) * (Wd / 2048.0)
    base = disk_blur(base.astype(np.float32), coc)
    eyelight = disk_blur(eyelight, coc) if coc > 1 else eyelight
    # foreground in lit air
    a = np.clip(fg[..., 3], 0, 1)
    D = air_depth(D, Z)
    Dfg = np.where(a > 0.001, D, 400.0)
    frgb = apply_fog(cam, meta, fg[..., :3], a, Dfg).astype(np.float32)
    img = base * (1 - a[..., None]) + frgb
    Dall = np.where(a > 0.5, D, 260.0).astype(np.float32)
    # sonar and shock light that travels over surfaces
    hunter = None
    if "id" in ex:
        hunter = (np.abs(ex["id"][..., 0] - 2.0) < 0.45).astype(np.uint8)
        hunter = cv2.GaussianBlur(cv2.dilate(hunter, np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 1.5)
    img = FX.surface_waves(img, cam, meta, d, Dfg, a, hunter)
    air = scatter(cam, meta, Dall)
    img = img + air
    rays = god_rays(cam, meta, eyelight * (1 - a[..., None]))
    if rays is not None:
        img = img + rays
    glow = ex.get("glow")
    extra = None
    if glow is not None:
        extra = np.maximum(glow[..., :3] - 0.55, 0) * 0.55
    img, fxglow = FX.draw_world(img, cam, meta, Dfg, a)
    if fxglow is not None:
        extra = fxglow if extra is None else extra + fxglow
    img = bloom(img.astype(np.float32), extra, meta)
    img = FX.screen(img, cam, meta, a, ex)
    # grade
    g = meta.get("grade", {})
    img = img * (2.0 ** g.get("exposure", 0.0))
    img = tonemap(img)
    out = l2s(img)
    sat = g.get("sat", 1.04)
    lum = out @ np.array([0.25, 0.62, 0.13], np.float32)
    out = lum[..., None] + (out - lum[..., None]) * sat
    # deep, coloured blacks and a gentle filmic S
    lift = np.array(g.get("lift", (0.006, 0.008, 0.020)), np.float32)
    out = np.clip(out, 0, 1)
    out = out + (out * (1 - out)) * (out - 0.42) * g.get("contrast", 0.30)
    out = out * (1 - lift) + lift
    xx = (np.arange(Wd) - Wd / 2) / (Wd / 2)
    yy = (np.arange(H) - H / 2) / (Wd / 2)
    rr = xx[None, :] ** 2 + (yy[:, None] * 1.5) ** 2
    out *= (1 - g.get("vignette", 0.26) * np.clip(rr - 0.22, 0, 1.2) ** 1.25)[..., None]
    out = FX.titles(out.astype(np.float32), meta)
    out *= g.get("fade", 1.0)
    rng = np.random.default_rng(f + 17)
    dither = (rng.random((H, Wd, 1), np.float32) + rng.random((H, Wd, 1), np.float32) - 1.0)
    out = np.clip(out + dither / 300.0, 0, 1)          # triangular dither sized for the 8-bit delivery
    cv2.imwrite(os.path.join(odir, f"{f:04d}.png"), (out[..., ::-1] * 65535 + 0.5).astype(np.uint16),
                [cv2.IMWRITE_PNG_COMPRESSION, 1])


def main():
    rdir, odir = sys.argv[1], sys.argv[2]
    os.makedirs(odir, exist_ok=True)
    args = [a for a in sys.argv[3:] if not a.startswith("--")]
    jobs = 1
    if "--jobs" in sys.argv:
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1])
        args = [a for a in args if a != str(jobs)] if len(args) > 2 else args
    if len(args) >= 2:
        frames = list(range(int(args[0]), int(args[1]) + 1))
    else:
        frames = sorted(int(n[:-5]) for n in os.listdir(os.path.join(rdir, "meta")) if n.endswith(".json"))
    t = time.time()
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as p:
            p.starmap(frame, [(rdir, odir, f) for f in frames], chunksize=1)
    else:
        for f in frames:
            frame(rdir, odir, f)
            print("comp", f, round(time.time() - t, 1), flush=True)
    print("composited", len(frames), "frames in", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
