"""Hand-drawn 2-D effects laid into the film with the brush engine, anchored in the 3-D world."""
import os, math
import numpy as np
import cv2

from geo import world as W
from geo.common import norm
from paint import brush as B

ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "assets")


def s2l(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.clip(c, 0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def hexl(h):
    h = h.lstrip("#")
    return s2l(np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32))


def surface_waves(img, cam, meta, d, D, a, hunter=None):
    """spheres of sound / shock sweeping across the 3-D world: they catch on edges and draw them."""
    waves = meta.get("waves", [])
    if not waves:
        return img
    Dc = np.minimum(D, 500).astype(np.float32)
    lg = np.log(Dc + 0.5)
    gx = cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.sqrt(gx * gx + gy * gy) * 9.0, 0, 1)
    k = img.shape[1] / 2048.0
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8))          # unbroken contours, not dashes
    edge = cv2.GaussianBlur(edge, (0, 0), max(1.5 * k, 0.7)) * 0.85
    lum = img @ np.array([0.25, 0.6, 0.15], np.float32)
    soft = cv2.GaussianBlur(lum, (0, 0), max(2.0 * k, 0.8))
    detail = np.clip(np.abs(soft - cv2.GaussianBlur(lum, (0, 0), 6.0 * k)) * 22, 0, 1)    # broad forms only, no fizz
    P = cam.o.astype(np.float32) + d * Dc[..., None]
    below = (d[..., 2] < -1e-4)
    tw = np.where(below, (W.WATER_Z - cam.o[2]) / np.minimum(d[..., 2], -1e-4), 1e6).astype(np.float32)
    water = below & (tw < Dc) | (below & (a < 0.5))
    Pw = cam.o.astype(np.float32) + d * np.minimum(tw, 500)[..., None]
    P = np.where(water[..., None], Pw, P)
    solid = np.clip(a + water, 0, 1).astype(np.float32)
    for w in waves:
        o = np.asarray(w["origin"], np.float32)
        v = P - o
        dist = np.linalg.norm(v, axis=-1)
        s = (dist - w["radius"]) / w["width"]
        band = np.exp(-np.where(s > 0, s * w.get("lead", 2.4), s) ** 2)
        if "dir" in w:
            c = (v @ np.asarray(w["dir"], np.float32)) / np.maximum(dist, 1e-3)
            band *= np.clip((c - w.get("cone", 0.6)) / 0.2, 0, 1)
        if "dir" in w and hunter is not None:
            band = band * (1.0 - hunter)              # a call does not light up the caller
        lines = w.get("fill", 0.06) + edge * w.get("edge", 1.4) + detail * w.get("detail", 0.7)
        img = img + (hexl(w["color"]) * (band * lines * solid * w["amt"])[..., None]).astype(np.float32)
    return img


def _occluded(cam, p, D, a, W_, H_):
    uv, z = cam.project(p)
    dist = np.linalg.norm(p - cam.o, axis=1)
    xi = np.clip(uv[:, 0].astype(int), 0, W_ - 1)
    yi = np.clip(uv[:, 1].astype(int), 0, H_ - 1)
    occ = (a[yi, xi] > 0.5) & (D[yi, xi] < dist - 0.15)
    return uv, z, occ


def _dot(buf, x, y, r, col, al, ang, elong, seed):
    """a mote of light: soft core, faint halo, very slightly drawn out like a touch of the brush"""
    H_, W_ = buf.shape[:2]
    R = int(math.ceil(r * elong * 2.8)) + 1
    x0, x1 = max(int(x) - R, 0), min(int(x) + R + 1, W_)
    y0, y1 = max(int(y) - R, 0), min(int(y) + R + 1, H_)
    if x1 <= x0 or y1 <= y0:
        return
    xx = np.arange(x0, x1, dtype=np.float32) + 0.5 - x
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - y
    c, s = math.cos(ang), math.sin(ang)
    u = (xx * c + yy * s) / (r * elong)
    v = (-xx * s + yy * c) / r
    wob = 1.0 + 0.055 * np.sin(np.arctan2(v, u) * 2 + seed)
    q = (u * u + v * v) / (wob * wob)
    core = np.exp(-q * q * 0.9) * 0.85 + np.exp(-q * 0.35) * 0.17
    buf[y0:y1, x0:x1] += (core * al)[..., None] * col


def draw_world(img, cam, meta, D, a):
    H_, W_ = img.shape[:2]
    rings = meta.get("rings", [])
    parts = meta.get("particles", [])
    strokes = meta.get("strokes", [])
    if not rings and not parts and not strokes:
        return img, None
    layer = np.zeros((H_, W_, 4), np.float32)
    dots = np.zeros((H_, W_, 3), np.float32)
    k = W_ / 2048.0
    for r in rings:
        c = np.asarray(r["c"], float)
        n = norm(np.asarray(r["n"], float))
        u = norm(np.cross(n, (0, 0, 1.0) if abs(n[2]) < 0.9 else (0, 1.0, 0)))
        v = np.cross(n, u)
        rng = np.random.default_rng(int(r.get("seed", 1)))
        col = hexl(r.get("color", "#8fe8ff"))
        for arc in range(int(r.get("arcs", 5))):
            a0 = arc / r.get("arcs", 5) * 6.2832 + rng.uniform(-0.4, 0.4)
            span = rng.uniform(0.5, 1.25) * r.get("span", 1.0)
            t = np.linspace(a0, a0 + span, 28)
            wob = 1 + 0.025 * np.sin(t * 7 + rng.uniform(0, 6))
            pts = c + (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) * (r["r"] * wob * rng.uniform(0.97, 1.03))[:, None]
            uv, z, occ = _occluded(cam, pts, D, a, W_, H_)
            if np.any(z < 0.3):
                continue
            i0 = 0
            for i in range(1, len(pts) + 1):
                if i == len(pts) or occ[i]:
                    if i - i0 > 3:
                        wpx = max(r.get("width", 0.03) / z[i0:i].mean() * cam.f, 0.8)
                        B.path_stroke(layer, uv[i0:i], min(wpx, 14 * k), col, col * 1.2, r["alpha"], rng.uniform(0, 99),
                                      0.2, 4, 0.45, 1, (0.45, 0.45))
                    i0 = i + 1
    for p in parts:
        pos = np.asarray(p["p"], float)
        vel = np.asarray(p.get("v", (0, 0, 0)), float)
        pts = np.stack([pos - vel * 0.5, pos, pos + vel * 0.5])
        uv, z, occ = _occluded(cam, pts, D, a, W_, H_)
        if z[1] < 0.3 or occ[1]:
            continue
        if not (-60 < uv[1, 0] < W_ + 60 and -60 < uv[1, 1] < H_ + 60):
            continue
        r = p["size"] / z[1] * cam.f
        blur = p.get("coc", 0.0)
        al = p["a"]
        if r > 40 * k:
            al *= 40 * k / r
            r = 40 * k
        if r < 0.75:
            al *= r / 0.75
            r = 0.75
        col = hexl(p["color"]) * p.get("gain", 1.0)
        L = np.linalg.norm(uv[2] - uv[0])
        if L > r * 2.2 and r < 9 * k:
            B.path_stroke(layer, uv, r, col, col * 1.25, al, p.get("seed", 3), 0.05, 3, 0.55, 1, (0.55, 0.35))
        elif r > 9 * k:
            # close to the lens a spark is out of focus: a wide faint disc, never a hard shard
            _dot(dots, uv[1, 0], uv[1, 1], r * 1.15, col, al * max(0.22, 7 * k / r), 0.0, 1.0, int(p.get("seed", 3)))
        else:
            _dot(dots, uv[1, 0], uv[1, 1], r, col, al, p.get("ang", 0.7), p.get("elong", 1.18), int(p.get("seed", 3)))
    for s in strokes:
        pts = np.asarray(s["pts"], float)
        uv, z, occ = _occluded(cam, pts, D, a, W_, H_)
        if np.any(z < 0.3):
            continue
        col = hexl(s["color"]) * s.get("gain", 1.0)
        B.path_stroke(layer, uv, max(s["width"] / z.mean() * cam.f, 0.8), col, col * 1.2, s["alpha"], s.get("seed", 2),
                      s.get("dry", 0.2), 4, 0.4, 1, tuple(s.get("taper", (0.3, 0.5))))
    glow = layer[..., :3].astype(np.float32) + dots
    return img + glow, glow * 0.9


# ------------------------------------------------------------------ screen-space drawing
def screen(img, cam, meta, a, ex):
    H_, W_ = img.shape[:2]
    k = W_ / 2048.0
    bm = meta.get("beam")
    if bm and bm["amt"] > 0.001:
        img = moonbeam(img, cam, meta, bm)
    sl = meta.get("speed")
    if sl and sl["amt"] > 0.001:
        layer = np.zeros((H_, W_, 4), np.float32)
        rng = np.random.default_rng(int(sl["seed"]))
        c = cam.project(np.asarray(sl["focus"])[None])[0][0] if "focus" in sl else np.array([W_ / 2, H_ / 2])
        col = hexl(sl.get("color", "#8fc8ee"))
        col2 = hexl(sl.get("color2", "#3d78ac"))
        for i in range(int(sl.get("n", 70))):
            th = rng.uniform(0, 6.2832)
            heavy = rng.random() < 0.30
            r0 = rng.uniform(0.46, 0.98) * W_ * 0.55
            L = rng.uniform(0.07, 0.28) * W_ * sl.get("len", 1.0) * (1.3 if heavy else 1.0)
            s_ = np.linspace(r0, r0 + L, 11)
            bend = rng.uniform(0.07, 0.30) * (1 if rng.random() < 0.8 else -1)
            u = (s_ - r0) / (W_ * 0.5)
            wob = 0.008 * np.sin(u * rng.uniform(9, 17) + rng.uniform(0, 6))
            tt = th + bend * u + wob
            pts = c + np.stack([np.cos(tt) * s_, np.sin(tt) * s_ * 0.75], 1)
            al = sl["amt"] * rng.uniform(0.4, 1.0)
            if heavy:                      # a loaded, splitting brush: a loose cluster of hairs
                wd = rng.uniform(14.0, 30.0) * k
                nrm = np.array([-math.sin(th), math.cos(th) * 0.75])
                for j in range(7):
                    a_ = int(rng.integers(0, 5))
                    b_ = int(rng.integers(7, 11))
                    cc = col if j < 3 else col2
                    B.path_stroke(layer, pts[a_:b_ + 1] + nrm * rng.uniform(-0.5, 0.5) * wd, rng.uniform(1.2, 3.8) * k, cc,
                                  cc * 1.5, al * rng.uniform(0.35, 0.62), rng.uniform(0, 99), 0.12, 3, 0.5, 1, (0.85, 0.45))
            else:
                B.path_stroke(layer, pts, rng.uniform(2.0, 4.6) * k, col, col * 1.35, al * 0.55, rng.uniform(0, 99), 0.22, 4, 0.5,
                              1, (0.9, 0.35))
        img = img + layer[..., :3]
    im = meta.get("impact")
    if im:
        img = impact_frame(img, cam, meta, a, ex, im)
    fl = meta.get("flash2d", 0.0)
    if fl > 0.001:
        c = cam.project(np.asarray(meta["points"]["moth"])[None])[0][0]
        xx = np.arange(W_, dtype=np.float32) - c[0]
        yy = np.arange(H_, dtype=np.float32) - c[1]
        r = np.sqrt(xx[None, :] ** 2 + yy[:, None] ** 2) / W_
        w = np.exp(-(r / (0.20 + 0.5 * fl)) ** 2)[..., None]
        img = img + (hexl("#fff0d0") * 2.4 * fl) * w + hexl("#ff7a3a") * fl * 0.5
    return img.astype(np.float32)


_streak = None


def moonbeam(img, cam, meta, bm):
    """a painted shaft of moonlight finding the moth: broad dry-brush streaks in lit air"""
    global _streak
    H_, W_ = img.shape[:2]
    if _streak is None:
        rng = np.random.default_rng(3)
        s = np.zeros((256, 1024, 4), np.float32)
        for i in range(240):
            y = rng.uniform(0, 256)
            B.stroke(s, rng.uniform(0, 1024), y, rng.normal(0, 0.006), rng.uniform(90, 420), rng.uniform(1.5, 11),
                     (1, 1, 1), None, rng.uniform(0.15, 0.6), rng.uniform(0, 99), 0.4, 5, 0.5)
        _streak = cv2.GaussianBlur(s[..., 0], (0, 0), 1.2)
    to = np.asarray(bm["to"], float)
    p, z = cam.project(np.stack([to, to + W.moon_dir() * min(6.0, 0.35 * np.linalg.norm(to - cam.o))]))
    if np.any(z < 0.3):
        return img
    axis = p[1] - p[0]
    n = np.linalg.norm(axis)
    if n < 4:
        return img
    axis /= n
    xx, yy = np.meshgrid(np.arange(W_, dtype=np.float32) - p[0, 0], np.arange(H_, dtype=np.float32) - p[0, 1])
    u = xx * axis[0] + yy * axis[1]
    v = -xx * axis[1] + yy * axis[0]
    half = bm.get("width", 0.8) / z[0] * cam.f * 0.55
    wid = half * (1.0 + np.clip(-u, -half, 0) / (half * 6) + np.clip(u, 0, None) / (W_ * 0.9) * 0.4)
    across = np.exp(-(v / np.maximum(wid, 1)) ** 2)
    along = np.clip((u + half * 2.2) / (half * 3.0), 0, 1) * np.exp(-np.clip(u, 0, None) / (W_ * 0.75))
    mx = ((u / W_ * 620 + meta["time"] * 9) % 1023).astype(np.float32)
    my = (np.clip(v / np.maximum(wid, 1) * 62 + 128, 0, 255)).astype(np.float32)
    st = cv2.remap(_streak, mx, my, cv2.INTER_LINEAR)
    beam = across * along * (0.55 + 1.1 * st)
    pool = np.exp(-(xx * xx + yy * yy) / (half * 1.25) ** 2) * 0.55
    add = hexl("#5fa0d8") * ((beam * 0.085 + pool * 0.045) * bm["amt"])[..., None]
    lum = img @ np.array([0.25, 0.6, 0.15], np.float32)
    return img + add.astype(np.float32) * (1.0 + np.clip(lum * 5, 0, 1.5))[..., None]


def impact_frame(img, cam, meta, a, ex, im):
    """two graphic frames at the instant of the snap: ink on light, then light on ink."""
    H_, W_ = img.shape[:2]
    k = W_ / 2048.0
    ids = ex.get("id")
    if ids is None:
        ids = np.zeros((H_, W_), np.float32)
    if ids.ndim == 3:
        ids = ids[..., 0]
    moth = ((ids > 0.5) & (ids < 1.5) & (a > 0.5)).astype(np.float32)
    moth = cv2.GaussianBlur(moth, (0, 0), 0.7)
    other = np.clip(a - moth, 0, 1)
    c = cam.project(np.asarray(meta["points"]["moth"])[None])[0][0]
    rng = np.random.default_rng(int(im.get("seed", 5)))
    layer = np.zeros((H_, W_, 4), np.float32)

    def burst(col, n, r0, r1, wmin, wmax, alpha, curl=0.0):
        for i in range(n):
            th = rng.uniform(0, 6.2832)
            a0 = rng.uniform(*r0) * W_
            a1 = a0 + rng.uniform(*r1) * W_
            s = np.linspace(a0, a1, 7)
            tt = th + curl * (s - a0) / W_
            pts = c + np.stack([np.cos(tt) * s, np.sin(tt) * s], 1)
            B.path_stroke(layer, pts, rng.uniform(wmin, wmax) * k, col, col * 1.1, alpha * rng.uniform(0.6, 1.0),
                          rng.uniform(0, 99), 0.3, 5, 0.25, 0, (0.7, 0.12))

    if im["mode"] == "ink":
        bg = np.empty_like(img)
        bg[:] = hexl("#fff4dc") * 1.5
        xx = np.arange(W_, dtype=np.float32) - c[0]
        yy = np.arange(H_, dtype=np.float32) - c[1]
        r = np.sqrt(xx[None, :] ** 2 + yy[:, None] ** 2) / W_
        bg = bg + (hexl("#ff9a2e") - hexl("#fff4dc") * 1.5) * np.clip((r - 0.16) * 2.2, 0, 1)[..., None]
        bg = bg + (hexl("#d3185c") - hexl("#ff9a2e")) * np.clip((r - 0.44) * 3.0, 0, 1)[..., None]
        burst(hexl("#12031c"), 230, (0.14, 0.40), (0.2, 0.6), 2.0, 15.0, 1.0, 0.05)
        burst(hexl("#fffdf2"), 80, (0.05, 0.22), (0.1, 0.35), 1.0, 5.0, 0.9)
        out = bg * (1 - layer[..., 3:4]) + layer[..., :3]
        ink = hexl("#0c0214")
        rim = np.clip(cv2.dilate(moth, np.ones((int(9 * k) | 1, int(9 * k) | 1), np.uint8)) - moth, 0, 1)[..., None]
        # the world drops back: a violet wash that thins toward the source, with an inked contour
        near = np.clip((r - 0.07) * 3.2, 0, 1)
        wash = (other * (0.18 + 0.60 * near))[..., None]
        out = out * (1 - wash) + hexl("#3a0b4a") * wash
        solid = (a > 0.5).astype(np.uint8)
        con = (cv2.dilate(solid, np.ones((3, 3), np.uint8)) - cv2.erode(solid, np.ones((3, 3), np.uint8))).astype(np.float32)
        con = (cv2.GaussianBlur(con, (0, 0), 0.7) * (1 - moth) * (0.35 + 0.65 * near))[..., None]
        out = out * (1 - con) + ink * con
        out = out * (1 - rim) + hexl("#ff2a72") * 1.2 * rim
        out = out * (1 - moth[..., None]) + ink * moth[..., None]
        return out.astype(np.float32)
    # "dark": light drawn on ink — the eyes sketched an instant before they exist
    bg = np.empty_like(img)
    bg[:] = hexl("#0b0216")
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    centres = []
    for side in (-1, 1):
        e = np.array((W.EYE_X * side, W.EYE_Y, W.EYE_Z))
        ec = cam.project(e[None])[0][0]
        rp = W.EYE_R / np.linalg.norm(e - cam.o) * cam.f
        centres.append((side, ec, rp))
        q = np.sqrt((xx - ec[0]) ** 2 + (yy - ec[1]) ** 2) / rp
        bg = bg + hexl("#5a0f4e") * (np.exp(-(q / 1.15) ** 2) * 0.9)[..., None] + hexl("#c2461c") * (np.exp(-((q - 0.55) / 0.3) ** 2) * 0.35)[..., None]
    burst(hexl("#ff3a6e"), 90, (0.07, 0.30), (0.2, 0.7), 1.0, 7.0, 0.95)
    burst(hexl("#ffd27a"), 110, (0.03, 0.18), (0.1, 0.5), 0.8, 4.5, 1.0)
    for side, ec, rp in centres:
        for ring, wd, col, n in ((1.07, 13.0, "#fff6e0", 7), (0.80, 24.0, "#ffb52e", 8), (0.58, 12.0, "#35e8dc", 6),
                                 (0.40, 20.0, "#fff6e0", 5)):
            for j in range(n):
                a0 = rng.uniform(0, 6.28)
                t = np.linspace(a0, a0 + rng.uniform(1.0, 2.4), 36)
                rr = rp * ring * rng.uniform(0.92, 1.08) * (1 + 0.03 * np.sin(t * 5 + j))
                pts = ec + np.stack([np.cos(t) * rr, np.sin(t) * rr], 1)
                B.path_stroke(layer, pts, wd * k * rng.uniform(0.45, 1.1), hexl(col) * 1.3, hexl(col), 0.95,
                              rng.uniform(0, 99), 0.25, 5, 0.25, 0, (0.4, 0.45))
        # lashes of light flicked outward along the top of each eye
        for j in range(15):
            th = -math.pi / 2 + side * 0.25 + (j - 7) * 0.19 + rng.uniform(-0.05, 0.05)
            s_ = np.linspace(1.12, rng.uniform(1.45, 2.0), 8)
            tt = th + side * 0.28 * (s_ - 1.12) ** 1.2
            pts = ec + np.stack([np.cos(tt), np.sin(tt)], 1) * (s_ * rp)[:, None]
            B.path_stroke(layer, pts, rng.uniform(9, 24) * k, hexl("#ffd98a") * 1.3, hexl("#ff2a72"), 0.95,
                          rng.uniform(0, 99), 0.3, 5, 0.25, 0, (0.15, 0.75))
    out = bg * (1 - layer[..., 3:4]) + layer[..., :3] * 1.35
    edge = np.clip(cv2.dilate(moth, np.ones((int(11 * k) | 1, int(11 * k) | 1), np.uint8)) - moth, 0, 1)[..., None]
    halo = cv2.GaussianBlur(moth, (0, 0), 14 * k)[..., None]
    out = out + hexl("#ff7a2a") * 2.0 * halo * (1 - moth[..., None])
    out = out * (1 - moth[..., None]) + hexl("#fffaf0") * 2.2 * moth[..., None]
    out = out + hexl("#ffb52e") * 1.6 * edge
    return out.astype(np.float32)


_title = None


def titles(out, meta):
    """hand-painted title, brushed on from left to right"""
    global _title
    t = meta.get("title")
    if not t or t["a"] <= 0.001:
        return out
    if _title is None:
        im = cv2.imread(os.path.join(ASSETS, "bg", "title.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
        _title = im
    H_, W_ = out.shape[:2]
    tw = int(W_ * t.get("width", 0.40))
    th = int(tw * _title.shape[0] / _title.shape[1])
    s = cv2.resize(_title, (tw, th), interpolation=cv2.INTER_AREA)
    x0 = (W_ - tw) // 2
    y0 = int(H_ * t.get("y", 0.72)) - th // 2
    xs = np.linspace(0, 1, tw)[None, :]
    ys = np.linspace(0, 1, th)[:, None]
    rev = t.get("reveal", 1.0)
    ragged = 0.035 * np.sin(ys * 61) + 0.025 * np.sin(ys * 17 + 2)
    m = np.clip((rev * 1.15 - 0.07 - xs + ragged) / 0.05, 0, 1)
    al = (s[..., 3] * m * t["a"])[..., None]
    rgb = s[..., 2::-1]
    reg = out[y0:y0 + th, x0:x0 + tw]
    glow = cv2.GaussianBlur((al[..., 0]).astype(np.float32), (0, 0), tw * 0.012)[..., None]
    reg = reg + glow * np.array([1.0, 0.55, 0.25], np.float32) * 0.22
    out[y0:y0 + th, x0:x0 + tw] = reg * (1 - al) + rgb * al
    return np.clip(out, 0, 1).astype(np.float32)
