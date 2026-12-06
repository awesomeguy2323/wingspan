"""WINGSPAN brush engine: bristle strokes in 2D and directly on 3D surfaces (numba)."""
import os
import numpy as np
from numba import njit
from PIL import Image


@njit(cache=True, inline="always")
def _h(ix, iy):
    h = (ix * 374761393 + iy * 668265263) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFF) / 1048575.0


@njit(cache=True)
def vnoise(x, y):
    ix = int(np.floor(x))
    iy = int(np.floor(y))
    fx = x - ix
    fy = y - iy
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    a = _h(ix, iy)
    b = _h(ix + 1, iy)
    c = _h(ix, iy + 1)
    d = _h(ix + 1, iy + 1)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


@njit(cache=True, inline="always")
def _ss(e0, e1, x):
    t = (x - e0) / (e1 - e0)
    if t < 0:
        t = 0.0
    elif t > 1:
        t = 1.0
    return t * t * (3 - 2 * t)


@njit(cache=True)
def brush_alpha(u, v, seed, dry, nb, soft):
    """u along stroke (-1..1), v across (-1..1). returns (alpha, bristle_tone)"""
    n1 = vnoise(v * nb + seed * 13.17, u * 1.3 + seed * 3.1)
    n2 = vnoise(v * nb * 2.7 + seed * 7.7, u * 3.7 + seed)
    n3 = vnoise(u * 5.0 + seed * 1.9, v * 2.0 - seed)
    e = abs(v) + (n2 - 0.5) * 0.38 + (n3 - 0.5) * 0.18
    edge = 1.0 - _ss(1.0 - soft, 1.0, e)
    if u > 0:
        end = 1.0 - _ss(0.72 - soft * 0.3, 1.0, u + (n1 - 0.5) * 0.7)
    else:
        end = 1.0 - _ss(0.82 - soft * 0.3, 1.0, -u + (n1 - 0.5) * 0.22 + v * v * 0.18)
    d = dry * _ss(-0.5, 1.0, u)
    streak = _ss(d - 0.12, d + 0.12, n1 * 0.68 + n2 * 0.32) if d > 0.001 else 1.0
    tone = n1 * 0.75 + n2 * 0.25
    return edge * end * streak, tone


@njit(cache=True)
def stroke2d(img, cx, cy, ang, hl, hw, bend, c1, c2, opacity, seed, dry, nb, soft, mode):
    """img (H,W,4) float32 premultiplied. mode 0 over, 1 add, 2 multiply-rgb, 3 erase,
    4 over only where alpha already exists (clip)."""
    H = img.shape[0]
    W = img.shape[1]
    r = (hl * 1.2 + hw * (1.2 + abs(bend)))
    x0 = max(int(cx - r), 0)
    x1 = min(int(cx + r) + 1, W)
    y0 = max(int(cy - r), 0)
    y1 = min(int(cy + r) + 1, H)
    ca = np.cos(ang)
    sa = np.sin(ang)
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx = x + 0.5 - cx
            dy = y + 0.5 - cy
            u = (dx * ca + dy * sa) / hl
            if u > 1.2 or u < -1.2:
                continue
            v = (-dx * sa + dy * ca) / hw - bend * (u * u - 0.33)
            if v > 1.25 or v < -1.25:
                continue
            a, tone = brush_alpha(u, v, seed, dry, nb, soft)
            a *= opacity
            if a <= 0.002:
                continue
            k = _ss(0.32, 0.68, tone)
            cr = c1[0] * (1 - k) + c2[0] * k
            cg = c1[1] * (1 - k) + c2[1] * k
            cb = c1[2] * (1 - k) + c2[2] * k
            if mode == 0:
                ia = 1 - a
                img[y, x, 0] = img[y, x, 0] * ia + cr * a
                img[y, x, 1] = img[y, x, 1] * ia + cg * a
                img[y, x, 2] = img[y, x, 2] * ia + cb * a
                img[y, x, 3] = img[y, x, 3] * ia + a
            elif mode == 1:
                img[y, x, 0] += cr * a
                img[y, x, 1] += cg * a
                img[y, x, 2] += cb * a
                img[y, x, 3] = min(1.0, img[y, x, 3] + a * max(cr, max(cg, cb)))
            elif mode == 2:
                img[y, x, 0] *= 1 - a + a * cr
                img[y, x, 1] *= 1 - a + a * cg
                img[y, x, 2] *= 1 - a + a * cb
            elif mode == 3:
                ia = 1 - a
                img[y, x, 0] *= ia
                img[y, x, 1] *= ia
                img[y, x, 2] *= ia
                img[y, x, 3] *= ia
            elif mode == 4:
                al = img[y, x, 3]
                ia = 1 - a
                img[y, x, 0] = img[y, x, 0] * ia + cr * a * al
                img[y, x, 1] = img[y, x, 1] * ia + cg * a * al
                img[y, x, 2] = img[y, x, 2] * ia + cb * a * al


def stroke(img, cx, cy, ang, hl, hw, color, color2=None, opacity=1.0, seed=0.0, dry=0.3,
           nb=7.0, soft=0.22, bend=0.0, mode=0):
    c1 = np.asarray(color, np.float32)
    c2 = c1 if color2 is None else np.asarray(color2, np.float32)
    stroke2d(img, float(cx), float(cy), float(ang), max(float(hl), 0.7), max(float(hw), 0.6),
             float(bend), c1, c2, float(opacity), float(seed), float(dry), float(nb), float(soft), int(mode))


def path_stroke(img, pts, width, color, color2=None, opacity=1.0, seed=0.0, dry=0.15, nb=5.0,
                soft=0.3, mode=0, taper=(0.3, 0.3)):
    """stroke along a polyline (pixel coords), width in px (half-width), tapered ends."""
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    L = d[-1]
    if L < 1e-3:
        return
    c1 = np.asarray(color, np.float32)
    c2 = c1 if color2 is None else np.asarray(color2, np.float32)
    _path(img, pts.astype(np.float64), d.astype(np.float64), float(width), c1, c2, float(opacity),
          float(seed), float(dry), float(nb), float(soft), int(mode), float(taper[0]), float(taper[1]))


@njit(cache=True)
def _path(img, pts, d, width, c1, c2, opacity, seed, dry, nb, soft, mode, t0, t1):
    H = img.shape[0]
    W = img.shape[1]
    L = d[-1]
    n = pts.shape[0]
    pad = width * 1.4 + 2
    x0 = max(int(pts[:, 0].min() - pad), 0)
    x1 = min(int(pts[:, 0].max() + pad) + 1, W)
    y0 = max(int(pts[:, 1].min() - pad), 0)
    y1 = min(int(pts[:, 1].max() + pad) + 1, H)
    if x1 <= x0 or y1 <= y0:
        return
    best = np.full((y1 - y0, x1 - x0), 1e18)
    us = np.zeros((y1 - y0, x1 - x0))
    vs = np.zeros((y1 - y0, x1 - x0))
    for i in range(n - 1):
        ax = pts[i, 0]
        ay = pts[i, 1]
        bx = pts[i + 1, 0]
        by = pts[i + 1, 1]
        ex = bx - ax
        ey = by - ay
        l2 = ex * ex + ey * ey
        if l2 < 1e-9:
            continue
        sx0 = max(int(min(ax, bx) - pad), x0)
        sx1 = min(int(max(ax, bx) + pad) + 1, x1)
        sy0 = max(int(min(ay, by) - pad), y0)
        sy1 = min(int(max(ay, by) + pad) + 1, y1)
        sl = np.sqrt(l2)
        for y in range(sy0, sy1):
            for x in range(sx0, sx1):
                px = x + 0.5 - ax
                py = y + 0.5 - ay
                t = (px * ex + py * ey) / l2
                tc = min(max(t, 0.0), 1.0)
                qx = px - ex * tc
                qy = py - ey * tc
                dist = qx * qx + qy * qy
                if dist < best[y - y0, x - x0]:
                    best[y - y0, x - x0] = dist
                    us[y - y0, x - x0] = (d[i] + tc * sl) / L
                    sign = 1.0 if (ex * py - ey * px) > 0 else -1.0
                    vs[y - y0, x - x0] = sign * np.sqrt(dist)
    for y in range(y0, y1):
        for x in range(x0, x1):
            if best[y - y0, x - x0] > pad * pad:
                continue
            u01 = us[y - y0, x - x0]
            tp = 1.0
            if t0 > 0 and u01 < t0:
                tp = 0.12 + 0.88 * np.sin(u01 / t0 * 1.5707963)
            if t1 > 0 and u01 > 1 - t1:
                tp = min(tp, 0.04 + 0.96 * np.sin((1 - u01) / t1 * 1.5707963))
            v = vs[y - y0, x - x0] / (width * max(tp, 0.02))
            if v > 1.3 or v < -1.3:
                continue
            u = u01 * 2 - 1
            a, tone = brush_alpha(u * 0.55, v, seed, dry, nb, soft)
            if best[y - y0, x - x0] > (width * tp * 1.3) ** 2:
                continue
            a *= opacity
            if a <= 0.002:
                continue
            k = _ss(0.32, 0.68, tone)
            cr = c1[0] * (1 - k) + c2[0] * k
            cg = c1[1] * (1 - k) + c2[1] * k
            cb = c1[2] * (1 - k) + c2[2] * k
            if mode == 0:
                ia = 1 - a
                img[y, x, 0] = img[y, x, 0] * ia + cr * a
                img[y, x, 1] = img[y, x, 1] * ia + cg * a
                img[y, x, 2] = img[y, x, 2] * ia + cb * a
                img[y, x, 3] = img[y, x, 3] * ia + a
            elif mode == 1:
                img[y, x, 0] += cr * a
                img[y, x, 1] += cg * a
                img[y, x, 2] += cb * a
                img[y, x, 3] = min(1.0, img[y, x, 3] + a * max(cr, max(cg, cb)))
            elif mode == 2:
                img[y, x, 0] *= 1 - a + a * cr
                img[y, x, 1] *= 1 - a + a * cg
                img[y, x, 2] *= 1 - a + a * cb
            elif mode == 3:
                ia = 1 - a
                img[y, x, 0] *= ia
                img[y, x, 1] *= ia
                img[y, x, 2] *= ia
                img[y, x, 3] *= ia
            elif mode == 4:
                al = img[y, x, 3]
                ia = 1 - a
                img[y, x, 0] = img[y, x, 0] * ia + cr * a * al
                img[y, x, 1] = img[y, x, 1] * ia + cg * a * al
                img[y, x, 2] = img[y, x, 2] * ia + cb * a * al


# ------------------------------------------------------------------ 3D surface painting
@njit(cache=True)
def _raster(tri_pos, tri_nrm, tri_uv, size_w, size_h, P, N, M):
    for t in range(tri_pos.shape[0]):
        x0, y0 = tri_uv[t, 0, 0] * size_w, tri_uv[t, 0, 1] * size_h
        x1, y1 = tri_uv[t, 1, 0] * size_w, tri_uv[t, 1, 1] * size_h
        x2, y2 = tri_uv[t, 2, 0] * size_w, tri_uv[t, 2, 1] * size_h
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        mnx = max(int(min(x0, min(x1, x2))) - 2, 0)
        mxx = min(int(max(x0, max(x1, x2))) + 3, size_w)
        mny = max(int(min(y0, min(y1, y2))) - 2, 0)
        mxy = min(int(max(y0, max(y1, y2))) + 3, size_h)
        for y in range(mny, mxy):
            for x in range(mnx, mxx):
                px = x + 0.5
                py = y + 0.5
                a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
                b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
                c = 1 - a - b
                m = min(a, min(b, c))
                if m < -0.02:
                    # padding ring around islands
                    lim = -2.0 / max(1.0, np.sqrt(abs(den)))
                    if m < lim or M[y, x] >= 1:
                        continue
                    pri = 0.5 + m
                else:
                    pri = 1.0 + m
                if pri <= M[y, x]:
                    continue
                M[y, x] = pri
                for k in range(3):
                    P[y, x, k] = a * tri_pos[t, 0, k] + b * tri_pos[t, 1, k] + c * tri_pos[t, 2, k]
                    N[y, x, k] = a * tri_nrm[t, 0, k] + b * tri_nrm[t, 1, k] + c * tri_nrm[t, 2, k]


class Surface:
    """texel cloud of a UV-mapped mesh, for painting strokes in 3D."""

    def __init__(self, mesh, w, h, cell):
        ti, tu = mesh.tris()
        nrm = mesh.vertex_normals()
        P = np.zeros((h, w, 3))
        N = np.zeros((h, w, 3))
        M = np.zeros((h, w))
        uv = tu.copy()
        _raster(mesh.verts[ti].astype(np.float64), nrm[ti].astype(np.float64), uv.astype(np.float64), w, h, P, N, M)
        self.w, self.h = w, h
        ys, xs = np.nonzero(M > 0)
        self.idx = (ys * w + xs).astype(np.int64)
        P = P[ys, xs]
        N = N[ys, xs]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        self.cell = cell
        mn = P.min(0) - cell * 2
        dims = np.maximum(((P.max(0) - mn) / cell).astype(np.int64) + 3, 1)
        key = ((P - mn) / cell).astype(np.int64)
        flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
        order = np.argsort(flat, kind="stable")
        self.P = P[order].astype(np.float32)
        self.N = N[order].astype(np.float32)
        self.idx = self.idx[order]
        flat = flat[order]
        ncell = int(np.prod(dims))
        self.start = np.searchsorted(flat, np.arange(ncell + 1)).astype(np.int64)
        self.mn = mn.astype(np.float64)
        self.dims = dims
        self.col = np.zeros((len(self.P), 4), np.float32)
        self.nrm = np.zeros((len(self.P), 3), np.float32)  # painted tangent-ish normal offsets

    def fill(self, rgb):
        self.col[:, :3] = np.asarray(rgb, np.float32)
        self.col[:, 3] = 1

    def stroke(self, c, n, t, hl, hw, color, color2=None, opacity=1.0, seed=0.0, dry=0.3, nb=6.0,
               soft=0.22, bend=0.0, tilt=None, mode=0, depth=None):
        c1 = np.asarray(color, np.float32)
        c2 = c1 if color2 is None else np.asarray(color2, np.float32)
        tl = np.zeros(3) if tilt is None else np.asarray(tilt, float)
        n = np.asarray(n, float)
        n = n / (np.linalg.norm(n) + 1e-12)
        t = np.asarray(t, float)
        t = t - n * np.dot(t, n)
        t = t / (np.linalg.norm(t) + 1e-12)
        _stroke3d(self.P, self.N, self.col, self.nrm, self.start, self.mn, self.dims, self.cell,
                  np.asarray(c, float), n, t, np.cross(n, t), float(hl), float(hw), float(bend), c1, c2,
                  float(opacity), float(seed), float(dry), float(nb), float(soft), tl, tilt is not None, int(mode),
                  float(depth if depth is not None else max(hw * 2.0, hl * 0.5)))

    def image(self, bg=(0, 0, 0)):
        img = np.zeros((self.h * self.w, 4), np.float32)
        img[:, :3] = bg
        img[self.idx] = self.col
        return dilate(img.reshape(self.h, self.w, 4), self.mask(), 6)

    def mask(self):
        m = np.zeros(self.h * self.w, bool)
        m[self.idx] = True
        return m.reshape(self.h, self.w)

    def normal_image(self):
        img = np.zeros((self.h * self.w, 3), np.float32)
        v = self.nrm.copy()
        v[:, 2] += 1.0
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        img[:] = (0, 0, 1)
        img[self.idx] = v
        out = dilate(img.reshape(self.h, self.w, 3), self.mask(), 6)
        return out * 0.5 + 0.5


@njit(cache=True)
def _stroke3d(P, N, col, nrm, start, mn, dims, cell, c, n, t, b, hl, hw, bend, c1, c2, opacity, seed, dry,
              nb, soft, tilt, has_tilt, mode, depth):
    r = max(hl, hw) * 1.35
    lo0 = max(int((c[0] - r - mn[0]) / cell), 0)
    hi0 = min(int((c[0] + r - mn[0]) / cell), dims[0] - 1)
    lo1 = max(int((c[1] - r - mn[1]) / cell), 0)
    hi1 = min(int((c[1] + r - mn[1]) / cell), dims[1] - 1)
    lo2 = max(int((c[2] - r - mn[2]) / cell), 0)
    hi2 = min(int((c[2] + r - mn[2]) / cell), dims[2] - 1)
    for i in range(lo0, hi0 + 1):
        for j in range(lo1, hi1 + 1):
            s = start[(i * dims[1] + j) * dims[2] + lo2]
            e = start[(i * dims[1] + j) * dims[2] + hi2 + 1]
            for q in range(s, e):
                dx = P[q, 0] - c[0]
                dy = P[q, 1] - c[1]
                dz = P[q, 2] - c[2]
                u = (dx * t[0] + dy * t[1] + dz * t[2]) / hl
                if u > 1.2 or u < -1.2:
                    continue
                v = (dx * b[0] + dy * b[1] + dz * b[2]) / hw - bend * (u * u - 0.33)
                if v > 1.25 or v < -1.25:
                    continue
                hgt = dx * n[0] + dy * n[1] + dz * n[2]
                if hgt > depth or hgt < -depth:
                    continue
                if N[q, 0] * n[0] + N[q, 1] * n[1] + N[q, 2] * n[2] < 0.25:
                    continue
                a, tone = brush_alpha(u, v, seed, dry, nb, soft)
                a *= opacity
                if a <= 0.002:
                    continue
                k = _ss(0.32, 0.68, tone)
                cr = c1[0] * (1 - k) + c2[0] * k
                cg = c1[1] * (1 - k) + c2[1] * k
                cb = c1[2] * (1 - k) + c2[2] * k
                if mode == 0:
                    col[q, 0] = col[q, 0] * (1 - a) + cr * a
                    col[q, 1] = col[q, 1] * (1 - a) + cg * a
                    col[q, 2] = col[q, 2] * (1 - a) + cb * a
                    col[q, 3] = col[q, 3] * (1 - a) + a
                elif mode == 2:
                    col[q, 0] *= 1 - a + a * cr
                    col[q, 1] *= 1 - a + a * cg
                    col[q, 2] *= 1 - a + a * cb
                if has_tilt:
                    w = min(a * 1.4, 1.0)
                    rg = (tone - 0.5) * 0.35
                    nrm[q, 0] = nrm[q, 0] * (1 - w) + (tilt[0] + rg) * w
                    nrm[q, 1] = nrm[q, 1] * (1 - w) + (tilt[1] + v * 0.18) * w
                    nrm[q, 2] = nrm[q, 2] * (1 - w)


@njit(cache=True)
def _dilate_once(img, m, out, mo):
    H = img.shape[0]
    W = img.shape[1]
    C = img.shape[2]
    for y in range(H):
        for x in range(W):
            if m[y, x]:
                mo[y, x] = True
                for c in range(C):
                    out[y, x, c] = img[y, x, c]
                continue
            cnt = 0
            acc = np.zeros(C)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy = y + dy
                    xx = x + dx
                    if 0 <= yy < H and 0 <= xx < W and m[yy, xx]:
                        cnt += 1
                        for c in range(C):
                            acc[c] += img[yy, xx, c]
            if cnt:
                mo[y, x] = True
                for c in range(C):
                    out[y, x, c] = acc[c] / cnt
            else:
                mo[y, x] = False
                for c in range(C):
                    out[y, x, c] = img[y, x, c]


def dilate(img, mask, n):
    a = img.astype(np.float32)
    m = mask.copy()
    for _ in range(n):
        o = np.empty_like(a)
        mo = np.zeros_like(m)
        _dilate_once(a, m, o, mo)
        a, m = o, mo
    return a


# ------------------------------------------------------------------ io
def canvas(w, h, color=None):
    c = np.zeros((h, w, 4), np.float32)
    if color is not None:
        c[..., :3] = color
        c[..., 3] = 1
    return c


def hexc(s):
    s = s.lstrip("#")
    return np.array([int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def save_png(path, img, premultiplied=True, dither=True, flip=True):
    """img float (H,W,3|4) in display (sRGB) space; flip: row 0 = v=0 (bottom)."""
    a = img.astype(np.float32).copy()
    if a.shape[2] == 4 and premultiplied:
        al = a[..., 3:4]
        a[..., :3] = a[..., :3] / np.maximum(al, 1e-4)
    if dither:
        rng = np.random.default_rng(1)
        a = a + (rng.random(a.shape[:2])[..., None] - 0.5) / 255.0
    a = np.clip(a, 0, 1)
    if flip:
        a = a[::-1]
    mode = "RGBA" if a.shape[2] == 4 else "RGB"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)      # a fresh checkout has no assets/ yet
    Image.fromarray((a * 255 + 0.5).astype(np.uint8), mode).save(path, compress_level=3)


def bleed_rgb(img, n=8):
    """premultiplied RGBA: extend colour into transparent texels to avoid dark fringes."""
    al = img[..., 3]
    rgb = img[..., :3] / np.maximum(al[..., None], 1e-4)
    d = dilate(rgb.astype(np.float32), al > 0.2, n)
    out = img.copy()
    out[..., :3] = d * np.maximum(al[..., None], 1e-4)
    out[..., 3] = np.maximum(al, 1e-4)
    return out
