"""Painted backdrop: night sky + moon panorama and three depths of distant forest."""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo.common import fbm3, catmull, norm
from paint import brush as B
from paint.tex_eyes import over, lerp_pal, sm, save_rgba

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "bg")
H = B.hexc
SKY_W, SKY_H = 4096, 2048
AZ0, AZ1, EL0, EL1 = -90.0, 90.0, -12.0, 78.0
MOON_AZ, MOON_EL, MOON_R = 23.0, 26.0, 2.25
LAYERS = [("far3", 150.0), ("far2", 108.0), ("far1", 78.0)]
LX0, LX1, LZ0, LZ1 = -150.0, 150.0, -7.0, 101.0
LW = 4096
LH = int(LW * (LZ1 - LZ0) / (LX1 - LX0))
CAM_REF = np.array([0.0, -21.0, 0.4])


def sky():
    rng = np.random.default_rng(5)
    kx = SKY_W / (AZ1 - AZ0)
    ky = SKY_H / (EL1 - EL0)
    az = (np.arange(SKY_W) + 0.5) / kx + AZ0
    el = (np.arange(SKY_H) + 0.5) / ky + EL0
    A, E = np.meshgrid(az, el)

    def basecol(e, a):
        c = lerp_pal(e, [(-12, "#07131f"), (-2, "#143248"), (4, "#17344f"), (11, "#122745"), (22, "#0c1736"),
                         (38, "#080d25"), (55, "#05071a"), (78, "#030410")])
        d = np.hypot((a - MOON_AZ) * np.cos(np.radians(MOON_EL)), e - MOON_EL)
        g = np.exp(-(d / 17.0) ** 1.5)[..., None]
        c = c * (1 - g) + H("#2d5a82") * g
        g2 = np.exp(-(d / 5.5) ** 2)[..., None]
        c = c * (1 - g2) + H("#7fb2d6") * g2
        return c

    n = fbm3(np.stack([A / 26, E / 13, np.zeros_like(A)], -1), 4, 4)
    base = basecol(E, A) * (0.9 + 0.22 * n)[..., None]
    img = B.canvas(SKY_W, SKY_H)
    img[..., :3] = base
    img[..., 3] = 1

    def px(a, e):
        return np.array([(a - AZ0) * kx, (e - EL0) * ky])

    def flow(a, e):
        d = np.arctan2(e - MOON_EL, a - MOON_AZ) + np.pi / 2
        r = np.hypot(a - MOON_AZ, e - MOON_EL)
        w = np.exp(-(r / 24) ** 2)
        base_ang = 0.18 * np.sin(a / 17 + e / 9) + 0.12 * np.sin(e / 5 - a / 29)
        return np.arctan2(np.sin(base_ang) * (1 - w) + np.sin(d) * w, np.cos(base_ang) * (1 - w) + np.cos(d) * w)

    # broad washes then finer strokes: the sky is brushed, never a flat ramp
    for n_, hl, hw, op, jit in ((900, 150, 46, 0.75, 0.11), (2600, 80, 20, 0.65, 0.09), (2400, 40, 8, 0.45, 0.10)):
        for i in range(n_):
            a, e = rng.uniform(AZ0, AZ1), rng.uniform(EL0, EL1)
            c = basecol(np.array(e), np.array(a)) * (1 + rng.normal(0, jit))
            c = c + rng.normal(0, 0.006, 3)
            p = px(a, e)
            B.stroke(img, p[0], p[1], flow(a, e), hl * rng.uniform(0.6, 1.4), hw * rng.uniform(0.6, 1.3),
                     np.clip(c, 0, 1), np.clip(c * 1.16, 0, 1), op, rng.uniform(0, 99), 0.35, 7, 0.25, rng.normal(0, 0.2))
    # stars, sparse and cold
    for i in range(900):
        a, e = rng.uniform(AZ0, AZ1), rng.uniform(4, EL1)
        d = np.hypot(a - MOON_AZ, e - MOON_EL)
        if d < 9:
            continue
        p = px(a, e)
        bright = rng.random() ** 3
        r = 1.0 + bright * 2.6
        c = H("#cfe4ff") if rng.random() < 0.8 else H("#b9fff2")
        B.stroke(img, p[0], p[1], 0.3, r * 1.2, r, c, None, 0.25 + 0.75 * bright, rng.uniform(0, 99), 0.0, 3, 0.55, 0, 0)
    # halo rings, hand drawn and broken
    for ring, wid, op in ((3.1, 5.0, 0.20), (4.6, 7.0, 0.12), (7.4, 12.0, 0.07)):
        for k in range(22):
            a0 = rng.uniform(0, 6.28)
            s = np.linspace(a0, a0 + rng.uniform(0.35, 1.1), 20)
            rr = ring * (1 + rng.normal(0, 0.04))
            pts = np.stack([px(MOON_AZ + np.cos(s) * rr / np.cos(np.radians(MOON_EL)), MOON_EL + np.sin(s) * rr)[i] for i in (0, 1)], 1)
            B.path_stroke(img, pts, wid * rng.uniform(0.5, 1.4), H("#8cc4e6"), H("#c8ecff"), op, rng.uniform(0, 99), 0.4, 4, 0.4)
    # moon disc
    dA = (A - MOON_AZ) * np.cos(np.radians(MOON_EL))
    dE = E - MOON_EL
    r = np.hypot(dA, dE) / MOON_R
    nm = fbm3(np.stack([dA * 1.15, dE * 1.15, np.zeros_like(A)], -1), 5, 31)
    a = sm(1.03, 0.97, r + (nm - 0.5) * 0.04)
    col = lerp_pal(nm + (r - 0.5) * 0.12, [(0.30, "#8fadc9"), (0.46, "#bdd6ea"), (0.58, "#e4f2fc"), (0.75, "#fbfeff")])
    over(img, col, a)
    for i in range(420):
        t, rr = rng.uniform(0, 6.28), np.sqrt(rng.random()) * 0.93
        x, y = np.cos(t) * rr, np.sin(t) * rr
        p = px(MOON_AZ + x * MOON_R / np.cos(np.radians(MOON_EL)), MOON_EL + y * MOON_R)
        v = fbm3(np.array([x * MOON_R * 1.15, y * MOON_R * 1.15, 0.0]), 5, 31)
        c = lerp_pal(np.array(v), [(0.30, "#93b2cf"), (0.5, "#cbe0f2"), (0.7, "#fbfeff")]) * rng.uniform(0.94, 1.06)
        B.stroke(img, p[0], p[1], t + 1.57 + rng.normal(0, 0.4), rng.uniform(5, 15), rng.uniform(2.5, 6), np.clip(c, 0, 1),
                 None, 0.75, rng.uniform(0, 99), 0.3, 4, 0.3)
    for i in range(70):  # bright lit limb toward upper right
        t = rng.uniform(-0.5, 1.9)
        s = np.linspace(t, t + 0.35, 10)
        rr = MOON_R * rng.uniform(0.9, 0.99)
        pts = np.stack([(MOON_AZ + np.cos(s) * rr / np.cos(np.radians(MOON_EL)) - AZ0) * kx,
                        (MOON_EL + np.sin(s) * rr - EL0) * ky], 1)
        B.path_stroke(img, pts, rng.uniform(1.2, 3.5), H("#ffffff"), None, 0.8, rng.uniform(0, 99), 0.2, 4, 0.35)
    # thin cloud drifts across and below the moon
    for band, (ce, ca, wa, count, dens) in enumerate(((23.2, 20, 26, 240, 1.0), (31.5, 33, 20, 140, 0.7),
                                                    (14, -34, 34, 220, 0.6), (38, -12, 30, 120, 0.45),
                                                    (8, 44, 28, 150, 0.55))):
        for i in range(count):
            a = ca + rng.normal(0, wa * 0.45)
            e = ce + rng.normal(0, 1.05) + np.sin(a / 7.5 + band) * 0.9
            L = rng.uniform(1.5, 6.5)
            s = np.linspace(-0.5, 0.5, 14)
            pa = a + s * L
            pe = e + np.sin(pa / 7.5 + band) * 0.9 - np.sin(a / 7.5 + band) * 0.9 + rng.normal(0, 0.15) * s
            d = np.hypot(a - MOON_AZ, e - MOON_EL)
            lit = np.exp(-(d / 11.0) ** 2)
            c = H("#182a4c") * (1 - lit) + H("#6f9cc4") * lit
            if rng.random() < 0.25:
                c = c * 1.45
            pts = np.stack([(pa - AZ0) * kx, (pe - EL0) * ky], 1)
            fade = np.exp(-((a - ca) / wa) ** 2)
            B.path_stroke(img, pts, rng.uniform(3.0, 13.0), np.clip(c, 0, 1), np.clip(c * 1.2, 0, 1),
                          rng.uniform(0.2, 0.55) * dens * fade * (0.55 if d < MOON_R * 1.1 else 1), rng.uniform(0, 99),
                          0.35, 5, 0.4, 0, (0.4, 0.4))
    save_rgba(os.path.join(OUT, "sky.png"), img)


def zx(x, z):
    return np.array([(x - LX0) / (LX1 - LX0) * LW, (z - LZ0) / (LZ1 - LZ0) * LH])


K = LW / (LX1 - LX0)


def paint_layer(name, y, seed):
    rng = np.random.default_rng(seed)
    depth = {150.0: 0, 108.0: 1, 78.0: 2}[y]
    body = H(["#17324c", "#10243d", "#091629"][depth])
    body2 = H(["#1c3a57", "#16304c", "#0e1f36"][depth])
    rim = H(["#3d6a8c", "#4a7fa4", "#5c98bc"][depth])
    dist = y - CAM_REF[1]
    moon_x = np.tan(np.radians(MOON_AZ)) * dist
    moon_z = CAM_REF[2] + np.tan(np.radians(MOON_EL)) * dist / np.cos(np.radians(MOON_AZ))
    moon_r = np.tan(np.radians(10.5)) * dist
    img = B.canvas(LW, LH)

    def P(x, z):
        return zx(x, z)

    def clear_of_moon(x, z, pad=1.0):
        return np.hypot(x - moon_x, z - moon_z) > moon_r * pad

    def stroke_w(pts, w, c1, c2=None, op=1.0, dry=0.15, taper=(0.0, 0.0), soft=0.22):
        q = np.array([P(*p) for p in pts])
        B.path_stroke(img, q, w * K, c1, c2, op, rng.uniform(0, 99), dry, 5, soft, 0, taper)

    def clump(cx, cz, rx, rz, n, c1, c2, rimc, size=(0.5, 1.6)):
        for i in range(n):
            a = rng.uniform(0, 6.28)
            r = np.sqrt(rng.random())
            x, z = cx + np.cos(a) * r * rx, cz + np.sin(a) * r * rz
            lit = (np.cos(a) * 0.6 + np.sin(a) * 0.8) * r
            c = c1 if rng.random() < 0.6 else c2
            if lit > 0.66 and rng.random() < 0.17:
                c = rimc
            p = P(x, z)
            L = rng.uniform(*size)
            B.stroke(img, p[0], p[1], rng.normal(-0.5, 0.7), L * K, L * 0.42 * K, c * rng.uniform(0.85, 1.15), None,
                     0.97, rng.uniform(0, 99), 0.1, 3.5, 0.25, rng.normal(0, 0.5))

    # trunks
    ntr = [32, 21, 14][depth]
    xs = np.linspace(LX0 + 4, LX1 - 4, ntr) + rng.normal(0, (LX1 - LX0) / ntr * 0.42, ntr)
    for x in xs:
        w = rng.uniform(0.55, 1.5) * [1.0, 1.35, 1.7][depth] * (1.9 if rng.random() < 0.14 else 1)
        if abs(x - moon_x) < moon_r * 0.55:
            x = moon_x + np.sign(x - moon_x + 0.1) * moon_r * rng.uniform(0.7, 1.2)
        if depth == 2 and abs(x) < 9:
            x += np.sign(x + 0.01) * 10
        lean = rng.normal(0, 0.075)
        H_ = LZ1 + 8
        zz = np.linspace(LZ0, H_, 14)
        cx = x + lean * (zz - LZ0) + np.cumsum(rng.normal(0, 0.32, 14)) * 0.5
        ww = w * (1 + 1.4 * np.exp(-(zz - LZ0) / 5.0)) * (1 - 0.35 * (zz - LZ0) / (H_ - LZ0))
        trunk = np.stack([cx, zz], 1)
        for j in range(int(5 + w * 3)):
            off = (rng.uniform(-1, 1)) * 0.62
            pts = trunk + np.stack([ww * off, np.zeros(14)], 1)
            c = body if rng.random() < 0.65 else body2
            stroke_w(catmull(pts, 40), ww.mean() * rng.uniform(0.34, 0.62), c * rng.uniform(0.9, 1.1), c * 1.12, 1.0, 0.04)
        stroke_w(catmull(trunk, 40), ww.mean() * 0.72, body, body2, 1.0, 0.0)
        side = 1 if x < moon_x else -1
        a = 0
        while a < 12:
            n = int(rng.integers(2, 5))
            pts = trunk[a:a + n + 1] + np.stack([ww[a:a + n + 1] * 0.80 * side + rng.normal(0, 0.1, len(trunk[a:a + n + 1])),
                                                np.zeros(len(trunk[a:a + n + 1]))], 1)
            if len(pts) > 1 and rng.random() < 0.72:
                stroke_w(catmull(pts, 20), w * rng.uniform(0.06, 0.15), rim * rng.uniform(0.8, 1.15), rim * 0.75,
                         rng.uniform(0.55, 0.95), 0.3, (0.3, 0.4), 0.3)
            a += n
        for j in range(int(w * 12)):
            i = int(rng.integers(0, 12))
            t = rng.random()
            q = trunk[i] * (1 - t) + trunk[i + 1] * t + (ww[i] * rng.uniform(-0.6, 0.6), 0)
            c = body2 * rng.uniform(1.0, 1.35)
            stroke_w([q, q + (lean * 1.6 + rng.normal(0, 0.1), rng.uniform(0.8, 3.4))], rng.uniform(0.07, 0.2), c, None, 0.8, 0.35, (0.3, 0.3))
        # branches and their leaf masses
        for b in range(int(rng.integers(2, 5))):
            i = int(rng.integers(3, 11))
            s = 1 if rng.random() < 0.5 else -1
            p0 = trunk[i] + (ww[i] * 0.4 * s, rng.uniform(-2, 2))
            p1 = p0 + (s * rng.uniform(3, 9), rng.uniform(0.5, 5))
            p2 = p1 + (s * rng.uniform(3, 10), rng.uniform(-2.5, 4))
            if not clear_of_moon(p2[0], p2[1], 0.9):
                continue
            br = catmull([p0, p1, p2], 24)
            stroke_w(br, w * 0.34, body, body2, 1.0, 0.05, (0.0, 0.75))
            stroke_w(br + (0, w * 0.2), w * 0.06, rim * 0.8, None, 0.5, 0.35, (0.1, 0.7))
            for k in range(3):
                tip = br[int(rng.integers(8, 23))]
                d = rng.normal(0, 1, 2)
                tw = catmull([tip, tip + d * 1.5 + (0, 0.8), tip + d * 3.4 + (0, rng.uniform(-1, 1))], 10)
                stroke_w(tw, w * 0.09, body, None, 1.0, 0.1, (0.0, 0.8))
                if p2[1] > 31 and rng.random() < 0.65 and clear_of_moon(tw[-1][0], tw[-1][1], 0.9):
                    clump(tw[-1][0], tw[-1][1], rng.uniform(2, 4.5), rng.uniform(1.2, 2.6), 46, body, body2, rim * 0.9)
    # canopy roof with sky holes
    ceil = [66, 58, 52][depth]
    n = [150, 90, 60][depth]
    for i in range(n):
        x = rng.uniform(LX0, LX1)
        z = ceil + abs(rng.normal(0, 17)) + 5 * np.sin(x / 13 + depth * 2)
        if not clear_of_moon(x, z, 1.15):
            continue
        clump(x, z, rng.uniform(3.5, 9), rng.uniform(2, 5), 80, body * 0.92, body2 * 0.95, rim * 0.85, (0.55, 1.7))
    # hanging moss
    for i in range([40, 60, 70][depth]):
        x = rng.uniform(LX0, LX1)
        z = ceil + rng.uniform(-6, 14)
        if not clear_of_moon(x, z - 5, 1.0):
            continue
        for k in range(int(rng.integers(3, 8))):
            xx = x + rng.normal(0, 1.2)
            L = rng.uniform(3, 12)
            stroke_w(catmull([(xx, z), (xx + rng.normal(0, .5), z - L * .5), (xx + rng.normal(0, .9), z - L)], 14),
                     rng.uniform(0.10, 0.32), body2, body, 0.85, 0.3, (0.05, 0.85))
    # far bank, undergrowth, ferns
    gz = lambda x: -2.6 + fbm3(np.array([x / 14.0, depth * 3.1, 0]), 4, 8) * 4.2 + depth * -0.35
    for x in np.arange(LX0, LX1, 1.0):
        top = gz(x)
        stroke_w([(x, LZ0), (x + rng.normal(0, 0.6), top)], rng.uniform(0.9, 1.7), body, body2, 1.0, 0.05, (0.0, 0.35))
    for i in range([200, 220, 240][depth]):
        x = rng.uniform(LX0, LX1)
        z = gz(x) + rng.uniform(-0.8, 0.5)
        if rng.random() < 0.5:
            clump(x, z, rng.uniform(0.9, 2.8), rng.uniform(0.6, 1.5), 26, body, body2, rim, (0.25, 0.8))
        else:
            for k in range(int(rng.integers(3, 7))):
                s = rng.uniform(-1, 1)
                L = rng.uniform(1.4, 3.8)
                pts = catmull([(x, z - 0.4), (x + s * L * 0.5, z + L * 0.65), (x + s * L * 1.1, z + L * 0.4 - abs(s) * 0.9)], 12)
                c = body2 if rng.random() < 0.8 else rim * 0.8
                stroke_w(pts, rng.uniform(0.09, 0.2), c, body, 0.95, 0.25, (0.05, 0.8))
    # atmosphere: low mist brushed in front of this depth
    al = img[..., 3].copy()
    mist = H(["#2b5474", "#1f4262", "#163350"][depth])
    zz = (np.arange(LH) + 0.5) / LH * (LZ1 - LZ0) + LZ0
    h = np.exp(-np.clip(zz + 3.0, 0, None) / [9.0, 7.5, 6.0][depth])[:, None]
    f = (h * [0.82, 0.68, 0.55][depth]).astype(np.float32)
    rgb = img[..., :3] / np.maximum(img[..., 3:4], 1e-4)
    rgb = rgb * (1 - f[..., None]) + mist * f[..., None]
    img[..., :3] = rgb * al[..., None]
    for i in range([260, 220, 180][depth]):
        x = rng.uniform(LX0, LX1)
        z = rng.uniform(-3.2, 2.5) + abs(rng.normal(0, 1.5))
        L = rng.uniform(4, 16)
        pts = catmull([(x - L / 2, z), (x, z + rng.normal(0, 0.6)), (x + L / 2, z + rng.normal(0, 0.4))], 20)
        q = np.array([P(*p) for p in pts])
        B.path_stroke(img, q, rng.uniform(0.35, 1.3) * K, mist * 1.15, mist * 1.35, rng.uniform(0.07, 0.22), rng.uniform(0, 99),
                      0.35, 5, 0.6, 0, (0.45, 0.45))
    img = B.bleed_rgb(img, 6)
    save_rgba(os.path.join(OUT, name + ".png"), img)


if __name__ == "__main__":
    import time
    t = time.time()
    os.makedirs(OUT, exist_ok=True)
    sky()
    print("sky", time.time() - t)
    for i, (n, y) in enumerate(LAYERS):
        paint_layer(n, y, 300 + i)
        print(n, time.time() - t)
