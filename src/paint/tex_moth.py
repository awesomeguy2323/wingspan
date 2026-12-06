"""Hand-painted moth wing textures. Colour fields are designed here and then laid down
stroke by stroke with the brush engine, strokes following the vein anatomy."""
import sys, os
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo import moth as M
from geo.common import fbm3, norm
from paint import brush as B

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "tex")
W = 2048


class Wing:
    def __init__(self, outline, box):
        self.box = box
        self.out = M.outline_dense(outline, 900)

    def px(self, p):
        x0, y0, s = self.box
        return (np.asarray(p) - (x0, y0)) / s * W

    def local(self):
        x0, y0, s = self.box
        g = (np.arange(W) + 0.5) / W * s
        return np.meshgrid(g + x0, g + y0)

    def mask(self, grow=0.0):
        im = Image.new("L", (W * 2, W * 2), 0)
        d = ImageDraw.Draw(im)
        pts = self.px(self.out) * 2
        d.polygon([tuple(p) for p in pts], fill=255)
        m = np.array(im.resize((W, W), Image.LANCZOS), np.float32) / 255
        return m

    def inside_samples(self, n, rng, pad=0.02):
        x0, y0, s = self.box
        m = self.mask()
        import cv2
        k = int(pad / s * W) | 1
        md = cv2.dilate(m, np.ones((k, k), np.uint8))
        ys, xs = np.nonzero(md > 0.3)
        i = rng.integers(0, len(xs), n)
        p = np.stack([xs[i], ys[i]], 1) + rng.random((n, 2))
        return p / W * s + (x0, y0)


def H(s):
    return B.hexc(s)


def mixf(a, b, t):
    t = np.clip(t, 0, 1)[..., None]
    return a * (1 - t) + b * t


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def noise2(X, Y, s, seed):
    return fbm3(np.stack([X * s, Y * s, np.zeros_like(X)], -1), 4, seed)


# ------------------------------------------------------------ forewing field
def fore_field(X, Y):
    r = np.hypot(X, Y - 0.01)
    th = np.arctan2(Y, X + 1e-6)
    n1 = noise2(X, Y, 7, 3)
    n2 = noise2(X, Y, 19, 11)
    c = np.zeros(X.shape + (3,)) + H("#75665f")
    c = mixf(c, H("#938188"), smooth(0.45, 0.7, n1))
    c = mixf(c, H("#5b4a43"), smooth(0.52, 0.75, noise2(X, Y, 11, 29)))
    rw = r + (n2 - 0.5) * 0.045
    wig = 0.022 * np.sin(th * 17 + 1.0) + 0.012 * np.sin(th * 33)
    c = mixf(c, H("#46363a"), smooth(0.27, 0.12, rw))                       # basal shade
    am = rw - (0.305 + wig * 0.9)
    c = mixf(c, H("#b09d8e"), smooth(0.075, 0.015, np.abs(am - 0.035)))      # pale band
    c = mixf(c, H("#2c2024"), smooth(0.020, 0.005, np.abs(am)))              # antemedial line
    med = smooth(0.33, 0.42, rw) * smooth(0.64, 0.55, rw)
    c = mixf(c, H("#6b5a5c"), med * 0.55)
    pm = rw - (0.655 + wig * 1.25)
    c = mixf(c, H("#bda997"), smooth(0.085, 0.01, np.abs(pm - 0.045)))
    c = mixf(c, H("#31232a"), smooth(0.017, 0.004, np.abs(pm)))
    c = mixf(c, H("#31232a"), smooth(0.010, 0.002, np.abs(pm - 0.105)) * 0.75)
    c = mixf(c, H("#574640"), smooth(0.76, 0.93, rw) * 0.9)
    # tornal shadow blotch and apical crescent
    d = np.hypot((X - 0.60) / 0.17, (Y + 0.215) / 0.075) + (n1 - 0.5) * 0.9
    c = mixf(c, H("#2d1f20"), smooth(1.15, 0.6, d))
    d = np.hypot((X - 0.855) / 0.12, (Y - 0.165) / 0.045) + (n2 - 0.5) * 0.7
    c = mixf(c, H("#cdbba6"), smooth(1.2, 0.7, d))
    d = np.hypot((X - 0.875) / 0.095, (Y - 0.085) / 0.050) + (n2 - 0.5) * 0.7
    c = mixf(c, H("#2b1d21"), smooth(1.15, 0.7, d))
    # central cloud
    d = np.hypot((X - 0.50) / 0.20, (Y + 0.09) / 0.07) + (n1 - 0.5) * 1.2
    c = mixf(c, H("#4a393a"), smooth(1.2, 0.5, d) * 0.85)
    # discal spot
    d = np.hypot((X - 0.475 + (Y - 0.04) * 0.4) / 0.036, (Y - 0.045) / 0.027) + (n2 - 0.5) * 0.35
    c = mixf(c, H("#d3c1a9"), smooth(1.75, 1.25, d) * smooth(0.95, 1.2, d))
    c = mixf(c, H("#241619"), smooth(1.05, 0.85, d))
    # costa shading
    c = mixf(c, H("#4a3a3a"), smooth(0.12, 0.19, Y - 0.02 * np.sin(X * 8)) * smooth(0.75, 0.6, X) * 0.6)
    return c


def hind_field(X, Y):
    r = np.hypot(X, Y)
    n1 = noise2(X, Y, 8, 51)
    n2 = noise2(X, Y, 23, 61)
    rw = r + (n1 - 0.5) * 0.09
    c = np.zeros(X.shape + (3,)) + H("#7a2338")
    c = mixf(c, H("#c23a31"), smooth(0.10, 0.28, rw))
    c = mixf(c, H("#e0662f"), smooth(0.30, 0.46, rw))
    c = mixf(c, H("#e9a152"), smooth(0.47, 0.60, rw))
    c = mixf(c, H("#a77f63"), smooth(0.59, 0.70, rw))
    c = mixf(c, H("#d84063"), smooth(0.55, 0.75, n2) * smooth(0.5, 0.25, rw) * 0.8)
    return c


def eye_layers(X, Y):
    """returns (colour, coverage, emission) for the eyespot"""
    n1 = noise2(X, Y, 28, 71)
    n2 = noise2(X, Y, 60, 83)
    dx, dy = X - M.EYE_C[0], Y - M.EYE_C[1]
    d = np.hypot(dx / 1.04, dy / 0.98) / M.EYE_R + (n1 - 0.5) * 0.055
    ang = np.arctan2(dy, dx)
    col = np.zeros(X.shape + (3,))
    em = np.zeros(X.shape)
    cov = smooth(1.33, 1.27, d)

    def ring(r0, r1, c, e, soft=0.025):
        nonlocal col, em
        w = smooth(r0 - soft, r0 + soft, d) * smooth(r1 + soft, r1 - soft, d)
        col = mixf(col, c, w)
        em = em * (1 - w) + e * w

    col[:] = H("#e9d4a6")
    em[:] = 0.5
    ring(-1, 1.18, H("#0b0610"), 0.0)
    ring(-1, 0.935, H("#e8431c"), 1.25)
    ring(-1, 0.875, H("#ffae24"), 2.0)
    streak = 0.5 + 0.5 * np.sin(ang * 46 + n1 * 14)
    gold2 = smooth(0.80, 0.72, d) * smooth(0.66, 0.76, d)
    col = mixf(col, H("#ffe07a"), gold2)
    em = em * (1 - gold2) + 2.6 * gold2
    ring(-1, 0.695, H("#120a1c"), 0.0, 0.012)
    ring(-1, 0.665, H("#159a9f"), 1.2, 0.012)
    teal = smooth(0.66, 0.60, d) * smooth(0.47, 0.57, d) * smooth(0.45, 0.65, streak)
    col = mixf(col, H("#6ff2dc"), teal)
    em = em * (1 - teal) + 2.2 * teal
    ring(-1, 0.50, H("#0d0a2c"), 0.05, 0.015)
    violet = smooth(0.45, 0.15, d) * smooth(0.45, 0.75, n1)
    col = mixf(col, H("#2d1a63"), violet)
    # fine radial scale streaks across rings
    s = (np.sin(ang * 93 + n2 * 23) * 0.5 + 0.5)
    col = col * (0.88 + 0.24 * smooth(0.3, 0.8, s))[..., None]
    # catch-lights: crescent toward the midline/world-up, plus two sparks
    cx, cy = dx / M.EYE_R, dy / M.EYE_R
    a = np.hypot(cx + 0.17, cy + 0.19)
    bb = np.hypot(cx + 0.08, cy + 0.08)
    cres = smooth(0.175, 0.145, a) * smooth(0.135, 0.17, bb)
    sp = smooth(0.062, 0.045, np.hypot(cx - 0.19, cy - 0.17)) + smooth(0.032, 0.02, np.hypot(cx - 0.27, cy - 0.05))
    cl = np.clip(cres + sp, 0, 1)
    col = mixf(col, H("#fff7e4"), cl)
    em = em * (1 - cl) + 3.0 * cl
    return col, cov, em


# ------------------------------------------------------------ stroke reconstruction
def lay_strokes(img, wing, field_img, n, hl, hw, rng, jitter=0.05, ang_jit=0.18, opacity=0.95, dry=0.25,
                flow=None, hue_j=0.03):
    s = wing.box[2]
    P = wing.inside_samples(n, rng, 0.035)
    q = np.clip(wing.px(P).astype(int), 0, W - 1)
    cols = field_img[q[:, 1], q[:, 0]]
    px = wing.px(P)
    for i in range(n):
        p = P[i]
        if flow is None:
            ang = np.arctan2(p[1] + 0.0, p[0] + 0.06)
        else:
            ang = flow(p)
        ang += rng.normal(0, ang_jit)
        v = 1 + rng.normal(0, jitter)
        c = np.clip(cols[i] * v + rng.normal(0, hue_j, 3) * 0.5, 0, 1)
        c2 = np.clip(c * (1 + rng.normal(0, jitter * 2.2)), 0, 1)
        B.stroke(img, px[i, 0], px[i, 1], ang, hl / s * W * rng.uniform(0.6, 1.4), hw / s * W * rng.uniform(0.6, 1.4),
                 c, c2, opacity, rng.uniform(0, 100), dry, 4.5, 0.28, rng.normal(0, 0.18))


def curve(img, wing, pts, width, color, rng, color2=None, opacity=1.0, dry=0.2, taper=(0.25, 0.3), jit=0.0015,
          mode=0):
    from geo.common import catmull
    p = catmull(np.array(pts, float), max(12, len(pts) * 10))
    p = p + rng.normal(0, jit, p.shape)
    B.path_stroke(img, wing.px(p), width / wing.box[2] * W, color, color2, opacity, rng.uniform(0, 90), dry, 4.0,
                  0.3, mode, taper)


def veins(wing, ends, rng):
    out = []
    for e in ends:
        e = np.array(e, float)
        mid = e * 0.55 + (0.0, 0.028 * np.sign(e[1] + 0.08))
        out.append([(0.012, 0.0), tuple(e * 0.25 + (0, 0.008)), tuple(mid), tuple(e * 0.985)])
    return out


FORE_VEINS = [(0.88, 0.19), (1.0, 0.145), (0.95, 0.07), (0.955, -0.01), (0.90, -0.085), (0.815, -0.17),
              (0.70, -0.24), (0.55, -0.28), (0.33, -0.20)]
HIND_VEINS = [(0.55, 0.015), (0.665, -0.11), (0.66, -0.23), (0.64, -0.35), (0.52, -0.47), (0.36, -0.52),
              (0.19, -0.465), (0.07, -0.33)]


def finish(name, img, wing, mask, rim=None):
    rgb = img[..., :3] / np.maximum(img[..., 3:4], 1e-4)
    out = np.concatenate([rgb, mask[..., None]], -1).astype(np.float32)
    B.save_png(os.path.join(OUT, name), out, premultiplied=False)


def edge_work(img, wing, rng, dark, light, n=360):
    out = wing.out
    N = len(out)
    for i in range(n):
        k = rng.integers(0, N)
        seg = [out[(k + j) % N] for j in range(0, int(rng.integers(5, 14)))]
        c = out.mean(0)
        seg = np.array(seg)
        inward = norm(c - seg)
        off = rng.uniform(0.003, 0.016)
        col = dark if off < 0.010 else light
        B.path_stroke(img, wing.px(seg + inward * off), rng.uniform(0.0025, 0.006) / wing.box[2] * W, col,
                      col * 1.2, rng.uniform(0.6, 0.95), rng.uniform(0, 50), 0.2)


def paint_fore(under=False):
    rng = np.random.default_rng(7 if not under else 8)
    w = Wing(M.FORE_OUTLINE, M.FORE_UVBOX)
    X, Y = w.local()
    F = fore_field(X, Y).astype(np.float32)
    if under:
        F = (F * np.array([0.78, 0.70, 0.70]) * 0.85 + H("#4a3330") * 0.18).astype(np.float32)
    img = B.canvas(W, W, H("#6d5d58"))
    lay_strokes(img, w, F, 1500, 0.060, 0.020, rng, 0.07)
    lay_strokes(img, w, F, 5200, 0.027, 0.0075, rng, 0.07, 0.15)
    lay_strokes(img, w, F, 5200, 0.012, 0.0036, rng, 0.09, 0.25, 0.9, 0.15)
    # veins: a shadow line and a light line
    for v in veins(w, FORE_VEINS, rng):
        curve(img, w, v, 0.0036, H("#33252a"), rng, H("#46363a"), 0.62, 0.15, (0.02, 0.6))
        curve(img, w, [(x - 0.002, y + 0.0055) for x, y in v], 0.0022, H("#bfae9c"), rng, H("#a8938a"), 0.5, 0.35,
              (0.1, 0.6))
    if not under:
        # crisp wavy cross-lines painted by hand
        for base, wd, col in ((0.305, 0.0065, "#241a1f"), (0.655, 0.0058, "#281c22"), (0.76, 0.0030, "#2e2126"),
                              (0.347, 0.0030, "#d3c2ad"), (0.70, 0.0030, "#d8c8b2")):
            th = np.linspace(-0.62, 0.60, 90)
            if base < 0.5:
                th = np.linspace(-0.85, 0.55, 80)
            m = 0.9 if base < 0.5 else 1.25
            rr = base + (0.022 * np.sin(th * 17 + 1.0) + 0.012 * np.sin(th * 33)) * m
            pts = np.stack([rr * np.cos(th), rr * np.sin(th) + 0.01], 1)
            for a in range(0, len(pts) - 8, 7):
                if rng.random() < 0.9:
                    curve(img, w, pts[a:a + 10][::3], wd * rng.uniform(0.6, 1.25), H(col), rng, H(col) * 1.25,
                          rng.uniform(0.75, 0.98), 0.12, (0.3, 0.3), 0.001)
        # chevrons toward the margin
        for t in np.linspace(-0.40, 0.50, 11):
            rr = 0.845 + rng.normal(0, 0.008)
            a = (rr * np.cos(t), rr * np.sin(t) + 0.012)
            b = ((rr - 0.035) * np.cos(t + 0.036), (rr - 0.035) * np.sin(t + 0.036) + 0.012)
            c = (rr * np.cos(t + 0.072), rr * np.sin(t + 0.072) + 0.012)
            curve(img, w, [a, b, c], 0.0036, H("#cbb9a7"), rng, H("#a58f86"), 0.85, 0.25)
        # discal comma, bright flecks
        curve(img, w, [(0.462, 0.06), (0.478, 0.044), (0.488, 0.026)], 0.0045, H("#efe2cc"), rng, None, 0.95, 0.05)
        for _ in range(90):
            p = w.inside_samples(1, rng, 0.0)[0]
            a = np.arctan2(p[1], p[0] + 0.05)
            L = rng.uniform(0.008, 0.02)
            curve(img, w, [p, p + (np.cos(a) * L, np.sin(a) * L)], rng.uniform(0.0016, 0.0032),
                  H("#d9cbb5") if rng.random() < 0.55 else H("#1f1519"), rng, None, rng.uniform(0.55, 0.9), 0.3)
        # costal ticks
        for x in np.linspace(0.1, 0.86, 17):
            y = np.interp(x, [0.0, 0.16, 0.34, 0.55, 0.76, 0.92], [0.045, 0.105, 0.165, 0.20, 0.215, 0.205])
            curve(img, w, [(x, y + 0.002), (x + 0.012, y - 0.022 - rng.uniform(0, 0.018))], rng.uniform(0.003, 0.006),
                  H("#241a1e"), rng, None, 0.85, 0.25, (0.05, 0.7))
    # long basal hair strokes
    for _ in range(380):
        a = rng.uniform(-0.75, 0.5)
        r0 = rng.uniform(0.0, 0.11)
        p0 = np.array([np.cos(a), np.sin(a)]) * r0
        p1 = p0 + np.array([np.cos(a + rng.normal(0, .1)), np.sin(a + rng.normal(0, .1))]) * rng.uniform(0.04, 0.14)
        curve(img, w, [p0, (p0 + p1) / 2 + (0, 0.004), p1], 0.0022,
              H("#b3a294") if rng.random() < 0.45 else H("#4b3a39"), rng, None, 0.8, 0.35, (0.05, 0.8))
    edge_work(img, w, rng, H("#2a1d20"), H("#c2b09f"), 330)
    finish("fore_under.png" if under else "fore_top.png", img, w, w.mask())


def paint_hind():
    rng = np.random.default_rng(17)
    w = Wing(M.HIND_OUTLINE, M.HIND_UVBOX)
    X, Y = w.local()
    F = hind_field(X, Y).astype(np.float32)
    img = B.canvas(W, W, H("#b4463a"))
    lay_strokes(img, w, F, 1100, 0.045, 0.016, rng, 0.07)
    lay_strokes(img, w, F, 4200, 0.020, 0.0055, rng, 0.08, 0.14)
    lay_strokes(img, w, F, 3600, 0.009, 0.0028, rng, 0.10, 0.2, 0.85, 0.15)
    for v in veins(w, HIND_VEINS, rng):
        curve(img, w, v, 0.0027, H("#5b1626"), rng, H("#7a2330"), 0.6, 0.2, (0.02, 0.6))
        curve(img, w, [(x, y + 0.004) for x, y in v], 0.0017, H("#ffc27a"), rng, H("#ff8a5a"), 0.55, 0.35, (0.1, 0.6))
    # marginal double lines (the Io-moth echo)
    out = w.out
    c = np.array([0.20, -0.14])
    for inset, wd, col in ((0.935, 0.0062, "#35101f"), (0.875, 0.0045, "#42142a"), (0.905, 0.0030, "#ffd28a")):
        pts = c + (out - c) * inset
        sel = pts[(pts[:, 1] < -0.12) | (pts[:, 0] > 0.56)]
        sel = sel[np.argsort(np.arctan2(sel[:, 1] - c[1], sel[:, 0] - c[0]))]
        for a in range(0, len(sel) - 20, 17):
            curve(img, w, sel[a:a + 22][::5], wd, H(col), rng, H(col) * 1.2, 0.9, 0.12, (0.2, 0.2))
    base_rgb = img[..., :3] / np.maximum(img[..., 3:4], 1e-4)
    # eyespot: field then stroke reconstruction with ring-tangent and radial brushwork
    ecol, cov, em = eye_layers(X, Y)
    eye = B.canvas(W, W)
    eye[..., :3] = ecol
    eye[..., 3] = 1
    Ef = ecol.astype(np.float32)
    for n, hl, hw, mode, op in ((2300, 0.017, 0.0042, "tan", 0.8), (2600, 0.012, 0.0022, "rad", 0.55)):
        rr = np.sqrt(rng.random(n)) * M.EYE_R * 1.25
        aa = rng.uniform(0, 2 * np.pi, n)
        P = M.EYE_C + np.stack([np.cos(aa) * rr, np.sin(aa) * rr], 1)
        q = np.clip(w.px(P).astype(int), 0, W - 1)
        for i in range(n):
            col = Ef[q[i, 1], q[i, 0]]
            ang = aa[i] + (np.pi / 2 if mode == "tan" else 0) + rng.normal(0, 0.08)
            px = w.px(P[i])
            j = 1 + rng.normal(0, 0.07)
            B.stroke(eye, px[0], px[1], ang, hl / w.box[2] * W * rng.uniform(0.6, 1.3), hw / w.box[2] * W,
                     np.clip(col * j, 0, 1), np.clip(col * (j + 0.16), 0, 1), op, rng.uniform(0, 99), 0.25, 4.0, 0.3,
                     (0.25 if mode == "tan" else 0.0))
    # restore crisp catchlights on top
    ex = M.EYE_C
    for _ in range(26):
        a = rng.uniform(3.35, 4.9)
        rr = M.EYE_R * rng.uniform(0.235, 0.30)
        pts = [ex + rr * np.array([np.cos(a + k), np.sin(a + k)]) for k in (-0.16, 0, 0.16)]
        curve(eye, w, pts, rng.uniform(0.0022, 0.0048), H("#fffaf0"), rng, H("#ffeccc"), 0.95, 0.1)
    for off, rad in (((0.19, 0.17), 0.0085), ((0.27, 0.05), 0.0045)):
        p = w.px(ex + np.array(off) * M.EYE_R)
        B.stroke(eye, p[0], p[1], 0.7, rad / w.box[2] * W * 1.2, rad / w.box[2] * W, H("#fffaf0"), None, 1.0, 3, 0.0, 4, 0.2)
    ergb = eye[..., :3] / np.maximum(eye[..., 3:4], 1e-4)
    edge_n = noise2(X, Y, 90, 5)
    d = np.hypot((X - ex[0]) / 1.04, (Y - ex[1]) / 0.98) / M.EYE_R + (edge_n - 0.5) * 0.12
    a = smooth(1.31, 1.25, d)[..., None]
    img[..., :3] = base_rgb * (1 - a) + ergb * a
    img[..., 3] = 1
    # hairy base, edge work
    for _ in range(520):
        a = rng.uniform(-1.45, 0.15)
        r0 = rng.uniform(0.0, 0.09)
        p0 = np.array([np.cos(a), np.sin(a)]) * r0
        p1 = p0 + np.array([np.cos(a + rng.normal(0, .12)), np.sin(a + rng.normal(0, .12))]) * rng.uniform(0.04, 0.12)
        curve(img, w, [p0, (p0 + p1) / 2, p1], 0.002, H("#e8896a") if rng.random() < 0.4 else H("#74243a"), rng, None,
              0.75, 0.35, (0.05, 0.8))
    edge_work(img, w, rng, H("#3b1522"), H("#e9b98a"), 260)
    finish("hind_top.png", img, w, w.mask())
    # emission strength (stored /3)
    rgb = img[..., :3]
    lum = rgb @ np.array([0.3, 0.55, 0.15])
    fieldem = 0.42 * smooth(0.04, 0.5, lum)
    a = smooth(1.33, 1.24, d)
    emis = fieldem * (1 - a) + (em * (0.45 + 0.75 * smooth(0.0, 0.7, lum))) * a
    g = np.clip(emis / 3.0, 0, 1).astype(np.float32)
    B.save_png(os.path.join(OUT, "hind_emit.png"), np.repeat(g[..., None], 3, 2), premultiplied=False)
    # underside
    F2 = (F * 0.35 + H("#5d4a45") * 0.65).astype(np.float32)
    u = B.canvas(W, W, H("#5d4a45"))
    lay_strokes(u, w, F2, 1200, 0.040, 0.013, rng, 0.08)
    lay_strokes(u, w, F2, 3600, 0.015, 0.0042, rng, 0.1)
    for v in veins(w, HIND_VEINS, rng):
        curve(u, w, v, 0.003, H("#8e776b"), rng, None, 0.6, 0.2, (0.02, 0.6))
    edge_work(u, w, rng, H("#2e2022"), H("#b19c8c"), 240)
    finish("hind_under.png", u, w, w.mask())


def paint_wing_normals():
    """brush-stroke normal map: light breaks into strokes along the veins."""
    for name, outline, box, seed in (("fore_nrm.png", M.FORE_OUTLINE, M.FORE_UVBOX, 41),
                                     ("hind_nrm.png", M.HIND_OUTLINE, M.HIND_UVBOX, 42)):
        rng = np.random.default_rng(seed)
        w = Wing(outline, box)
        img = B.canvas(W, W, (0.5, 0.5, 1.0))
        P = w.inside_samples(2600, rng, 0.04)
        px = w.px(P)
        for i, p in enumerate(P):
            ang = np.arctan2(p[1], p[0] + 0.06) + rng.normal(0, 0.15)
            tx, ty = rng.normal(0, 0.20, 2)
            col = np.array([0.5 + tx, 0.5 + ty, 1.0], np.float32)
            B.stroke(img, px[i, 0], px[i, 1], ang, rng.uniform(0.03, 0.075) / w.box[2] * W,
                     rng.uniform(0.007, 0.018) / w.box[2] * W, col, None, 0.95, rng.uniform(0, 80), 0.3, 6.0, 0.18,
                     rng.normal(0, 0.2))
        out = img[..., :3] / np.maximum(img[..., 3:4], 1e-4)
        B.save_png(os.path.join(OUT, name), out.astype(np.float32), premultiplied=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    import time
    t = time.time()
    paint_fore(False)
    print("fore", time.time() - t)
    paint_fore(True)
    paint_hind()
    paint_wing_normals()
    print("done", time.time() - t)
