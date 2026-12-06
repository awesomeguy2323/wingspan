"""THE EYES. Painted light: eye rings (24 re-struck drawings, played on 2s), a separate
pupil and catch-lights so the gaze can move, and the colossal wing-light (24 drawings)."""
import sys, os
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo import moth as M
from geo.common import fbm3, catmull, resample_arclen, norm
from paint import brush as B

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "eyes")
H = B.hexc
NDRAW = 24
ESIZE = 2048
EHALF = 1.62          # texture half-width in eye radii


def P(u, v):
    return np.array([(u / EHALF * 0.5 + 0.5) * ESIZE, (v / EHALF * 0.5 + 0.5) * ESIZE])


K = ESIZE / (2 * EHALF)   # px per eye radius


def radial_grid(size, half):
    g = ((np.arange(size) + 0.5) / size - 0.5) * 2 * half
    u, v = np.meshgrid(g, g)
    return u, v, np.hypot(u, v), np.arctan2(v, u)


def sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def over(img, rgb, a):
    a = a[..., None].astype(np.float32)
    img[..., :3] = img[..., :3] * (1 - a) + np.asarray(rgb, np.float32) * a
    img[..., 3:4] = img[..., 3:4] * (1 - a) + a


def lerp_pal(t, stops):
    xs = [s[0] for s in stops]
    cols = np.array([H(s[1]) for s in stops])
    return np.stack([np.interp(t, xs, cols[:, i]) for i in range(3)], -1)


def tube_stroke(img, r0, th0, length, curl, width, c1, c2, op, seed, dry=0.15, taper=(0.15, 0.75), mode=0):
    s = np.linspace(0, 1, 14)
    r = r0 + length * s
    th = th0 + curl * s ** 1.6
    pts = np.stack([np.cos(th) * r, np.sin(th) * r], 1)
    px = (pts / EHALF * 0.5 + 0.5) * ESIZE
    B.path_stroke(img, px, width * K, c1, c2, op, seed, dry, 4.0, 0.35, mode, taper)


def radial_dab(img, r, th, hl, hw, c1, c2, op, seed, dry=0.2, jit=0.0, tang=False):
    p = P(np.cos(th) * r, np.sin(th) * r)
    ang = th + (np.pi / 2 if tang else 0) + jit
    B.stroke(img, p[0], p[1], ang, hl * K, hw * K, c1, c2, op, seed, dry, 4.0, 0.3)


def eye_drawing(d):
    ph = d / NDRAW
    rng = np.random.default_rng(1234)
    noise_rng = np.random.default_rng(9000 + d)
    img = B.canvas(ESIZE, ESIZE)
    u, v, r, th = radial_grid(ESIZE, EHALF)
    n1 = fbm3(np.stack([np.cos(th) * 5, np.sin(th) * 5, r * 2.0 - ph * 0], -1), 4, 3).astype(np.float32)
    n2 = fbm3(np.stack([np.cos(th) * 17, np.sin(th) * 17, r * 7.0], -1), 3, 5).astype(np.float32)
    TAU = 2 * np.pi
    # ---------------- aura
    a = (sm(1.60, 1.02, r + (n1 - 0.5) * 0.35) ** 1.6) * 0.52
    over(img, lerp_pal(r, [(1.0, "#ff5a2a"), (1.2, "#e0206a"), (1.45, "#6a1a8a"), (1.62, "#2a1060")]), a)
    for i in range(240):
        t0 = rng.uniform(0, TAU)
        rr = rng.uniform(1.03, 1.33)
        fl = np.sin(TAU * (ph * rng.integers(1, 3) + rng.random()))
        c = lerp_pal(rr + rng.uniform(-0.05, 0.05), [(1.0, "#ff7a2c"), (1.2, "#f0306e"), (1.45, "#7a22a0")])
        tube_stroke(img, rr, t0 + 0.02 * fl, rng.uniform(0.1, 0.32) * (1 + 0.25 * fl), rng.uniform(0.15, 0.55),
                    rng.uniform(0.012, 0.034), c, c * 1.18, rng.uniform(0.35, 0.75), rng.uniform(0, 99), 0.4)
    # ---------------- flame lashes: the eyes' living edge
    for i in range(150):
        t0 = i / 150 * TAU + rng.normal(0, 0.02)
        upper = max(0.0, np.sin(t0))
        k = int(rng.integers(1, 3))
        o = rng.random()
        fl = np.sin(TAU * (ph * k + o))
        fl2 = np.sin(TAU * (ph * (k + 1) + o * 3))
        L = (rng.uniform(0.10, 0.30) + (upper ** 2) * 0.16 + (0.22 if rng.random() < 0.08 else 0)) * (1 + 0.24 * fl)
        curl = (0.26 + 0.14 * rng.random()) * (1 if np.cos(t0) < 0 else -1) * (0.4 + upper) + 0.08 * fl2
        pal = rng.random()
        c1 = H("#ffd25a") if pal < 0.3 else (H("#ff6a1e") if pal < 0.68 else H("#ff2f68"))
        c2 = H("#fff0b0") if pal < 0.3 else H("#ffab38")
        tube_stroke(img, 1.045, t0 + 0.018 * fl2, L, curl, rng.uniform(0.010, 0.027), c1, c2, 0.97,
                    rng.uniform(0, 99), 0.12, (0.06, 0.85))
        if rng.random() < 0.5:
            tube_stroke(img, 1.05, t0 + 0.012, L * 0.55, curl * 0.6, 0.0055, H("#fff6d8"), H("#ffd27a"), 0.9,
                        rng.uniform(0, 99), 0.1, (0.1, 0.8))
    # ---------------- cream halo
    wob = (n1 - 0.5) * 0.05
    a = sm(1.135, 1.095, r + wob + (n2 - 0.5) * 0.045)
    over(img, lerp_pal(r, [(0.98, "#ffb964"), (1.06, "#ffe6b8"), (1.13, "#ff9a52")]), a)
    for i in range(900):
        o = rng.random()
        t0 = rng.uniform(0, TAU)
        rr = 1.015 + ((o + ph) % 1.0) * 0.085
        c = [H("#fff3cf"), H("#ffd58c"), H("#ff9646")][int(rng.integers(0, 3))]
        radial_dab(img, rr, t0, rng.uniform(0.018, 0.05), rng.uniform(0.0045, 0.009), c, c * 1.1, 0.9,
                   rng.uniform(0, 99), 0.25, rng.normal(0, 0.12))
    # ---------------- black ring
    a = sm(1.028, 1.008, r + wob + (n2 - 0.5) * 0.028)
    over(img, lerp_pal(r, [(0.8, "#1a0618"), (0.92, "#07030f"), (1.03, "#250a24")]), a)
    for i in range(520):
        t0 = rng.uniform(0, TAU) + ph * 0.18 * (1 if i % 2 else -1)
        rr = rng.uniform(0.815, 0.995)
        c = [H("#2e0e3e"), H("#12081f"), H("#4a1238"), H("#05020a")][int(rng.integers(0, 4))]
        radial_dab(img, rr, t0, rng.uniform(0.05, 0.13), rng.uniform(0.006, 0.014), c, c * 1.15, 0.85,
                   rng.uniform(0, 99), 0.35, rng.normal(0, 0.05), True)
    for i in range(90):  # embers swimming in the dark ring
        o = rng.random()
        t0 = rng.uniform(0, TAU) + ph * 0.35
        rr = rng.uniform(0.83, 0.98)
        c = [H("#ff4a24"), H("#e23078"), H("#2fd7cf")][int(rng.integers(0, 3))]
        radial_dab(img, rr, t0, rng.uniform(0.006, 0.026), rng.uniform(0.0022, 0.004), c, None,
                   0.85 * (0.5 + 0.5 * np.sin(TAU * (ph * 2 + o))), rng.uniform(0, 99), 0.1, 0, True)
    # ---------------- gold ring
    a = sm(0.822, 0.800, r + wob * 0.6 + (n2 - 0.5) * 0.04)
    over(img, lerp_pal(r + (n1 - 0.5) * 0.05, [(0.60, "#fff6c8"), (0.655, "#ffdc4a"), (0.73, "#ffa514"),
                                                (0.79, "#ff5610"), (0.82, "#c61a1e")]), a)
    for i in range(1500):
        o = rng.random()
        t0 = rng.uniform(0, TAU) + 0.012 * np.sin(TAU * (ph + o))
        rr = 0.625 + ((o + ph * (1 if rng.random() < 0.8 else 2)) % 1.0) * 0.185
        base = lerp_pal(rr + rng.normal(0, 0.028), [(0.62, "#fff4b8"), (0.68, "#ffd23a"), (0.75, "#ff8e12"),
                                                    (0.82, "#e0321a")])
        j = rng.uniform(0.82, 1.2)
        radial_dab(img, rr, t0, rng.uniform(0.022, 0.07), rng.uniform(0.004, 0.0095), np.clip(base * j, 0, 1),
                   np.clip(base * j * 1.18, 0, 1), 0.88, rng.uniform(0, 99), 0.3, rng.normal(0, 0.06))
    # ---------------- separator and iris
    a = sm(0.625, 0.610, r + wob * 0.4 + (n2 - 0.5) * 0.022)
    over(img, np.broadcast_to(H("#0b0512"), r.shape + (3,)), a)
    a = sm(0.592, 0.580, r + wob * 0.3 + (n2 - 0.5) * 0.018)
    over(img, lerp_pal(r + (n1 - 0.5) * 0.08, [(0.36, "#04233f"), (0.44, "#0a5d78"), (0.52, "#12a8a4"),
                                              (0.565, "#6ff0da"), (0.59, "#0d6a72")]), a)
    for i in range(1150):
        o = rng.random()
        t0 = rng.uniform(0, TAU) + 0.02 * np.sin(TAU * (ph + o * 2))
        rr = rng.uniform(0.40, 0.555)
        bright = 0.5 + 0.5 * np.sin(TAU * (ph + o) + t0 * 3)
        pal = rng.random()
        if pal < 0.42:
            c = H("#35d9cd")
        elif pal < 0.62:
            c = H("#b9fff0")
        elif pal < 0.85:
            c = H("#1268a6")
        else:
            c = H("#06304f")
        radial_dab(img, rr + 0.015 * np.sin(TAU * (ph + o)), t0, rng.uniform(0.02, 0.075), rng.uniform(0.0028, 0.0065),
                   np.clip(c * (0.75 + 0.4 * bright), 0, 1), np.clip(c * 1.2, 0, 1), 0.85, rng.uniform(0, 99), 0.3,
                   rng.normal(0, 0.05))
    for i in range(90):  # golden flecks bleeding into the iris
        t0 = rng.uniform(0, TAU)
        radial_dab(img, rng.uniform(0.545, 0.585), t0, rng.uniform(0.01, 0.028), 0.0035, H("#ffe79a"), None, 0.85,
                   rng.uniform(0, 99), 0.15, rng.normal(0, 0.05))
    # dark well under the pupil
    a = sm(0.425, 0.40, r)
    over(img, np.broadcast_to(H("#05031a"), r.shape + (3,)), a)
    save_rgba(os.path.join(OUT, f"eye_{d:02d}.png"), img)
    return d


def save_rgba(path, img):
    out = img.copy()
    al = out[..., 3:4]
    out[..., :3] = out[..., :3] / np.maximum(al, 1e-4)
    B.save_png(path, np.clip(out, 0, 1), premultiplied=False)


def pupil():
    rng = np.random.default_rng(77)
    S = 1024
    half = 0.56
    k = S / (2 * half)
    img = B.canvas(S, S)
    u, v, r, th = radial_grid(S, half)
    n1 = fbm3(np.stack([u * 7, v * 7, np.zeros_like(u)], -1), 4, 13).astype(np.float32)
    n2 = fbm3(np.stack([np.cos(th) * 14, np.sin(th) * 14, r * 9], -1), 3, 19).astype(np.float32)
    a = sm(0.455, 0.40, r + (n2 - 0.5) * 0.07)
    over(img, lerp_pal(r + (n1 - 0.5) * 0.25, [(0.0, "#05020f"), (0.22, "#0b0630"), (0.34, "#14094a"),
                                              (0.41, "#07041c"), (0.46, "#030110")]), a)

    def px(x, y):
        return (np.array([x, y]) / half * 0.5 + 0.5) * S

    # slow violet nebula swirling inside the abyss
    for i in range(320):
        t0 = rng.uniform(-3.4, 0.9)
        rr = rng.uniform(0.10, 0.37)
        s = np.linspace(0, 1, 12)
        ang = t0 + s * rng.uniform(0.25, 0.9)
        rad = rr + s * rng.normal(0, 0.03)
        pts = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1)
        w = np.clip(1 - abs(t0 + 1.4) / 2.4, 0, 1)
        c = [H("#2a1466"), H("#40207e"), H("#173a86"), H("#6a2486")][int(rng.integers(0, 4))]
        B.path_stroke(img, (pts / half * 0.5 + 0.5) * S, rng.uniform(0.004, 0.014) * k, c, c * 1.25,
                      0.55 * w + 0.05, rng.uniform(0, 99), 0.3, 4, 0.4, 4, (0.35, 0.5))
    for i in range(210):
        t0 = rng.uniform(0, 6.283)
        rr = np.sqrt(rng.random()) * 0.38
        p = px(np.cos(t0) * rr, np.sin(t0) * rr)
        rad = (0.0016 if rng.random() < 0.93 else 0.0045) * k
        c = [H("#cfe9ff"), H("#ffd9a0"), H("#9cf7ea")][int(rng.integers(0, 3))]
        B.stroke(img, p[0], p[1], rng.uniform(0, 3), rad * 1.4, rad, c, None, rng.uniform(0.25, 0.95),
                 rng.uniform(0, 99), 0.0, 3, 0.5, 0, 4)
    # a thin cold lip where pupil meets iris
    for i in range(190):
        t0 = rng.uniform(0, 6.283)
        radial_p = px(np.cos(t0) * 0.412, np.sin(t0) * 0.412)
        B.stroke(img, radial_p[0], radial_p[1], t0 + 1.5708, rng.uniform(0.012, 0.035) * k, 0.0035 * k, H("#2b7fa8"),
                 H("#77d9e4"), rng.uniform(0.2, 0.6), rng.uniform(0, 99), 0.3, 3, 0.4)
    save_rgba(os.path.join(OUT, "pupil.png"), img)


def catch():
    rng = np.random.default_rng(88)
    S = 1024
    half = 0.56
    k = S / (2 * half)
    img = B.canvas(S, S)

    def pts_px(pts):
        return (np.asarray(pts) / half * 0.5 + 0.5) * S

    # the great crescent, upper side toward the bridge of the face
    c = np.array([0.0, 0.0])
    for i in range(46):
        a0 = rng.uniform(1.72, 2.2)
        a1 = a0 + rng.uniform(0.45, 0.80)
        rr = rng.uniform(0.255, 0.318)
        s = np.linspace(a0, a1, 14)
        pts = c + np.stack([np.cos(s), np.sin(s)], 1) * rr
        taper = (0.45, 0.45)
        B.path_stroke(img, pts_px(pts), rng.uniform(0.006, 0.019) * k, H("#fffdf4"), H("#ffedc4"), rng.uniform(0.7, 1.0),
                      rng.uniform(0, 99), 0.12, 5, 0.3, 0, taper)
    for cen, rad in (((0.17, -0.15), 0.036), ((0.245, -0.055), 0.017), ((0.11, -0.235), 0.009)):
        p = pts_px([cen])[0]
        for j in range(5):
            B.stroke(img, p[0] + rng.normal(0, 3), p[1] + rng.normal(0, 3), rng.uniform(0, 3), rad * k * 1.1,
                     rad * k * 0.9, H("#fffdf6"), H("#fff0d0"), 0.95, rng.uniform(0, 99), 0.0, 4, 0.22)
    # reflected forest: a faint curved window of cyan along the lower rim
    for i in range(30):
        a0 = rng.uniform(-1.5, -0.8)
        s = np.linspace(a0, a0 + rng.uniform(0.2, 0.6), 12)
        rr = rng.uniform(0.34, 0.385)
        pts = np.stack([np.cos(s), np.sin(s)], 1) * rr
        B.path_stroke(img, pts_px(pts), rng.uniform(0.002, 0.006) * k, H("#5fd8e8"), H("#b6f4ff"), rng.uniform(0.3, 0.7),
                      rng.uniform(0, 99), 0.3, 4, 0.4, 0, (0.4, 0.4))
    save_rgba(os.path.join(OUT, "catch.png"), img)


# ------------------------------------------------------------------ the colossal wings of light
WX0, WX1, WZ0, WZ1 = -84.0, 84.0, -16.0, 52.0
WW = 3584
WH = int(WW * (WZ1 - WZ0) / (WX1 - WX0))
ROOT_Z = -1.2
WK = WW / (WX1 - WX0)
SCALE = 58.0


def wpx(p):
    p = np.asarray(p, float)
    return (p - (WX0, WZ0)) * WK


def lobe(kind, side):
    """outline of a colossal wing in plane coords (x, z): the moth's own anatomy, enormous."""
    if kind == "hind":
        out = M.outline_dense(M.HIND_OUTLINE, 500)
        yaw = -9 * M.D
        root = np.array([0.4, ROOT_Z - 2.6])
        k = np.array([69.0, 69.0])
    else:
        out = M.outline_dense(M.FORE_OUTLINE, 500)
        yaw = -20 * M.D
        root = np.array([1.0, ROOT_Z - 2.4])
        k = np.array([74.0, 58.0])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    o = out @ R.T
    z = -o[:, 1] * k[1] + root[1]
    x = (o[:, 0] * k[0] + root[0]) * side
    return np.stack([x, z], 1), np.array([root[0] * side, root[1]])


def mask_of(poly):
    from PIL import Image, ImageDraw
    im = Image.new("L", (WW, WH), 0)
    ImageDraw.Draw(im).polygon([tuple(q) for q in wpx(poly)], fill=255)
    return np.array(im, np.float32) / 255


def wing_drawing(d):
    import cv2
    ph = d / NDRAW
    rng = np.random.default_rng(555)
    img = B.canvas(WW, WH)
    TAU = 2 * np.pi
    gx = (np.arange(WW) + 0.5) / WK + WX0
    gz = (np.arange(WH) + 0.5) / WK + WZ0
    X, Z = np.meshgrid(gx, gz)
    lobes = [(k, s) for k in ("fore", "hind") for s in (-1, 1)]
    for kind, side in lobes:
        poly, root = lobe(kind, side)
        m = mask_of(poly)
        soft = cv2.GaussianBlur(m, (0, 0), 14)
        dist = np.hypot(X - root[0], Z - root[1])
        ang = np.arctan2(Z - root[1], (X - root[0]))
        n = fbm3(np.stack([ang * 9, dist * 0.11 - ph * 0.0, np.full_like(ang, side)], -1), 4, 21 + (kind == "fore"))
        n = n.astype(np.float32)
        if kind == "hind":
            col = lerp_pal(dist / 38.0, [(0.0, "#ffd884"), (0.18, "#ff6a24"), (0.45, "#d71f56"), (0.72, "#ff5522"),
                                        (0.95, "#ff9440"), (1.15, "#c22a6a")])
            base = 0.30
        else:
            col = lerp_pal(dist / 62.0, [(0.0, "#ff9a58"), (0.18, "#d9246c"), (0.45, "#6a1c86"), (0.75, "#3a2290"),
                                        (0.95, "#a22a86"), (1.15, "#2a2a90")])
            base = 0.20
        edge = np.clip((soft - cv2.GaussianBlur(m, (0, 0), 60)) * 2.2, 0, 1)
        a = soft * (base * (0.45 + 1.15 * sm(0.38, 0.7, n)) + edge * 0.34)
        over(img, col.astype(np.float32), np.clip(a, 0, 0.9))
        # long streaming strokes along the veins
        ys, xs = np.nonzero(m > 0.5)
        N = 520 if kind == "hind" else 430
        for i in range(N):
            j = rng.integers(0, len(xs))
            q = np.array([xs[j] / WK + WX0, ys[j] / WK + WZ0])
            v = q - root
            R = np.linalg.norm(v)
            th = np.arctan2(v[1], v[0])
            o = rng.random()
            flow = ((o + ph) % 1.0 - 0.5) * 5.0
            L = rng.uniform(3.0, 11.0)
            s = np.linspace(-0.5, 0.5, 12)
            rr = np.maximum(R + flow + s * L, 0.5)
            tt = th + rng.normal(0, 0.012) + s * rng.normal(0, 0.03) + 0.012 * np.sin(TAU * (ph + o) + s * 3)
            pts = root + np.stack([np.cos(tt) * rr, np.sin(tt) * rr], 1)
            fade = np.sin(np.pi * ((o + ph) % 1.0)) ** 0.6
            if kind == "hind":
                c = lerp_pal(R / 38.0 + rng.normal(0, 0.1), [(0.0, "#fff0b0"), (0.2, "#ff9230"), (0.45, "#ff2c66"),
                                                              (0.75, "#ff7a2a"), (1.0, "#ffd070")])
            else:
                c = lerp_pal(R / 62.0 + rng.normal(0, 0.1), [(0.0, "#ffc07a"), (0.2, "#ff3c86"), (0.5, "#8a35c8"),
                                                              (0.8, "#3f5ae0"), (1.0, "#d0509a")])
            B.path_stroke(img, wpx(pts), rng.uniform(0.09, 0.50) * WK, c * 0.92, np.clip(c * 1.22, 0, 1),
                          rng.uniform(0.25, 0.8) * fade, rng.uniform(0, 99), 0.35, 5.0, 0.3, 0, (0.35, 0.45))
        # veins of molten light
        vlist = [(0.55, 0.015), (0.665, -0.11), (0.66, -0.23), (0.64, -0.35), (0.52, -0.47), (0.36, -0.52),
                 (0.19, -0.465), (0.07, -0.33)] if kind == "hind" else [(0.88, 0.19), (1.0, 0.145), (0.95, 0.01), (0.90, -0.085),
                                                     (0.70, -0.24), (0.45, -0.25)]
        tips = []
        for vi, end in enumerate(vlist):
            a_ = np.arctan2(end[1], end[0])
            ref = M.outline_dense(M.HIND_OUTLINE if kind == "hind" else M.FORE_OUTLINE, 500)
            i = int(np.argmin(((ref - end) ** 2).sum(1)))
            tip = poly[i]
            mid = root + (tip - root) * 0.52 + np.array([0, 1.4 * (1 if kind == "hind" else -0.4)])
            pts = catmull([root, root + (tip - root) * 0.22, mid, root + (tip - root) * 0.96], 40)
            pts = pts + np.stack([np.zeros(40), 0.18 * np.sin(np.linspace(0, 9, 40) - TAU * ph + vi)], 1)
            c = H("#ffc46a") if kind == "hind" else H("#ff7ab4")
            B.path_stroke(img, wpx(pts), 0.34 * WK, c, np.clip(c * 1.2, 0, 1), 0.78, vi * 7.1, 0.15, 4, 0.35, 0, (0.05, 0.8))
            B.path_stroke(img, wpx(pts + (0.05, 0.1)), 0.10 * WK, H("#fff3d2"), None, 0.8, vi * 3.3, 0.1, 3, 0.35, 0, (0.1, 0.85))
        # scalloped margin lines (the Io echo, drawn huge)
        inner = (kind == "hind")
        for inset, wd, cc, op in ((0.985, 0.34, "#fff0c4", 0.95), (0.935, 0.55, "#ff7a3a" if inner else "#d0408a", 0.8),
                                  (0.885, 0.20, "#ffd88a" if inner else "#8fa0ff", 0.8)):
            pts = root + (poly - root) * inset
            keep = np.linalg.norm(poly - root, axis=1) > (19 if inner else 27)
            idx = np.nonzero(keep)[0]
            step = 16
            for a0 in range(0, len(idx) - step, step - 3):
                seg = pts[idx[a0:a0 + step + 2]]
                if np.max(np.linalg.norm(np.diff(seg, axis=0), axis=1)) > 4:
                    continue
                o = rng.random()
                B.path_stroke(img, wpx(seg), wd * WK * rng.uniform(0.6, 1.25), H(cc), np.clip(H(cc) * 1.15, 0, 1),
                              op * (0.82 + 0.18 * np.sin(TAU * (ph * 2 + o))), rng.uniform(0, 99), 0.18, 4, 0.35, 0, (0.3, 0.3))
        # flying fringe and shed scales beyond the margin
        for i in range(430):
            j = rng.integers(0, len(poly))
            q = poly[j]
            v = norm(q - root)
            if np.linalg.norm(q - root) < 16:
                continue
            o = rng.random()
            t = (o + ph) % 1.0
            p0 = q + v * (t * rng.uniform(1.5, 8.0)) + rng.normal(0, 0.35, 2)
            L = rng.uniform(0.35, 2.2) * (1 - t * 0.6)
            c = [H("#ffd890"), H("#ff8038"), H("#ff3a74"), H("#8ff0e0")][int(rng.choice(4, p=[.35, .3, .27, .08]))]
            B.path_stroke(img, wpx([p0, p0 + v * L * 0.5 + (0, 0.1), p0 + v * L]), rng.uniform(0.07, 0.22) * WK, c, None,
                          (1 - t) ** 0.8 * 0.9, rng.uniform(0, 99), 0.2, 3, 0.35, 0, (0.2, 0.6))
        # powdery scale dabs, thickest near the rim
        for i in range(900):
            j = rng.integers(0, len(poly))
            f = 1 - abs(rng.normal(0, 0.16))
            q = root + (poly[j] - root) * f + rng.normal(0, 0.3, 2)
            if np.linalg.norm(q - root) < 12:
                continue
            o = rng.random()
            c = [H("#fff2c8"), H("#ffb060"), H("#ff5a8a")][int(rng.integers(0, 3))]
            p = wpx(q)
            v = q - root
            B.stroke(img, p[0], p[1], np.arctan2(v[1], v[0]), rng.uniform(0.18, 0.55) * WK, rng.uniform(0.08, 0.16) * WK,
                     c, None, rng.uniform(0.4, 0.95) * (0.55 + 0.45 * np.sin(TAU * (ph + o))), rng.uniform(0, 99), 0.1, 3, 0.35)
    # radiance at the bridge of the face
    dist = np.hypot(X, (Z - ROOT_Z) * 1.15)
    a = np.exp(-(dist / 9.0) ** 2) * 0.88
    over(img, lerp_pal(dist / 14.0, [(0, "#fff6da"), (0.35, "#ffc060"), (0.8, "#ff5230"), (1.3, "#b0246a")]).astype(np.float32),
         a.astype(np.float32))
    for i in range(210):
        o = rng.random()
        th = rng.uniform(-0.5, np.pi + 0.5) if i % 3 else rng.normal(np.pi / 2, 0.22)
        r0 = 1.0 + ((o + ph) % 1.0) * 9.0
        L = rng.uniform(2, 9)
        pts = np.array([0, ROOT_Z]) + np.outer(np.linspace(r0, r0 + L, 6), (np.cos(th), np.sin(th)))
        B.path_stroke(img, wpx(pts), rng.uniform(0.05, 0.24) * WK, H("#fff2cc"), H("#ff9a42"),
                      np.sin(np.pi * ((o + ph) % 1.0)) * 0.7, rng.uniform(0, 99), 0.2, 4, 0.4, 0, (0.2, 0.7))
    small = img
    save_rgba(os.path.join(OUT, f"wing_{d:02d}.png"), small)
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    pupil()
    catch()
    with Pool(5) as p:
        for d in p.imap_unordered(eye_drawing, range(NDRAW)):
            print("eye", d, flush=True)
        for d in p.imap_unordered(wing_drawing, range(NDRAW)):
            print("wing", d, flush=True)


if __name__ == "__main__":
    import time
    t = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        os.makedirs(OUT, exist_ok=True)
        pupil()
        catch()
        eye_drawing(0)
        wing_drawing(0)
    else:
        main()
    print("total", time.time() - t)
