"""Bat membrane, ear and skin paintings."""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo import bat as BT
from geo.common import catmull, norm
from paint import brush as B

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "tex")
H = B.hexc
S = 2048


def membrane():
    rng = np.random.default_rng(61)
    atlas = np.zeros((S, S, 3), np.float32)
    atlas[:] = H("#3a2434")
    for name, (x0, y0, x1, y1) in BT.ATLAS.items():
        w, h = int((x1 - x0) * S), int((y1 - y0) * S)
        img = B.canvas(w, h, H("#3a2434"))
        sc = max(w, h) / 1024.0
        # mottled skin, strokes running along the fingers (v)
        for i in range(int(650 * w * h / 1e6) + 60):
            c = H(["#432a3c", "#311d2e", "#4c3040", "#2c1c32", "#553741"][int(rng.integers(0, 5))]) * rng.uniform(0.9, 1.12)
            B.stroke(img, rng.uniform(0, w), rng.uniform(0, h), 1.57 + rng.normal(0, 0.3), rng.uniform(30, 120) * sc,
                     rng.uniform(8, 30) * sc, np.clip(c, 0, 1), np.clip(c * 1.18, 0, 1), 0.8, rng.uniform(0, 99), 0.35, 6, 0.25,
                     rng.normal(0, 0.2))
        # elastic fibre bundles: fine diagonal threads
        for i in range(int(520 * w * h / 1e6) + 50):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            a = (0.55 if x < w / 2 else np.pi - 0.55) + rng.normal(0, 0.08)
            L = rng.uniform(40, 150) * sc
            B.stroke(img, x, y, a, L, rng.uniform(1.0, 2.2) * sc, H("#76505a"), H("#8d6368"), rng.uniform(0.18, 0.45),
                     rng.uniform(0, 99), 0.2, 3, 0.4, rng.normal(0, 0.1))

        def vein(p0, ang, L, wd, depth):
            pts = [np.array(p0, float)]
            a = ang
            for k in range(6):
                a += rng.normal(0, 0.22)
                pts.append(pts[-1] + np.array([np.cos(a), np.sin(a)]) * L / 6)
            pts = catmull(np.array(pts), 30)
            B.path_stroke(img, pts + (1.5, 2.0), wd * 1.5, H("#1c0d1c"), None, 0.55, rng.uniform(0, 99), 0.1, 3, 0.5, 0, (0.02, 0.8))
            B.path_stroke(img, pts, wd, H("#8a5560"), H("#a36a6c"), 0.85, rng.uniform(0, 99), 0.1, 3, 0.4, 0, (0.02, 0.8))
            if depth > 0:
                for k in range(int(rng.integers(2, 4))):
                    i = int(rng.integers(6, 24))
                    vein(pts[i], a + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1), L * rng.uniform(0.35, 0.6), wd * 0.55, depth - 1)

        n = max(3, int(6 * (w * h) / (1024 * 1024)) + 3)
        for k in range(n):
            y = h * (0.05 + 0.8 * k / n) + rng.normal(0, 8)
            vein((0, y), rng.uniform(0.35, 0.8), w * rng.uniform(0.35, 0.75), 3.6 * sc, 2)
            vein((w, y + rng.normal(0, 30)), np.pi - rng.uniform(0.35, 0.8), w * rng.uniform(0.3, 0.7), 3.2 * sc, 2)
        # darker along the bones, thin catching light along the free edge
        for x in (4, w - 4):
            for i in range(26):
                y = rng.uniform(0, h)
                B.stroke(img, x + rng.normal(0, 8), y, 1.57, rng.uniform(50, 150) * sc, rng.uniform(8, 18) * sc, H("#1d1022"),
                         H("#2a1830"), 0.75, rng.uniform(0, 99), 0.25, 4, 0.4)
        for i in range(34):
            x = rng.uniform(0, w)
            B.stroke(img, x, h - rng.uniform(5, 12) * sc, rng.normal(0, 0.06), rng.uniform(25, 80) * sc, rng.uniform(2.5, 6) * sc,
                     H("#8b646e"), H("#b58a8a"), 0.85, rng.uniform(0, 99), 0.2, 3, 0.3)
        ox, oy = int(x0 * S), int(y0 * S)
        atlas[oy:oy + h, ox:ox + w] = img[..., :3] / np.maximum(img[..., 3:4], 1e-4)
    # push the painted values apart so veins and strokes survive distance and motion
    mid = np.median(atlas.reshape(-1, atlas.shape[-1]), axis=0)
    atlas = np.clip(mid + (atlas - mid) * 1.45, 0, 1).astype(atlas.dtype)
    B.save_png(os.path.join(OUT, "membrane.png"), atlas)


def ear():
    rng = np.random.default_rng(62)
    w, h = 512, 1024
    img = B.canvas(w, h, H("#4b2c38"))
    for i in range(420):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        d = abs(x - w / 2) / (w / 2)
        base = H("#8a4f56") * (1 - d) + H("#33202e") * d
        c = np.clip(base * rng.uniform(0.82, 1.2), 0, 1)
        B.stroke(img, x, y, 1.57 + (x - w / 2) / w * 0.6 + rng.normal(0, 0.1), rng.uniform(30, 120), rng.uniform(6, 18), c,
                 np.clip(c * 1.16, 0, 1), 0.85, rng.uniform(0, 99), 0.3, 6, 0.25)
    # the transverse ridges of a long ear
    for k in range(13):
        y = h * (0.10 + 0.058 * k)
        for s in (-1, 1):
            p = catmull([(w / 2 + s * w * 0.10, y - 6), (w / 2 + s * w * 0.28, y + 10), (w / 2 + s * w * 0.45, y + 2)], 16)
            B.path_stroke(img, p + (0, -8), 6.5, H("#2a1521"), None, 0.7, k, 0.2, 3, 0.45, 0, (0.2, 0.4))
            B.path_stroke(img, p, 4.5, H("#c08078"), H("#a86a6e"), 0.8, k + s, 0.2, 3, 0.4, 0, (0.2, 0.4))
    mid = catmull([(w / 2, 0), (w / 2 + 14, h * 0.45), (w / 2 - 6, h * 0.92)], 40)
    B.path_stroke(img, mid, 8, H("#b77a74"), H("#8c525a"), 0.9, 2, 0.15, 3, 0.4, 0, (0.0, 0.6))
    for i in range(46):
        y = rng.uniform(40, h * 0.8)
        s = rng.choice([-1, 1])
        p = catmull([(w / 2 + 8 * s, y), (w / 2 + s * rng.uniform(40, 110), y + rng.uniform(30, 90)),
                     (w / 2 + s * rng.uniform(90, 220), y + rng.uniform(40, 140))], 14)
        B.path_stroke(img, p, rng.uniform(1.4, 3.0), H("#b06a6c"), None, 0.55, i, 0.2, 3, 0.4, 0, (0.05, 0.8))
    for x in (14, w - 14):
        for i in range(40):
            y = rng.uniform(0, h)
            B.stroke(img, x + rng.normal(0, 7), y, 1.57, rng.uniform(40, 110), rng.uniform(8, 20), H("#241422"), H("#35202e"), 0.9,
                     rng.uniform(0, 99), 0.25, 4, 0.35)
    B.save_png(os.path.join(OUT, "ear.png"), img[..., :3] / np.maximum(img[..., 3:4], 1e-4))


def skin():
    rng = np.random.default_rng(63)
    S_ = 1024
    img = B.canvas(S_, S_, H("#33202b"))
    for n, L, Wd, pal in ((380, (40, 120), (12, 34), ["#3d2631", "#2a1a27", "#482c35", "#241828"]),
                          (2200, (8, 30), (2, 7), ["#5a3942", "#1c1120", "#6c454a", "#3a2533"])):
        for i in range(n):
            c = H(pal[int(rng.integers(0, 4))]) * rng.uniform(0.88, 1.14)
            B.stroke(img, rng.uniform(0, S_), rng.uniform(0, S_), 1.57 + rng.normal(0, 0.4), rng.uniform(*L), rng.uniform(*Wd),
                     np.clip(c, 0, 1), np.clip(c * 1.2, 0, 1), 0.85, rng.uniform(0, 99), 0.3, 5, 0.25, rng.normal(0, 0.25))
    for i in range(900):
        B.stroke(img, rng.uniform(0, S_), rng.uniform(0, S_), rng.uniform(0, 3), rng.uniform(3, 8), rng.uniform(1.5, 3.5),
                 H("#8a5f60"), None, 0.5, rng.uniform(0, 99), 0.0, 3, 0.5)
    B.save_png(os.path.join(OUT, "batskin.png"), img[..., :3] / np.maximum(img[..., 3:4], 1e-4))


if __name__ == "__main__":
    membrane()
    ear()
    skin()
    print("ok")
