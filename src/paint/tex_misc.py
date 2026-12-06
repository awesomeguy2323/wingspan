"""Pool brushwork, ground paint, and the hand-lettered title."""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo.common import catmull, fbm3
from paint import brush as B

A = os.path.join(os.path.dirname(__file__), "..", "..", "assets")
H = B.hexc


def water():
    """R,G: sideways / vertical break-up of reflections, B: value. 0.5 = neutral."""
    rng = np.random.default_rng(12)
    w, h = 4096, 3510
    k = w / 140.0
    img = B.canvas(w, h, (0.5, 0.5, 0.505))
    for n, Lr, Wr, op in ((2600, (2.5, 8.0), (0.22, 0.55), 0.55), (9000, (0.7, 3.2), (0.06, 0.18), 0.75),
                          (7000, (0.25, 1.1), (0.025, 0.07), 0.8)):
        for i in range(n):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            c = np.array([0.5 + rng.normal(0, 0.16), 0.5 + rng.normal(0, 0.18), 0.505 + rng.normal(0, 0.055)], np.float32)
            B.stroke(img, x, y, rng.normal(0, 0.035), rng.uniform(*Lr) * k, rng.uniform(*Wr) * k, np.clip(c, 0, 1), None,
                     op, rng.uniform(0, 99), 0.4, 5, 0.3, rng.normal(0, 0.15))
    B.save_png(os.path.join(A, "bg", "water.png"), img[..., :3], flip=False)


def ground():
    """a broad painting of the bank: wet earth, moss mats, leaf litter (planar, 80 x 80 units)."""
    rng = np.random.default_rng(31)
    S = 3072
    k = S / 80.0
    img = B.canvas(S, S, H("#2e2a34"))
    nrm = B.canvas(S, S, (0.5, 0.5, 1.0))

    def lay(n, L, Wd, pal, op, pick=None, tilt=0.18):
        for i in range(n):
            x, y = rng.uniform(0, S), rng.uniform(0, S)
            if pick is not None:
                v = fbm3(np.array([x / k * 0.16, y / k * 0.16, 0.0]), 4, 4)
                if not pick(v):
                    continue
            c = H(pal[int(rng.integers(0, len(pal)))]) * rng.uniform(0.85, 1.18)
            ang = rng.uniform(0, 3.14)
            hl, hw = rng.uniform(*L) * k, rng.uniform(*Wd) * k
            bend = rng.normal(0, 0.3)
            seed = rng.uniform(0, 99)
            B.stroke(img, x, y, ang, hl, hw, np.clip(c, 0, 1), np.clip(c * 1.22, 0, 1), op, seed, 0.3, 5, 0.22, bend)
            t = np.array([0.5 + rng.normal(0, tilt), 0.5 + rng.normal(0, tilt), 1.0], np.float32)
            B.stroke(nrm, x, y, ang, hl, hw, t, None, 0.9, seed, 0.3, 5, 0.22, bend)

    lay(2600, (0.8, 2.6), (0.25, 0.7), ["#2a2531", "#393040", "#252a3a", "#41343a"], 0.9)
    lay(26000, (0.18, 0.55), (0.05, 0.14), ["#24463e", "#36594a", "#1c3638", "#52704c"], 0.95, lambda v: v > 0.50, 0.3)
    lay(9000, (0.14, 0.34), (0.06, 0.13), ["#5b4a45", "#6f5b4c", "#483845", "#7a6a62"], 0.95, lambda v: v < 0.56, 0.25)
    lay(5000, (0.05, 0.16), (0.018, 0.04), ["#8fa088", "#a89a8c", "#6f8f7a"], 0.85, lambda v: v > 0.44, 0.35)
    B.save_png(os.path.join(A, "tex", "ground.png"), img[..., :3])
    B.save_png(os.path.join(A, "tex", "ground_n.png"), nrm[..., :3], dither=False)


# hand-built letterforms on a 10 x 14 grid: each letter is a list of brush paths
LETTERS = {
    "W": (13.0, [[(0, 14), (1.6, 7), (3.2, 0)], [(3.2, 0), (4.9, 5), (6.4, 10.5)], [(6.4, 10.5), (8, 5), (9.7, 0)],
                 [(9.7, 0), (11.4, 7), (13, 14.4)]]),
    "I": (2.0, [[(1.0, 14), (1.1, 7), (0.9, 0)]]),
    "N": (9.0, [[(0.4, 0), (0.5, 7), (0.3, 14)], [(0.3, 14), (4.3, 7.2), (8.5, 0)], [(8.5, 0), (8.7, 7), (8.5, 14.6)]]),
    "G": (10.0, [[(9.2, 11.6), (6.8, 14), (3.2, 13.4), (0.7, 10), (0.4, 6), (1.6, 2), (4.8, 0), (8, 0.8), (9.4, 3.6),
                  (9.3, 6.4)], [(5.4, 6.5), (7.6, 6.6), (10.2, 6.7)]]),
    "S": (8.0, [[(7.6, 12.2), (5.4, 14), (2.2, 13.6), (0.8, 11.2), (1.9, 8.7), (5, 7.2), (7.3, 5.2), (7.7, 2.6),
                 (5.7, 0.4), (2.5, 0), (0.2, 1.7)]]),
    "P": (8.4, [[(0.5, 0), (0.6, 7), (0.4, 14)], [(0.5, 13.9), (4.6, 14.1), (7.7, 12.3), (8, 9.8), (6.2, 7.4), (2.6, 6.7), (0.7, 6.8)]]),
    "A": (10.4, [[(0, 0), (2.6, 7), (5.2, 14.5)], [(5.2, 14.5), (7.8, 7), (10.4, 0)], [(2.3, 4.6), (5.2, 5.1), (8.2, 4.6)]]),
}


def title():
    rng = np.random.default_rng(4)
    word = "WINGSPAN"
    gap = 4.6
    total = sum(LETTERS[c][0] for c in word) + gap * (len(word) - 1)
    W_ = 2400
    k = (W_ - 200) / total
    H_ = int(14 * k + 200)
    img = B.canvas(W_, H_)
    x = 100.0
    for ch in word:
        wd, paths = LETTERS[ch]
        for p in paths:
            pts = catmull(np.array(p, float), max(len(p) * 14, 30))
            px = np.stack([x + pts[:, 0] * k, 100 + (14 - pts[:, 1]) * k], 1)
            L = np.linalg.norm(np.diff(px, axis=0), axis=1).sum()
            # under-glow stroke, body stroke, then loose bright bristles
            B.path_stroke(img, px + (4, 6), 1.02 * k, H("#e0416a"), H("#ff7a3a"), 0.80, rng.uniform(0, 99), 0.3, 8, 0.3, 0, (0.18, 0.35))
            B.path_stroke(img, px, 0.82 * k, H("#fff1d4"), H("#ffc96a"), 1.0, rng.uniform(0, 99), 0.18, 9, 0.18, 0, (0.2, 0.34))
            B.path_stroke(img, px, 0.46 * k, H("#fff7e6"), H("#ffdf9e"), 0.9, rng.uniform(0, 99), 0.10, 6, 0.25, 0, (0.25, 0.35))
            for j in range(3):
                off = rng.normal(0, 0.44 * k, 2)
                a, b = sorted(rng.integers(0, len(px), 2))
                if b - a > 6:
                    B.path_stroke(img, px[a:b] + off, rng.uniform(0.04, 0.11) * k, H("#fffaf0"), H("#ffd98a"), 0.85,
                                  rng.uniform(0, 99), 0.3, 3, 0.35, 0, (0.4, 0.5))
            # flicked tail
            d = px[-1] - px[-5]
            d /= np.linalg.norm(d) + 1e-6
            B.path_stroke(img, np.stack([px[-1] - d * 8, px[-1] + d * rng.uniform(8, 38) + rng.normal(0, 4, 2)]), 0.22 * k,
                          H("#ffd079"), None, 0.85, rng.uniform(0, 99), 0.35, 4, 0.4, 0, (0.1, 0.8))
        x += (wd + gap) * k
    for i in range(150):
        px = np.array([rng.uniform(60, W_ - 60), 100 + 7 * k + rng.normal(0, 4.5 * k)])
        r = rng.uniform(1.0, 4.0)
        B.stroke(img, px[0], px[1], -0.5, r * 2.2, r, H("#ffcf7a") if rng.random() < 0.7 else H("#ff5c86"), None,
                 rng.uniform(0.2, 0.7), rng.uniform(0, 99), 0.1, 3, 0.4)
    out = img.copy()
    out[..., :3] /= np.maximum(out[..., 3:4], 1e-4)
    B.save_png(os.path.join(A, "bg", "title.png"), out, premultiplied=False, flip=False)


if __name__ == "__main__":
    os.makedirs(os.path.join(A, "bg"), exist_ok=True)
    water()
    ground()
    title()
    print("ok")
