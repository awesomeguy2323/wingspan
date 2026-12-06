"""Bark, moss, leaf and fern paintings."""
import sys, os
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geo import forest as F
from geo.common import Mesh, fbm3, norm, grid_mesh, catmull
from paint import brush as B

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "tex")
H = B.hexc


def tube_axis_dir(surf, mesh_rows, cols, mesh):
    pass


def paint_bark(name, mesh, tw, th, seed, density=1.0, moss=1.0, lichen=1.0, scale=1.0, ncols=None):
    """paint strokes directly on the surface; strokes run along the grain (up the trunk)."""
    rng = np.random.default_rng(seed)
    surf = B.Surface(mesh, tw, th, cell=0.14 * scale)
    P, N = surf.P.astype(float), surf.N.astype(float)
    surf.fill(H("#4a3f45"))
    # grain direction field from mesh rows
    V = mesh.verts.reshape(-1, ncols, 3)
    axis = V.mean(1)
    zs = axis[:, 2]
    order = np.argsort(zs)
    ta = np.gradient(axis[order], axis=0)
    ta = norm(ta)

    def grain(p):
        i = np.clip(np.searchsorted(zs[order], p[2]), 0, len(order) - 1)
        return ta[i]

    ti, _ = mesh.tris()
    v = mesh.verts
    area = np.linalg.norm(np.cross(v[ti[:, 1]] - v[ti[:, 0]], v[ti[:, 2]] - v[ti[:, 0]]), axis=1).sum() * 0.5

    def sample(n):
        i = rng.integers(0, len(P), n)
        return P[i], N[i]

    def lay(count, hl, hw, palette, weights, op=0.95, dry=0.3, tilt=0.35, ridge_pick=None, jit=0.12, bend=0.15,
            soft=0.2):
        n = int(count)
        pts, nrm = sample(n)
        ridge = F.ridge_noise(pts, 3) if ridge_pick is not None else None
        w = np.array(weights, float)
        w /= w.sum()
        ch = rng.choice(len(palette), n, p=w)
        for k in range(n):
            if ridge_pick is not None and not ridge_pick(ridge[k]):
                continue
            g = grain(pts[k]) + rng.normal(0, jit, 3)
            c = np.clip(H(palette[ch[k]]) * rng.uniform(0.86, 1.14), 0, 1)
            c2 = np.clip(c * rng.uniform(0.8, 1.28), 0, 1)
            tl = (rng.normal(0, tilt), rng.normal(0, tilt * 0.45), 0)
            surf.stroke(pts[k], nrm[k], g, hl * rng.uniform(0.55, 1.5), hw * rng.uniform(0.6, 1.4), c, c2, op,
                        rng.uniform(0, 99), dry, 5.5, soft, rng.normal(0, bend), tilt=tl)

    base = area / (scale * scale)
    # broad value masses
    lay(base * 4.5 * density, 0.55 * scale, 0.17 * scale,
        ["#43383f", "#5a4a4c", "#383446", "#6b5a55", "#4a4254"], [3, 3, 2, 1.5, 2], 0.9, 0.25, 0.30)
    # grain
    lay(base * 22 * density, 0.30 * scale, 0.052 * scale,
        ["#5c4d50", "#756461", "#3c313a", "#5a566b", "#8a7870"], [3, 2, 2.5, 1.5, 0.8], 0.92, 0.35, 0.45)
    # deep furrows
    lay(base * 26 * density, 0.24 * scale, 0.024 * scale, ["#1b1420", "#241a28", "#150f19"], [2, 2, 1], 0.95, 0.2, 0.2,
        ridge_pick=lambda r: r < 0.55, jit=0.07)
    # lit ridge crests
    lay(base * 34 * density, 0.17 * scale, 0.019 * scale, ["#a8968a", "#8d7b7c", "#bbaa98", "#7f7a92"], [2, 3, 1, 1.5],
        0.9, 0.4, 0.5, ridge_pick=lambda r: r > 0.76, jit=0.09)
    # cross cracks
    n = int(base * 5 * density)
    pts, nrm = sample(n)
    for k in range(n):
        g = grain(pts[k])
        side = np.cross(nrm[k], g) + g * rng.normal(0, 0.35)
        surf.stroke(pts[k], nrm[k], side, rng.uniform(0.04, 0.13) * scale, rng.uniform(0.007, 0.014) * scale,
                    H("#1d1522"), H("#2a2030"), 0.85, rng.uniform(0, 99), 0.25, 4, 0.25, rng.normal(0, 0.4),
                    tilt=(0, rng.normal(0, 0.5), 0))
    # moss: drifting patches, thicker on upward faces
    if moss > 0:
        n = int(base * 90 * moss)
        pts, nrm = sample(n)
        mm = fbm3(pts * 0.9 / scale, 4, seed + 31) + nrm[:, 2] * 0.18 + (fbm3(pts * 4 / scale, 3, seed + 8) - 0.5) * 0.2
        sel = mm > 0.575
        pts, nrm, mm = pts[sel], nrm[sel], mm[sel]
        pal = ["#1f3a34", "#31524a", "#476a4e", "#6f8a58", "#9cae6c"]
        for k in range(len(pts)):
            q = np.clip((mm[k] - 0.575) * 6 + rng.normal(0, 0.8), 0, 3.99)
            if rng.random() < 0.05:
                q = 4
            c = H(pal[int(q)]) * rng.uniform(0.85, 1.15)
            surf.stroke(pts[k], nrm[k], rng.normal(0, 1, 3), rng.uniform(0.018, 0.05) * scale,
                        rng.uniform(0.008, 0.019) * scale, np.clip(c, 0, 1), np.clip(c * 1.25, 0, 1), 0.92,
                        rng.uniform(0, 99), 0.2, 4, 0.3, 0.0, tilt=(rng.normal(0, 0.6), rng.normal(0, 0.6), 0))
    # lichen blooms
    if lichen > 0:
        n = int(base * 0.9 * lichen)
        pts, nrm = sample(n)
        for k in range(n):
            R = rng.uniform(0.05, 0.16) * scale
            tint = ["#8fa89c", "#a9b6a0", "#7f93a4"][int(rng.integers(0, 3))]
            a = norm(np.cross(nrm[k], rng.normal(0, 1, 3)))
            b = np.cross(nrm[k], a)
            for j in range(int(75 * rng.uniform(0.6, 1.4))):
                an = rng.uniform(0, 6.283)
                rr = R * np.sqrt(rng.random())
                p = pts[k] + (a * np.cos(an) + b * np.sin(an)) * rr
                edge = rr / R > 0.66
                c = H(tint) * (1.08 if edge else 0.92) * rng.uniform(0.86, 1.14)
                surf.stroke(p, nrm[k], a * -np.sin(an) + b * np.cos(an), R * 0.17, R * 0.085, np.clip(c, 0, 1), None,
                            0.9, rng.uniform(0, 99), 0.1, 3, 0.35, rng.normal(0, 0.5), depth=R)
    img = surf.image((0.27, 0.23, 0.26))
    B.save_png(os.path.join(OUT, name + ".png"), img[..., :3])
    B.save_png(os.path.join(OUT, name + "_n.png"), surf.normal_image(), dither=False)


def leaf_atlas(name, palette, seed, n=4, W=512, H_=1024, vein="#9fb59a", hole=True):
    rng = np.random.default_rng(seed)
    atlas = np.zeros((H_, W * n, 4), np.float32)
    for v in range(n):
        img = B.canvas(W, H_)
        t = np.linspace(0, 1, 200)
        half = 0.5 * W * 0.96 * np.sin(np.pi * np.clip(t * 0.9 + 0.08, 0, 1)) ** 0.75
        half *= 1 + 0.035 * np.sin(t * 40 + v) * (rng.random() < 0.7)
        half[-1] = 1
        yy, xx = np.mgrid[0:H_, 0:W]
        ty = yy / (H_ - 1)
        hw = np.interp(ty, t, half) / (np.sin(np.pi * np.clip(ty * 0.92 + 0.08, 0, 1)) ** 0.7 + 1e-3) * 1.0
        # the mesh already shapes the outline; uv spans full width, so alpha just trims edges
        edge = np.abs(xx - W / 2) / (W / 2)
        ragged = fbm3(np.stack([xx / 37.0, yy / 37.0, np.zeros_like(xx) + v], -1), 3, seed)
        alpha = np.clip((0.97 - edge - (ragged - 0.5) * 0.20) * 40, 0, 1) * np.clip((0.995 - ty) * 80, 0, 1)
        base = H(palette[v % len(palette)])
        img[..., :3] = base
        img[..., 3] = 1
        for k in range(240):
            x = rng.uniform(0, W)
            y = rng.uniform(0, H_)
            side = 1 if x > W / 2 else -1
            ang = np.arctan2(0.8, side * 0.65) + rng.normal(0, 0.12)
            c = np.clip(base * rng.uniform(0.68, 1.4) + rng.normal(0, 0.012, 3), 0, 1)
            B.stroke(img, x, y, ang, rng.uniform(40, 130), rng.uniform(9, 26), c, np.clip(c * 1.2, 0, 1), 0.85,
                     rng.uniform(0, 99), 0.35, 6, 0.2, rng.normal(0, 0.2))
        vc = H(vein)
        B.path_stroke(img, [(W / 2, 0), (W / 2 + rng.normal(0, 12), H_ * 0.5), (W / 2 + rng.normal(0, 10), H_ * 0.97)],
                      7, vc, vc * 0.8, 0.95, 3.0, 0.1, 3, 0.35, 0, (0.0, 0.6))
        for k in range(9):
            y = H_ * (0.08 + k * 0.095)
            for s in (-1, 1):
                p = catmull([(W / 2, y), (W / 2 + s * W * 0.22, y + H_ * 0.07), (W / 2 + s * W * 0.43, y + H_ * 0.17)], 14)
                B.path_stroke(img, p, 3.2, vc, vc * 0.85, 0.75, k + s, 0.2, 3, 0.35, 0, (0.0, 0.7))
        # bite holes and blemishes
        if hole:
            for k in range(int(rng.integers(1, 5))):
                x, y = rng.uniform(W * 0.15, W * 0.85), rng.uniform(H_ * 0.15, H_ * 0.85)
                r = rng.uniform(8, 28)
                B.stroke(img, x, y, rng.uniform(0, 3), r * 1.7, r * 1.4, base * 0.35, None, 0.95, rng.uniform(0, 9), 0.05, 3, 0.3)
        img[..., :3] *= alpha[..., None]
        img[..., 3] *= alpha
        img = B.bleed_rgb(img, 8)
        atlas[:, v * W:(v + 1) * W] = img
    atlas[..., :3] /= np.maximum(atlas[..., 3:4], 1e-4)
    atlas[..., 3] = np.where(atlas[..., 3] < 0.01, 0, atlas[..., 3])
    B.save_png(os.path.join(OUT, name), atlas, premultiplied=False)


def all_textures():
    import time
    t0 = time.time()
    for name, mesh, tw, th in F.snag_sections():
        paint_bark(name, mesh, tw, th, 11, density=1.0, moss=1.0, lichen=1.0, scale=0.62 if name == "snag_hero" else 0.9,
                   ncols=F.SNAG_SIDES + 1)
        print(name, time.time() - t0, flush=True)
    # three reusable trunk paintings (reference proportions: height 40, radius 1.6)
    for i, (seed, moss) in enumerate(((101, 0.7), (202, 0.35), (303, 0.9))):
        m = F.trunk_mesh(26, 1.6, 1.15, 0.0, seed, nside=96, nrows=200, bend=0.25)
        paint_bark(f"trunk{i}", m, 1536, 3072, seed, density=0.9, moss=moss, lichen=0.7, scale=2.0, ncols=97)
        print("trunk", i, time.time() - t0, flush=True)
    leaf_atlas("leaves.png", ["#2c4a46", "#3a5a4c", "#243d48", "#46604a"], 5)
    leaf_atlas("fern.png", ["#31544c", "#3d6252", "#294750", "#4a6a50"], 9, vein="#8fb49c", hole=False, W=256, H_=512)


if __name__ == "__main__":
    all_textures()
