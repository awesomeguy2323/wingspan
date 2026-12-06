"""Forest geometry: the hero snag, trunks, roots, leaves, ferns, rocks, moss. Pure numpy."""
import numpy as np
from .common import (Mesh, tube, uv_sphere, grid_mesh, catmull, resample_arclen, norm, rot_x, rot_y,
                     rot_z, rot_axis, fbm3, vnoise3, frames_along)

WATER_Z = -3.25

# ------------------------------------------------------------------ hero snag (the moth's perch)
SNAG_CTRL = [(2.9, 1.7, -6.5), (1.9, 1.35, -4.0), (0.85, 1.02, -1.9), (0.0, 0.93, 0.0), (-0.74, 0.99, 1.75),
             (-1.08, 1.08, 2.55), (-1.30, 1.16, 3.15)]
SNAG_RAD = [1.85, 1.25, 1.00, 0.93, 0.82, 0.70, 0.58]
SNAG_N = 290
SNAG_SIDES = 200


def snag_axis():
    path = catmull(np.array(SNAG_CTRL, float), SNAG_N)
    rad = np.interp(np.linspace(0, 1, SNAG_N), np.linspace(0, 1, len(SNAG_RAD)), SNAG_RAD)
    return path, rad


def ridge_noise(p, seed=3):
    """vertical bark ridges in 3-D: stretched noise."""
    q = p * np.array([3.4, 3.4, 0.62])
    n = fbm3(q, 3, seed)
    r = 1.0 - np.abs(n * 2 - 1)
    return r


def snag_mesh():
    path, rad = snag_axis()
    t, n, b = frames_along(path, (0, 1, 0))
    th = np.linspace(0, 2 * np.pi, SNAG_SIDES, endpoint=False)
    verts = np.zeros((SNAG_N, SNAG_SIDES, 3))
    for i in range(SNAG_N):
        ring_dir = np.cos(th)[:, None] * n[i] + np.sin(th)[:, None] * b[i]
        p = path[i] + ring_dir * rad[i]
        rid = ridge_noise(p)
        fine = fbm3(p * 7.0, 3, 9) - 0.5
        calm = np.clip((np.linalg.norm(p - np.array([0, 0, -0.05]), axis=1) - 0.55) / 0.8, 0, 1)
        d = (rid - 0.62) * 0.20 * (0.22 + 0.78 * calm) + fine * 0.05 * (0.25 + 0.75 * calm)
        flare = np.clip((-1.5 - path[i][2]) / 4.0, 0, 1)
        d = d + flare * 0.7 * np.maximum(0, np.sin(th * 5 + 1.3)) ** 3
        v = path[i] + ring_dir * (rad[i] + d)[:, None]
        # broken, splintered crown
        if i > SNAG_N - 40:
            k = (i - (SNAG_N - 40)) / 39.0
            sp = fbm3(np.stack([np.cos(th) * 4, np.sin(th) * 4, np.zeros_like(th)], 1), 3, 77)
            v += t[i] * (k ** 2 * ((sp - 0.42) * 3.0))[:, None]
            v -= ring_dir * (k ** 3 * 0.18)
        verts[i] = v
    P = np.concatenate([verts, verts[:, :1]], 1)
    uu, vv = np.meshgrid(np.linspace(0, 1, SNAG_SIDES + 1), np.linspace(0, 1, SNAG_N))
    m = grid_mesh(P, np.stack([uu, vv], -1))
    return m


def snag_sections():
    """split along the length so the area round the moth gets its own dense texture."""
    m = snag_mesh()
    C = SNAG_SIDES + 1
    path, _ = snag_axis()
    iz0 = int(np.searchsorted(path[:, 2], -1.55))
    iz1 = int(np.searchsorted(path[:, 2], 1.65))
    out = []
    for name, a, b, tw, th in (("snag_lo", 0, iz0, 1536, 1536), ("snag_hero", iz0, iz1, 4096, 2560),
                              ("snag_hi", iz1, SNAG_N - 1, 1536, 1536)):
        V = m.verts.reshape(SNAG_N, C, 3)[a:b + 1]
        uu, vv = np.meshgrid(np.linspace(0, 1, C), np.linspace(0, 1, len(V)))
        out.append((name, grid_mesh(V, np.stack([uu, vv], -1)), tw, th))
    return out


# ------------------------------------------------------------------ generic trunks
def trunk_mesh(height, r0, r1, lean=0.0, seed=0, nside=56, nrows=90, bend=0.5, flare=0.9):
    """local trunk, base at origin, up +Z."""
    rng = np.random.default_rng(seed)
    ctrl = []
    for k in range(5):
        t = k / 4
        ctrl.append((lean * t * height + rng.normal(0, bend) * t, rng.normal(0, bend) * t, t * height))
    path = catmull(np.array(ctrl), nrows)
    s = np.linspace(0, 1, nrows)
    rad = r0 + (r1 - r0) * s
    tn, n, b = frames_along(path, (1, 0, 0))
    th = np.linspace(0, 2 * np.pi, nside, endpoint=False)
    V = np.zeros((nrows, nside, 3))
    phase = rng.uniform(0, 6)
    for i in range(nrows):
        d = np.cos(th)[:, None] * n[i] + np.sin(th)[:, None] * b[i]
        p = path[i] + d * rad[i]
        rid = ridge_noise(p / max(r0, 0.4) * 1.0, seed + 3)
        fl = np.clip(1 - path[i][2] / (r0 * 4.0), 0, 1) ** 2
        rr = rad[i] * (1 + (rid - 0.62) * 0.18 + fl * flare * (0.35 + np.maximum(0, np.sin(th * 6 + phase)) ** 2))
        lump = fbm3(p * 0.55, 3, seed + 9) - 0.5
        V[i] = path[i] + d * (rr * (1 + lump * 0.22))[:, None]
    P = np.concatenate([V, V[:, :1]], 1)
    uu, vv = np.meshgrid(np.linspace(0, 1, nside + 1), np.linspace(0, 1, nrows))
    return grid_mesh(P, np.stack([uu, vv], -1))


def limb(ctrl, r0, r1, seed=0, nside=14, n=40):
    path = catmull(np.array(ctrl, float), n)
    rad = np.linspace(r0, r1, n)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6)
    return tube(path, rad, nside, cap=True,
                radius_fn=lambda s, th: 1 + 0.16 * np.sin(th * 3 + s * 17 + ph) * np.cos(s * 31 + ph) + 0.08 * np.sin(th * 7 + s * 5))


def twigs(origin, direction, length, seed, depth=2, r=0.07):
    rng = np.random.default_rng(seed)
    m = Mesh()

    def rec(o, d, L, rr, dp):
        d = norm(d)
        mid = o + d * L * 0.5 + rng.normal(0, L * 0.12, 3)
        end = o + d * L + rng.normal(0, L * 0.2, 3)
        path = catmull([o, mid, end], 10)
        m.add(tube(path, np.linspace(rr, rr * 0.4, 10), 6, cap=True))
        if dp > 0:
            for _ in range(int(rng.integers(2, 4))):
                k = int(rng.integers(3, 9))
                nd = norm(d + rng.normal(0, 0.8, 3))
                rec(path[k], nd, L * rng.uniform(0.4, 0.7), rr * 0.5, dp - 1)

    rec(np.asarray(origin, float), np.asarray(direction, float), length, r, depth)
    return m


# ------------------------------------------------------------------ foliage
def leaf_mesh(L=1.0, W=0.55, cup=0.12, curl=0.2, nu=6, nv=8):
    """leaf along +X, normal +Z. uv: v along length, u across."""
    P = np.zeros((nv, nu, 3))
    uv = np.zeros((nv, nu, 2))
    for i in range(nv):
        t = i / (nv - 1)
        for j in range(nu):
            s = j / (nu - 1) * 2 - 1
            w = W * 0.5 * (np.sin(np.pi * min(t * 0.92 + 0.08, 1.0)) ** 0.7)
            x = t * L
            y = s * w
            z = cup * abs(s) ** 1.4 * w * 2 - curl * t * t * L * 0.5
            P[i, j] = (x, y, z)
            uv[i, j] = (0.5 + s * 0.5 * (w / (W * 0.5)), t)
    return grid_mesh(P, uv)


def leaf_cluster(n, radius, seed, size=(0.5, 0.9), droop=0.5, variants=4):
    rng = np.random.default_rng(seed)
    m = Mesh()
    for k in range(n):
        p = norm(rng.normal(0, 1, 3)) * radius * rng.random() ** 0.4
        p[2] *= 0.6
        L = rng.uniform(*size)
        lm = leaf_mesh(L, L * rng.uniform(0.45, 0.65), rng.uniform(0.05, 0.25), rng.uniform(0.0, 0.5))
        var = int(rng.integers(0, variants))
        lm.uvs = [np.stack([(u[:, 0] + var) / variants, u[:, 1]], 1) for u in lm.uvs]
        d = norm(norm(p + 1e-6) * 0.8 + rng.normal(0, 0.45, 3) + (0, 0, -droop))
        x = d
        z0 = norm(rng.normal(0, 0.35, 3) + (0, -0.5, 0.75))
        y = norm(np.cross(z0, x))
        z = np.cross(x, y)
        R = np.stack([x, y, z], 1)
        lm.verts = lm.verts @ R.T + p
        m.add(lm)
    return m


def fern_frond(length, seed, bend=0.9, pairs=18):
    """frond along +X, rising then arching; returns mesh (stem + pinnae)."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 40)
    path = np.stack([s * length * (1 - 0.15 * s), np.zeros_like(s),
                     length * (0.75 * s - bend * s ** 2)], 1)
    m = tube(path, np.linspace(0.028, 0.004, 40) * (length / 3), 5, cap=True)
    m.uvs = [np.stack([np.full(len(u), 0.01), u[:, 1] * 0.02], 1) for u in m.uvs]
    tn = norm(np.gradient(path, axis=0))
    for k in range(pairs):
        w = (k + 1.2) / (pairs + 1.5)
        i = int(w * 39)
        L = length * 0.22 * np.sin(np.pi * min(w * 0.9 + 0.08, 1)) ** 0.8 * rng.uniform(0.85, 1.1)
        for sd in (-1, 1):
            lm = leaf_mesh(L, L * 0.30, 0.18, 0.35, 5, 7)
            t = tn[i]
            side = norm(np.cross((0, 0, 1), t)) * sd
            x = norm(side + t * 0.55 + (0, 0, rng.normal(0.02, 0.08)))
            z0 = norm(np.cross(t, side) * sd + rng.normal(0, 0.1, 3))
            if z0[2] < 0:
                z0 = -z0
            y = norm(np.cross(z0, x))
            z = np.cross(x, y)
            lm.verts = lm.verts @ np.stack([x, y, z], 1).T + path[i]
            m.add(lm)
    return m


def rock(radii, seed, nu=48, nv=32):
    def disp(d):
        return 1 + (fbm3(d * 1.7, 4, seed) - 0.5) * 0.75 - np.maximum(0, fbm3(d * 4, 3, seed + 5) - 0.62) * 0.5
    return uv_sphere((0, 0, 0), radii, nu, nv, disp=disp)


def moss_blades(P, Nn, n, seed, length=0.05, width=0.008, color_a=(0.20, 0.30, 0.24), color_b=(0.45, 0.55, 0.32),
                clump=None):
    """tiny upright blades on sampled surface points; vertex colours + smooth normals."""
    rng = np.random.default_rng(seed)
    N = len(P)
    verts = np.zeros((n * 3, 3))
    col = np.zeros((n * 3, 3))
    sn = np.zeros((n * 3, 3))
    faces, uvs = [], []
    ca, cb = np.array(color_a), np.array(color_b)
    idx = rng.integers(0, N, n)
    for k in range(n):
        i = idx[k]
        p, nn = P[i], Nn[i]
        d = norm(nn + rng.normal(0, 0.7, 3) + (0, 0, 0.5))
        s = norm(np.cross(d, rng.normal(0, 1, 3))) * width * rng.uniform(0.6, 1.4)
        L = length * rng.uniform(0.4, 1.4)
        o = k * 3
        verts[o:o + 3] = (p - s, p + s, p + d * L)
        c = ca + (cb - ca) * rng.random() ** 1.5
        col[o:o + 3] = (c * 0.7, c * 0.7, c * 1.25)
        sn[o:o + 3] = norm(nn + d * 0.4)
        faces.append((o, o + 1, o + 2))
        uvs.append(np.array([(0, 0), (1, 0), (0.5, 1)]))
    m = Mesh(verts, faces, uvs)
    m.attrs["fcol"] = col
    m.attrs["snorm"] = sn
    return m


def lichen_rosette(center, normal, radius, seed, n=16):
    """a crust of rounded, overlapping lobes lying flat on the bark."""
    rng = np.random.default_rng(seed)
    nn = norm(normal)
    a = norm(np.cross(nn, (0.13, 0.4, 0.9)))
    b = np.cross(nn, a)
    m = Mesh()
    for ring, (scale, count) in enumerate(((1.0, n), (0.62, max(n - 5, 6)), (0.32, 6))):
        for k in range(count):
            ang = k / count * 2 * np.pi + rng.normal(0, 0.22) + ring * 0.4
            r = radius * scale * rng.uniform(0.62, 1.05)
            d = a * np.cos(ang) + b * np.sin(ang)
            side = np.cross(nn, d)
            lift = nn * (0.002 + rng.uniform(0, radius * 0.07))
            base = np.asarray(center) + nn * (0.005 + 0.004 * ring)
            w = r * rng.uniform(0.34, 0.48)
            verts = [base, base + d * r * 0.55 + side * w + lift * 0.6, base + d * r * 0.88 + side * w * 0.72 + lift,
                     base + d * r + side * rng.normal(0, w * 0.15) + lift * 1.15, base + d * r * 0.88 - side * w * 0.72 + lift,
                     base + d * r * 0.55 - side * w + lift * 0.6]
            pm = Mesh(verts, [(0, 1, 2, 3, 4, 5)], [np.array([(0.5, 0), (0.95, 0.5), (0.85, 0.9), (0.5, 1), (0.15, 0.9), (0.05, 0.5)])])
            shade = rng.uniform(0.75, 1.12) * (1.0 - 0.10 * ring)
            dark, mid, pale = (0.17, 0.22, 0.24), (0.32, 0.40, 0.39), (0.52, 0.60, 0.56)
            pm.attrs["fcol"] = np.array([dark, mid, pale, pale, pale, mid]) * shade
            pm.attrs["snorm"] = np.tile(nn, (6, 1))
            m.add(pm)
    return m


def mushroom(pos, up, h, cap, seed):
    up = norm(up)
    pos = np.asarray(pos, float)
    rng = np.random.default_rng(seed)
    side = norm(np.cross(up, rng.normal(0, 1, 3)))
    path = catmull([pos, pos + up * h * 0.55 + side * h * 0.12, pos + up * h + side * h * 0.1], 10)
    m = tube(path, np.linspace(cap * 0.16, cap * 0.10, 10), 8, cap=False)
    m.uvs = [u * 0.2 for u in m.uvs]
    top = path[-1]
    nu, nr = 20, 8
    P = np.zeros((nr, nu + 1, 3))
    uv = np.zeros((nr, nu + 1, 2))
    z = norm(up + side * 0.25)
    x = norm(np.cross(z, (0.2, 0.9, 0.1)))
    y = np.cross(z, x)
    for i in range(nr):
        t = i / (nr - 1)
        r = cap * np.sin(t * np.pi * 0.52)
        hh = cap * 0.72 * np.cos(t * np.pi * 0.52) - cap * 0.18 * t ** 4
        for j in range(nu + 1):
            a = j / nu * 2 * np.pi
            P[i, j] = top + (x * np.cos(a) + y * np.sin(a)) * r * (1 + 0.04 * np.sin(a * 7)) + z * hh
            uv[i, j] = (j / nu, 1 - t)
    m.add(grid_mesh(P, uv))
    return m
