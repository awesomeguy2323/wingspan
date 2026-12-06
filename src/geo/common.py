"""Pure-numpy mesh helpers shared by the texture painter and the Blender scene builder."""
import numpy as np


class Mesh:
    """verts (N,3); faces list of index tuples; uvs list (per face) of (k,2) arrays;
    attrs: dict name -> (N,k) per-vertex arrays."""
    def __init__(self, verts=None, faces=None, uvs=None, attrs=None):
        self.verts = np.zeros((0, 3)) if verts is None else np.asarray(verts, float)
        self.faces = [] if faces is None else list(faces)
        self.uvs = [] if uvs is None else list(uvs)
        self.attrs = {} if attrs is None else dict(attrs)

    def add(self, other):
        off = len(self.verts)
        self.verts = np.vstack([self.verts, other.verts])
        self.faces += [tuple(i + off for i in f) for f in other.faces]
        self.uvs += other.uvs
        keys = set(self.attrs) | set(other.attrs)
        for k in keys:
            a = self.attrs.get(k)
            b = other.attrs.get(k)
            if a is None:
                a = np.zeros((off,) + b.shape[1:])
            if b is None:
                b = np.zeros((len(other.verts),) + a.shape[1:])
            self.attrs[k] = np.concatenate([a, b])
        return self

    def copy(self):
        return Mesh(self.verts.copy(), list(self.faces), list(self.uvs),
                    {k: v.copy() for k, v in self.attrs.items()})

    def tris(self):
        """-> (T,3) vertex index array, (T,3,2) uv array"""
        ti, tu = [], []
        for f, uv in zip(self.faces, self.uvs):
            for j in range(1, len(f) - 1):
                ti.append((f[0], f[j], f[j + 1]))
                tu.append((uv[0], uv[j], uv[j + 1]))
        return np.array(ti, np.int64), np.array(tu, float)

    def vertex_normals(self):
        ti, _ = self.tris()
        v = self.verts
        fn = np.cross(v[ti[:, 1]] - v[ti[:, 0]], v[ti[:, 2]] - v[ti[:, 0]])
        n = np.zeros_like(v)
        for k in range(3):
            np.add.at(n, ti[:, k], fn)
        l = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(l, 1e-12)


def norm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_axis(axis, a):
    x, y, z = norm(axis)
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def catmull(points, n):
    """Catmull-Rom spline through points, resampled to n samples (uniform in parameter)."""
    p = np.asarray(points, float)
    m = len(p)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for s in np.linspace(0, m - 1, n):
        i = min(int(s), m - 2)
        t = s - i
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)


def resample_arclen(poly, n):
    p = np.asarray(poly, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, p[:, k]) for k in range(p.shape[1])], 1)


def frames_along(path, up=(0, 0, 1)):
    """parallel-transport frames along a path -> tangents, normals, binormals"""
    path = np.asarray(path, float)
    t = norm(np.gradient(path, axis=0))
    n = np.zeros_like(path)
    u = np.asarray(up, float)
    if abs(np.dot(norm(u), t[0])) > 0.95:
        u = np.array([1.0, 0, 0])
    n0 = norm(u - t[0] * np.dot(u, t[0]))
    n[0] = n0
    for i in range(1, len(path)):
        v = n[i - 1] - t[i] * np.dot(n[i - 1], t[i])
        n[i] = norm(v)
    b = np.cross(t, n)
    return t, n, b


def tube(path, radii, nside=10, cap=True, uv_scale=(1.0, 1.0), radius_fn=None, up=(0, 0, 1)):
    """swept tube. uv: u around (0..1), v along (0..1) times uv_scale.
    radius_fn(i_along(0..1), theta) -> multiplier"""
    path = np.asarray(path, float)
    m = len(path)
    radii = np.broadcast_to(np.asarray(radii, float), (m,))
    t, n, b = frames_along(path, up)
    th = np.linspace(0, 2 * np.pi, nside, endpoint=False)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    d = d / max(d[-1], 1e-9)
    verts = []
    for i in range(m):
        mult = np.ones(nside) if radius_fn is None else radius_fn(d[i], th)
        ring = path[i] + (np.cos(th)[:, None] * n[i] + np.sin(th)[:, None] * b[i]) * (radii[i] * mult)[:, None]
        verts.append(ring)
    verts = np.vstack(verts)
    faces, uvs = [], []
    for i in range(m - 1):
        for j in range(nside):
            a = i * nside + j
            bb = i * nside + (j + 1) % nside
            c = bb + nside
            dd = a + nside
            faces.append((a, bb, c, dd))
            u0, u1 = j / nside, (j + 1) / nside
            uvs.append(np.array([(u0, d[i]), (u1, d[i]), (u1, d[i + 1]), (u0, d[i + 1])]) * uv_scale)
    if cap:
        for end, i, flip in ((0, 0, True), (1, m - 1, False)):
            c = len(verts)
            verts = np.vstack([verts, path[i] + t[i] * (radii[i] * 0.6) * (1 if end else -1)])
            for j in range(nside):
                a = i * nside + j
                bb = i * nside + (j + 1) % nside
                f = (a, bb, c) if not flip else (bb, a, c)
                faces.append(f)
                uvs.append(np.array([(j / nside, d[i]), ((j + 1) / nside, d[i]), ((j + .5) / nside, d[i])]) * uv_scale)
    return Mesh(verts, faces, uvs)


def uv_sphere(center, radii, nu=32, nv=20, R=None, disp=None):
    """ellipsoid with uv (u azimuth, v polar). disp(dirs)->multiplier"""
    us = np.linspace(0, 2 * np.pi, nu + 1)
    vs = np.linspace(0, np.pi, nv + 1)
    dirs = []
    for v in vs[1:-1]:
        for u in us[:-1]:
            dirs.append((np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), -np.cos(v)))
    dirs.append((0, 0, -1))
    dirs.append((0, 0, 1))
    dirs = np.array(dirs)
    m = np.ones(len(dirs)) if disp is None else disp(dirs)
    verts = dirs * np.asarray(radii, float) * m[:, None]
    if R is not None:
        verts = verts @ np.asarray(R).T
    verts = verts + center
    faces, uvs = [], []
    bot, top = len(dirs) - 2, len(dirs) - 1
    for i in range(nv - 2):
        for j in range(nu):
            a = i * nu + j
            b = i * nu + (j + 1) % nu
            faces.append((a, b, b + nu, a + nu))
            uvs.append(np.array([(j / nu, (i + 1) / nv), ((j + 1) / nu, (i + 1) / nv),
                                 ((j + 1) / nu, (i + 2) / nv), (j / nu, (i + 2) / nv)]))
    for j in range(nu):
        faces.append((bot, (j + 1) % nu, j))
        uvs.append(np.array([((j + .5) / nu, 0), ((j + 1) / nu, 1 / nv), (j / nu, 1 / nv)]))
        i = nv - 2
        faces.append((i * nu + j, i * nu + (j + 1) % nu, top))
        uvs.append(np.array([(j / nu, (nv - 1) / nv), ((j + 1) / nu, (nv - 1) / nv), ((j + .5) / nu, 1)]))
    return Mesh(verts, faces, uvs)


def grid_mesh(P, uv=None):
    """P (R,C,3) -> mesh"""
    R, C = P.shape[:2]
    verts = P.reshape(-1, 3)
    if uv is None:
        uu, vv = np.meshgrid(np.linspace(0, 1, C), np.linspace(0, 1, R))
        uv = np.stack([uu, vv], -1)
    faces, uvs = [], []
    for i in range(R - 1):
        for j in range(C - 1):
            a = i * C + j
            faces.append((a, a + 1, a + C + 1, a + C))
            uvs.append(np.array([uv[i, j], uv[i, j + 1], uv[i + 1, j + 1], uv[i + 1, j]]))
    return Mesh(verts, faces, uvs)


# ---------------- value noise (vectorised) -----------------
def _hash(ix, iy, iz, seed):
    h = (ix * 374761393 + iy * 668265263 + iz * 1274126177 + seed * 982451653) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def vnoise3(p, seed=0):
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + w * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def fbm3(p, octaves=4, seed=0, gain=0.5):
    a, s, tot, nrm = 1.0, 1.0, 0.0, 0.0
    for o in range(octaves):
        tot = tot + a * vnoise3(np.asarray(p) * s, seed + o * 17)
        nrm += a
        a *= gain
        s *= 2.03
    return tot / nrm
