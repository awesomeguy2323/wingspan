"""The moth: outlines, meshes and a parametric rig. Pure numpy (used by painter and Blender).

Moth-local frame: +Y head, +X right, +Z dorsal (away from the bark it clings to)."""
import numpy as np
from .common import (Mesh, tube, uv_sphere, grid_mesh, catmull, resample_arclen, norm, rot_x, rot_y,
                     rot_z, rot_axis, fbm3, vnoise3)

# wing-local frame: +x span, +y toward leading edge (head), +z up
FORE_OUTLINE = [(0.0, 0.045), (0.16, 0.105), (0.34, 0.165), (0.55, 0.20), (0.76, 0.215), (0.92, 0.205),
                (1.045, 0.175), (1.02, 0.125), (0.965, 0.10), (0.975, 0.045), (1.0, -0.005),
                (0.935, -0.035), (0.925, -0.09), (0.935, -0.13), (0.855, -0.15), (0.82, -0.19),
                (0.81, -0.235), (0.735, -0.235), (0.68, -0.27), (0.615, -0.305), (0.53, -0.285),
                (0.40, -0.235), (0.25, -0.175), (0.12, -0.11), (0.02, -0.045)]
HIND_OUTLINE = [(0.0, 0.03), (0.14, 0.075), (0.30, 0.085), (0.45, 0.065), (0.565, 0.015), (0.65, -0.075),
                (0.69, -0.18), (0.668, -0.255), (0.69, -0.305), (0.635, -0.385), (0.575, -0.42),
                (0.545, -0.485), (0.465, -0.50), (0.395, -0.545), (0.315, -0.52), (0.235, -0.525),
                (0.17, -0.46), (0.10, -0.39), (0.05, -0.28), (0.015, -0.14)]
# texture frames: (x0, y0, side) of the square mapped to uv 0..1
FORE_UVBOX = (-0.04, -0.60, 1.12)
HIND_UVBOX = (-0.03, -0.62, 0.76)
EYE_C = np.array([0.365, -0.235])   # eyespot centre on the hindwing
EYE_R = 0.170


def outline_dense(outline, n=420):
    pts = list(outline)
    closed = np.array(pts + [pts[0]], float)
    # smooth but keep the scallop corners: catmull between control points
    return resample_arclen(catmull(closed, len(pts) * 14), n)


def wing_mesh(outline, uvbox, nang=96, nrad=40):
    """root-fan mesh; veins radiate from the root so topology follows the anatomy."""
    dense = catmull(np.array(list(outline[1:]) , float), 600)
    edge = resample_arclen(dense, nang)
    root_a = np.array(outline[0], float)
    root_b = np.array(outline[-1], float)
    roots = root_a[None] + (root_b - root_a)[None] * np.linspace(0, 1, nang)[:, None]
    ks = np.linspace(0, 1, nrad) ** 0.92
    P = roots[None] + (edge - roots)[None] * ks[:, None, None]  # (nrad, nang, 2)
    P3 = np.concatenate([P, np.zeros(P.shape[:2] + (1,))], -1)
    x0, y0, s = uvbox
    uv = (P - np.array([x0, y0])) / s
    m = grid_mesh(P3, uv)
    return m


def wing_deform(local, pose, side, root):
    """local (N,3) wing coords -> moth coords.
    pose: yaw, elev, roll (radians), bend (spanwise curl), twist, fold (hindwing pleat 0..1),
    flex (tip lag), scale"""
    p = local.copy()
    x, y = p[:, 0], p[:, 1]
    fold = pose.get("fold", 0.0)
    if fold > 0:
        k = 1.0 - 0.62 * fold
        neg = np.minimum(y, 0)
        p[:, 1] = y + neg * (k - 1.0)
        p[:, 2] += fold * (-0.010) * np.clip(-y * 4, 0, 1)
    s = np.clip(x / 1.0, 0, 1.2)
    p[:, 2] += pose.get("bend", 0.0) * s ** 2.0
    p[:, 2] += pose.get("flex", 0.0) * np.clip(s - 0.35, 0, 1) ** 2 * 1.6
    # camber across chord
    p[:, 2] += pose.get("camber", 0.025) * np.sin(np.clip(x * 3.0, 0, np.pi)) * np.clip(1 - ((y + 0.02) / 0.3) ** 2, 0, 1)
    tw = pose.get("twist", 0.0) * s
    c, sn = np.cos(tw), np.sin(tw)
    yy = p[:, 1] * c - p[:, 2] * sn
    zz = p[:, 1] * sn + p[:, 2] * c
    p[:, 1], p[:, 2] = yy, zz
    # undulating margin ripple
    rip = pose.get("ripple", 0.0)
    if rip:
        r = np.hypot(p[:, 0], p[:, 1])
        p[:, 2] += rip * np.sin(r * 14 - pose.get("phase", 0.0)) * np.clip(r - 0.35, 0, 1) * 0.12
    p *= pose.get("scale", 1.0)
    R = rot_z(pose["yaw"]) @ rot_y(-pose["elev"]) @ rot_x(pose["roll"])
    p = p @ R.T
    p += root
    if side < 0:
        p[:, 0] *= -1
    return p


D = np.pi / 180
REST_FORE = dict(yaw=-70 * D, elev=-2.0 * D, roll=-23 * D, bend=-0.03, twist=0.0, fold=0.0, flex=0.0, camber=0.018)
REST_HIND = dict(yaw=-73 * D, elev=-5.5 * D, roll=-17 * D, bend=-0.03, twist=0.0, fold=1.0, flex=0.0, camber=0.01,
                 scale=0.80)
SHOW_FORE = dict(yaw=17 * D, elev=7 * D, roll=-2 * D, bend=0.025, twist=-0.05, fold=0.0, flex=0.0, camber=0.03)
SHOW_HIND = dict(yaw=-9 * D, elev=4 * D, roll=0 * D, bend=0.02, twist=0.0, fold=0.0, flex=0.0, camber=0.02,
                 scale=1.04)
FORE_ROOT = np.array([0.072, 0.135, 0.158])
HIND_ROOT = np.array([0.066, 0.030, 0.122])


def mix_pose(a, b, t):
    keys = set(a) | set(b)
    out = {}
    for k in keys:
        va = a.get(k, 1.0 if k == "scale" else 0.0)
        vb = b.get(k, 1.0 if k == "scale" else 0.0)
        out[k] = va + (vb - va) * t
    return out


# ------------------------------------------------------------------ body
def thorax_mesh():
    return uv_sphere((0, 0.085, 0.092), (0.112, 0.150, 0.092), 40, 28)


def head_mesh():
    return uv_sphere((0, 0.255, 0.078), (0.082, 0.075, 0.070), 32, 22)


def eye_mesh(side):
    c = np.array([0.064 * side, 0.288, 0.083])
    return uv_sphere(c, (0.052, 0.056, 0.052), 36, 24, R=rot_z(-0.3 * side))


def abdomen_path(curl=0.0, breathe=0.0):
    ys = np.linspace(0.0, -0.50, 44)
    t = (0.0 - ys) / 0.50
    z = 0.080 - 0.028 * t + curl * t ** 2
    path = np.stack([np.zeros_like(ys), ys, z], 1)
    base = np.interp(t, [0, 0.12, 0.35, 0.65, 0.88, 1.0], [0.070, 0.092, 0.090, 0.068, 0.036, 0.010])
    seg = 1.0 + 0.075 * np.abs(np.sin(t * np.pi * 6.2)) ** 0.5 - 0.04
    return path, base * seg * (1 + breathe * np.sin(t * np.pi))


def abdomen_mesh(curl=0.0, breathe=0.0):
    path, rad = abdomen_path(curl, breathe)
    return tube(path, rad, 28, cap=True, radius_fn=lambda s, th: 1.0 - 0.10 * np.maximum(0, np.sin(th) * 0), up=(0, 0, 1))


def antenna_mesh(side, az=0.0, el=0.0, curl=0.0, spread=0.0, wave=0.0):
    base = np.array([0.030 * side, 0.305, 0.128])
    ctrl = np.array([(0, 0, 0), (0.055, 0.080, 0.045), (0.135, 0.155, 0.070), (0.235, 0.215, 0.062),
                     (0.330, 0.250, 0.030)], float)
    ctrl[:, 0] *= side * (1 + spread * 0.35)
    path = catmull(ctrl, 40)
    s = np.linspace(0, 1, len(path))
    # pose: rotate progressively along the length
    out = np.zeros_like(path)
    for i in range(len(path)):
        w = s[i]
        R = rot_z(-az * side * (0.45 + 0.55 * w)) @ rot_x(el * (0.5 + 0.5 * w) + curl * w * w)
        v = R @ path[i]
        v[2] += wave * np.sin(w * 5.0) * 0.015
        out[i] = v
    path = out + base
    rad = np.interp(s, [0, 0.08, 0.8, 1.0], [0.011, 0.0065, 0.0035, 0.0015])
    m = tube(path, rad, 6, cap=True)
    m.attrs["kind"] = np.zeros((len(m.verts), 1))
    # pectinations (the feathers): thin tapered blades on both sides, swept toward the tip
    verts, faces, uvs = [], [], []
    tang = norm(np.gradient(path, axis=0))
    nbr = 34
    for k in range(nbr):
        w = (k + 1.0) / (nbr + 1.5)
        i = int(w * (len(path) - 1))
        j = min(i + 1, len(path) - 1)
        f = w * (len(path) - 1) - i
        p = path[i] * (1 - f) + path[j] * f
        t = tang[i]
        upv = np.array([0, 0, 1.0])
        lat = norm(np.cross(t, upv))
        length = 0.075 * np.sin(np.pi * min(w * 0.93 + 0.05, 1.0)) ** 0.65
        for sd in (-1, 1):
            d = norm(lat * sd * 1.0 + t * 0.55 + upv * (0.28))
            mid = p + d * length * 0.55 + upv * 0.006
            tip = p + norm(d + t * 0.5) * length
            wv = t * 0.0036
            o = len(verts)
            verts += [p - wv, p + wv, mid + wv * 0.75, mid - wv * 0.75, tip]
            faces += [(o, o + 1, o + 2, o + 3), (o + 3, o + 2, o + 4)]
            uvs += [np.array([(0, 0), (1, 0), (0.9, 0.55), (0.1, 0.55)]), np.array([(0.1, .55), (.9, .55), (.5, 1)])]
    fm = Mesh(verts, faces, uvs)
    fm.attrs["kind"] = np.ones((len(fm.verts), 1))
    return m.add(fm)


LEG_ATTACH = [(0.062, 0.175, 0.035), (0.085, 0.095, 0.028), (0.072, 0.005, 0.040)]
LEG_FOOT = [(0.225, 0.325, 0.0), (0.300, 0.070, 0.0), (0.230, -0.215, 0.0)]


def leg_chain(attach, foot, bulge_dir, l1, l2):
    """two-bone IK from attach to ankle (just above the foot), knee bulging toward bulge_dir."""
    a = np.asarray(attach, float)
    f = np.asarray(foot, float)
    ankle = f + norm(a - f) * 0.055 + np.array([0, 0, 0.012])
    d = ankle - a
    dist = np.linalg.norm(d)
    dist = min(dist, (l1 + l2) * 0.999)
    u = norm(d)
    x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = np.sqrt(max(l1 * l1 - x * x, 0))
    b = norm(np.asarray(bulge_dir, float) - u * np.dot(bulge_dir, u))
    knee = a + u * x + b * h
    ankle = a + u * dist
    return a, knee, ankle, f


def leg_mesh(side, idx, foot=None, lift=0.0):
    a = np.array(LEG_ATTACH[idx]) * (side, 1, 1)
    f = np.array(LEG_FOOT[idx] if foot is None else foot, float)
    if foot is None:
        f = f * (side, 1, 1)
    f = f + (0, 0, lift)
    bul = np.array([side * 0.45, 0.0, 1.0])
    p0, p1, p2, p3 = leg_chain(a, f, bul, 0.135, 0.150)
    femur = np.array([p0 + (p1 - p0) * t for t in np.linspace(0, 1, 7)])
    tib = np.array([p1 + (p2 - p1) * t for t in np.linspace(0, 1, 7)])
    tars = catmull([p2, p2 + (p3 - p2) * 0.55 + (0, 0, 0.006), p3 + (0, 0, 0.004)], 9)
    m = tube(femur, np.interp(np.linspace(0, 1, 7), [0, .3, 1], [0.017, 0.019, 0.009]), 8)
    m.add(tube(tib, np.interp(np.linspace(0, 1, 7), [0, .4, 1], [0.0095, 0.010, 0.0065]), 8))
    m.add(tube(tars, np.linspace(0.0062, 0.0030, 9), 6))
    fwd = norm(p3 - p2)
    lat = norm(np.cross(fwd, (0, 0, 1)))
    for s2 in (-1, 1):  # tarsal claws
        claw = catmull([p3 + (0, 0, 0.004), p3 + fwd * 0.014 + lat * s2 * 0.009 + (0, 0, 0.006),
                        p3 + fwd * 0.022 + lat * s2 * 0.014 + (0, 0, -0.001)], 6)
        m.add(tube(claw, np.linspace(0.0028, 0.0006, 6), 5))
    return m


# ------------------------------------------------------------------ fur
def fur_strands(n, seed, surf_pts, surf_nrm, flow, length, width, colors, jitter=0.35, lift=0.6):
    """tapered blades; returns mesh with 'fcol' (vertex colour) and 'snorm' (smooth shading normal)."""
    rng = np.random.default_rng(seed)
    N = len(surf_pts)
    idx = rng.integers(0, N, n)
    P = surf_pts[idx]
    Nn = surf_nrm[idx]
    verts = np.zeros((n * 5, 3))
    col = np.zeros((n * 5, 3))
    sn = np.zeros((n * 5, 3))
    faces, uvs = [], []
    for k in range(n):
        p, nn = P[k], Nn[k]
        fl = flow(p, nn)
        fl = fl - nn * np.dot(fl, nn)
        fl = norm(fl + rng.normal(0, jitter, 3) * 0.5)
        L = length(p) * rng.uniform(0.65, 1.35)
        d1 = norm(fl + nn * lift * rng.uniform(0.6, 1.4))
        d2 = norm(fl * 1.25 + nn * lift * 0.2)
        side = norm(np.cross(d1, nn)) * width * rng.uniform(0.7, 1.3)
        p0 = p - nn * 0.002
        p1 = p0 + d1 * L * 0.55
        p2 = p1 + d2 * L * 0.5
        o = k * 5
        verts[o:o + 5] = (p0 - side, p0 + side, p1 + side * 0.65, p1 - side * 0.65, p2)
        c = colors(p, nn, rng)
        col[o:o + 5] = (c * 0.72, c * 0.72, c, c, c * 1.22)
        sn[o:o + 5] = norm(nn + fl * 0.25)
        faces += [(o, o + 1, o + 2, o + 3), (o + 3, o + 2, o + 4)]
        uvs += [np.array([(0, 0), (1, 0), (.9, .6), (.1, .6)]), np.array([(.1, .6), (.9, .6), (.5, 1)])]
    m = Mesh(verts, faces, uvs)
    m.attrs["fcol"] = col
    m.attrs["snorm"] = sn
    return m


def surface_samples(mesh, n, seed):
    rng = np.random.default_rng(seed)
    ti, _ = mesh.tris()
    v = mesh.verts
    nr = mesh.vertex_normals()
    a = np.linalg.norm(np.cross(v[ti[:, 1]] - v[ti[:, 0]], v[ti[:, 2]] - v[ti[:, 0]]), axis=1)
    pick = rng.choice(len(ti), n, p=a / a.sum())
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    P = (v[ti[pick]] * w[:, :, None]).sum(1)
    Nn = norm((nr[ti[pick]] * w[:, :, None]).sum(1))
    return P, Nn


def _lin(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def body_fur():
    """all static fur on thorax + head (moth-local)."""
    th = thorax_mesh()
    P, Nn = surface_samples(th, 6000, 1)
    cream, grey, umber, choc, rose = _lin("#cdbfae"), _lin("#8b7c74"), _lin("#5a4a45"), _lin("#2b1d1c"), _lin("#a0807e")

    def col_th(p, n, rng):
        x, y = p[0], p[1]
        if n[2] > 0.45 and abs(x) < 0.052 - (y - 0.1) * 0.05 and y < 0.19:
            c = umber if rng.random() < 0.62 else (choc if rng.random() < 0.5 else rose)
        elif y > 0.17:
            c = cream if rng.random() < 0.75 else rose
        elif y < 0.0:
            c = rose if rng.random() < 0.4 else grey
        else:
            c = grey if rng.random() < 0.6 else (umber if rng.random() < 0.6 else cream)
        return c * rng.uniform(0.85, 1.12)

    fur = fur_strands(len(P), 2, P, Nn, lambda p, n: np.array([p[0] * 0.8, -1.0, 0.05]),
                      lambda p: 0.062 if p[1] > 0.12 else 0.052, 0.0036, col_th, 0.45, 0.62)
    # collar ruff
    ang = np.random.default_rng(5).uniform(0, 2 * np.pi, 1100)
    cy = np.random.default_rng(6).uniform(0.19, 0.222, 1100)
    ring = np.stack([np.cos(ang) * 0.078, cy, 0.085 + np.sin(ang) * 0.066], 1)
    rn = norm(np.stack([np.cos(ang), np.zeros(1100) + 0.15, np.sin(ang)], 1))
    fur.add(fur_strands(1100, 7, ring, rn, lambda p, n: np.array([0, -0.55, 0.0]) + n * 0.35,
                        lambda p: 0.068, 0.0034,
                        lambda p, n, r: (cream if r.random() < 0.8 else rose) * r.uniform(0.95, 1.12), 0.35, 0.8))
    hd = head_mesh()
    P, Nn = surface_samples(hd, 2200, 9)
    keep = ~((np.abs(P[:, 0]) > 0.032) & (P[:, 1] > 0.262))
    P, Nn = P[keep], Nn[keep]
    fur.add(fur_strands(len(P), 10, P, Nn, lambda p, n: np.array([p[0] * 2.0, -0.6, 0.6]),
                        lambda p: 0.028, 0.0026,
                        lambda p, n, r: (cream if (n[2] > 0.3 and r.random() < 0.6) else grey) * r.uniform(0.9, 1.1), 0.4, 0.7))
    # palps
    for s in (-1, 1):
        path = catmull([(0.018 * s, 0.30, 0.045), (0.026 * s, 0.345, 0.040), (0.022 * s, 0.372, 0.055)], 8)
        pm = tube(path, np.linspace(0.017, 0.006, 8), 8)
        P, Nn = surface_samples(pm, 220, 20 + s)
        fur.add(fur_strands(len(P), 21 + s, P, Nn, lambda p, n: np.array([0, 0.9, 0.2]),
                            lambda p: 0.018, 0.0022, lambda p, n, r: umber * r.uniform(0.9, 1.2), 0.3, 0.45))
    return fur


def abdomen_fur(curl=0.0):
    m = abdomen_mesh(curl)
    P, Nn = surface_samples(m, 3200, 31)
    grey, umber, tan, dark = _lin("#8a7b74"), _lin("#55453f"), _lin("#b3a18f"), _lin("#33262a")

    def col(p, n, r):
        t = -p[1] / 0.5
        band = np.sin(t * np.pi * 6.2) ** 2
        if n[2] > 0.5 and abs(p[0]) < 0.02:
            return (umber if r.random() < 0.7 else dark) * r.uniform(0.95, 1.25)
        if band < 0.18:
            return tan * r.uniform(0.9, 1.1)
        return (grey if r.random() < 0.65 else umber) * r.uniform(0.88, 1.12)

    return fur_strands(len(P), 32, P, Nn, lambda p, n: np.array([p[0] * 0.2, -1.0, 0.0]),
                       lambda p: 0.040, 0.0030, col, 0.3, 0.35)


def leg_fur(legm, seed):
    P, Nn = surface_samples(legm, 260, seed)
    return fur_strands(len(P), seed + 1, P, Nn, lambda p, n: np.array([np.sign(p[0]) * 0.4, -0.7, -0.2]),
                       lambda p: 0.022, 0.0017,
                       lambda p, n, r: _lin("#8d7c70") * r.uniform(0.8, 1.2), 0.5, 0.65)


def wing_fringe(outline, uvbox, seed, n=520):
    """cilia along the outer margin, in wing-local coords"""
    dense = catmull(np.array(list(outline[1:]), float), 600)
    edge = resample_arclen(dense, n)
    rng = np.random.default_rng(seed)
    verts, faces, uvs = [], [], []
    root = np.array([0.0, 0.0])
    for i in range(int(n * 0.12), int(n * 0.93)):
        p = edge[i]
        t = norm(edge[min(i + 1, n - 1)] - edge[max(i - 1, 0)])
        nrm = np.array([-t[1], t[0]])
        if np.dot(nrm, p - np.array([0.35, -0.08])) < 0:
            nrm = -nrm
        radial = norm(p - root)
        d = norm(nrm * 0.65 + radial * 0.6 + rng.normal(0, 0.12, 2))
        L = 0.022 * rng.uniform(0.55, 1.25)
        w = t * 0.0021
        base = p - d * 0.007
        o = len(verts)
        tip = p + d * L
        verts += [(base[0] - w[0], base[1] - w[1], 0), (base[0] + w[0], base[1] + w[1], 0), (tip[0], tip[1], 0.0)]
        faces.append((o, o + 1, o + 2))
        x0, y0, s = uvbox
        q = (p - d * 0.012 - (x0, y0)) / s
        uvs.append(np.array([q, q, q]))
    return Mesh(verts, faces, uvs)
