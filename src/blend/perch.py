"""The hero snag with its moss, lichen and little pale mushrooms."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import lib as L
from geo import forest as F
from geo.common import Mesh, norm, fbm3, catmull
from geo import moth as M

BARK = dict(shadow=L.hexlin("#121839"), body=L.hexlin("#2d466f"), lit=L.hexlin("#94bce4"), eye_gain=0.5)
GREEN = dict(shadow=L.hexlin("#16284a"), body=L.hexlin("#376a86"), lit=L.hexlin("#b4ecea"))


def build(coll=None):
    coll = coll or L.collection("perch")
    full = F.snag_mesh()
    ti, _ = full.tris()
    bvh = BVHTree.FromPolygons([Vector(v) for v in full.verts], [tuple(map(int, t)) for t in ti])
    for name, mesh, tw, th in F.snag_sections():
        mat = L.paint_material("bark_" + name, albedo_tex=L.image(name + ".png"), nrm_tex=L.image(name + "_n.png", True),
                               nrm_strength=0.9, obj_id=L.ID_PERCH, rim=0.9, rim_break=0.55, **BARK)
        L.mesh_obj(name, mesh, mat, coll)
    # moss cushions as real blades, thickest on upward faces, kept clear of the moth's feet
    P, Nn = M.surface_samples(full, 60000, 71)
    keep = (P[:, 2] > -3.6) & (P[:, 2] < 3.5)
    mm = fbm3(P * 1.15, 4, 42) + Nn[:, 2] * 0.20
    keep &= mm > 0.66
    near = np.linalg.norm(P - np.array([0.0, 0.0, 0.0]), axis=1)
    keep &= ~((near < 0.72) & (Nn[:, 1] < -0.2))
    P, Nn = P[keep], Nn[keep]
    fur_mat = L.paint_material("moss", color_attr="fcol", normal_attr="snorm", obj_id=L.ID_PERCH, rim=0.8, rim_break=0.1,
                               trans=0.5, **GREEN)
    if len(P) > 50:
        L.mesh_obj("moss", F.moss_blades(P, Nn, 26000, 5, 0.062, 0.0085, (0.09, 0.21, 0.22), (0.38, 0.53, 0.40)),
                   fur_mat, coll, smooth=False)
    # a few foreground tufts close to the moth, outside its footprint
    rng = np.random.default_rng(8)
    def hit(x, z):
        h = bvh.ray_cast(Vector((x, -6, z)), Vector((0, 1, 0)))
        return (None, None) if h[0] is None else (np.array(h[0]), np.array(h[1]))

    clumps = Mesh()
    for (x, z, r, n) in ((-0.72, 0.55, 0.17, 900), (-0.55, 0.78, 0.12, 500), (0.55, -0.86, 0.14, 700),
                         (0.30, 0.98, 0.09, 350), (-0.30, -1.05, 0.12, 450), (0.95, -1.35, 0.18, 800)):
        pts, nrm = [], []
        for k in range(260):
            a = rng.uniform(0, 6.28)
            rr = r * np.sqrt(rng.random())
            p, nn = hit(x + rr * np.cos(a), z + rr * np.sin(a) * 0.8)
            if p is None:
                continue
            bulge = (1 - (rr / r) ** 2) * r * 0.35
            pts.append(p + nn * bulge)
            nrm.append(nn)
        if len(pts) > 10:
            clumps.add(F.moss_blades(np.array(pts), np.array(nrm), n, int(x * 100) + 500, 0.045, 0.0055,
                                     (0.09, 0.22, 0.22), (0.40, 0.56, 0.41)))
    L.mesh_obj("moss_clumps", clumps, fur_mat, coll, smooth=False)
    lich = Mesh()
    for (x, z, r) in ((-0.50, -0.35, 0.085), (-0.66, -0.12, 0.05), (0.62, 0.52, 0.10), (0.50, 0.72, 0.055),
                      (-0.12, 1.28, 0.12), (0.18, -0.92, 0.07), (-0.82, 1.15, 0.07), (1.12, -0.80, 0.09),
                      (-0.92, 1.85, 0.12), (-0.25, -1.62, 0.12)):
        p, nn = hit(x, z)
        if p is None:
            continue
        lich.add(F.lichen_rosette(p, nn, r, int(abs(x * 311 + z * 97)) + 1, 18))
        for k in range(3):
            q, qn = hit(x + rng.normal(0, r), z + rng.normal(0, r))
            if q is not None:
                lich.add(F.lichen_rosette(q, qn, r * 0.45, k + 40, 11))
    lm = L.paint_material("lichen", color_attr="fcol", normal_attr="snorm", obj_id=L.ID_PERCH, rim=0.7, rim_break=0.0,
                          **GREEN)
    L.mesh_obj("lichen", lich, lm, coll)
    # pale caps: cold, quiet, they only turn warm when the eyes open
    cap = L.paint_material("shroom", albedo=L.hexlin("#8f8a98"), obj_id=L.ID_PERCH, rim=0.9, trans=0.45, eye_gain=0.42,
                           shadow=L.hexlin("#2b3766"), body=L.hexlin("#6f93bd"), lit=L.hexlin("#e5f6ff"),
                           emit=(0.003, 0.009, 0.017, 1))
    sh = Mesh()
    for (x, z, h, c) in ((0.98, -1.12, 0.15, 0.075), (1.08, -1.26, 0.10, 0.050), (0.93, -1.30, 0.07, 0.036),
                         (-0.95, 1.52, 0.15, 0.075), (-1.04, 1.38, 0.09, 0.047), (1.18, -1.55, 0.21, 0.11),
                         (1.30, -1.72, 0.13, 0.062)):
        p, nn = hit(x, z)
        if p is None:
            p, nn = hit(x - 0.18, z)
        if p is None:
            continue
        up = norm(nn * 0.7 + np.array([0.1, -0.1, 0.8]))
        sh.add(F.mushroom(p - up * 0.01, up, h, c, int(h * 1000)))
    L.mesh_obj("mushrooms", sh, cap, coll)
    # broken twigs reaching out of the snag
    tw = Mesh()
    tw.add(F.twigs((-1.0, 0.6, 1.95), (-1.0, -0.25, 0.25), 1.25, 3, 2, 0.075))
    tw.add(F.twigs((0.95, 0.65, -1.15), (1.0, -0.15, 0.15), 1.25, 9, 2, 0.075))
    tm = L.paint_material("twig", albedo=L.hexlin("#5d4c4c"), obj_id=L.ID_PERCH, rim=1.0, **BARK)
    L.mesh_obj("twigs", tw, tm, coll)
    return bvh, coll
