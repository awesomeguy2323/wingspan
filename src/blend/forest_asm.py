"""Dress the stage: swamp trunks standing in a black pool, roots, hummocks, banks, ferns, leaves."""
import numpy as np
import bpy
from mathutils import Vector
from . import lib as L
from geo import forest as F
from geo import moth as M
from geo.common import Mesh, norm, fbm3, catmull, grid_mesh, rot_z
from geo.world import WATER_Z

BARK = dict(shadow=L.hexlin("#0f1634"), body=L.hexlin("#27436c"), lit=L.hexlin("#8fbce4"))
LEAF = dict(shadow=L.hexlin("#0e1c3c"), body=L.hexlin("#2a5878"), lit=L.hexlin("#a6e2ec"))
EARTH = dict(shadow=L.hexlin("#101a38"), body=L.hexlin("#2c4a70"), lit=L.hexlin("#93c0e0"))

# x, y, radius, height, lean, painting, rotation seed
TRUNKS = [(-15.4, -5.0, 2.05, 38, 0.035, 0, 1), (17.2, -1.5, 1.85, 38, -0.04, 2, 2),
          (-12.9, 9.0, 1.02, 34, -0.025, 1, 3), (18.6, 13.5, 1.20, 34, 0.045, 0, 4),
          (-21.5, 19.0, 1.95, 40, 0.02, 2, 5), (20.0, 28.0, 1.45, 40, -0.02, 1, 6),
          (-8.0, 37.0, 0.72, 34, 0.065, 0, 7), (31.0, 17.0, 2.05, 40, -0.05, 0, 8),
          (-35.0, 27.0, 1.95, 40, 0.0, 1, 9), (7.4, 47.0, 0.60, 34, -0.05, 2, 10),
          (-27.0, 45.0, 1.10, 40, 0.03, 0, 11), (37.0, 42.0, 1.40, 40, 0.0, 2, 12),
          (-46.0, 47.0, 2.00, 42, -0.02, 2, 13), (49.0, 50.0, 1.60, 42, 0.03, 1, 14),
          (31.5, 55.0, 0.55, 34, 0.085, 1, 15), (-33.0, 56.0, 0.70, 36, -0.065, 2, 16),
          (-25.0, -15.0, 1.60, 36, 0.05, 1, 17), (26.5, -17.0, 1.75, 36, -0.06, 0, 18),
          (-52.0, 10.0, 2.4, 42, 0.02, 0, 19), (54.0, 6.0, 2.3, 42, -0.03, 2, 20),
          (-4.2, 52.0, 0.34, 30, -0.10, 1, 22)]


def ground_height(x, y):
    # open pool down the middle, banks climbing at the sides and along the far shore
    px = np.abs(x - 1.0) / (16.0 + 3.0 * np.sin(y * 0.11) + 2.0 * np.sin(y * 0.31 + 1))
    s = np.clip((px - 0.80) * 2.4, 0, 1)
    far = np.clip((y - 44 - 5 * np.sin(x * 0.13)) / 9.0, 0, 1)
    s = np.maximum(s, far * 0.8)
    s = s * s * (3 - 2 * s)
    n = fbm3(np.stack([x * 0.19, y * 0.19, np.zeros_like(x)], -1), 4, 12)
    side = np.clip((px - 1.15) * 0.9, 0, 1) * 3.4
    return -4.7 + s * (1.9 + (n - 0.5) * 2.6) + side


S3_EYE = np.array([-1.5, -21.0, -1.9])


def blocks_moon(P, cone=8.5):
    md = np.array([np.sin(np.radians(23)) * np.cos(np.radians(26)), np.cos(np.radians(23)) * np.cos(np.radians(26)),
                   np.sin(np.radians(26))])
    v = np.atleast_2d(P) - S3_EYE
    c = (v @ md) / np.maximum(np.linalg.norm(v, axis=1), 1e-6)
    return float(np.mean(c > np.cos(np.radians(cone))))


def build(coll=None):
    coll = coll or L.collection("forest")
    rng = np.random.default_rng(2)
    trunk_mats = [L.paint_material(f"trunk{i}", albedo_tex=L.image(f"trunk{i}.png"),
                                   nrm_tex=L.image(f"trunk{i}_n.png", True), nrm_strength=1.0, obj_id=L.ID_BG,
                                   rim=0.85, rim_break=0.55, **BARK) for i in range(3)]
    root_mats = [L.paint_material(f"root{i}", albedo_tex=L.image(f"trunk{i}.png"), obj_id=L.ID_BG, rim=0.9,
                                  rim_break=0.2, **BARK) for i in range(3)]
    ground_mat = L.paint_material("ground", albedo_tex=L.image("ground.png"), nrm_tex=L.image("ground_n.png", True),
                                  nrm_strength=1.0, obj_id=L.ID_BG, rim=0.35, rim_break=0.5, **EARTH)
    moss_mat = L.paint_material("fmoss", color_attr="fcol", normal_attr="snorm", obj_id=L.ID_BG, rim=0.8,
                                rim_break=0.1, trans=0.5, **LEAF)
    leaf_mat = L.paint_material("leaf", albedo_tex=L.image("leaves.png"), cutout=True, obj_id=L.ID_BG, rim=0.7,
                                rim_break=0.2, trans=0.9, trans_col=L.hexlin("#a8d8b0"), **LEAF)
    fern_mat = L.paint_material("fern", albedo_tex=L.image("fern.png"), cutout=True, obj_id=L.ID_BG, rim=0.8,
                                rim_break=0.2, trans=0.8, trans_col=L.hexlin("#b8e8b8"), **LEAF)

    # ---------------- ground
    xs = np.linspace(-70, 70, 360)
    ys = np.linspace(-30, 61, 240)
    X, Y = np.meshgrid(xs, ys)
    Z = ground_height(X, Y)
    detail = (fbm3(np.stack([X * 0.9, Y * 0.9, np.zeros_like(X)], -1), 3, 5) - 0.5) * 0.45
    P = np.stack([X, Y, Z + detail], -1)
    uv = np.stack([(X + 40) / 80.0, (Y + 25) / 80.0], -1)
    g = grid_mesh(P, uv)
    ob = L.mesh_obj("ground", g, ground_mat, coll)
    for node in ground_mat.node_tree.nodes:
        if node.bl_idname == 'ShaderNodeTexImage':
            node.extension = 'MIRROR'

    # ---------------- trunks, buttress roots, mossy hummocks
    mound = Mesh()
    tufts_P, tufts_N = [], []
    for i, (x, y, r, h, lean, paint, seed) in enumerate(TRUNKS):
        m = F.trunk_mesh(h, r, r * 0.62, lean, seed * 13, nside=56 if r > 1 else 36, nrows=90, bend=0.35 + r * 0.12)
        base = np.array([x, y, -4.6])
        m.verts = m.verts @ rot_z(seed * 2.1).T if abs(lean) < 0.01 else m.verts
        m.verts += base
        tname = f"moonblock_trunk_{i}" if blocks_moon(m.verts, 7.0) > 0.01 else f"trunk_{i}"
        L.mesh_obj(tname, m, trunk_mats[paint], coll)
        roots = Mesh()
        nr = int(rng.integers(3, 6)) if r > 0.5 else 2
        for k in range(nr):
            a = rng.uniform(0, 6.283)
            d = np.array([np.cos(a), np.sin(a), 0])
            top = base + d * r * 0.55 + (0, 0, 1.4 + rng.uniform(0.2, 1.2 + r * 0.9))
            knee = base + d * (r * 1.5 + rng.uniform(0.3, 1.0)) + (0, 0, 1.65 + rng.uniform(-0.2, 0.35))
            foot = base + d * (r * 2.1 + rng.uniform(0.9, 2.4)) + (0, 0, 0.3)
            lm = F.limb([top, knee, foot], r * 0.27, r * 0.07, seed + k, 12, 26)
            lm.uvs = [u * (0.18, 0.2) + (rng.uniform(0, 0.7), rng.uniform(0, 0.7)) for u in lm.uvs]
            roots.add(lm)
        L.mesh_obj(f"roots_{i}", roots, root_mats[paint], coll)
        if r > 0.5:
            rk = F.rock((r * 2.0, r * 1.7, r * 0.55), seed + 40, 40, 24)
            rk.verts += (x, y, WATER_Z - r * 0.12)
            rk.uvs = [(u * 0.12 + (0.2 + 0.03 * i % 0.5, 0.3)) for u in rk.uvs]
            mound.add(rk)
            P_, N_ = M.surface_samples(rk, 1500, seed)
            sel = (P_[:, 2] > WATER_Z + 0.02) & (N_[:, 2] > 0.35)
            tufts_P.append(P_[sel])
            tufts_N.append(N_[sel])
    # stray boulders and a drowned log
    for k, (x, y, sx, sy, sz) in enumerate(((-9.6, -8.5, 2.6, 2.0, 1.05), (10.8, -7.0, 2.3, 1.9, 0.9),
                                            (-4.6, 17.0, 1.3, 1.1, 0.55), (7.8, 3.5, 0.9, 0.8, 0.45),
                                            (13.6, 38.0, 2.4, 1.8, 0.8), (-14.0, 33.0, 2.0, 1.6, 0.9),
                                            (-6.9, -1.4, 0.75, 0.65, 0.34))):
        rk = F.rock((sx, sy, sz), k + 90, 48, 28)
        rk.verts += (x, y, WATER_Z - 0.05)
        rk.uvs = [(u * 0.14 + (0.1 + 0.09 * k, 0.55)) for u in rk.uvs]
        mound.add(rk)
        P_, N_ = M.surface_samples(rk, 2600, k + 7)
        sel = (P_[:, 2] > WATER_Z + 0.03) & (N_[:, 2] > 0.25)
        tufts_P.append(P_[sel])
        tufts_N.append(N_[sel])
    L.mesh_obj("hummocks", mound, ground_mat, coll)
    P_ = np.concatenate(tufts_P)
    N_ = np.concatenate(tufts_N)
    L.mesh_obj("hummock_moss", F.moss_blades(P_, N_, 16000, 3, 0.19, 0.028, (0.09, 0.22, 0.22), (0.46, 0.62, 0.40)),
               moss_mat, coll, smooth=False)
    # bank grass
    bx = rng.uniform(-45, 45, 26000)
    by = rng.uniform(-18, 58, 26000)
    bz = ground_height(bx, by)
    sel = (bz > WATER_Z - 0.05) & (bz < WATER_Z + 1.6) & ((np.abs(bx) > 9) | (by > 30))
    pts = np.stack([bx, by, bz], 1)[sel]
    L.mesh_obj("bank_grass", F.moss_blades(pts, np.tile((0, 0, 1.0), (len(pts), 1)), 15000, 17, 0.55, 0.05,
                                          (0.08, 0.20, 0.22), (0.38, 0.55, 0.40)), moss_mat, coll, smooth=False)
    log = F.limb([(-30, 36, -3.6), (-20, 33.5, -2.7), (-11, 32, -3.5)], 1.15, 0.8, 3, 24, 60)
    log.uvs = [u * (1.0, 0.5) for u in log.uvs]
    L.mesh_obj("drowned_log", log, root_mats[1], coll)

    # ---------------- limbs reaching over the pool, hung with leaves
    limbs = Mesh()
    blockers = Mesh()
    block_leaves = Mesh()
    leaf_spots = []

    def branch(ctrl, r0, r1, seed, leaves, spread=1.6):
        lm = F.limb(ctrl, r0, r1, seed, 12, 40)
        lm.uvs = [u * (0.25, 0.5) + (0.3, 0.2) for u in lm.uvs]
        (blockers if blocks_moon(lm.verts) > 0.01 else limbs).add(lm)
        p = catmull(np.array(ctrl, float), 40)
        for k in range(leaves):
            i = int(rng.integers(18, 40))
            leaf_spots.append((p[i] + rng.normal(0, spread * 0.35, 3), spread))
            tw = F.twigs(p[i], rng.normal(0, 1, 3) + (0, 0, -0.5), spread * 0.9, seed * 50 + k, 1, r1 * 0.5)
            (blockers if blocks_moon(tw.verts) > 0.01 else limbs).add(tw)

    branch([(-15.0, -5.0, 9.6), (-12.0, -5.6, 11.4), (-8.6, -6.0, 11.0), (-5.4, -5.4, 9.6)], 0.55, 0.07, 1, 9, 1.5)
    branch([(16.8, -1.5, 12.0), (13.0, -3.5, 12.8), (9.8, -4.0, 11.3), (7.8, -3.6, 9.4)], 0.50, 0.06, 2, 8, 1.4)
    branch([(-15.6, -5.0, 3.4), (-18.5, -7.0, 5.6), (-17.0, -9.0, 8.0)], 0.35, 0.06, 3, 5, 1.5)
    branch([(-12.9, 9.0, 13.0), (-9.0, 8.0, 16.5), (-4.5, 9.0, 17.8)], 0.34, 0.04, 4, 6, 1.7)
    branch([(18.6, 13.5, 16.0), (14.0, 12.0, 19.5), (8.5, 13.0, 21.0)], 0.38, 0.05, 5, 6, 2.0)
    branch([(-21.5, 19.0, 15.0), (-16.0, 17.0, 20.0), (-9.0, 18.0, 23.0)], 0.55, 0.06, 6, 7, 2.4)
    branch([(20.0, 28.0, 20.0), (15.0, 26.0, 26.0), (8.0, 27.0, 29.0)], 0.5, 0.06, 7, 7, 2.8)
    branch([(31.0, 17.0, 10.0), (25.0, 14.0, 13.0), (21.0, 13.0, 11.5)], 0.45, 0.05, 8, 6, 2.0)
    branch([(-35.0, 27.0, 11.0), (-29.0, 24.0, 15.0), (-24.0, 24.0, 14.0)], 0.45, 0.05, 9, 6, 2.2)
    branch([(-25.0, -15.0, 10.0), (-18.0, -17.0, 12.5), (-12.5, -17.0, 10.6)], 0.4, 0.05, 10, 7, 1.7)
    branch([(26.5, -17.0, 11.0), (19.5, -18.0, 13.0), (13.5, -17.5, 10.8)], 0.4, 0.05, 11, 7, 1.7)
    L.mesh_obj("limbs", limbs, root_mats[0], coll)
    leaves = Mesh()
    for k, (p, s) in enumerate(leaf_spots):
        c = F.leaf_cluster(int(30 + s * 8), s * 0.95, 1000 + k, (0.42, 0.85), 0.65)
        c.verts += p
        (block_leaves if blocks_moon(c.verts) > 0.01 else leaves).add(c)
    # high canopy: darker clumps that roof the frame
    for k in range(150):
        x = rng.uniform(-48, 48)
        y = rng.uniform(-6, 52)
        z = 25 + abs(rng.normal(0, 8)) + max(0, 14 - abs(x)) * 0.35
        # keep a window open to the moon and to the eyes
        md = np.array([np.sin(np.radians(23)) * np.cos(np.radians(26)), np.cos(np.radians(23)) * np.cos(np.radians(26)),
                       np.sin(np.radians(26))])
        v = np.array([x, y, z]) - (0, -28, 0)
        if np.dot(v, md) / np.linalg.norm(v) > np.cos(np.radians(13)):
            continue
        c = F.leaf_cluster(38, rng.uniform(2.0, 3.6), 3000 + k, (0.9, 1.7), 0.5)
        c.verts += (x, y, z)
        (block_leaves if blocks_moon(c.verts) > 0.01 else leaves).add(c)
    L.mesh_obj("leaves", leaves, leaf_mat, coll, smooth=False)
    if len(blockers.verts):
        L.mesh_obj("moonblock_limbs", blockers, root_mats[0], coll)
    if len(block_leaves.verts):
        L.mesh_obj("moonblock_leaves", block_leaves, leaf_mat, coll, smooth=False)

    # ---------------- ferns
    ferns = Mesh()

    def fern_plant(c, size, n, seed):
        r = np.random.default_rng(seed)
        for k in range(n):
            a = k / n * 6.283 + r.uniform(-0.4, 0.4)
            f = F.fern_frond(size * r.uniform(0.7, 1.15), seed * 31 + k, r.uniform(0.55, 0.95), 17)
            f.verts = f.verts @ rot_z(a).T + c
            ferns.add(f)

    for k, (x, y, z, s) in enumerate(((-10.6, -8.8, -2.45, 3.6), (-8.3, -9.4, -2.85, 2.3), (11.6, -7.4, -2.65, 3.1),
                                      (9.6, -6.6, -2.95, 1.9), (-14.8, -2.0, -2.6, 3.4), (14.9, -3.8, -2.7, 2.8),
                                      (-12.9, 7.4, -2.9, 1.8), (19.4, 11.9, -2.9, 2.0), (-21.0, 15.5, -2.4, 3.2),
                                      (22.0, 22.0, -2.3, 3.0), (-4.6, 17.0, -2.85, 1.2), (13.6, 38.0, -2.6, 2.2),
                                      (-6.9, -1.4, -3.0, 0.85))):
        fern_plant(np.array((x, y, z)), s, 9, 400 + k)
    for k in range(70):
        x = rng.uniform(14, 46) * (1 if k % 2 else -1)
        y = rng.uniform(-16, 56)
        z = float(ground_height(np.array(x), np.array(y)))
        if z < WATER_Z - 0.2:
            continue
        fern_plant(np.array((x, y, z - 0.1)), rng.uniform(1.6, 3.4), 7, 700 + k)
    L.mesh_obj("ferns", ferns, fern_mat, coll, smooth=False)
    return coll
