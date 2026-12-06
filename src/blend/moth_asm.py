"""Builds the moth in Blender and poses it from a state dictionary."""
import bpy
import numpy as np
from mathutils import Vector, Matrix
from . import lib as L
from geo import moth as M
from geo.common import Mesh, tube, norm, rot_x, rot_y, rot_z, catmull

D = np.pi / 180


def eye_material():
    mat = bpy.data.materials.new("moth_eye")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    nt = L.NT(t)
    G = nt.n('ShaderNodeGroup', node_tree=L.globals_group()).outputs
    geo = nt.n('ShaderNodeNewGeometry')
    N, V = geo.outputs['Normal'], geo.outputs['Incoming']
    tc = nt.n('ShaderNodeTexCoord')
    vor = nt.n('ShaderNodeTexVoronoi')
    vor.inputs['Scale'].default_value = 150.0
    nt.L(tc.outputs['Object'], vor.inputs['Vector'])
    fac = nt.sstep(0.15, 0.75, vor.outputs['Distance'])
    base = nt.mix(fac, L.hexlin("#150b14"), L.hexlin("#05030a"))
    ndv = nt.vm('DOT_PRODUCT', N, V)
    refl = nt.vm('SUBTRACT', nt.cscale(N, nt.mul(ndv, 2.0)), V)

    def spot(d, e0, e1, col, k):
        dd = nt.vm('DOT_PRODUCT', refl, nt.vm('NORMALIZE', d))
        return nt.cscale(col, nt.mul(nt.sstep(e0, e1, dd), k))

    c = nt.cadd(base, spot((0.35, -0.55, 0.78), 0.955, 0.972, L.hexlin("#dff0ff"), 1.5))
    c = nt.cadd(c, spot((-0.55, -0.75, 0.25), 0.985, 0.992, L.hexlin("#bcd9ff"), 0.9))
    c = nt.cadd(c, spot((0.6, -0.2, -0.75), 0.55, 0.98, L.hexlin("#31486e"), 0.35))
    rim = nt.sstep(0.55, 0.9, nt.sub(1.0, nt.math('ABSOLUTE', ndv)))
    c = nt.cadd(c, nt.cscale(L.hexlin("#385a86"), nt.mul(rim, 0.45)))
    amt = nt.mul(G["eye_amt"], G["eye_rim"])
    warm = nt.cadd(spot((0.1, -0.9, -0.4), 0.9, 0.985, L.hexlin("#ffb347"), 1.6),
                   nt.cscale(L.hexlin("#ff5a2a"), nt.mul(rim, 0.40)))
    warm = nt.cscale(warm, amt)
    c = nt.cadd(c, warm)
    c = nt.cadd(c, nt.cscale((1, 0.9, 0.75, 1), G["flash"]))
    em = nt.n('ShaderNodeEmission')
    nt.L(c, em.inputs[0])
    out = nt.n('ShaderNodeOutputMaterial')
    nt.L(em.outputs[0], out.inputs[0])
    L.aov_nodes(nt, L.ID_MOTH, warm)
    return mat


class Moth:
    def __init__(self, bvh, origin_hint=(0.0, 0.0, 0.0), head_dir=(0.05, 0.0, -1.0), coll=None):
        self.coll = coll or L.collection("moth")
        hit, nrm, _, _ = bvh.ray_cast(Vector((origin_hint[0], -6.0, origin_hint[2])), Vector((0, 1, 0)))
        n = Vector(nrm).normalized().lerp(Vector((0, -1, 0.12)).normalized(), 0.65).normalized()
        y = Vector(head_dir).normalized()
        y = (y - n * y.dot(n)).normalized()
        x = y.cross(n).normalized()
        self.matrix = Matrix(((x.x, y.x, n.x, hit.x), (x.y, y.y, n.y, hit.y), (x.z, y.z, n.z, hit.z), (0, 0, 0, 1)))
        self.bvh = bvh
        self.root = bpy.data.objects.new("moth_root", None)
        L.link(self.root, self.coll)
        self.root.matrix_world = self.matrix
        self.body = bpy.data.objects.new("moth_body", None)
        L.link(self.body, self.coll)
        self.body.parent = self.root
        self._materials()
        self._build()
        self.state = None

    # ------------------------------------------------------------
    def _materials(self):
        wing_tints = dict(shadow=L.hexlin("#1d2752"), body=L.hexlin("#4a689e"), lit=L.hexlin("#aed4ff"), self_light=True)
        self.mat_fore = L.paint_material("w_fore", albedo_tex=L.image("fore_top.png"), under_tex=L.image("fore_under.png"),
                                         nrm_tex=L.image("fore_nrm.png", True), nrm_strength=0.8, cutout=True,
                                         obj_id=L.ID_MOTH, rim=0.85, rim_break=0.65, trans=0.55,
                                         trans_col=L.hexlin("#c9b0a0"), **wing_tints)
        # three samplers max here (Metal limit with two Shader-to-RGB passes): underside is a flat tone
        self.mat_hind = L.paint_material("w_hind", albedo_tex=L.image("hind_top.png"), under_color=L.hexlin("#5d4a45"),
                                         nrm_tex=L.image("hind_nrm.png", True), nrm_strength=0.6, cutout=True,
                                         emit_tex=L.image("hind_emit.png", True), emit_value=0.0,
                                         obj_id=L.ID_MOTH, rim=0.8, rim_break=0.65, trans=0.55,
                                         trans_col=L.hexlin("#ffb08a"), **wing_tints)
        self.mat_fur = L.paint_material("m_fur", color_attr="fcol", normal_attr="snorm", obj_id=L.ID_MOTH, rim=1.0,
                                        rim_break=0.2, trans=0.35, shadow=L.hexlin("#212c58"),
                                        body=L.hexlin("#5474ae"), lit=L.hexlin("#bcdcff"), eye_gain=0.85, self_light=True)
        self.mat_skin = L.paint_material("m_skin", albedo=L.hexlin("#3a2c2e"), obj_id=L.ID_MOTH, rim=0.8,
                                         shadow=L.hexlin("#1c2650"), body=L.hexlin("#4a6aa2"), lit=L.hexlin("#b0d6ff"), self_light=True)
        self.mat_leg = L.paint_material("m_leg", albedo=L.hexlin("#5c4a44"), obj_id=L.ID_MOTH, rim=0.9,
                                        shadow=L.hexlin("#202a54"), body=L.hexlin("#5070aa"), lit=L.hexlin("#b6daff"), self_light=True)
        self.mat_ant = L.paint_material("m_ant", albedo=L.hexlin("#b49c82"), obj_id=L.ID_MOTH, rim=0.9, trans=0.9,
                                        shadow=L.hexlin("#303e70"), body=L.hexlin("#6286be"), lit=L.hexlin("#c8e4ff"), self_light=True,
                                        emit=(0.004, 0.007, 0.012, 1))
        self.mat_eye = eye_material()

    def _child(self, ob, parent=None):
        ob.parent = parent or self.body
        return ob

    def _build(self):
        c = self.coll
        th = M.thorax_mesh()
        th.add(M.head_mesh())
        self._child(L.mesh_obj("moth_thorax", th, self.mat_skin, c))
        self.eyes = [self._child(L.mesh_obj(f"moth_eye{s}", M.eye_mesh(s), self.mat_eye, c)) for s in (-1, 1)]
        self._child(L.mesh_obj("moth_fur", M.body_fur(), self.mat_fur, c))
        # abdomen is its own little hierarchy so it can curl and breathe
        self.abd = bpy.data.objects.new("moth_abd", None)
        L.link(self.abd, c)
        self.abd.parent = self.body
        self.abd.location = (0, -0.02, 0.08)
        am = M.abdomen_mesh()
        am.verts -= (0, -0.02, 0.08)
        self._child(L.mesh_obj("moth_abdomen", am, self.mat_skin, c), self.abd)
        af = M.abdomen_fur()
        af.verts -= (0, -0.02, 0.08)
        self._child(L.mesh_obj("moth_abfur", af, self.mat_fur, c), self.abd)
        # wings
        self.wings = {}
        self.wing_local = {}
        for kind, outline, box, root, mat, seed in (
                ("fore", M.FORE_OUTLINE, M.FORE_UVBOX, M.FORE_ROOT, self.mat_fore, 3),
                ("hind", M.HIND_OUTLINE, M.HIND_UVBOX, M.HIND_ROOT, self.mat_hind, 4)):
            wm = M.wing_mesh(outline, box)
            fr = M.wing_fringe(outline, box, seed)
            self.wing_local[kind] = (wm.verts.copy(), fr.verts.copy(), root)
            for side in (-1, 1):
                o = self._child(L.mesh_obj(f"moth_{kind}{side}", wm, mat, c, flip=side < 0))
                f = self._child(L.mesh_obj(f"moth_{kind}fr{side}", fr, mat, c, flip=side < 0))
                self.wings[(kind, side)] = (o, f)
        self.ants = {}
        for side in (-1, 1):
            m = M.antenna_mesh(side)
            m.attrs.pop("kind", None)
            self.ants[side] = self._child(L.mesh_obj(f"moth_ant{side}", m, self.mat_ant, c, smooth=False))
        # legs: find the bark under each foot so contact is exact
        self.inv = self.matrix.inverted()
        self.feet = {}
        for side in (-1, 1):
            for i in range(3):
                f = np.array(M.LEG_FOOT[i], float) * (side, 1, 1)
                start = self.matrix @ Vector((f[0], f[1], 0.8))
                direc = (self.matrix.to_3x3() @ Vector((0, 0, -1))).normalized()
                hit = self.bvh.ray_cast(start, direc)
                if hit[0] is not None:
                    f[2] = (self.inv @ hit[0]).z + 0.004
                self.feet[(side, i)] = f
        zs = [v[2] for v in self.feet.values()]
        self.surface_lift = max(0.0, max(zs) - 0.015)
        self.legs = {}
        for key, f in self.feet.items():
            side, i = key
            m = M.leg_mesh(side, i, foot=f)
            ob = L.mesh_obj(f"moth_leg{side}_{i}", m, self.mat_leg, c)
            ob.parent = self.root
            fm = M.leg_fur(m, 50 + i * 2 + (side > 0))
            fo = L.mesh_obj(f"moth_legfur{side}_{i}", fm, self.mat_fur, c)
            fo.parent = self.root
            # fur follows its leg point-for-point: remember nearest leg vertex per blade
            P = m.verts
            base = fm.verts.reshape(-1, 5, 3)
            d = ((base[:, 0][:, None, :] - P[None]) ** 2).sum(-1)
            near = d.argmin(1)
            off = base - P[near][:, None, :]
            self.legs[key] = (ob, fo, near, off)

    # ------------------------------------------------------------
    def apply(self, s):
        """s: fore, hind (pose dicts; optional *_L override), ant=(az,el,curl,spread,wave) per side,
        body_dz, body_pitch, body_roll, body_dy, abd_curl, abd_breathe, emit, leg_shift"""
        lift = self.surface_lift
        bz = s.get("body_dz", 0.0) + lift
        self.body.location = (s.get("body_dx", 0.0), s.get("body_dy", 0.0), bz)
        self.body.rotation_euler = (s.get("body_pitch", 0.0), s.get("body_roll", 0.0), s.get("body_yaw", 0.0))
        br = s.get("abd_breathe", 0.0)
        self.abd.scale = (1 + br, 1.0, 1 + br * 1.3)
        self.abd.rotation_euler = (s.get("abd_curl", 0.0), 0, s.get("abd_yaw", 0.0))
        for kind in ("fore", "hind"):
            wv, fv, root = self.wing_local[kind]
            for side in (-1, 1):
                pose = s.get(f"{kind}_{side}", s[kind])
                o, f = self.wings[(kind, side)]
                L.set_verts(o, M.wing_deform(wv, pose, side, root))
                L.set_verts(f, M.wing_deform(fv, pose, side, root))
        for side in (-1, 1):
            az, el, curl, spread, wave = s.get(f"ant_{side}", s.get("ant", (0, 0, 0, 0, 0)))
            m = M.antenna_mesh(side, az, el, curl, spread, wave)
            L.set_verts(self.ants[side], m.verts)
        # legs: feet planted, hips ride with the body
        from mathutils import Euler
        R = np.array(Euler(self.body.rotation_euler).to_matrix())
        off = np.array(self.body.location)
        for key, (ob, fo, near, foff) in self.legs.items():
            side, i = key
            a0 = np.array(M.LEG_ATTACH[i], float) * (side, 1, 1)
            a = R @ a0 + off
            foot = self.feet[key] + np.array(s.get(f"foot_{side}_{i}", (0, 0, 0)))
            old = M.LEG_ATTACH[i]
            M.LEG_ATTACH[i] = tuple(a * (side, 1, 1))
            m = M.leg_mesh(side, i, foot=foot)
            M.LEG_ATTACH[i] = old
            L.set_verts(ob, m.verts)
            L.set_verts(fo, (m.verts[near][:, None, :] + foff).reshape(-1, 3))
        self.mat_hind.node_tree.nodes["emit_value"].outputs[0].default_value = s.get("emit", 0.0)

    def world(self, p):
        """moth-body local point -> world (computed directly so it is safe inside render handlers)"""
        B = Matrix.LocRotScale(self.body.location, self.body.rotation_euler, None)
        return self.matrix @ (B @ Vector(p))
