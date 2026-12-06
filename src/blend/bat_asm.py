"""Builds the bat and poses it. Wings are rebuilt from the joint solve at every (sub)frame, so
motion blur sees the true membrane motion."""
import numpy as np
import bpy
from mathutils import Vector, Matrix, Euler
from . import lib as L
from geo import bat as BT
from geo import rig
from geo.common import Mesh, grid_mesh, norm

TONE = dict(shadow=L.hexlin("#10142e"), body=L.hexlin("#33486e"), lit=L.hexlin("#a4c8ee"))


def eye_material():
    mat = bpy.data.materials.new("bat_eye")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    nt = L.NT(t)
    G = nt.n('ShaderNodeGroup', node_tree=L.globals_group()).outputs
    geo = nt.n('ShaderNodeNewGeometry')
    N, V = geo.outputs['Normal'], geo.outputs['Incoming']
    ndv = nt.vm('DOT_PRODUCT', N, V)
    refl = nt.vm('SUBTRACT', nt.cscale(N, nt.mul(ndv, 2.0)), V)

    def spot(d, e0, e1, col, k):
        dd = nt.vm('DOT_PRODUCT', refl, nt.vm('NORMALIZE', d))
        return nt.cscale(col, nt.mul(nt.sstep(e0, e1, dd), k))

    c = nt.cadd(L.hexlin("#07050c"), spot((0.2, -0.6, 0.75), 0.90, 0.95, L.hexlin("#cfe9ff"), 2.6))
    c = nt.cadd(c, spot((-0.3, -0.9, -0.15), 0.80, 0.99, L.hexlin("#27486e"), 0.5))
    rim = nt.sstep(0.45, 0.85, nt.sub(1.0, nt.math('ABSOLUTE', ndv)))
    c = nt.cadd(c, nt.cscale(L.hexlin("#46709c"), nt.mul(rim, 0.5)))
    # the two giant eyes mirrored, tiny, in the hunter's own
    amt = G["eye_amt"]
    w = L.hexlin("#000000")
    for key in ("eyeL_pos", "eyeR_pos"):
        ld = nt.vm('NORMALIZE', nt.vm('SUBTRACT', G[key], geo.outputs['Position']))
        dd = nt.vm('DOT_PRODUCT', refl, ld)
        w = nt.cadd(w, nt.cscale(L.hexlin("#ffad2e"), nt.mul(nt.sstep(0.88, 0.93, dd), 2.2)))
        w = nt.cadd(w, nt.cscale(L.hexlin("#ff3a5e"), nt.mul(nt.sstep(0.6, 0.93, dd), 0.7)))
    w = nt.cscale(w, amt)
    c = nt.cadd(c, w)
    em = nt.n('ShaderNodeEmission')
    nt.L(c, em.inputs[0])
    out = nt.n('ShaderNodeOutputMaterial')
    nt.L(em.outputs[0], out.inputs[0])
    L.aov_nodes(nt, L.ID_BAT, w)
    return mat


class Bat:
    def __init__(self):
        self.coll = L.collection("bat")
        c = self.coll
        mk = lambda name, **kw: L.paint_material(name, obj_id=L.ID_BAT, **{**TONE, **kw})
        self.mat_mem = mk("b_mem", albedo_tex=L.image("membrane.png"), rim=0.55, rim_break=0.0, trans=1.0,
                          eye_gain=1.15, albedo_mul=(0.56, 0.80, 1.22, 1), trans_warm=1.05)
        self.mat_bone = mk("b_bone", albedo=L.hexlin("#4a2e36"), rim=1.0, rim_break=0.0)
        self.mat_fur = mk("b_fur", color_attr="fcol", normal_attr="snorm", rim=0.9, rim_break=0.15, trans=0.35,
                          trans_col=L.hexlin("#ff9a70"))
        self.mat_skin = mk("b_skin", albedo_tex=L.image("batskin.png"), rim=0.9, rim_break=0.0)
        self.mat_ear = mk("b_ear", albedo_tex=L.image("ear.png"), rim=1.0, rim_break=0.0, trans=1.2,
                          trans_col=L.hexlin("#ff7a62"))
        self.mat_mouth = mk("b_mouth", albedo=L.hexlin("#6a1830"), rim=0.2, emit=(0.006, 0.0006, 0.002, 1))
        self.mat_tongue = mk("b_tongue", albedo=L.hexlin("#b5465c"), rim=0.5, emit=(0.008, 0.001, 0.004, 1))
        self.mat_tooth = mk("b_tooth", albedo=L.hexlin("#e9e0d2"), rim=0.8, emit=(0.025, 0.035, 0.05, 1))
        self.mat_nose = mk("b_nose", albedo=L.hexlin("#0f0812"), rim=0.8)
        self.mat_whisk = mk("b_whisk", albedo=L.hexlin("#b9a8a8"), rim=0.6, trans=0.8)
        self.mat_eye = eye_material()
        # how strongly the giant eyes light the hunter: turned down when it should cut out as a silhouette
        self.eye_gains = []
        for m in (self.mat_mem, self.mat_bone, self.mat_fur, self.mat_skin, self.mat_ear, self.mat_mouth, self.mat_tongue,
                  self.mat_tooth, self.mat_nose, self.mat_whisk):
            for n in m.node_tree.nodes:
                if n.type == 'GROUP' and "eye_gain" in n.inputs:
                    self.eye_gains.append((n.inputs["eye_gain"], n.inputs["eye_gain"].default_value))

        def empty(name, parent=None, loc=(0, 0, 0)):
            o = bpy.data.objects.new(name, None)
            L.link(o, c)
            o.parent = parent
            o.location = loc
            return o

        self.root = empty("bat_root")
        self.head = empty("bat_head", self.root, (0.30, 0, 0.09))
        hp = np.array([0.30, 0, 0.09])
        self.jaw = empty("bat_jaw", self.head, tuple(BT.JAW_PIVOT - hp))

        def part(name, m, mat, parent, origin, smooth=True):
            m = m.copy()
            m.verts = m.verts - origin
            o = L.mesh_obj(name, m, mat, c, smooth=smooth)
            o.parent = parent
            return o

        part("b_torso", BT.torso_mesh(), self.mat_skin, self.root, 0)
        fur = BT.body_fur()
        # torso fur is rigid to the body, head fur rides the head
        nt_fur = 6500
        tf = Mesh(fur.verts[:nt_fur * 5], fur.faces[:nt_fur * 2], fur.uvs[:nt_fur * 2],
                  {k: v[:nt_fur * 5] for k, v in fur.attrs.items()})
        hf = Mesh(fur.verts[nt_fur * 5:], [tuple(i - nt_fur * 5 for i in f) for f in fur.faces[nt_fur * 2:]],
                  fur.uvs[nt_fur * 2:], {k: v[nt_fur * 5:] for k, v in fur.attrs.items()})
        part("b_fur_t", tf, self.mat_fur, self.root, 0, False)
        part("b_fur_h", hf, self.mat_fur, self.head, hp, False)
        part("b_skull", BT.skull_mesh(), self.mat_skin, self.head, hp)
        part("b_muzzle", BT.muzzle_mesh(), self.mat_skin, self.head, hp)
        part("b_leaf", BT.noseleaf_mesh(), self.mat_ear, self.head, hp)
        part("b_whisk", BT.whiskers(), self.mat_whisk, self.head, hp)
        part("b_teeth_u", BT.upper_teeth(), self.mat_tooth, self.head, hp)
        self.brows = {}
        for s in (-1, 1):
            self.brows[s] = part(f"b_brow{s}", BT.brow_mesh(s), self.mat_skin, self.head, hp)
            part(f"b_eye{s}", BT.eye_mesh(s), self.mat_eye, self.head, hp)
            part(f"b_nostril{s}", BT.nostril_mesh(s), self.mat_nose, self.head, hp)
        jm, path, wid = BT.jaw_mesh()
        jp = BT.JAW_PIVOT
        part("b_jaw", jm, self.mat_skin, self.jaw, jp)
        part("b_jawin", BT.mouth_inside(path, wid), self.mat_mouth, self.jaw, jp)
        part("b_tongue", BT.tongue_mesh(path), self.mat_tongue, self.jaw, jp)
        part("b_teeth_l", BT.lower_teeth(path, wid), self.mat_tooth, self.jaw, jp)
        up = path + (0, 0, 0.022)
        part("b_palate", BT.mouth_inside(up, wid * 0.96, True), self.mat_mouth, self.head, hp)
        self.ears = {}
        for s in (-1, 1):
            e = part(f"b_ear{s}", BT.ear_mesh(s), self.mat_ear, self.head, hp)
            t = part(f"b_tragus{s}", BT.ear_mesh(s, tragus=True), self.mat_ear, self.head, hp)
            self.ears[s] = (e, t)
        # dynamic parts
        pose = self._default()
        geo = self._dynamic(pose)
        self.dyn = {}
        for name, (m, mat) in geo.items():
            o = L.mesh_obj(name, m, mat, c)
            o.parent = self.root
            self.dyn[name] = o
        self.objects = [o for o in c.objects if o.type == 'MESH']
        self.mouth_world = Vector((0, 0, 0))
        self.matrix = Matrix.Identity(4)

    def _default(self):
        return dict(visible=True, pos=(0, 0, 0), fwd=(1, 0, 0), wing=BT.flap(0.25))

    def _dynamic(self, p):
        out = {}
        tuck = p.get("tuck", 0.0)
        legs = {s: BT.leg_joints(s, p.get("leg_spread", 0.0), tuck) for s in (1, -1)}
        for s in (1, -1):
            wp = p.get("wing_L" if s > 0 else "wing_R", p.get("wing"))
            J, pp = BT.wing_joints(s, wp)
            mem = Mesh()
            for name, P, uv in BT.membrane(s, J, pp, legs[s], p.get("phase", 0.0)):
                g = grid_mesh(P, uv)
                if s < 0:
                    g.faces = [tuple(reversed(f)) for f in g.faces]
                    g.uvs = [u[::-1] for u in g.uvs]
                mem.add(g)
            out[f"b_mem{s}"] = (mem, self.mat_mem)
            out[f"b_bones{s}"] = (BT.wing_bones(s, J), self.mat_bone)
            out[f"b_leg{s}"] = (BT.leg_mesh(s, legs[s], tuck), self.mat_bone)
        name, P, uv = BT.uro_membrane(legs[1], legs[-1], tuck, p.get("wing", {}).get("billow", 0.05))
        out["b_uro"] = (grid_mesh(P, uv), self.mat_mem)
        out["b_tail"] = (BT.tail_mesh(tuck), self.mat_bone)
        return out

    def apply(self, p, structural=True):
        vis = bool(p) and p.get("visible", True)
        if structural:
            for o in self.objects:
                L.show(o, vis)
        if not vis:
            return
        for sock, base in self.eye_gains:
            sock.default_value = base * p.get("eye_dim", 1.0)
        R_, pos_, s = rig.bat_basis(p)
        R = Matrix(R_.tolist())
        M = Matrix.LocRotScale(Vector(pos_.tolist()), R.to_quaternion(), Vector((s, s, s)))
        self.root.matrix_world = M
        self.matrix = M
        hy, hp_, hr = p.get("head", (0.0, 0.0, 0.0))
        he = Euler((hr, -hp_, hy), 'XYZ')
        self.head.rotation_euler = he
        jaw = p.get("jaw", 0.1)
        self.jaw.rotation_euler = (0, jaw, 0)
        ears = p.get("ears", (0.0, 0.0))
        hpiv = np.array([0.30, 0, 0.09])
        for side in (-1, 1):
            e, t = self.ears[side]
            L.set_verts(e, BT.ear_mesh(side, ears[0], ears[1]).verts - hpiv)
            L.set_verts(t, BT.ear_mesh(side, ears[0], ears[1], True).verts - hpiv)
            L.set_verts(self.brows[side], BT.brow_mesh(side, p.get("angry", 1.0)).verts - hpiv)
        for name, (m, mat) in self._dynamic(p).items():
            L.set_verts(self.dyn[name], m.verts)
        H = Matrix.LocRotScale(Vector((0.30, 0, 0.09)), he, None)
        self.mouth_world = M @ (H @ Vector((0.50, 0, -0.065)))

    def head_world(self, p=(0.55, 0.0, 0.14)):
        H = Matrix.LocRotScale(Vector((0.30, 0, 0.09)), self.head.rotation_euler, None)
        return self.matrix @ (H @ (Vector(p) - Vector((0.30, 0, 0.09))))
