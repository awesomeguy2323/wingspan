"""Blender-side helpers: meshes from geo.Mesh, images, and the 'painted light' shader."""
import bpy
import numpy as np
import os
import math
from mathutils import Vector, Matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEX = os.path.join(ROOT, "assets", "tex")

# AOV object ids
ID_BG, ID_MOTH, ID_BAT, ID_WATER, ID_EYES, ID_SKY, ID_PERCH, ID_MOON = 0, 1, 2, 3, 4, 5, 6, 7


def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def mesh_obj(name, m, mat=None, coll=None, smooth=True, flip=False):
    me = bpy.data.meshes.new(name)
    faces = [tuple(reversed(f)) if flip else tuple(f) for f in m.faces]
    me.from_pydata(m.verts.tolist(), [], faces)
    if m.uvs:
        uvl = me.uv_layers.new(name="UVMap")
        flat = []
        for uv in m.uvs:
            u = uv[::-1] if flip else uv
            flat.append(np.asarray(u, np.float32))
        flat = np.concatenate(flat).astype(np.float32).ravel()
        uvl.data.foreach_set("uv", flat)
    for k, v in m.attrs.items():
        v = np.asarray(v, np.float32)
        if v.ndim == 2 and v.shape[1] == 3:
            a = me.attributes.new(k, 'FLOAT_VECTOR', 'POINT')
            a.data.foreach_set("vector", v.ravel())
        else:
            a = me.attributes.new(k, 'FLOAT', 'POINT')
            a.data.foreach_set("value", v.reshape(len(v), -1)[:, 0])
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    ob = bpy.data.objects.new(name, me)
    if mat:
        me.materials.append(mat)
    link(ob, coll)
    return ob


def show(ob, visible):
    """touch render visibility only when it really changes: every write rebuilds dependency relations"""
    if ob.hide_render == visible:
        ob.hide_render = not visible


def set_verts(ob, verts):
    ob.data.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    ob.data.update()


def set_attr_vec(ob, name, v):
    ob.data.attributes[name].data.foreach_set("vector", np.asarray(v, np.float32).ravel())


_imgs = {}


def image(name, noncolor=False):
    key = (name, noncolor)
    if key not in _imgs:
        im = bpy.data.images.load(os.path.join(TEX, name), check_existing=False)
        im.colorspace_settings.name = 'Non-Color' if noncolor else 'sRGB'
        _imgs[key] = im
    return _imgs[key]


def srgb2lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hexlin(h, a=1.0):
    h = h.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    l = srgb2lin(c)
    return (float(l[0]), float(l[1]), float(l[2]), a)


# ------------------------------------------------------------------ node DSL
class NT:
    def __init__(self, tree):
        self.t = tree

    def n(self, typ, **kw):
        node = self.t.nodes.new(typ)
        for k, v in kw.items():
            setattr(node, k, v)
        return node

    def L(self, a, b):
        self.t.links.new(a, b)

    def _in(self, sock, v):
        if isinstance(v, (int, float)):
            sock.default_value = v
        elif isinstance(v, (tuple, list)):
            dv = sock.default_value
            sock.default_value = tuple(v)[:len(dv)]
        else:
            self.L(v, sock)

    def math(self, op, a, b=None, c=None, clamp=False):
        m = self.n('ShaderNodeMath', operation=op, use_clamp=clamp)
        self._in(m.inputs[0], a)
        if b is not None:
            self._in(m.inputs[1], b)
        if c is not None:
            self._in(m.inputs[2], c)
        return m.outputs[0]

    def add(self, a, b):
        return self.math('ADD', a, b)

    def mul(self, a, b):
        return self.math('MULTIPLY', a, b)

    def sub(self, a, b):
        return self.math('SUBTRACT', a, b)

    def sstep(self, e0, e1, x):
        m = self.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', clamp=True)
        self._in(m.inputs[0], x)
        self._in(m.inputs[1], e0)
        self._in(m.inputs[2], e1)
        return m.outputs[0]

    def vm(self, op, a, b=None, scale=None):
        m = self.n('ShaderNodeVectorMath', operation=op)
        self._in(m.inputs[0], a)
        if b is not None:
            self._in(m.inputs[1], b)
        if scale is not None:
            self._in(m.inputs[3], scale)
        if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE'):
            return m.outputs[1]
        return m.outputs[0]

    def mix(self, fac, a, b, mode='MIX'):
        m = self.n('ShaderNodeMix', data_type='RGBA', blend_type=mode)
        m.clamp_factor = True
        self._in(m.inputs[0], fac)
        self._in(m.inputs[6], a)
        self._in(m.inputs[7], b)
        return m.outputs[2]

    def cmul(self, a, b):
        return self.mix(1.0, a, b, 'MULTIPLY')

    def cadd(self, a, b, fac=1.0):
        return self.mix(fac, a, b, 'ADD')

    def cscale(self, c, s):
        return self.vm('SCALE', c, scale=s)

    def ramp(self, x, stops, interp='LINEAR'):
        r = self.n('ShaderNodeValToRGB')
        cr = r.color_ramp
        cr.interpolation = interp
        while len(cr.elements) > 1:
            cr.elements.remove(cr.elements[-1])
        cr.elements[0].position = stops[0][0]
        cr.elements[0].color = stops[0][1]
        for p, c in stops[1:]:
            e = cr.elements.new(p)
            e.color = c
        self._in(r.inputs[0], x)
        return r.outputs[0]

    def sep(self, c):
        s = self.n('ShaderNodeSeparateColor')
        self._in(s.inputs[0], c)
        return s.outputs[0], s.outputs[1], s.outputs[2]

    def tex(self, img, vec=None, interp='Cubic', ext='EXTEND'):
        t = self.n('ShaderNodeTexImage', image=img, interpolation=interp, extension=ext)
        if vec is not None:
            self.L(vec, t.inputs[0])
        return t

    def value(self, name, v):
        n = self.n('ShaderNodeValue')
        n.name = name
        n.label = name
        n.outputs[0].default_value = v
        return n.outputs[0]

    def rgb(self, name, c):
        n = self.n('ShaderNodeRGB')
        n.name = name
        n.label = name
        n.outputs[0].default_value = c
        return n.outputs[0]

    def vec(self, name, v):
        n = self.n('ShaderNodeCombineXYZ')
        n.name = name
        n.label = name
        for i in range(3):
            n.inputs[i].default_value = v[i]
        return n.outputs[0]


# ------------------------------------------------------------------ globals
GLOBALS = {
    "moon_rim_dir": (0.55, 0.65, 0.52),
    "eyeL_pos": (-16.0, 40.0, 12.0),
    "eyeR_pos": (16.0, 40.0, 12.0),
}
_group = None


def globals_group():
    global _group
    if _group:
        return _group
    g = bpy.data.node_groups.new("WS_Globals", 'ShaderNodeTree')
    nt = NT(g)
    out = nt.n('NodeGroupOutput')
    items = []

    def sock(name, kind, node_out):
        g.interface.new_socket(name=name, in_out='OUTPUT', socket_type=kind)
        items.append((name, node_out))

    sock("moon_rim_dir", 'NodeSocketVector', nt.vec("moon_rim_dir", GLOBALS["moon_rim_dir"]))
    sock("moon_rim_col", 'NodeSocketColor', nt.rgb("moon_rim_col", hexlin("#9fd2ff")))
    sock("moon_amt", 'NodeSocketFloat', nt.value("moon_amt", 1.0))
    sock("eyeL_pos", 'NodeSocketVector', nt.vec("eyeL_pos", GLOBALS["eyeL_pos"]))
    sock("eyeR_pos", 'NodeSocketVector', nt.vec("eyeR_pos", GLOBALS["eyeR_pos"]))
    sock("eye_amt", 'NodeSocketFloat', nt.value("eye_amt", 0.0))
    sock("flash", 'NodeSocketFloat', nt.value("flash", 0.0))
    sock("sonar", 'NodeSocketFloat', nt.value("sonar", 0.0))
    sock("clip_z", 'NodeSocketFloat', nt.value("clip_z", -3.25))
    sock("moth_self", 'NodeSocketFloat', nt.value("moth_self", 0.0))
    sock("eye_rim", 'NodeSocketFloat', nt.value("eye_rim", 0.0))
    sock("moth_cold", 'NodeSocketFloat', nt.value("moth_cold", 0.0))
    for name, o in items:
        nt.L(o, out.inputs[name])
    _group = g
    return g


def gset(name, v):
    g = globals_group()
    n = g.nodes[name]
    if n.bl_idname == 'ShaderNodeValue':
        n.outputs[0].default_value = float(v)
    elif n.bl_idname == 'ShaderNodeRGB':
        n.outputs[0].default_value = tuple(v)
    else:
        for i in range(3):
            n.inputs[i].default_value = float(v[i])


# ------------------------------------------------------------------ painted-light shader
_paint = None
PAINT_IN = [
    ("albedo", 'NodeSocketColor', (0.5, 0.5, 0.5, 1)),
    ("normal", 'NodeSocketVector', None),
    ("smooth_n", 'NodeSocketVector', None),
    ("shadow", 'NodeSocketColor', hexlin("#26325e")),
    ("body", 'NodeSocketColor', hexlin("#53709c")),
    ("lit", 'NodeSocketColor', hexlin("#c4e2ff")),
    ("rim", 'NodeSocketFloat', 1.0),
    ("rim_break", 'NodeSocketFloat', 0.5),
    ("trans", 'NodeSocketFloat', 0.0),
    ("trans_col", 'NodeSocketColor', (1, 1, 1, 1)),
    ("emit", 'NodeSocketColor', (0, 0, 0, 1)),
    ("eye_gain", 'NodeSocketFloat', 1.0),
    ("trans_warm", 'NodeSocketFloat', 0.85),
]


def paint_group():
    global _paint
    if _paint:
        return _paint
    g = bpy.data.node_groups.new("WS_Paint", 'ShaderNodeTree')
    for name, kind, dv in PAINT_IN:
        s = g.interface.new_socket(name=name, in_out='INPUT', socket_type=kind)
        if dv is not None:
            s.default_value = dv
    g.interface.new_socket(name="color", in_out='OUTPUT', socket_type='NodeSocketColor')
    g.interface.new_socket(name="warm", in_out='OUTPUT', socket_type='NodeSocketColor')
    nt = NT(g)
    I = nt.n('NodeGroupInput').outputs
    out = nt.n('NodeGroupOutput')
    G = nt.n('ShaderNodeGroup', node_tree=globals_group()).outputs
    N = I["normal"]
    SN = I["smooth_n"]
    # light gathering: sun=R, eye lights=G,B
    dif = nt.n('ShaderNodeBsdfDiffuse')
    dif.inputs[0].default_value = (1, 1, 1, 1)
    nt.L(N, dif.inputs['Normal'])
    s2r = nt.n('ShaderNodeShaderToRGB')
    nt.L(dif.outputs[0], s2r.inputs[0])
    m, el, er = nt.sep(s2r.outputs[0])
    trn = nt.n('ShaderNodeBsdfTranslucent')
    trn.inputs[0].default_value = (1, 1, 1, 1)
    nt.L(N, trn.inputs['Normal'])
    s2t = nt.n('ShaderNodeShaderToRGB')
    nt.L(trn.outputs[0], s2t.inputs[0])
    tm, tel, ter = nt.sep(s2t.outputs[0])
    tm = nt.mul(tm, I["trans"])
    tel = nt.mul(tel, I["trans"])
    ter = nt.mul(ter, I["trans"])

    m = nt.mul(m, G["moon_amt"])
    band1 = nt.sstep(0.012, 0.085, m)
    band2 = nt.sstep(0.30, 0.47, m)
    tint = nt.mix(band1, I["shadow"], I["body"])
    tint = nt.mix(band2, tint, I["lit"])
    # sky fill from above, ground darkness below
    nz = nt.sep(SN)[2]
    amb = nt.n('ShaderNodeMapRange', clamp=True)
    nt._in(amb.inputs[0], nz)
    nt._in(amb.inputs[1], -1.0)
    nt._in(amb.inputs[2], 1.0)
    nt._in(amb.inputs[3], 0.55)
    nt._in(amb.inputs[4], 1.25)
    ambv = nt.mix(band1, nt.cscale(tint, amb.outputs[0]), tint)
    col = nt.cmul(I["albedo"], ambv)
    col = nt.cscale(col, nt.add(0.25, nt.mul(G["moon_amt"], 0.75)))
    # translucent moonlight
    col = nt.cadd(col, nt.cscale(nt.cmul(nt.cmul(I["albedo"], (0.34, 0.50, 0.85, 1)), I["lit"]), nt.mul(tm, 0.9)))
    # rim from the moon
    geo = nt.n('ShaderNodeNewGeometry')
    V = geo.outputs['Incoming']
    facing = nt.math('ABSOLUTE', nt.vm('DOT_PRODUCT', N, V))
    facing_s = nt.math('ABSOLUTE', nt.vm('DOT_PRODUCT', SN, V))
    f = nt.add(nt.mul(facing, I["rim_break"]), nt.mul(facing_s, nt.sub(1.0, I["rim_break"])))
    edge = nt.sstep(0.60, 0.74, nt.sub(1.0, f))
    mdir = nt.vm('NORMALIZE', G["moon_rim_dir"])
    side = nt.sstep(-0.05, 0.45, nt.vm('DOT_PRODUCT', SN, mdir))
    rim = nt.mul(nt.mul(edge, side), nt.mul(I["rim"], G["moon_amt"]))
    rimc = nt.cmul(G["moon_rim_col"], nt.cadd(I["albedo"], (0.22, 0.22, 0.22, 1)))
    col = nt.cadd(col, nt.cscale(rimc, nt.mul(rim, 1.35)))

    # ---- the eyes: warm painted light with banded falloff
    amt = nt.mul(G["eye_amt"], I["eye_gain"])
    warm = (0.0, 0.0, 0.0, 1.0)
    for chan, tch, pos, ramp in (
            (el, tel, G["eyeL_pos"], [(0.0, (0, 0, 0, 1)), (0.04, hexlin("#3a0a35")), (0.16, hexlin("#a5164a")),
                                     (0.36, hexlin("#ff4b1c")), (0.62, hexlin("#ff9d24")), (1.0, hexlin("#fff0b8"))]),
            (er, ter, G["eyeR_pos"], [(0.0, (0, 0, 0, 1)), (0.04, hexlin("#2c0b45")), (0.16, hexlin("#8c1660")),
                                     (0.36, hexlin("#f5306a")), (0.62, hexlin("#ff8a2c")), (1.0, hexlin("#ffe9b0"))])):
        v = nt.mul(chan, amt)
        v = nt.add(v, nt.mul(nt.mul(tch, amt), I["trans_warm"]))
        rc = nt.ramp(nt.math('MINIMUM', nt.mul(v, 0.5), 1.0), ramp)
        boost = nt.add(1.0, nt.mul(nt.math('MAXIMUM', nt.sub(v, 1.4), 0.0), 0.35))
        rc = nt.cscale(rc, boost)
        # warm rim toward this eye
        ldir = nt.vm('NORMALIZE', nt.vm('SUBTRACT', pos, geo.outputs['Position']))
        eside = nt.sstep(0.0, 0.6, nt.vm('DOT_PRODUCT', SN, ldir))
        back = nt.sstep(0.1, -0.75, nt.vm('DOT_PRODUCT', V, ldir))
        er_ = nt.mul(nt.mul(nt.sstep(0.55, 0.78, nt.sub(1.0, f)), nt.math('MAXIMUM', eside, nt.mul(back, 0.6))),
                     nt.mul(nt.mul(amt, I["rim"]), G["eye_rim"]))
        lift = nt.cadd(nt.cscale(I["albedo"], 2.1), (0.045, 0.035, 0.03, 1))
        warm = nt.cadd(warm, nt.cmul(lift, rc))
        warm = nt.cadd(warm, nt.cscale(nt.ramp(0.55, ramp), nt.mul(er_, 1.25)))
    col = nt.cadd(col, warm)
    # a white flash washes everything at the instant of the snap
    col = nt.cadd(col, nt.cscale(nt.cadd(I["albedo"], (0.35, 0.28, 0.2, 1)), nt.mul(G["flash"], 2.2)))
    col = nt.cadd(col, I["emit"])
    nt.L(col, out.inputs["color"])
    nt.L(warm, out.inputs["warm"])
    _paint = g
    return g


def paint_material(name, albedo=None, albedo_tex=None, nrm_tex=None, nrm_strength=1.0, normal_attr=None,
                   obj_id=ID_BG, alpha_tex=None, color_attr=None, emit=None, emit_tex=None, emit_value=None,
                   under_tex=None, uv_name="UVMap", albedo_mul=None, cutout=False, under_color=None, self_light=False, **params):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    nt = NT(t)
    pg = nt.n('ShaderNodeGroup', node_tree=paint_group())
    geo = nt.n('ShaderNodeNewGeometry')
    alpha = None
    # albedo
    if albedo_tex is not None:
        tx = nt.tex(albedo_tex)
        alb = tx.outputs[0]
        alpha = tx.outputs[1]
        if under_color is not None:
            alb = nt.mix(geo.outputs['Backfacing'], alb, under_color)
        if under_tex is not None:
            tu = nt.tex(under_tex)
            bf = geo.outputs['Backfacing']
            alb = nt.mix(bf, alb, tu.outputs[0])
            alpha = tx.outputs[1]
    elif color_attr is not None:
        a = nt.n('ShaderNodeAttribute', attribute_name=color_attr)
        g = nt.n('ShaderNodeGamma')
        nt.L(a.outputs['Color'], g.inputs[0])
        g.inputs[1].default_value = 2.2
        alb = g.outputs[0]
    else:
        alb = nt.rgb("base", albedo)
    if albedo_mul is not None:
        alb = nt.cmul(alb, albedo_mul)
    nt.L(alb, pg.inputs["albedo"])
    # normals
    if normal_attr is not None:
        a = nt.n('ShaderNodeAttribute', attribute_name=normal_attr)
        vt = nt.n('ShaderNodeVectorTransform', vector_type='NORMAL', convert_from='OBJECT', convert_to='WORLD')
        nt.L(a.outputs['Vector'], vt.inputs[0])
        base_n = nt.vm('NORMALIZE', vt.outputs[0])
    else:
        base_n = geo.outputs['Normal']
    if nrm_tex is not None:
        tx = nt.tex(nrm_tex)
        nm = nt.n('ShaderNodeNormalMap', uv_map=uv_name)
        nm.inputs['Strength'].default_value = nrm_strength
        nt.L(tx.outputs[0], nm.inputs['Color'])
        nt.L(nm.outputs[0], pg.inputs["normal"])
    else:
        nt.L(base_n, pg.inputs["normal"])
    nt.L(base_n, pg.inputs["smooth_n"])
    # emission
    if emit_tex is not None:
        te = nt.tex(emit_tex)
        ev = nt.value("emit_value", 0.0 if emit_value is None else emit_value)
        strength = nt.mul(te.outputs[0], nt.mul(ev, 3.0))
        em = nt.cscale(alb, strength)
        nt.L(em, pg.inputs["emit"])
    elif emit is not None:
        nt._in(pg.inputs["emit"], emit)
    for k, v in params.items():
        nt._in(pg.inputs[k], v)
    if self_light:
        # the moth blazes with its own light during the display
        gs = nt.n('ShaderNodeGroup', node_tree=globals_group()).outputs
        add = nt.cscale(nt.cmul(nt.cadd(alb, (0.03, 0.02, 0.015, 1)), (1.0, 0.62, 0.40, 1)), gs["moth_self"])
        add = nt.cadd(add, nt.cscale(nt.cmul(nt.cadd(alb, (0.015, 0.015, 0.015, 1)), (0.22, 0.38, 0.66, 1)), gs["moth_cold"]))
        base_em = pg.inputs["emit"]
        if base_em.is_linked:
            src = base_em.links[0].from_socket
            add = nt.cadd(add, src)
        else:
            add = nt.cadd(add, tuple(base_em.default_value))
        nt.L(add, base_em)
    emis = nt.n('ShaderNodeEmission')
    nt.L(pg.outputs["color"], emis.inputs[0])
    shader = emis.outputs[0]
    # everything under the pool is cut away; the water itself is painted in the composite
    gg = nt.n('ShaderNodeGroup', node_tree=globals_group()).outputs
    keep = nt.math('GREATER_THAN', nt.sep(geo.outputs['Position'])[2], gg["clip_z"])
    if alpha_tex is not None or cutout:
        al = alpha if alpha_tex is None else nt.tex(alpha_tex).outputs[0]
        keep = nt.mul(keep, nt.math('GREATER_THAN', al, 0.5))
    tr = nt.n('ShaderNodeBsdfTransparent')
    mix = nt.n('ShaderNodeMixShader')
    nt.L(keep, mix.inputs[0])
    nt.L(tr.outputs[0], mix.inputs[1])
    nt.L(shader, mix.inputs[2])
    shader = mix.outputs[0]
    out = nt.n('ShaderNodeOutputMaterial')
    nt.L(shader, out.inputs[0])
    aov_nodes(nt, obj_id, pg.outputs["warm"])
    mat.surface_render_method = 'DITHERED'
    return mat


def aov_nodes(nt, obj_id, glow=None):
    # object id travels in the red channel (EEVEE leaves scalar AOVs empty in multilayer files)
    a = nt.n('ShaderNodeOutputAOV', aov_name="id")
    a.inputs['Color'].default_value = (float(obj_id), 0.0, 0.0, 1.0)
    g = nt.n('ShaderNodeOutputAOV', aov_name="glow")
    if glow is not None:
        nt.L(glow, g.inputs['Color'])
    else:
        g.inputs['Color'].default_value = (0, 0, 0, 1)


def emission_material(name, color=None, tex=None, strength=1.0, obj_id=ID_EYES, additive=False, alpha=False,
                      glow=True):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    nt = NT(t)
    al = None
    if tex is not None:
        tx = nt.tex(tex)
        col = tx.outputs[0]
        al = tx.outputs[1]
    else:
        col = nt.rgb("base", color)
    sv = nt.value("strength", strength)
    colS = nt.cscale(col, sv)
    em = nt.n('ShaderNodeEmission')
    nt.L(colS, em.inputs[0])
    shader = em.outputs[0]
    if additive:
        tr = nt.n('ShaderNodeBsdfTransparent')
        ad = nt.n('ShaderNodeAddShader')
        nt.L(tr.outputs[0], ad.inputs[0])
        nt.L(shader, ad.inputs[1])
        shader = ad.outputs[0]
        mat.surface_render_method = 'BLENDED'
    elif alpha:
        tr = nt.n('ShaderNodeBsdfTransparent')
        mix = nt.n('ShaderNodeMixShader')
        nt.L(al, mix.inputs[0])
        nt.L(tr.outputs[0], mix.inputs[1])
        nt.L(shader, mix.inputs[2])
        shader = mix.outputs[0]
        mat.surface_render_method = 'BLENDED'
    out = nt.n('ShaderNodeOutputMaterial')
    nt.L(shader, out.inputs[0])
    aov_nodes(nt, obj_id, colS if glow else None)
    return mat
