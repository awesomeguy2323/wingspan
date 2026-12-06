"""Quick look-development renders. usage: blender -b --factory-startup -P lookdev.py -- OUTDIR"""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
import numpy as np
from mathutils import Vector
from blend import lib as L
from blend import perch, moth_asm
from geo import moth as M

out = sys.argv[sys.argv.index("--") + 1]
os.makedirs(out, exist_ok=True)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.eevee.taa_render_samples = 48
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x, sc.render.resolution_y = 1536, 644
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = L.hexlin("#070b1c")
bvh, _ = perch.build()
moth = moth_asm.Moth(bvh)


def sun(name, color, energy, direction):
    l = bpy.data.lights.new(name, 'SUN')
    l.energy = energy
    l.color = color
    l.angle = math.radians(2.5)
    o = bpy.data.objects.new(name, l)
    L.link(o)
    o.rotation_euler = Vector(direction).normalized().to_track_quat('Z', 'Y').to_euler()
    return o


def point(name, color, energy, loc, size=1.0):
    l = bpy.data.lights.new(name, 'POINT')
    l.energy = energy
    l.color = color
    l.shadow_soft_size = size
    o = bpy.data.objects.new(name, l)
    L.link(o)
    o.location = loc
    return o


sun("moon", (1, 0, 0), 3.2, (0.50, -0.45, 0.75))
eL = point("eyeL", (0, 1, 0), 0, (-23, 45, 15), 4)
eR = point("eyeR", (0, 0, 1), 0, (23, 45, 15), 4)
mg = point("mothglow", (0, 1, 0), 0, (0, -0.7, 0.5), 0.15)
cam = bpy.data.cameras.new("cam")
co = bpy.data.objects.new("cam", cam)
L.link(co)
sc.camera = co


def look(pos, tgt, lens, fstop=None, fdist=None):
    co.location = pos
    co.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
    cam.lens = lens
    cam.sensor_width = 36
    cam.dof.use_dof = fstop is not None
    if fstop:
        cam.dof.aperture_fstop = fstop
        cam.dof.focus_distance = fdist or (Vector(tgt) - Vector(pos)).length


def render(name):
    t = time.time()
    sc.render.filepath = os.path.join(out, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("TIME", name, round(time.time() - t, 2), flush=True)


rest = dict(fore=M.REST_FORE, hind=M.REST_HIND, ant=(0.0, 0.0, 0.0, 0.0, 0.0))
show = dict(fore=M.SHOW_FORE, hind=M.SHOW_HIND, ant=(0.25, 0.35, 0.1, 0.4, 0.0), emit=1.0)
moth.apply(rest)
bpy.context.view_layer.update()
C = moth.world((0, -0.12, 0.1))
nz = (moth.matrix.to_3x3() @ Vector((0, 0, 1))).normalized()
look(C + nz * 5.2 + Vector((0.2, -0.3, 0.3)), C, 75, 0.35)
render("rest_front")
H = moth.world((0, 0.18, 0.12))
look(H + Vector((1.7, -2.3, -0.55)), H, 85, 0.45)
render("rest_low")
moth.apply(show)
L.gset("eye_amt", 1.0)
eL.data.energy = eR.data.energy = 60000
mg.data.energy = 14
mg.location = C + Vector((0, -0.75, 0.25))
look(C + nz * 5.6 + Vector((0, -0.3, 0.1)), C, 62, 0.6)
render("show_front")
