"""The whole stage: builds every asset once and applies a per-instant state from the timeline."""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix

from . import lib as L
from . import perch, moth_asm, forest_asm
from geo import world as W


class Stage:
    def __init__(self, res=W.RES, samples=48, with_bat=True):
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        sc = bpy.context.scene
        self.sc = sc
        sc.render.engine = 'BLENDER_EEVEE'
        sc.eevee.taa_render_samples = samples
        sc.eevee.light_threshold = 0.0005
        sc.eevee.shadow_resolution_scale = 0.6
        sc.view_settings.view_transform = 'Standard'
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.film_transparent = True
        sc.render.fps = W.FPS
        sc.render.filter_size = 1.35
        w = bpy.data.worlds.new("w")
        sc.world = w
        w.use_nodes = True
        w.node_tree.nodes['Background'].inputs[0].default_value = (0, 0, 0, 1)
        vl = sc.view_layers[0]
        vl.use_pass_z = True
        for n, t in (("id", 'COLOR'), ("glow", 'COLOR')):
            a = vl.aovs.add()
            a.name = n
            a.type = t
        im = sc.render.image_settings
        im.media_type = 'MULTI_LAYER_IMAGE'
        im.file_format = 'OPEN_EXR_MULTILAYER'
        im.color_depth = '16'
        im.exr_codec = 'ZIP'
        self.bvh, _ = perch.build()
        self.moth = moth_asm.Moth(self.bvh)
        forest_asm.build()
        self.bat = None
        if with_bat:
            try:
                from . import bat_asm
                self.bat = bat_asm.Bat()
            except ImportError:
                pass
        self._lights()
        cam = bpy.data.cameras.new("cam")
        self.cam = cam
        self.co = bpy.data.objects.new("cam", cam)
        L.link(self.co)
        sc.camera = self.co
        cam.sensor_width = 36
        cam.clip_start = 0.05
        cam.clip_end = 1000

    def _sun(self, name, color, direction):
        l = bpy.data.lights.new(name, 'SUN')
        l.energy = 3.2
        l.color = color
        l.angle = math.radians(3.0)
        l.shadow_maximum_resolution = 0.004
        o = bpy.data.objects.new(name, l)
        L.link(o)
        o.rotation_euler = Vector(direction).normalized().to_track_quat('Z', 'Y').to_euler()
        return o

    def _point(self, name, color, loc, size, shadow=True):
        l = bpy.data.lights.new(name, 'POINT')
        l.energy = 0
        l.color = color
        l.shadow_soft_size = size
        l.use_shadow = shadow
        o = bpy.data.objects.new(name, l)
        L.link(o)
        o.location = loc
        return o

    def _lights(self):
        self.moon = self._sun("moon", (1, 0, 0), (0.55, -0.40, 0.74))
        # only the moon casts shadows: point-light shadow maps cost seconds a frame and showed nothing
        self.eyeL = self._point("eyeL", (0, 1, 0), (-W.EYE_X, 47, W.EYE_Z), 5.0, False)
        self.eyeR = self._point("eyeR", (0, 0, 1), (W.EYE_X, 47, W.EYE_Z), 5.0, False)
        self.fillL = self._point("fillL", (0, 1, 0), (-8, -9, 6), 1.5, False)
        self.fillR = self._point("fillR", (0, 0, 1), (9, -6, 7), 1.5, False)
        self.glow = self._point("mothglow", (0, 1, 0), (0, -0.8, 0.5), 0.25)
        self.glow2 = self._point("mothglow2", (0, 0, 1), (0.6, -0.9, -0.2), 0.25, False)

    # ------------------------------------------------------------
    def set_camera(self, c, mirror=False):
        pos = Vector(c["pos"])
        tgt = Vector(c["target"])
        q = (tgt - pos).to_track_quat('-Z', 'Y')
        M = Matrix.LocRotScale(pos, q, None) @ Matrix.Rotation(c.get("roll", 0.0), 4, 'Z')
        sy = c.get("shift_y", 0.0)
        if mirror:
            F = Matrix.Identity(4)
            F[2][2] = -1
            F[2][3] = 2 * W.WATER_Z
            Y = Matrix.Identity(4)
            Y[1][1] = -1
            M = F @ M @ Y
            sy = -sy
        self.co.location = M.to_translation()
        self.co.rotation_mode = 'QUATERNION'
        self.co.rotation_quaternion = M.to_quaternion()
        self.cam.lens = c["lens"]
        self.cam.shift_x = c.get("shift_x", 0.0)
        self.cam.shift_y = sy
        fs = c.get("fstop")
        self.cam.dof.use_dof = fs is not None
        if fs is not None:
            self.cam.dof.aperture_fstop = fs
            self.cam.dof.focus_distance = c["focus"]

    def apply(self, s, mirror=False, structural=True):
        """structural=False inside motion-blur sub-frames: nothing may appear or vanish mid-render"""
        if getattr(self, "_blockers", None) is None:
            self._blockers = [o for o in bpy.data.objects if o.name.startswith("moonblock_")]
        if structural:
            clear = s.get("clear_moon", False)
            for o in self._blockers:
                L.show(o, not clear)
        self.set_camera(s["cam"], mirror)
        self.moth.apply(s["moth"])
        if self.bat:
            self.bat.apply(s.get("bat"), structural)
        lt = s["lights"]
        self.moon.data.energy = 3.2
        L.gset("moon_amt", lt.get("moon", 1.0))
        L.gset("moon_rim_dir", lt.get("rim_dir", (0.55, 0.65, 0.5)))
        e = lt.get("eyes", 0.0)
        L.gset("eye_amt", lt.get("eye_amt", 1.0) if (e > 0 or lt.get("glow", 0) > 0) else 0.0)
        L.gset("eye_rim", lt.get("eye_rim", min(e * 1.35, 1.0)))
        L.gset("moth_cold", lt.get("moth_cold", 0.0))
        L.gset("flash", lt.get("flash", 0.0))
        epos = lt.get("eye_pos", ((-W.EYE_X, 47, W.EYE_Z), (W.EYE_X, 47, W.EYE_Z)))
        self.eyeL.location, self.eyeR.location = epos
        L.gset("eyeL_pos", epos[0])
        L.gset("eyeR_pos", epos[1])
        self.eyeL.data.energy = 42000 * e
        self.eyeR.data.energy = 42000 * e
        f = lt.get("fill", e)
        self.fillL.data.energy = 1500 * f
        self.fillR.data.energy = 1350 * f
        g = lt.get("glow", 0.0)
        gp = self.moth.world((0, -0.18, 0.1))
        n = (self.moth.matrix.to_3x3() @ Vector((0, 0, 1))).normalized()
        self.glow.location = gp + n * 0.75
        self.glow2.location = gp + n * 0.55 + Vector((0.8, -0.1, -0.5))
        self.glow.data.energy = 11 * g
        self.glow2.data.energy = 6 * g
        L.gset("moth_self", lt.get("moth_self", 0.0))
        fp = lt.get("fill_pos", ((-8, -9, 6), (9, -6, 7)))
        self.fillL.location, self.fillR.location = fp
        if "fill_pos" in lt:
            self.fillL.data.energy = 3300 * f
            self.fillR.data.energy = 2100 * f
        if structural:
            for ob in (self.eyeL, self.eyeR, self.fillL, self.fillR, self.glow, self.glow2):
                L.show(ob, ob.data.energy > 0.0)
