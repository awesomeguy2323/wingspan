"""Render driver.
blender -b --factory-startup -P render.py -- --out DIR [--frames 1:528 | 1,40,300] [--scale 1.0] [--samples 48] [--nomb]
"""
import sys, os, json, time, argparse, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
import numpy as np

from blend import lib as L
from blend.stage import Stage
from anim import timeline as T
from anim import shutter as SH
from geo import world as W

argv = sys.argv[sys.argv.index("--") + 1:]
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--frames", default=None)
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--nomb", action="store_true")
ap.add_argument("--steps", type=int, default=8, help="motion-blur time steps")
ap.add_argument("--skip-existing", action="store_true")
args = ap.parse_args(argv)

if args.frames is None:
    frames = list(range(1, T.LAST + 1))
else:
    frames = []
    for part in args.frames.split(","):
        if ":" in part:
            a, b, *s = part.split(":")
            frames += list(range(int(a), int(b) + 1, int(s[0]) if s else 1))
        else:
            frames.append(int(part))

res = (int(W.RES[0] * args.scale) // 2 * 2, int(W.RES[1] * args.scale) // 2 * 2)
for d in ("fg", "rf", "meta"):
    os.makedirs(os.path.join(args.out, d), exist_ok=True)

t0 = time.time()
stage = Stage(res, args.samples)
sc = stage.sc
print("stage built", round(time.time() - t0, 1), flush=True)

CUR = {"f": frames[0], "mirror": False}


def handler(scene, depsgraph=None):
    t = scene.frame_current_final
    s = T.evaluate(t, CUR["f"])
    stage.apply(s, CUR["mirror"], structural=False)


bpy.app.handlers.frame_change_pre.append(handler)
sc.render.motion_blur_shutter = 0.5
sc.eevee.motion_blur_steps = args.steps
sc.eevee.motion_blur_max = 64

times = []
for f in frames:
    meta_path = os.path.join(args.out, "meta", f"{f:04d}.json")
    if args.skip_existing and os.path.exists(meta_path) and os.path.exists(os.path.join(args.out, "fg", f"{f:04d}.exr")):
        continue
    t1 = time.time()
    CUR["f"], CUR["mirror"] = f, False
    s = T.evaluate(float(f), f)
    mb = s.get("motion_blur", True) and not args.nomb
    sc.render.use_motion_blur = mb
    shutter, steps = SH.plan(f, s, args.steps)
    sc.render.motion_blur_shutter = shutter
    sc.eevee.motion_blur_steps = steps
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.eevee.taa_render_samples = args.samples
    sc.frame_set(f)
    stage.apply(s)
    sc.render.filepath = os.path.join(args.out, "fg", f"{f:04d}.exr")
    bpy.ops.render.render(write_still=True)
    # mirrored pass for the pool
    rpath = os.path.join(args.out, "rf", f"{f:04d}.exr")
    if s.get("water", True) and s.get("reflect", True):
        CUR["mirror"] = True
        sc.render.use_motion_blur = False
        sc.render.resolution_x, sc.render.resolution_y = res[0] // 2, res[1] // 2
        sc.eevee.taa_render_samples = max(args.samples // 3, 12)
        sc.frame_set(f)
        stage.apply(s, True)
        sc.render.filepath = rpath
        bpy.ops.render.render(write_still=True)
        CUR["mirror"] = False
        stage.apply(s)
    elif os.path.exists(rpath):
        os.remove(rpath)
    meta = T.meta(s, stage)
    c = s["cam"]
    stage.set_camera(c)
    bpy.context.view_layer.update()
    meta["cam"] = {"matrix": [list(r) for r in stage.co.matrix_world.normalized()], "lens": c["lens"], "sensor": 36.0,
                   "shift_x": c.get("shift_x", 0.0), "shift_y": c.get("shift_y", 0.0)}
    with open(meta_path, "w") as fh:
        json.dump(meta, fh)
    dt = time.time() - t1
    times.append(dt)
    print(f"FRAME {f} {dt:.2f}s shutter {shutter:.3f} steps {steps}", flush=True)
if times:
    print(f"RENDERED {len(times)} frames, mean {np.mean(times):.2f}s, total {time.time() - t0:.1f}s")
