"""Frame-sequence quality checks.
    python qc.py FRAMEDIR OUTDIR
Writes a temporal-change report (popping / flicker outside cuts), a clipped-pixel report and sheets of every frame.
"""
import os, sys, json
import numpy as np
import cv2
from multiprocessing import Pool

CUTS = {97, 157, 205, 257, 289, 291, 292, 293, 294, 295, 391, 433, 469}   # shot changes and the graphic snap frames


def load(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:
        im = im.astype(np.float32) / 65535
    else:
        im = im.astype(np.float32) / 255
    return im


def stats(path):
    im = load(path)
    lum = im @ np.array([0.11, 0.59, 0.30], np.float32)
    small = cv2.resize(lum, (256, 108), interpolation=cv2.INTER_AREA)
    return dict(mean=float(lum.mean()), white=float((lum > 0.985).mean()), black=float((lum < 0.004).mean()),
                bad=int((~np.isfinite(im)).sum())), small


def tile(args):
    path, w = args
    im = load(path)
    h = int(round(w * im.shape[0] / im.shape[1]))
    t = (cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) * 255 + 0.5).astype(np.uint8)
    cv2.putText(t, os.path.basename(path)[:-4], (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return t


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(".png"))
    nums = [int(os.path.basename(f)[:-4]) for f in files]
    with Pool(6) as p:
        res = p.map(stats, files)
        tiles = p.map(tile, [(f, 512) for f in files])
    st = [r[0] for r in res]
    sm = [r[1] for r in res]
    diff = [0.0] + [float(np.abs(sm[i] - sm[i - 1]).mean()) for i in range(1, len(sm))]
    lines = [f"{len(files)} frames, missing: {sorted(set(range(1, 529)) - set(nums))[:20]}",
             f"non-finite values: {sum(s['bad'] for s in st)}"]
    pops = []
    for i in range(2, len(files) - 1):
        f = nums[i]
        if f in CUTS or f + 1 in CUTS:
            continue
        local = np.median(diff[max(i - 4, 1):i + 5])
        if diff[i] > max(2.2 * local, local + 0.012):
            pops.append((f, round(diff[i], 4), round(float(local), 4)))
    lines.append(f"temporal spikes (frame, change, neighbourhood): {pops}")
    # flicker: brightness that goes one way and straight back
    fl = []
    for i in range(1, len(files) - 1):
        a, b, c = st[i - 1]["mean"], st[i]["mean"], st[i + 1]["mean"]
        if nums[i] in CUTS or nums[i] + 1 in CUTS or nums[i] - 1 in CUTS:
            continue
        if (b - a) * (b - c) > 0 and min(abs(b - a), abs(b - c)) > 0.008:
            fl.append((nums[i], round(b - (a + c) / 2, 4)))
    lines.append(f"brightness flicker candidates: {fl}")
    lines.append("frames with >4% near-white: " + str([(nums[i], round(s['white'], 3)) for i, s in enumerate(st) if s['white'] > 0.04]))
    rep = "\n".join(lines)
    open(os.path.join(out, "qc.txt"), "w").write(rep + "\n")
    json.dump(dict(frames=nums, diff=diff, mean=[s["mean"] for s in st]), open(os.path.join(out, "qc.json"), "w"))
    h, w = tiles[0].shape[:2]
    per, cols = 24, 4
    for s in range(0, len(tiles), per):
        grp = tiles[s:s + per]
        rows = (len(grp) + cols - 1) // cols
        S = np.full((rows * (h + 3), cols * (w + 3), 3), 70, np.uint8)
        for i, t in enumerate(grp):
            y, x = (i // cols) * (h + 3), (i % cols) * (w + 3)
            S[y:y + h, x:x + w] = t
        cv2.imwrite(os.path.join(out, f"all_{s // per + 1:02d}.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(rep)


if __name__ == "__main__":
    main()
