"""Builds the pictures used by docs/STYLE_GUIDE.md from the film's own frames and paintings.
    python guide_images.py FRAMEDIR
"""
import os, sys
import numpy as np
import cv2

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "images")


def load(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit("missing " + p)
    if im.dtype == np.uint16:
        im = (im / 257.0 + 0.5).astype(np.uint8)
    return im


def label(img, text, h=30):
    bar = np.full((h, img.shape[1], 3), 16, np.uint8)
    cv2.putText(bar, text, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (225, 225, 225), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def grid(tiles, cols, gap=6, bg=16):
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    S = np.full((rows * (h + gap) + gap, cols * (w + gap) + gap, 3), bg, np.uint8)
    for i, t in enumerate(tiles):
        y, x = gap + (i // cols) * (h + gap), gap + (i % cols) * (w + gap)
        S[y:y + h, x:x + w] = t
    return S


def swatches(img, n=7):
    """the frame's own palette, darkest to lightest"""
    px = cv2.resize(img, (128, 54), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(3)
    _, lab, cen = cv2.kmeans(px, n, None, (cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(cen @ np.array([0.11, 0.59, 0.30]))
    w = img.shape[1]
    bar = np.zeros((20, w, 3), np.uint8)
    for i, k in enumerate(order):
        bar[:, i * w // n:(i + 1) * w // n] = cen[k]
    return bar


def main():
    src = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    beats = ((60, "1  alone"), (135, "2  listening"), (172, "2  the hunter"), (232, "2  dive"), (287, "the last instant"),
             (312, "3  the eyes"), (418, "3  flight"), (450, "fold"), (515, "4  small again"))
    tiles = []
    for f, name in beats:
        im = cv2.resize(load(os.path.join(src, f"{f:04d}.png")), (640, 268), interpolation=cv2.INTER_AREA)
        tiles.append(label(np.vstack([im, swatches(im)]), name))
    cv2.imwrite(os.path.join(OUT, "colour_script.jpg"), grid(tiles, 3), [cv2.IMWRITE_JPEG_QUALITY, 91])

    # paint studies: our own textures, as painted
    def on_dark(path, size):
        im = cv2.imread(os.path.join(ROOT, "assets", path), cv2.IMREAD_UNCHANGED)
        if im.dtype == np.uint16:
            im = (im / 257.0 + 0.5).astype(np.uint8)
        if im.shape[2] == 4:
            a = im[..., 3:4].astype(np.float32) / 255
            im = (im[..., :3] * a + np.array([20, 12, 10]) * (1 - a)).astype(np.uint8)
        s = size / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        c = np.full((size, size, 3), (20, 12, 10), np.uint8)
        y, x = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
        c[y:y + im.shape[0], x:x + im.shape[1]] = im
        return c

    studies = (("tex/fore_top.png", "forewing: bark camouflage"), ("tex/hind_top.png", "hindwing: the hidden eye"),
               ("eyes/eye_00.png", "the eye of light, drawing 1 of 24"), ("eyes/wing_00.png", "wing of light, drawing 1 of 24"),
               ("tex/membrane.png", "bat membrane"), ("tex/snag_lo.png", "snag bark"))
    tiles = [label(on_dark(p, 420), n) for p, n in studies if os.path.exists(os.path.join(ROOT, "assets", p))]
    cv2.imwrite(os.path.join(OUT, "paint_studies.jpg"), grid(tiles, 3), [cv2.IMWRITE_JPEG_QUALITY, 91])
    print("wrote", os.listdir(OUT))


if __name__ == "__main__":
    main()
