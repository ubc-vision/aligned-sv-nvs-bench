"""Bake the qualitative-viewer JPEGs from the Tanks and Temples (ViewCrafter split) scene Family_4, frame 4 renders.

Writes images/qual/tnt/<method>-tto.jpg (TTO only) and <method>-ours.jpg (our protocol, PnP + TTO) for the native methods,
plus gt.jpg, all at 960x540 (TnT renders are 1024x576, except Ours at 960x540), and checks that the per-image PSNRs in script.js (the "scene:tnt" block) match metrics.csv.

Also writes <method>-{tto,ours}-err.jpg, the error overlays in the teaser's style (make_teaser.py): per-pixel L1 error
(mean over RGB) through the jet colormap, blended half and half with the ground truth in grayscale, on one scale shared
by every method and both alignments. Our protocol scores only co-visible pixels, so on the -ours overlays the pixels
outside the co-visibility mask show the grayscale ground truth with no error colour. TTO-only is scored unmasked, so its
overlay is coloured everywhere. Renders are resized to the viewer size before the error is taken.

Run from the repo root:  python3 images/tnt-Family_4/make_qual.py
"""
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image

FRAME = "frame_4.png"
SIZE = (960, 540)
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent.parent
KEY = "tnt"  # scene key in script.js SCENES
OUT = SRC.parent / "qual" / KEY
METHODS = ["flash3d", "lyra", "sharp", "anysplat", "depthsplat", "ours"]
ERROR_SCALE = 0.5  # L1 error (RGB in [0, 1]) at the top of the colormap; the same as the teaser
# The canonical co-visibility mask (the one Flash3D and DepthSplat are scored with), a plain 0/255 PNG.
MASK = SRC / "flash3d" / "mask" / FRAME


def save(src, name, size=None):
    im = Image.open(src).convert("RGB")
    if size:
        im = im.resize(size, Image.LANCZOS)
    im.save(OUT / name, quality=92)


def load(path):
    im = Image.open(path).convert("RGB")
    if im.size != SIZE:
        im = im.resize(SIZE, Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def jet(x):
    x = np.clip(x, 0.0, 1.0)[..., None]
    r, g, b = (np.clip(1.5 - np.abs(4 * x - c), 0.0, 1.0) for c in (3, 2, 1))
    return np.concatenate([r, g, b], -1)


def error_overlay(render, gt, mask=None):
    gray = (gt @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    out = 0.5 * gray + 0.5 * jet(np.abs(render - gt).mean(-1) / ERROR_SCALE)
    if mask is not None:
        out = np.where(mask[..., None], out, gray)
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255 + 0.5).astype(np.uint8))


OUT.mkdir(parents=True, exist_ok=True)
save(SRC / "gt" / FRAME, "gt.jpg", SIZE)
for m in METHODS:
    save(SRC / m / "tto-only" / FRAME, f"{m}-tto.jpg", SIZE)
    save(SRC / m / "ours-protocol" / FRAME, f"{m}-ours.jpg", SIZE)

gt = load(SRC / "gt" / FRAME)
covis = np.asarray(Image.open(MASK).convert("L").resize(SIZE, Image.NEAREST)) > 127
for m in METHODS:
    error_overlay(load(SRC / m / "tto-only" / FRAME), gt).save(OUT / f"{m}-tto-err.jpg", quality=90)
    error_overlay(load(SRC / m / "ours-protocol" / FRAME), gt, covis).save(OUT / f"{m}-ours-err.jpg", quality=90)

# The page carries the PSNRs inline (no fetch), so check them against metrics.csv.
js = (ROOT / "script.js").read_text()
js = js[js.index(f"// scene:{KEY}"):js.index(f"// end:{KEY}")]
bad = 0
for row in csv.DictReader(open(SRC / "metrics.csv")):
    if row["res"] != "native" or row["alignment"] not in ("tto", "ours"):
        continue
    want = f"{float(row['psnr']):.2f}"
    key = row["alignment"]
    pat = rf'\["{re.escape(row["method"])}",[^\]]*?{key}:{re.escape(want)}[,}}]'
    if not re.search(pat, js):
        print("PSNR mismatch in script.js:", row["method"], row["res"], row["alignment"], want)
        bad += 1
print("wrote", 1 + 4 * len(METHODS), "images;", "PSNRs match metrics.csv" if not bad else f"{bad} mismatches")
