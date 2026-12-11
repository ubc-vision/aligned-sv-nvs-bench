"""Bake the teaser images from the scan110 renders: the ground truth, plus the raw render and an error map per alignment.

Ground truth and renders are saved as JPEG as is; the page lays each render over the ground truth with an opacity slider.
Error overlay (the paper's Fig. 1 style): per-pixel L1 error (mean over RGB) through the jet colormap, blended half and
half with the ground truth in grayscale, so the error sits on the scene it belongs to. One shared scale for both.

Run from the repo root:  python3 images/dtu-scan110-flash3d/make_teaser.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

FRAME = 32
ERROR_SCALE = 0.5  # L1 error (RGB in [0, 1]) that maps to the top of the colormap
SRC = Path(__file__).resolve().parent
OUT = SRC.parent


def load(name):
    return np.asarray(Image.open(SRC / name / f"frame_{FRAME}.png").convert("RGB"), dtype=np.float32) / 255.0


def jet(x):
    x = np.clip(x, 0.0, 1.0)[..., None]
    r, g, b = (np.clip(1.5 - np.abs(4 * x - c), 0.0, 1.0) for c in (3, 2, 1))
    return np.concatenate([r, g, b], -1)


def overlay(err, base):
    gray = (base @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    return 0.5 * gray + 0.5 * jet(err / ERROR_SCALE)


def save(img, name):
    Image.fromarray((np.clip(img, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)).save(OUT / name, quality=90)


gt = load("gt")
save(gt, "dtu-scan110-gt.jpg")
for tag, folder in [("tto", "tto-only"), ("ours", "ours-protocol")]:
    render = load(folder)
    save(render, f"dtu-scan110-flash3d-{tag}.jpg")
    save(overlay(np.abs(render - gt).mean(-1), gt), f"teaser-scan110-{tag}-error.jpg")
