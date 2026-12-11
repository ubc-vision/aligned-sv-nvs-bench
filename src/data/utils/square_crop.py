"""Center-square crop helpers shared by the dataset parsers.

When `--square_crop` is set, every parsed image is cropped to the largest
centered square it contains before DUSt3R runs. Intrinsics are
shifted by the crop offsets; focal lengths are unchanged.

When `resize_to` is also supplied, the cropped S×S square is resized to
`resize_to`×`resize_to` (LANCZOS). Callers scale intrinsics by
`resize_to / S` (the returned `S` is always the pre-resize crop size).
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


def square_crop_geometry(h: int, w: int) -> Tuple[int, int, int]:
    """Return (S, off_y, off_x) for centered square crop of an HxW image."""
    s = min(h, w)
    off_y = (h - s) // 2
    off_x = (w - s) // 2
    return s, off_y, off_x


def _resize_square(img: np.ndarray, size: int) -> np.ndarray:
    """Resize a square HxW(xC) uint8 image to size×size with LANCZOS."""
    return np.array(Image.fromarray(img).resize((size, size), Image.LANCZOS))


def center_square_crop_images(
    images: List[np.ndarray],
    resize_to: Optional[int] = None,
) -> Tuple[List[np.ndarray], int, int, int]:
    """Crop a list of equally-sized HxW images to their largest centered square.

    When ``resize_to`` is given, each cropped square is then resized to
    ``resize_to``×``resize_to``. Returns the (cropped, optionally resized)
    images plus (S, off_y, off_x) where S is the pre-resize crop size.
    """
    if not images:
        return images, 0, 0, 0
    h, w = images[0].shape[:2]
    s, off_y, off_x = square_crop_geometry(h, w)
    cropped = [img[off_y:off_y + s, off_x:off_x + s] for img in images]
    if resize_to is not None:
        cropped = [_resize_square(img, resize_to) for img in cropped]
    return cropped, s, off_y, off_x


def center_square_crop_file_inplace(
    path: Path, resize_to: Optional[int] = None
) -> Tuple[int, int, int, int, int]:
    """Crop a single image file in place to its largest centered square.

    When ``resize_to`` is given, the cropped square is resized to
    ``resize_to``×``resize_to`` before saving. Returns
    (orig_h, orig_w, S, off_y, off_x) where S is the pre-resize crop size.
    """
    with Image.open(path) as im:
        im.load()
        w, h = im.size
        s, off_y, off_x = square_crop_geometry(h, w)
        cropped = im.crop((off_x, off_y, off_x + s, off_y + s))
        if resize_to is not None:
            cropped = cropped.resize((resize_to, resize_to), Image.LANCZOS)
        cropped.save(path)
    return h, w, s, off_y, off_x


def center_square_crop_files_inplace(
    paths: List[str], resize_to: Optional[int] = None
) -> Tuple[int, int, int, int, int]:
    """Crop every image file in `paths` in place; assumes equal source size.

    Returns (orig_h, orig_w, S, off_y, off_x) measured from the first file,
    where S is the pre-resize crop size.
    """
    if not paths:
        return 0, 0, 0, 0, 0
    orig_h, orig_w, s, off_y, off_x = center_square_crop_file_inplace(
        Path(paths[0]), resize_to
    )
    for p in paths[1:]:
        center_square_crop_file_inplace(Path(p), resize_to)
    return orig_h, orig_w, s, off_y, off_x


def shift_principal_point(
    fx: float, fy: float, cx: float, cy: float, off_x: int, off_y: int
) -> Tuple[float, float, float, float]:
    """Adjust pixel-space intrinsics for a top-left crop offset."""
    return fx, fy, cx - off_x, cy - off_y
