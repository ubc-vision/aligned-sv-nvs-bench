"""Minimal COLMAP text-model reader (cameras.txt + images.txt).

Poses come from COLMAP sparse/0 only, never transforms.json.
"""
import re
from pathlib import Path

import numpy as np


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def read_cameras_txt(path):
    """Return {camera_id: dict(model, width, height, params)}."""
    cams = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cams[int(parts[0])] = {
            "model": parts[1],
            "width": int(parts[2]),
            "height": int(parts[3]),
            "params": np.array([float(p) for p in parts[4:]]),
        }
    return cams


def read_images_txt(path):
    """Return {image_name: dict(qvec, tvec, camera_id)} (w2c convention)."""
    images = {}
    # Each image has a pose line then a 2D-points line (possibly empty), but do
    # NOT rely on alternation — empty points lines break naive pairing. A pose
    # line is identified by its 10th field being a filename (non-float).
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        try:
            float(parts[9])
            continue  # points line
        except ValueError:
            pass
        images[parts[9]] = {
            "qvec": np.array([float(p) for p in parts[1:5]]),
            "tvec": np.array([float(p) for p in parts[5:8]]),
            "camera_id": int(parts[8]),
        }
    return images


def frame_id_of(name):
    """Trailing integer of the stem — the only cross-dataset-safe id parse
    (4 filename schemes; never assume a fixed pad width)."""
    m = re.search(r"(\d+)$", Path(name).stem)
    return int(m.group(1)) if m else None


def load_scene_poses(sparse_dir):
    """Read sparse/0 text model → (K_px_by_cam, {frame_id: c2w 4x4}, (W, H))."""
    cams = read_cameras_txt(Path(sparse_dir) / "cameras.txt")
    images = read_images_txt(Path(sparse_dir) / "images.txt")
    c2w_by_id = {}
    cam_of_id = {}
    for name, rec in images.items():
        fid = frame_id_of(name)
        R = qvec2rotmat(rec["qvec"])
        t = rec["tvec"]
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w_by_id[fid] = np.linalg.inv(w2c)
        cam_of_id[fid] = rec["camera_id"]
    return cams, c2w_by_id, cam_of_id


def intrinsics_px(cam):
    """PINHOLE / SIMPLE_PINHOLE params → 3x3 pixel K."""
    p = cam["params"]
    if cam["model"] == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:  # PINHOLE
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    K = np.eye(3)
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = fx, fy, cx, cy
    return K
