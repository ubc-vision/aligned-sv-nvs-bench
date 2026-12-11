"""DUSt3R depth estimation utilities shared by dataset parsers.

This module centralizes the small helpers used to prepare inputs,
run DUSt3R inference and global alignment, and save depth caches.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import logging
import cv2
import numpy as np
import torch

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from src.data.utils.dust3r_image import load_images
from src.data.utils.sfm_utils import save_points3D_dust3r


logger = logging.getLogger(__name__)


def _install_sqpnp_fallback() -> None:
    """Work around an OpenCV 4.13 SQPnP regression in DUSt3R's pose init.

    DUSt3R's ``fast_pnp`` (dust3r/cloud_opt/init_im_poses.py) calls
    ``cv2.solvePnPRansac(..., flags=cv2.SOLVEPNP_SQPNP)`` during minimum-spanning-
    tree initialization. On certain degenerate point configurations OpenCV 4.13's
    SQPnP solver raises ``cv2.error: ... sqpnp.cpp:276: (-215:Assertion failed)
    ++num_null_vectors_ <= 6 in function 'computeOmega'``, which aborts global
    alignment for the whole scene. The classic ``SOLVEPNP_ITERATIVE`` solver has no
    such assertion, so we transparently retry with it when SQPnP throws. Applied
    once per process at import time; only the failing SQPnP path is affected.
    """
    if getattr(cv2, "_sqpnp_fallback_installed", False):
        return
    _orig_solve_pnp_ransac = cv2.solvePnPRansac

    def _solve_pnp_ransac(*args, **kwargs):
        try:
            return _orig_solve_pnp_ransac(*args, **kwargs)
        except cv2.error:
            if kwargs.get("flags") == cv2.SOLVEPNP_SQPNP:
                kwargs = dict(kwargs)
                kwargs["flags"] = cv2.SOLVEPNP_ITERATIVE
                return _orig_solve_pnp_ransac(*args, **kwargs)
            raise

    cv2.solvePnPRansac = _solve_pnp_ransac
    cv2._sqpnp_fallback_installed = True


_install_sqpnp_fallback()


@dataclass
class ImageEntry:
    index: int
    relative_image_path: Path
    image_path: Path
    w2c: np.ndarray
    intrinsics: Tuple[float, float, float, float]


@dataclass
class Dust3RDepthResult:
    """Unified DUSt3R output for both preset and blind modes."""
    image_paths: List[Path]
    depthmaps: List[np.ndarray]
    w2c_matrices: List[np.ndarray]
    intrinsics: List[np.ndarray]
    size: Tuple[int, int]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def prepare_dust3r_inputs(image_paths: Sequence[Path], is_mask=False) -> List[Dict]:
    """Load and preprocess images for DUSt3R without padding artifacts."""
    size = None
    str_paths = [str(p) for p in image_paths]
    inputs, _ = load_images(str_paths, size=512, square_ok=False, verbose=False, is_mask=is_mask)
    if len(inputs) > 0:
        size = inputs[0]['true_shape'][0]
    return inputs


def average_focal(fx: float, fy: float) -> float:
    if abs(fx - fy) > 1e-3:
        logger.warning("Anisotropic focal detected (fx=%.6f, fy=%.6f); averaging for DUSt3R.", fx, fy)
    return float(0.5 * (fx + fy))


def estimate_depth_with_dust3r(
    image_entries: Sequence[ImageEntry],
    model: torch.nn.Module,
    device: torch.device,
    args,
    verbose: bool = True,
    save_ply: bool = False,
) -> Dust3RDepthResult:
    """Run DUSt3R with known poses/intrinsics and return unified result."""
    if not image_entries:
        return Dust3RDepthResult([], [], [], [])

    image_paths = [entry.image_path for entry in image_entries]
    dust3r_inputs = prepare_dust3r_inputs(image_paths)
    dust3r_size = dust3r_inputs[0]['true_shape'][0]

    if verbose:
        logger.info("Running DUSt3R on %d images", len(dust3r_inputs))

    pairs = make_pairs(dust3r_inputs, scene_graph=args.scene_graph, symmetrize=True)
    if verbose:
        logger.info("Built %d image pairs using scene graph '%s'", len(pairs), args.scene_graph)

    if verbose:
        logger.info("Starting DUSt3R inference (batch size=%d)", args.dust3r_batch_size)
    output = inference(
        pairs,
        model,
        device,
        batch_size=args.dust3r_batch_size,
        verbose=verbose,
    )
    if verbose:
        logger.info("DUSt3R inference finished")

    if verbose:
        logger.info("Initializing global aligner (mode=%s)", GlobalAlignerMode.PointCloudOptimizer.value)
    scene = global_aligner(
        output,
        device=device,
        mode=GlobalAlignerMode.PointCloudOptimizer,
        min_conf_thr=args.dust3r_min_confidence,
        verbose=verbose,
    )

    known_poses = np.stack([np.linalg.inv(entry.w2c) for entry in image_entries])
    scene.preset_pose(known_poses)

    focals = [average_focal(*entry.intrinsics[:2]) for entry in image_entries]
    scene.preset_focal(focals)

    principal_points = [(entry.intrinsics[2], entry.intrinsics[3]) for entry in image_entries]
    if hasattr(scene, "im_pp") and any(param.requires_grad for param in scene.im_pp):
        scene.preset_principal_point(principal_points)
    elif verbose:
        logger.info("Skipping principal point preset because parameters are already fixed")

    if verbose:
        logger.info(
            "Running global alignment (iterations=%d, lr=%s, schedule=%s)",
            args.dust3r_iterations,
            args.dust3r_lr,
            args.dust3r_schedule,
        )
    scene.compute_global_alignment(
        init="known_poses",
        niter=args.dust3r_iterations,
        schedule=args.dust3r_schedule,
        lr=args.dust3r_lr,
    )
    if verbose:
        logger.info("Global alignment complete; extracting depth maps")

    depthmaps_t = scene.get_depthmaps()
    poses_c2w_t = scene.get_im_poses()
    intrinsics_t = scene.get_intrinsics()

    depthmaps: List[np.ndarray] = []
    for depth_tensor in depthmaps_t:
        if isinstance(depth_tensor, torch.Tensor):
            depth_tensor = depth_tensor.detach().cpu().numpy()
        depthmaps.append(depth_tensor.astype(np.float32))

    if isinstance(poses_c2w_t, torch.Tensor):
        poses_c2w = poses_c2w_t.detach().cpu().numpy()
    else:
        poses_c2w = np.asarray(poses_c2w_t)
    w2c_matrices: List[np.ndarray] = [np.linalg.inv(c2w).astype(np.float32) for c2w in poses_c2w]

    if isinstance(intrinsics_t, torch.Tensor):
        K_all = intrinsics_t.detach().cpu().numpy()
    else:
        K_all = np.asarray(intrinsics_t)
    Ks: List[np.ndarray] = [K.astype(np.float32) for K in K_all]


    return Dust3RDepthResult(
        image_paths=[e.image_path for e in image_entries],
        depthmaps=depthmaps,
        w2c_matrices=w2c_matrices,
        intrinsics=Ks,
        size=dust3r_size,
    )


def save_depth_cache(
    depth_cache: Dict[str, np.ndarray],
    scene_output_dir: Path,
    depth_dir_name: str = "dust3r_depths",
) -> Path:
    depth_root = scene_output_dir / depth_dir_name
    logger.info("Saving %d DUSt3R depth maps to %s", len(depth_cache), depth_root)
    for relative_path, depth in depth_cache.items():
        out_path = depth_root / relative_path
        out_path = out_path.with_suffix(".npy")
        ensure_dir(out_path.parent)
        np.save(out_path, depth)
    return depth_root


def estimate_depth_with_dust3r_blind(
    image_paths: Sequence[Path],
    model: torch.nn.Module,
    device: torch.device,
    args,
    verbose: bool = True,
    save_ply: bool = False,
    ply_path: Optional[Path] = None,
    bg_mask_path: Sequence[Path] = None,
    return_scene: bool = False,
) -> "Dust3RDepthResult | tuple[Dust3RDepthResult, object]":
    """Run DUSt3R when poses/intrinsics are unknown.

    Returns
    -------
    depthmaps : List[np.ndarray]
        Estimated depth maps (float32) in the same order as `image_paths`.
    w2c_matrices : List[np.ndarray]
        Estimated 4x4 world-to-camera extrinsics per image.
    intrinsics : List[np.ndarray]
        Estimated 3x3 pinhole intrinsics per image (pixel units).
    
    Notes
    -----
    - This function does NOT preset poses or intrinsics.
    - It performs global alignment to jointly estimate poses and intrinsics.
    - If `args.dust3r_iterations` is 0 or missing, it falls back to 300 iters.
    """
    if not image_paths:
        return Dust3RDepthResult([], [], [], [])

    inputs = prepare_dust3r_inputs(image_paths)
    if bg_mask_path is None:
        bg_mask = None
    else:
        bg_mask = prepare_dust3r_inputs(bg_mask_path, is_mask=True)

    # Single-image mode: DUSt3R's pairing/alignment needs at least one pair.
    # Duplicate the lone frame so make_pairs yields a self-pair; all per-frame
    # outputs are sliced back to the single real frame before returning.
    n_real = len(inputs)
    if n_real == 1:
        import copy
        dup = copy.deepcopy(inputs[0])
        dup["idx"] = 1
        dup["instance"] = "1"
        inputs = [inputs[0], dup]

    dust3r_size = inputs[0]['true_shape'][0]

    if verbose:
        logger.info("Running DUSt3R on %d images (blind mode)", len(inputs))

    scene_graph = getattr(args, "scene_graph", "complete")
    pairs = make_pairs(inputs, scene_graph=scene_graph, symmetrize=True)

    if verbose:
        logger.info("Built %d image pairs using scene graph '%s'", len(pairs), scene_graph)

    batch_size = getattr(args, "dust3r_batch_size", 1)
    if verbose:
        logger.info("Starting DUSt3R inference (batch size=%d)", batch_size)
    output = inference(pairs, model, device, batch_size=batch_size, verbose=verbose)

    if verbose:
        logger.info("Initializing global aligner (blind mode)")
    min_conf_thr = getattr(args, "dust3r_min_confidence", 3.0)
    scene = global_aligner(
        output,
        device=device,
        mode=GlobalAlignerMode.PointCloudOptimizer,
        min_conf_thr=min_conf_thr,
        verbose=verbose,
    )

    niter = getattr(args, "dust3r_iterations", None)
    if not niter or niter <= 0:
        niter = 300
    lr = getattr(args, "dust3r_lr", 0.01)
    schedule = getattr(args, "dust3r_schedule", "cosine")

    if verbose:
        logger.info("Global alignment (niter=%d, lr=%s, schedule=%s)", niter, lr, schedule)
    scene.compute_global_alignment(init="mst", niter=niter, schedule=schedule, lr=lr)

    # Collect outputs
    depthmaps_t = scene.get_depthmaps()
    im_poses_t = scene.get_im_poses()  # camera-to-world
    intrinsics_t = scene.get_intrinsics()

    depthmaps: List[np.ndarray] = []
    w2c_matrices: List[np.ndarray] = []
    intrinsics: List[np.ndarray] = []

    for d in depthmaps_t:
        if isinstance(d, torch.Tensor):
            d = d.detach().cpu().numpy()
        depthmaps.append(d.astype(np.float32))

    # Convert c2w -> w2c
    if isinstance(im_poses_t, torch.Tensor):
        im_poses = im_poses_t.detach().cpu().numpy()
    else:
        im_poses = np.asarray(im_poses_t)
    for c2w in im_poses:
        w2c = np.linalg.inv(c2w)
        w2c_matrices.append(w2c.astype(np.float32))

    # Intrinsics per image (3x3)
    if isinstance(intrinsics_t, torch.Tensor):
        K_all = intrinsics_t.detach().cpu().numpy()
    else:
        K_all = np.asarray(intrinsics_t)
    for K in K_all:
        intrinsics.append(K.astype(np.float32))


    if save_ply and ply_path is not None:
            scene_root = image_paths[0].parent.parent
            ply_path = scene_root / "sparse" / "0" / "points3D.ply"
            save_points3D_dust3r(ply_path, scene, bg_mask=bg_mask)

    # Single-image mode: drop the duplicated frame's per-frame outputs.
    if n_real == 1:
        depthmaps = depthmaps[:1]
        w2c_matrices = w2c_matrices[:1]
        intrinsics = intrinsics[:1]

    result = Dust3RDepthResult(
        image_paths=list(image_paths),
        depthmaps=depthmaps,
        w2c_matrices=w2c_matrices,
        intrinsics=intrinsics,
        size=dust3r_size,
    )
    if return_scene:
        return result, scene
    return result


def depth_result_to_cache(result: Dust3RDepthResult, relative_paths: Sequence[Path]) -> Dict[str, np.ndarray]:
    """Build a relative-path indexed depth cache from a unified result.

    Parameters
    ----------
    result : Dust3RDepthResult
        Unified DUSt3R result with depthmaps aligned to `relative_paths`.
    relative_paths : Sequence[Path]
        Relative paths (w.r.t. a scene root) ordered exactly like the
        images used to produce `result.depthmaps`.
    """
    cache: Dict[str, np.ndarray] = {}
    for rel, depth in zip(relative_paths, result.depthmaps):
        cache[rel.as_posix()] = depth
    return cache
