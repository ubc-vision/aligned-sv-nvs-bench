#!/usr/bin/env python3

import argparse
import json
import shutil
import sys
from pathlib import Path
import cv2
from typing import Dict, List, Optional, Tuple

import logging
import re

import numpy as np
import torch
from PIL import Image

from src.data.utils.camera import colmap_to_transforms, save_transforms
from src.data.utils.colmap_utils import read_model, qvec2rotmat
from src.data.utils.sfm_utils import (
    init_filestructure,
    save_extrinsic,
    save_intrinsics,
    save_points3D,
)
from src.data.utils.visibility_mask_utils import load_model
from src.data.utils.dataset_helpers import build_id_to_path_map, gather_paths_by_ids
from src.data.masks.geometric_consistency import GeometricConsistency
from src.data.utils.dust3r_depth import (
    ImageEntry,
    estimate_depth_with_dust3r,
    estimate_depth_with_dust3r_blind,
    depth_result_to_cache,
    save_depth_cache,
)
from src.data.utils.square_crop import center_square_crop_files_inplace


logger = logging.getLogger("parse_dl3dv_json")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

DEFAULT_SCENE_GRAPH = "complete"
DEFAULT_BATCH_SIZE = 1
DEFAULT_MIN_CONF_THR = 3.0
DEFAULT_ALIGN_ITERATIONS = 0
DEFAULT_ALIGN_LR = 0.01
DEFAULT_ALIGN_SCHEDULE = "cosine"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse DL3DV scene from JSON split and export in COLMAP format"
    )
    parser.add_argument(
        "--json_file",
        type=str,
        required=True,
        help="Path to the JSON file (e.g., train_test_split_1.json)",
    )
    parser.add_argument(
        "--data_dir", type=str, required=True, help="Path to the DL3DV data root"
    )
    parser.add_argument(
        "--image_resolution",
        type=int,
        default=4,
        help="DL3DV image resolution scale (selects images_{R} under gaussian_splat)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for COLMAP structure",
    )
    parser.add_argument(
        "--save_transforms",
        action="store_true",
        help="Also save camera transforms in NeRF transforms.json format",
    )
    parser.add_argument(
        "--compute_visibility_masks",
        action="store_true",
        help="Compute visibility masks for test images against train images",
    )
    parser.add_argument(
        "--square_crop",
        action="store_true",
        help="Center-crop every image to its largest contained square before DUSt3R.",
    )
    parser.add_argument(
        "--square_size",
        type=int,
        default=None,
        help="When set with --square_crop, resize each cropped square to this "
        "many pixels per side; intrinsics are scaled accordingly.",
    )
    parser.add_argument(
        "--dust3r_model_path",
        type=str,
        help="Path to DUSt3R model for depth/mask computation",
    )
    parser.add_argument(
        "--image_size", type=int, default=512, help="Image size for DUSt3R processing"
    )
    parser.add_argument(
        "--pixel_threshold",
        type=int,
        default=100,
        help="Pixel threshold for geometric consistency (defaults to internal setting)",
    )
    parser.add_argument(
        "--rel_depth_threshold",
        type=float,
        default=0.4,
        help="Relative depth threshold override (defaults to --depth_threshold)",
    )
    # DUSt3R-specific arguments
    dust3r_group = parser.add_argument_group("DUSt3R Options")
    dust3r_group.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device to use (e.g. cuda, cuda:0, cpu).",
    )
    dust3r_group.add_argument(
        "--scene_graph",
        type=str,
        default='swin-6',
        help=f"Scene graph strategy for DUSt3R pairing (default: {DEFAULT_SCENE_GRAPH}).",
    )
    dust3r_group.add_argument(
        "--dust3r_batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for DUSt3R inference (default: {DEFAULT_BATCH_SIZE}).",
    )
    dust3r_group.add_argument(
        "--dust3r_min_confidence",
        type=float,
        default=DEFAULT_MIN_CONF_THR,
        help=f"Minimum confidence threshold for DUSt3R aligner (default: {DEFAULT_MIN_CONF_THR}).",
    )
    dust3r_group.add_argument(
        "--dust3r_iterations",
        type=int,
        default=DEFAULT_ALIGN_ITERATIONS,
        help=f"Number of global alignment iterations (default: {DEFAULT_ALIGN_ITERATIONS} since poses are fixed).",
    )
    dust3r_group.add_argument(
        "--dust3r_lr",
        type=float,
        default=DEFAULT_ALIGN_LR,
        help=f"Learning rate for DUSt3R global alignment (default: {DEFAULT_ALIGN_LR}).",
    )
    dust3r_group.add_argument(
        "--dust3r_schedule",
        type=str,
        default=DEFAULT_ALIGN_SCHEDULE,
        choices=["cosine", "linear"],
        help=f"Learning rate schedule for DUSt3R alignment (default: {DEFAULT_ALIGN_SCHEDULE}).",
    )
    dust3r_group.add_argument(
        "--depth_dir_name",
        type=str,
        default="dust3r_depths",
        help="Directory name under the scene output where DUSt3R depth maps are stored.",
    )
    # Camera source selection
    parser.add_argument(
        "--camera_source",
        type=str,
        choices=["gt", "dust3r"],
        default="dust3r",
        help="Choose camera source: 'gt' (COLMAP from dataset) or 'dust3r' (estimated).",
    )
    return parser.parse_args()


def process_scene(
    json_file: str,
    data_dir: str,
    output_dir: str,
    is_save_transforms: bool = False,
    compute_visibility_masks: bool = False,
    dust3r_model_path: Optional[str] = None,
    image_size: int = 512,
    pixel_threshold: int = 100,
    rel_depth_threshold: float = 0.4,
    model: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
    args=None,
):
    """
    Process a DL3DV scene based on JSON configuration. Mirrors RE10K parser flow.
    - Copies images
    - Reads GT cameras from COLMAP (dataset)
    - Optionally estimates cameras/depth with DUSt3R
    - Saves COLMAP intrinsics/extrinsics and optional transforms.json
    - Optionally computes geometric-consistency co-visibility masks
    """
    json_path = Path(json_file)
    scene_id = json_path.stem

    # Load split JSON
    with open(json_file, "r") as f:
        split_data = json.load(f)
    train_ids = split_data.get("train_ids", [])
    test_ids = split_data.get("test_ids", [])
    logger.info("Processing scene %s: %d train, %d test frames", scene_id, len(train_ids), len(test_ids))

    # Scene paths
    scene_base = Path(data_dir) / scene_id
    # DL3DV may store data under 'gaussian_splat' or 'gaussian_splats'
    candidates = [
        scene_base / "gaussian_splat",
        scene_base / "gaussian_splats",
        scene_base,
    ]
    scene_dir = None
    for c in candidates:
        if c.exists():
            scene_dir = c
            break
    if scene_dir is None:
        print(f"Error: Scene directory not found under {scene_base}")
        return

    scene_output_dir = Path(output_dir) / scene_id
    scene_output_dir.mkdir(parents=True, exist_ok=True)

    # Locate images directory (images_{R} preferred, fallback to images)
    src_images_dir = scene_dir / f"images_{getattr(args, 'image_resolution', 4)}"
    if not src_images_dir.is_dir():
        # fallback to any images_* directory (choose the first sorted by scale), else 'images'
        images_candidates = sorted([p for p in scene_dir.glob("images_*") if p.is_dir()], key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 9999)
        if images_candidates:
            src_images_dir = images_candidates[0]
        else:
            alt = scene_dir / "images"
            src_images_dir = alt if alt.is_dir() else src_images_dir
    if not src_images_dir.is_dir():
        print(f"Error: Image directory not found (looked for images_{getattr(args, 'image_resolution', 4)} and images/*) under {scene_dir}")
        return
    dst_images_dir = scene_output_dir / "images"
    if dst_images_dir.exists():
        shutil.rmtree(dst_images_dir)
    dst_images_dir.mkdir(parents=True, exist_ok=True)

    # Only save images of candidate frames (train + test)
    keep_ids = set(train_ids) | set(test_ids)

    def _extract_numeric_id_from_name(name: str) -> Optional[int]:
        m = re.findall(r"\d+", Path(name).stem)
        return int(m[-1]) if m else None

    selected_src_paths: List[Path] = []
    selected_dst_paths: List[Path] = []
    # Prefer COLMAP image names to decide exact filenames; fallback to directory listing
    colmap_images = None
    try:
        colmap_images = read_model(str(scene_dir / "sparse" / "0"), ext=".bin")[1] if (scene_dir / "sparse" / "0").exists() else None
    except Exception:
        colmap_images = None

    # List files in the source images dir and filter by numeric id
    candidates = []
    for p in sorted(src_images_dir.iterdir()):
        if not p.is_file():
            continue
        img_id = _extract_numeric_id_from_name(p.name)
        if img_id is None or img_id not in keep_ids:
            continue
        candidates.append((img_id, p))
    # Sort by numeric id to keep a stable order
    candidates.sort(key=lambda t: t[0])
    for _id, p in candidates:
        selected_src_paths.append(p)
        selected_dst_paths.append(dst_images_dir / p.name)
        if _id is not None and _id in train_ids:
            shutil.copy2(str(p), scene_output_dir / "train.png")


    used_fallback_all = False
    if not selected_src_paths:
        print(f"Warning: No candidate images matched IDs in split for {scene_id}. Falling back to copying all images.")
        shutil.rmtree(dst_images_dir)
        shutil.copytree(src_images_dir, dst_images_dir)
        # Reset selected paths to all images in destination
        selected_dst_paths = sorted([p for p in dst_images_dir.iterdir() if p.is_file()], key=lambda p: p.name)
        used_fallback_all = True
    else:
        logger.info(f"copying {len(selected_src_paths)} selected images; first dst: {selected_dst_paths[0]}")
        for src_path, dst_path in zip(selected_src_paths, selected_dst_paths):
            shutil.copy2(src_path, dst_path)

    # Optional: in-place center-square crop on every saved image (and train.png)
    # before DUSt3R sees the directory.
    if getattr(args, "square_crop", False):
        square_size = getattr(args, "square_size", None)
        saved_paths_for_crop = [str(p) for p in dst_images_dir.iterdir() if p.is_file()]
        if saved_paths_for_crop:
            center_square_crop_files_inplace(saved_paths_for_crop, square_size)
        train_png = scene_output_dir / "train.png"
        if train_png.exists():
            center_square_crop_files_inplace([str(train_png)], square_size)

    # Initialize COLMAP output structure
    _, sparse_0_path, _ = init_filestructure(scene_output_dir)

    # Read original COLMAP model to get GT cameras
    src_sparse_dir = scene_dir / "sparse" / "0"
    cameras = images = points3D = None
    if src_sparse_dir.exists():
        try:
            cameras, images, points3D = read_model(str(src_sparse_dir), ext=".bin")
        except Exception as e:
            print(f"Warning: Error reading COLMAP model: {e}")

    # Extract GT intrinsics
    fx_gt = fy_gt = cx_gt = cy_gt = None
    try:
        any_img = next((p for p in dst_images_dir.glob("*.*") if p.is_file()))
        with Image.open(any_img) as im:
            w, h = im.size
        colmap_image_size = (h, w)
    except StopIteration:
        print("Error: No images found after copy; cannot infer image size")
        return

    # Build GT extrinsics (w2c) aligned with saved images order
    gt_w2c_list: List[np.ndarray] = []
    saved_image_files: List[str] = []
    if images:
        # Map basename -> (pose) and include only kept images in the order we copied
        pose_by_name: Dict[str, np.ndarray] = {}
        for img_id_key in images.keys():
            im = images[img_id_key]
            name = Path(im.name).name
            if not used_fallback_all:
                num_id = _extract_numeric_id_from_name(name)
                if num_id is None or num_id not in keep_ids:
                    continue
            R = qvec2rotmat(im.qvec)
            t = im.tvec
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = R.astype(np.float32)
            w2c[:3, 3] = t.astype(np.float32)
            pose_by_name[name] = w2c

        for dst_path in selected_dst_paths:
            name = dst_path.name
            if name in pose_by_name:
                gt_w2c_list.append(pose_by_name[name])
                saved_image_files.append(str(dst_path))
        # If some files were copied without matching COLMAP pose (unlikely), add them without poses
        for dst_path in selected_dst_paths:
            if str(dst_path) not in saved_image_files:
                saved_image_files.append(str(dst_path))
    else:
        # Build saved_image_files directly from copied images (already filtered)
        saved_image_files = [str(p) for p in selected_dst_paths]

    if fx_gt is not None:
        fx_final, fy_final, cx_final, cy_final = fx_gt, fy_gt, cx_gt, cy_gt
    else:
        fx_final = fy_final = cx_final = cy_final = 0.0  # will be replaced if using DUSt3R
    extrinsics_w2c_final = np.stack(gt_w2c_list) if gt_w2c_list else None

    # Depth and/or DUSt3R cameras if requested
    need_dust3r_cameras = (args.camera_source == "dust3r") if args else False
    depth_result = None
    if compute_visibility_masks or need_dust3r_cameras:
        if model is None or device is None:
            raise ValueError("DUSt3R model and device must be provided for depth/camera estimation")

        if need_dust3r_cameras:
            # Blind estimation of cameras and depth
            depth_result = estimate_depth_with_dust3r_blind(
                image_paths=[Path(p) for p in saved_image_files],
                model=model,
                device=device,
                args=args,
                verbose=True,
            )
        elif gt_w2c_list:
            # Known cameras, depth only
            image_entries: List[ImageEntry] = []
            for i, (img_path, w2c) in enumerate(zip(saved_image_files, gt_w2c_list)):
                image_entries.append(
                    ImageEntry(
                        index=i,
                        relative_image_path=Path(img_path).relative_to(scene_output_dir),
                        image_path=Path(img_path),
                        w2c=w2c,
                        intrinsics=(fx_gt, fy_gt, cx_gt, cy_gt) if fx_gt is not None else (0.0, 0.0, 0.0, 0.0),
                    )
                )
            depth_result = estimate_depth_with_dust3r(
                image_entries=image_entries,
                model=model,
                device=device,
                args=args,
                verbose=True,
            )
        else:
            # No GT cameras available; fallback to blind estimation
            depth_result = estimate_depth_with_dust3r_blind(
                image_paths=[Path(p) for p in saved_image_files],
                model=model,
                device=device,
                args=args,
                verbose=True,
            )

        if not depth_result.depthmaps:
            logger.error("Failed to compute DUSt3R outputs; aborting scene processing.")
            return

        # Save depth maps
        relative_paths = [Path(p).relative_to(scene_output_dir) for p in saved_image_files]
        depth_cache = depth_result_to_cache(depth_result, relative_paths)
        depth_root = save_depth_cache(depth_cache, scene_output_dir, args.depth_dir_name if args else "dust3r_depths")
        logger.info("Saved DUSt3R depth maps to %s", depth_root)

    # Select final intrinsics/poses from GT vs DUSt3R
    if depth_result and depth_result.intrinsics and args and args.camera_source == "dust3r":
        K0 = depth_result.intrinsics[0]
        fx_final, fy_final, cx_final, cy_final = float(K0[0, 0]), float(K0[1, 1]), float(K0[0, 2]), float(K0[1, 2])

        s_y, s_x = colmap_image_size
        s_y /= depth_result.size[0]
        s_x /= depth_result.size[1]

        fx_final = fx_final * s_x
        fy_final = fy_final * s_y
        cx_final = cx_final * s_x
        cy_final = cy_final * s_y

    if depth_result and depth_result.w2c_matrices and args and args.camera_source == "dust3r":
        extrinsics_w2c_final = np.stack(depth_result.w2c_matrices)
    if extrinsics_w2c_final is None:
        print("Error: No extrinsics available (neither GT nor DUSt3R). Aborting.")
        return

    # Save COLMAP intrinsics/extrinsics
    save_intrinsics(sparse_0_path, colmap_image_size, fx_final, fy_final, cx_final, cy_final)
    save_extrinsic(sparse_0_path, extrinsics_w2c_final, saved_image_files)
    save_points3D(sparse_0_path)

    # Save transforms.json if requested
    if is_save_transforms:
        transforms_data = colmap_to_transforms(
            extrinsics_w2c_final, saved_image_files, colmap_image_size, (fx_final, fy_final, cx_final, cy_final)
        )
        save_transforms(scene_output_dir / "transforms.json", transforms_data)

    # Save the mutated train_test_split.json
    with open(scene_output_dir / "train_test_split.json", "w") as f:
        json.dump({"train_ids": train_ids, "test_ids": test_ids}, f)

    # Compute visibility masks if requested
    if compute_visibility_masks:
        print(f"Computing visibility masks for scene {scene_id}...")

        id_to_path = build_id_to_path_map(saved_image_files)
        train_paths = gather_paths_by_ids(train_ids, id_to_path)
        test_paths = gather_paths_by_ids(test_ids, id_to_path)

        if (not train_paths or not test_paths) and id_to_path:
            # Try +1 offset if filenames are 1-indexed
            offset_train_paths = gather_paths_by_ids(train_ids, id_to_path)
            offset_test_paths = gather_paths_by_ids(test_ids, id_to_path)

        if not train_paths or not test_paths:
            print("Warning: Unable to compute masks because train/test paths are incomplete")
        else:
            masks_dir = scene_output_dir / "masks"
            masks_dir.mkdir(exist_ok=True)

            if model is None or device is None or depth_result is None:
                raise ValueError("DUSt3R model/depths are required for --compute_visibility_masks")

            # Reuse previously computed depth cache
            relative_paths = [Path(p).relative_to(scene_output_dir) for p in saved_image_files]
            depth_cache = depth_result_to_cache(depth_result, relative_paths)

            checker = GeometricConsistency(
                pixel_threshold=pixel_threshold,
                rel_depth_threshold=rel_depth_threshold,
            )

            # Helper to extract numeric id from filename
            def _extract_numeric_id_from_path(p: Path) -> Optional[int]:
                m = re.findall(r"\d+", p.stem)
                return int(m[-1]) if m else None

            for i, test_path in enumerate(test_paths):
                test_id = test_ids[i]
                # Locate test image index in saved_image_files
                test_index = None
                for k, p in enumerate(saved_image_files):
                    stem_id = _extract_numeric_id_from_path(Path(p))
                    if stem_id is None:
                        continue
                    if stem_id == test_id:
                        test_index = k
                        break
                if test_index is None:
                    continue

                test_extrinsics = extrinsics_w2c_final[test_index]
                K_test = checker.intrinsics_from_params(fx_final, fy_final, cx_final, cy_final)

                test_rel_path = Path(saved_image_files[test_index]).relative_to(scene_output_dir).as_posix()
                test_depth = depth_cache.get(test_rel_path)
                if test_depth is None:
                    logger.warning("Could not find depth for test image %s; skipping.", test_rel_path)
                    continue

                aggregated_mask = np.zeros(colmap_image_size, dtype=bool)

                for j, _ in enumerate(train_paths):
                    train_id = train_ids[j]
                    train_index = None
                    for k, p in enumerate(saved_image_files):
                        stem_id = _extract_numeric_id_from_path(Path(p))
                        if stem_id is None:
                            continue
                        if stem_id == train_id:
                            train_index = k
                            break
                    if train_index is None:
                        continue

                    train_extrinsics = extrinsics_w2c_final[train_index]
                    K_train = checker.intrinsics_from_params(fx_final, fy_final, cx_final, cy_final)

                    train_rel_path = Path(saved_image_files[train_index]).relative_to(scene_output_dir).as_posix()
                    train_depth = depth_cache.get(train_rel_path)
                    if train_depth is None:
                        logger.warning("Could not find depth for train image %s; skipping pair.", train_rel_path)
                        continue

                    test_depth = cv2.resize(test_depth, (colmap_image_size[1], colmap_image_size[0]), interpolation=cv2.INTER_LINEAR)
                    train_depth = cv2.resize(train_depth, (colmap_image_size[1], colmap_image_size[0]), interpolation=cv2.INTER_LINEAR)

                    consistency_result = checker.evaluate_pair(
                        depth_src=test_depth,
                        K_src=K_test,
                        E_src_w2c=test_extrinsics,
                        depth_tgt=train_depth,
                        K_tgt=K_train,
                        E_tgt_w2c=train_extrinsics,
                    )
                    aggregated_mask |= consistency_result.mask_src

                    # Optional per-pair visualization
                    viz_dir = masks_dir / "individual_views"
                    viz_dir.mkdir(exist_ok=True)
                    test_rgb = Image.open(saved_image_files[test_index]).convert("RGB")
                    train_rgb = Image.open(saved_image_files[train_index]).convert("RGB")
                    h, w = test_depth.shape
                    test_rgb = test_rgb.resize((w, h), Image.BILINEAR)
                    train_rgb = train_rgb.resize((w, h), Image.BILINEAR)
                    viz_path = viz_dir / f"test{test_id:06d}_train{train_id:06d}.png"
                    checker.create_individual_visualization(
                        src_depth=test_depth,
                        src_rgb=np.array(test_rgb),
                        tgt_depth=train_depth,
                        tgt_rgb=np.array(train_rgb),
                        mask_src=consistency_result.mask_src,
                        depth_src_to_tgt=consistency_result.depth_src_to_tgt,
                        depth_reprojected=consistency_result.depth_reprojected,
                        pixel_error=consistency_result.pixel_error,
                        depth_error=consistency_result.depth_error,
                        z_tgt=consistency_result.z_tgt,
                        x_tgt=consistency_result.x_tgt,
                        y_tgt=consistency_result.y_tgt,
                        x_reprojected=consistency_result.x_reprojected,
                        y_reprojected=consistency_result.y_reprojected,
                        src_view_idx=i,
                        tgt_view_idx=j,
                        src_view_id=test_id,
                        tgt_view_id=train_id,
                        output_path=viz_path,
                    )

                # Save aggregated mask for the test image
                final_mask_img = Image.fromarray((aggregated_mask * 255).astype(np.uint8))
                mask_path = masks_dir / f"{test_id:06d}_mask.png"
                final_mask_img.save(mask_path)
                logger.info("Saved aggregated mask for test image %s to %s", test_id, mask_path)

    print(f"Saved scene to: {scene_output_dir}")


def main():
    args = parse_args()
    
    if not Path(args.json_file).exists():
        print(f"Error: JSON file not found: {args.json_file}")
        sys.exit(1)
    if not Path(args.data_dir).exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        sys.exit(1)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    model, device = None, None
    if args.compute_visibility_masks or args.camera_source == "dust3r":
        device_str = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device_str)
        logger.info("Using device: %s", device)
        model = load_model(args.dust3r_model_path, device=device)
        model.eval()

    process_scene(
        args.json_file,
        args.data_dir,
        args.output_dir,
        args.save_transforms,
        args.compute_visibility_masks,
        args.dust3r_model_path,
        args.image_size,
        args.pixel_threshold,
        args.rel_depth_threshold,
        model,
        device,
        args,
    )


if __name__ == "__main__":
    main()
