#!/usr/bin/env python3

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

import logging

from src.data.utils.sfm_utils import (
    init_filestructure,
    save_extrinsic,
    save_intrinsics,
    save_points3D,
)
from src.data.utils.visibility_mask_utils import load_model
from src.data.utils.camera import colmap_to_transforms, save_transforms, transforms_to_colmap

from src.data.masks.geometric_consistency import GeometricConsistency
from src.data.utils.dust3r_depth import (
    estimate_depth_with_dust3r_blind,
    depth_result_to_cache,
    save_depth_cache,
)
from src.data.utils.square_crop import center_square_crop_files_inplace

import re


logger = logging.getLogger("parse_re10k_dir")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

DEFAULT_SCENE_GRAPH = "complete"
DEFAULT_BATCH_SIZE = 1
DEFAULT_MIN_CONF_THR = 3.0
DEFAULT_ALIGN_ITERATIONS = 300
DEFAULT_ALIGN_LR = 0.01
DEFAULT_ALIGN_SCHEDULE = "cosine"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse RE10K directory and extract data in COLMAP format"
    )
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to the directory containing transforms.json and images/")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for COLMAP structure")
    parser.add_argument(
        "--split_json",
        type=str,
        required=True,
        help="Path to train/test split JSON file",
    )
    parser.add_argument(
        "--save_transforms",
        action="store_true",
        help="Also save camera transforms in NeRF transforms.json format (DUSt3R cameras)",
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
        default=DEFAULT_SCENE_GRAPH,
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
        help=f"Number of global alignment iterations (default: {DEFAULT_ALIGN_ITERATIONS}).",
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
    parser.add_argument(
        "--dust3r_model_path",
        type=str,
        help="Path to DUSt3R model for visibility mask computation",
    )
    return parser.parse_args()


def _build_id_to_path_map(image_files: List[str]) -> Dict[int, Path]:
    """Map numeric IDs back to image file paths."""
    id_to_file: Dict[int, Path] = {}
    for file_path in image_files:
        path_obj = Path(file_path)
        stem = path_obj.stem
        m = re.findall(r"\d+", stem)
        if m:
            image_id = int(m[-1])
            id_to_file[image_id] = path_obj
        else:
            print(f"Warning: Could not extract numeric ID from filename '{stem}'")
    return id_to_file


def _gather_paths_by_ids(ids: List[int], id_to_file: Dict[int, Path]) -> List[str]:
    paths: List[str] = []
    for image_id in ids:
        path = id_to_file.get(image_id)
        if path is None:
            print(f"Warning: ID {image_id} not found in saved image files")
            continue
        paths.append(str(path))
    return paths


def process_transforms_scene(
    data_dir: str,
    output_dir: str,
    is_save_transforms: bool = False,
    compute_visibility_masks: bool = False,
    dust3r_model_path: str = None,
    image_size: int = 512,
    pixel_threshold: int = 100,
    rel_depth_threshold: float = 0.4,
    model: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
    args=None,
    split_json: Optional[str] = None,
) -> None:
    """
    Process a scene from transforms.json file (for reconfusion_export format).
    
    Args:
        data_dir: Directory containing transforms.json and images/
        output_dir: Output directory for COLMAP structure
        compute_visibility_masks: Whether to compute visibility masks
        dust3r_model_path: Path to DUSt3R model
        image_size: Size to which images are resized for DUSt3R
        pixel_threshold: Pixel threshold for geometric consistency
        rel_depth_threshold: Relative depth threshold for geometric consistency
    """
    data_path = Path(data_dir)
    transforms_file = data_path / "transforms.json"
    
    if not transforms_file.exists():
        print(f"Error: transforms.json not found in {data_dir}")
        return
    
    scene_id = data_path.name
    print(f"Processing scene {scene_id} from transforms.json")
    
    # Convert transforms.json to get image file paths and size; ignore original poses/intrinsics
    _, image_files_rel, colmap_image_size, _ = transforms_to_colmap(transforms_file)

    split_file = Path(split_json)

    def _id_from_path(p: Path) -> Optional[int]:
        m = re.findall(r"\d+", p.stem)
        return int(m[-1]) if m else None

    with open(split_file, "r") as f:
        split_data = json.load(f)
    train_ids: List[int] = split_data["train_ids"]
    test_ids: List[int] = split_data["test_ids"]

    # tnt is 0-indexed but images are 1-indexed
    train_ids = [idx + 1 for idx in train_ids]
    test_ids = [idx + 1 for idx in test_ids]
    keep_ids = set(train_ids) | set(test_ids)

    filtered_image_files_rel: List[str] = []
    for rel in image_files_rel:
        img_id = _id_from_path(Path(rel))
        if img_id is not None and img_id in keep_ids:
            filtered_image_files_rel.append(rel)

    if not filtered_image_files_rel:
        logger.warning("No images matched IDs from %s; falling back to all frames", split_file)
    else:
        logger.info(
            "Filtering frames by split: keeping %d of %d",
            len(filtered_image_files_rel),
            len(image_files_rel),
        )
        image_files_rel = filtered_image_files_rel

    # Create output directory structure
    scene_output_dir = Path(output_dir) / scene_id
    _, sparse_0_path, _ = init_filestructure(scene_output_dir)

    # Copy images into the scene folder preserving relative paths
    saved_image_files: List[str] = []
    for rel_path in image_files_rel:
        src_img = Path(data_dir) / rel_path
        dst_img = scene_output_dir / rel_path
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)

        if _id_from_path(Path(rel_path)) in train_ids:
            shutil.copy2(src_img, scene_output_dir / "train.png")
        saved_image_files.append(str(dst_img))

    # Optional: in-place center-square crop on every saved image (and train.png)
    # before DUSt3R sees the directory.
    if getattr(args, "square_crop", False) and saved_image_files:
        square_size = getattr(args, "square_size", None)
        _orig_h, _orig_w, s, _off_y, _off_x = center_square_crop_files_inplace(
            saved_image_files, square_size
        )
        train_png = scene_output_dir / "train.png"
        if train_png.exists():
            center_square_crop_files_inplace([str(train_png)], square_size)
        colmap_image_size = (square_size, square_size) if square_size else (s, s)

    # Always estimate cameras with DUSt3R (blind mode) and use them
    if model is None or device is None:
        raise ValueError("DUSt3R model and device must be provided to estimate cameras")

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

    # Save DUSt3R depth maps
    relative_paths = [Path(p).relative_to(scene_output_dir) for p in saved_image_files]
    depth_cache = depth_result_to_cache(depth_result, relative_paths)
    depth_root = save_depth_cache(depth_cache, scene_output_dir, args.depth_dir_name if args else "dust3r_depths")
    logger.info("Saved DUSt3R depth maps to %s", depth_root)

    # Use DUSt3R intrinsics and poses
    K0 = depth_result.intrinsics[0]
    fx_final, fy_final, cx_final, cy_final = float(K0[0, 0]), float(K0[1, 1]), float(K0[0, 2]), float(K0[1, 2])
    s_y, s_x = colmap_image_size
    s_y /= depth_result.size[0]
    s_x /= depth_result.size[1]

    fx_final = fx_final * s_x
    fy_final = fy_final * s_y
    cx_final = cx_final * s_x
    cy_final = cy_final * s_y

    extrinsics_w2c_final = np.stack(depth_result.w2c_matrices)

    # Save camera parameters in COLMAP format
    save_intrinsics(sparse_0_path, colmap_image_size, fx_final, fy_final, cx_final, cy_final)
    save_extrinsic(sparse_0_path, extrinsics_w2c_final, saved_image_files)
    save_points3D(sparse_0_path)

    # Optionally save transforms.json built from DUSt3R cameras
    if is_save_transforms:
        transforms_data = colmap_to_transforms(
            extrinsics_w2c_final, saved_image_files, colmap_image_size, (fx_final, fy_final, cx_final, cy_final)
        )
        save_transforms(scene_output_dir / "transforms.json", transforms_data)
    else:
        # Still copy original transforms.json for reference
        shutil.copy(transforms_file, scene_output_dir / "transforms.json")
    
    # Save 1-indexed IDs to match actual filenames (0001.png, 0002.png, …)
    # The original split JSON is 0-indexed; train_ids/test_ids here are already +1.
    with open(scene_output_dir / "train_test_split.json", "w") as f:
        json.dump({"train_ids": train_ids, "test_ids": test_ids}, f, indent=2)
    
    # Compute visibility masks if requested
    if compute_visibility_masks:
        print(f"Computing visibility masks for scene {scene_id}...")
        
        try:
            # if not train_test_split_file.exists():
            #     print("Warning: train_test_split.json not found, cannot compute visibility masks")
            #     return

            # with open(train_test_split_file, "r") as f:
            #     split_data = json.load(f)

            # train_ids = split_data.get("train_ids", [])
            # test_ids = split_data.get("test_ids", [])

            # if not train_ids or not test_ids:
            #     print("Warning: No train or test IDs found in split file")
            #     return

            print(f"Loaded train/test split: {len(train_ids)} train frames, {len(test_ids)} test frames")
            print(f"Train frame numbers: {train_ids}")
            print(f"Test frame numbers: {test_ids}")

            # Build ID to image path mapping from the saved image files
            id_to_path = _build_id_to_path_map(saved_image_files)

            train_paths = _gather_paths_by_ids(train_ids, id_to_path)
            test_paths = _gather_paths_by_ids(test_ids, id_to_path)

            if (not train_paths or not test_paths) and id_to_path:
                offset_train_ids = [idx + 1 for idx in train_ids]
                offset_test_ids = [idx + 1 for idx in test_ids]
                offset_train_paths = _gather_paths_by_ids(offset_train_ids, id_to_path)
                offset_test_paths = _gather_paths_by_ids(offset_test_ids, id_to_path)
                if offset_train_paths and offset_test_paths:
                    print("Adjusting frame indices by +1 to match image filenames")
                    train_ids, test_ids = offset_train_ids, offset_test_ids
                    train_paths, test_paths = offset_train_paths, offset_test_paths

            if not train_paths or not test_paths:
                print("Warning: Unable to compute masks because train/test paths are incomplete")
                return

            print(f"Using {len(train_paths)} train images and {len(test_paths)} test images")

            masks_dir = scene_output_dir / "masks"
            masks_dir.mkdir(exist_ok=True)

            # Reuse previously computed DUSt3R results/depth cache
            relative_paths = [Path(p).relative_to(scene_output_dir) for p in saved_image_files]
            depth_cache = depth_result_to_cache(depth_result, relative_paths)

            logger.info("Generating co-visibility masks with geometric consistency...")

            checker = GeometricConsistency(
                pixel_threshold=pixel_threshold,
                rel_depth_threshold=rel_depth_threshold,
            )

            def _extract_numeric_id_from_path(p: Path) -> Optional[int]:
                m = re.findall(r"\d+", p.stem)
                return int(m[-1]) if m else None

            for i, test_path in enumerate(test_paths):
                # Try to locate test id index within saved_image_files
                test_id = test_ids[i]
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

                for j, train_path in enumerate(train_paths):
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

                    # resize both depth maps to original image size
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

                    # Load and resize RGB images for visualization
                    test_rgb = Image.open(saved_image_files[test_index]).convert("RGB")
                    train_rgb = Image.open(saved_image_files[train_index]).convert("RGB")

                    h, w = test_depth.shape
                    test_rgb = test_rgb.resize((w, h), Image.BILINEAR)
                    train_rgb = train_rgb.resize((w, h), Image.BILINEAR)

                    # Save visualization of individual pair mask
                    viz_dir = masks_dir / "individual_views"
                    viz_dir.mkdir(exist_ok=True)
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

            print(f"Visibility masks saved to: {masks_dir}")

        except Exception as e:
            print(f"Error computing visibility masks: {e}")
            raise
    
    print(f"Output directory: {scene_output_dir}")


def main():
    args = parse_args()
    
    if not Path(args.data_dir).exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        sys.exit(1)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device_str = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    logger.info("Using device: %s", device)
    model = load_model(args.dust3r_model_path, device=device)
    model.eval()

    # Process the scene from transforms.json
    process_transforms_scene(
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
        split_json=args.split_json,
    )


if __name__ == "__main__":
    main()
