#!/usr/bin/env python3

import argparse
import cv2
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

import numpy as np
import torch
from PIL import Image
from einops import rearrange, repeat

from src.data.utils.sfm_utils import (
    init_filestructure,
    save_extrinsic,
    save_intrinsics,
    save_points3D,
)
from src.data.utils.torch_data_reader import TorchDataReader
from src.data.utils.camera import colmap_to_transforms, save_transforms
from src.data.utils.visibility_mask_utils import load_model

from src.data.masks.geometric_consistency import GeometricConsistency
from src.data.utils.dust3r_depth import (
    ImageEntry,
    estimate_depth_with_dust3r,
    estimate_depth_with_dust3r_blind,
    depth_result_to_cache,
    save_depth_cache,
)
from src.data.utils.square_crop import (
    center_square_crop_images,
    shift_principal_point,
    square_crop_geometry,
)


logger = logging.getLogger("parse_dtu_json")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

DEFAULT_SCENE_GRAPH = "complete"
DEFAULT_BATCH_SIZE = 1
DEFAULT_MIN_CONF_THR = 3.0
DEFAULT_ALIGN_ITERATIONS = 0
DEFAULT_ALIGN_LR = 0.01
DEFAULT_ALIGN_SCHEDULE = "cosine"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse DTU JSON and extract data using TorchDataReader"
    )
    parser.add_argument(
        "--json_file",
        type=str,
        required=True,
        help="Path to the JSON file (e.g., train_test_split_1.json)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="assets/raw/dtu",
        help="Path to the DTU data directory",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory for the scene data"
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
        help="Center-crop every image to its largest contained square before "
        "DUSt3R; intrinsics and submission masks are shifted/cropped accordingly.",
    )
    parser.add_argument(
        "--square_size",
        type=int,
        default=None,
        help="When set with --square_crop, resize each cropped square to this "
        "many pixels per side; intrinsics and masks are scaled accordingly.",
    )
    parser.add_argument(
        "--submission_masks_dir",
        type=str,
        default=None,
        help="Root of official DTU submission (idr) foreground-object masks "
        "(layout: <dir>/<scene>/<tid:03d>.png). When set, each computed "
        "covisibility mask is intersected (logical AND) with the object mask "
        "so the saved canonical mask is `covisible AND object` (DTU protocol).",
    )
    parser.add_argument(
        "--dust3r_model_path",
        type=str,
        help="Path to DUSt3R model for visibility mask computation",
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
    dust3r_group.add_argument(
        "--save_ply",
        action="store_true",
        help="Save DUSt3R point cloud as PLY file.",
    )
    # Camera source selection
    parser.add_argument(
        "--camera_source",
        type=str,
        choices=["gt", "dust3r"],
        default="dust3r",
        help="Choose camera source for both intrinsics and poses: 'gt' (dataset) or 'dust3r' (estimated).",
    )

    return parser.parse_args()


def extract_camera_params(
    cameras: np.ndarray, image_size: Tuple[int, int]
) -> Tuple[float, float, float, float, np.ndarray]:
    """
    Extract camera parameters from camera data.
    
    Args:
        cameras: Camera parameters array (num_cameras, 18)
        image_size: (height, width) of images
    
    Returns:
        Tuple of (fx, fy, cx, cy, extrinsics_w2c)
    """
    h, w = image_size
    
    # Convert to torch tensors for easier manipulation
    poses = torch.from_numpy(cameras)
    b, _ = poses.shape
    
    # Extract intrinsics (first 4 parameters: fx, fy, cx, cy as normalized values)
    fx, fy, cx, cy = poses[:, :4].T
    
    # Convert normalized coordinates to pixel coordinates
    fx *= w
    fy *= h
    cx *= w
    cy *= h
    
    # Use first camera's intrinsics (assuming all cameras have same intrinsics)
    fx_val = fx[0].item()
    fy_val = fy[0].item()
    cx_val = cx[0].item()
    cy_val = cy[0].item()
    
    # Extract extrinsics (pose parameters from indices 6 onwards)
    w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
    if poses.shape[1] >= 18:  # Ensure we have enough parameters for 3x4 pose matrix
        w2c[:, :3] = rearrange(poses[:, 6:18], "b (h w) -> b h w", h=3, w=4)
    
    # Convert to numpy
    extrinsics_w2c = w2c.numpy()
    
    return fx_val, fy_val, cx_val, cy_val, extrinsics_w2c


def save_images_as_png(
    images: List[np.ndarray], output_dir: Path, original_ids: List[int]
) -> List[str]:
    """
    Save images as PNG files using provided original IDs for filenames.

    Args:
        images: List of image arrays (already filtered to match `original_ids` order)
        output_dir: Directory to save images
        original_ids: Original IDs to use as filenames (e.g., frame indices)

    Returns:
        List of saved image file paths (as strings)
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True, parents=True)

    image_files: List[str] = []
    for idx, original_id in enumerate(original_ids):
        if idx < len(images):
            img = Image.fromarray(images[idx])
            image_path = images_dir / f"{original_id:06d}.png"
            img.save(image_path)
            image_files.append(str(image_path))

    return image_files


def _build_id_to_path_map(image_files: List[str]) -> Dict[int, Path]:
    """Map numeric IDs back to image file paths."""
    id_to_file: Dict[int, Path] = {}
    for file_path in image_files:
        path_obj = Path(file_path)
        stem = path_obj.stem
        try:
            image_id = int(stem.split("_")[1]) if "_" in stem else int(stem)
            id_to_file[image_id] = path_obj
        except ValueError:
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


def load_submission_mask(
    submission_dir: Path,
    scene_id: str,
    tid: int,
    target_hw: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Load an official DTU submission (idr) foreground mask for one frame.

    Processed to mirror ``extract_dtu_submission_masks.py`` exactly: convert to
    grayscale, threshold ``> 127``, center-crop to 1280x1024 when large enough,
    then NEAREST-resize to ``target_hw`` (H, W).

    Returns a bool array of shape ``target_hw`` (True = foreground/object), or
    None if the source mask file does not exist.
    """
    candidates = [
        submission_dir / scene_id / f"{tid:03d}.png",
        submission_dir / scene_id / "mask" / f"{tid:03d}.png",
    ]
    src = next((c for c in candidates if c.exists()), None)
    if src is None:
        return None
    with Image.open(src) as im:
        sub = np.array(im.convert("L"))
    sub_bin = sub > 127
    h, w = sub_bin.shape
    if w >= 1280 and h >= 1024:
        left = (w - 1280) // 2
        top = (h - 1024) // 2
        sub_bin = sub_bin[top:top + 1024, left:left + 1280]
    target_h, target_w = target_hw
    sub_bin = cv2.resize(
        sub_bin.astype(np.uint8), (target_w, target_h),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    return sub_bin


def process_scene(
    json_file: str,
    data_dir: str,
    output_dir: str,
    is_save_transforms: bool = False,
    compute_visibility_masks: bool = False,
    dust3r_model_path: str = None,
    image_size: int = 512,
    pixel_threshold: int = 100,
    rel_depth_threshold: float = 0.4,
    submission_masks_dir: Optional[str] = None,
    model: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
    args=None,
):
    """
    Process a single DTU scene using TorchDataReader.
    
    Args:
        json_file: Path to the train/test split JSON file
        data_dir: Path to the DTU data directory
        output_dir: Output directory for COLMAP structure
    """
    # Parse scene ID from JSON file path
    json_path = Path(json_file)
    scene_id = json_path.stem

    # Load JSON configuration
    with open(json_file, "r") as f:
        split_data = json.load(f)

    train_ids = split_data.get("train_ids", [])
    test_ids = split_data.get("test_ids", [])
    all_ids = sorted(set(train_ids + test_ids))

    print(f"Processing DTU scene {scene_id} with {len(all_ids)} images")
    print(f"Train IDs: {train_ids}")
    print(f"Test IDs: {test_ids}")

    # Load scene data using TorchDataReader
    try:
        torch_reader = TorchDataReader(data_dir)
        # DTU index may use scene_id with "_train" suffix
        scene_key = f"{scene_id}_train"
        images, cameras, _ = torch_reader.load_scene_images_and_cameras(scene_key)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Create output directory structure
    scene_output_dir = Path(output_dir) / scene_id
    _, sparse_0_path, _ = init_filestructure(scene_output_dir)

    # Filter images and cameras based on JSON IDs
    filtered_images, filtered_cameras = torch_reader.filter_data_by_indices(
        images, cameras, all_ids
    )

    # Optional: center-square crop (must run before DUSt3R / mask logic).
    pre_crop_image_size = filtered_images[0].shape[:2] if filtered_images else (0, 0)
    crop_off_y = crop_off_x = 0
    crop_s = None
    if getattr(args, "square_crop", False) and filtered_images:
        filtered_images, crop_s, crop_off_y, crop_off_x = center_square_crop_images(
            filtered_images, getattr(args, "square_size", None)
        )

    # Save images as PNG using original IDs
    image_files = save_images_as_png(filtered_images, scene_output_dir, all_ids)

    id_to_path = {
        int(Path(p).stem): Path(p)
        for p in image_files
        if Path(p).stem.isdigit()
    }

    train_paths = [str(id_to_path[id]) for id in train_ids if id in id_to_path]
    assert len(train_paths) == 1, "Only support one train image for now"
    shutil.copy(train_paths[0], scene_output_dir / "train.png")

    # Extract camera parameters
    if len(filtered_images) > 0:
        orig_image_size = filtered_images[0].shape[:2]  # (H, W) — post-crop when enabled
        fx, fy, cx, cy, extrinsics_w2c = extract_camera_params(
            filtered_cameras, pre_crop_image_size
        )
        fx, fy, cx, cy = shift_principal_point(fx, fy, cx, cy, crop_off_x, crop_off_y)
        # When the cropped square was resized, scale the GT intrinsics to match.
        square_size = getattr(args, "square_size", None)
        if square_size and crop_s:
            scale = square_size / crop_s
            fx, fy, cx, cy = fx * scale, fy * scale, cx * scale, cy * scale

        # Run DUSt3R if requested to estimate camera parameters or needed for masks
        need_dust3r_cameras = (args.camera_source == "dust3r")
        depth_result = None
        if compute_visibility_masks or need_dust3r_cameras:
            if model is None or device is None:
                raise ValueError(
                    "DUSt3R model and device must be provided for depth/camera estimation"
                )

            if need_dust3r_cameras:
                # Blind estimation of cameras and depth
                depth_result = estimate_depth_with_dust3r_blind(
                    image_paths=[Path(p) for p in image_files],
                    model=model,
                    device=device,
                    args=args,
                    verbose=True,
                    save_ply=args.save_ply,
                )
            else:
                # Known cameras, depth only
                image_entries: List[ImageEntry] = []
                for i, (img_path, w2c) in enumerate(zip(image_files, extrinsics_w2c)):
                    image_entries.append(
                        ImageEntry(
                            index=all_ids[i],
                            relative_image_path=Path(img_path).relative_to(scene_output_dir),
                            image_path=Path(img_path),
                            w2c=w2c,
                            intrinsics=(fx, fy, cx, cy),
                        )
                    )
                depth_result = estimate_depth_with_dust3r(
                    image_entries=image_entries,
                    model=model,
                    device=device,
                    args=args,
                    verbose=True,
                )

            if not depth_result.depthmaps:
                logger.error("Failed to compute DUSt3R outputs; aborting scene processing.")
                return

            # Save depth maps when computed (for reuse by masks or later steps)
            relative_paths = [Path(p).relative_to(scene_output_dir) for p in image_files]
            depth_cache = depth_result_to_cache(depth_result, relative_paths)
            depth_root = save_depth_cache(depth_cache, scene_output_dir, args.depth_dir_name)
            logger.info("Saved DUSt3R depth maps to %s", depth_root)

        # Choose final intrinsics/poses from GT vs DUSt3R per flags
        if depth_result and depth_result.intrinsics and args.camera_source == "dust3r":
            K0 = depth_result.intrinsics[0]
            fx_final, fy_final, cx_final, cy_final = (
                float(K0[0, 0]),
                float(K0[1, 1]),
                float(K0[0, 2]),
                float(K0[1, 2]),
            )

            s_y, s_x = orig_image_size
            s_y /= depth_result.size[0]
            s_x /= depth_result.size[1]

            fx_final = fx_final * s_x
            fy_final = fy_final * s_y
            cx_final = cx_final * s_x
            cy_final = cy_final * s_y
        else:
            fx_final, fy_final, cx_final, cy_final = fx, fy, cx, cy

        if depth_result and depth_result.w2c_matrices and args.camera_source == "dust3r":
            extrinsics_w2c_final = np.stack(depth_result.w2c_matrices)
        else:
            extrinsics_w2c_final = extrinsics_w2c

        # Save camera parameters in COLMAP format
        save_intrinsics(sparse_0_path, orig_image_size, fx_final, fy_final, cx_final, cy_final)
        save_extrinsic(sparse_0_path, extrinsics_w2c_final, image_files)
        save_points3D(sparse_0_path)

        # Save transforms.json if requested
        if is_save_transforms:
            transforms_data = colmap_to_transforms(
                extrinsics_w2c_final,
                image_files,
                orig_image_size,
                (fx_final, fy_final, cx_final, cy_final),
            )
            save_transforms(scene_output_dir / "transforms.json", transforms_data)

        shutil.copy(json_file, scene_output_dir / "train_test_split.json")

        # Compute visibility masks if requested
        if compute_visibility_masks:
            print(f"Computing visibility masks for scene {scene_id}...")

            # Create a mapping from ID to image file path

            train_paths = [str(id_to_path[id]) for id in train_ids if id in id_to_path]
            test_paths = [str(id_to_path[id]) for id in test_ids if id in id_to_path]

            if not train_paths or not test_paths:
                print("Warning: Unable to compute masks because train/test paths are incomplete")
            else:
                masks_dir = scene_output_dir / "masks"
                masks_dir.mkdir(exist_ok=True)
                viz_dir = masks_dir / "individual_views"
                viz_dir.mkdir(exist_ok=True)

                if model is None or device is None:
                    raise ValueError(
                        "DUSt3R model and device must be provided for --compute_visibility_masks"
                    )

                # Reuse previously computed depth_result/depth_cache
                if depth_result is None or not depth_result.depthmaps:
                    logger.error(
                        "Depth maps not available for mask generation; this should not happen."
                    )
                    return
                relative_paths = [Path(p).relative_to(scene_output_dir) for p in image_files]
                depth_cache = depth_result_to_cache(depth_result, relative_paths)

                logger.info("Generating co-visibility masks...")

                checker = GeometricConsistency(
                    pixel_threshold=pixel_threshold,
                    rel_depth_threshold=rel_depth_threshold,
                )

                for i, test_path in enumerate(test_paths):
                    test_id = test_ids[i]
                    test_extrinsics = extrinsics_w2c_final[all_ids.index(test_id)]
                    K_test = checker.intrinsics_from_params(
                        fx_final, fy_final, cx_final, cy_final
                    )

                    test_rel_path = Path(test_path).relative_to(scene_output_dir).as_posix()
                    test_depth = depth_cache.get(test_rel_path)
                    if test_depth is None:
                        logger.warning(
                            "Could not find depth for test image %s; skipping.",
                            test_rel_path,
                        )
                        continue

                    aggregated_mask = np.zeros(orig_image_size, dtype=bool)

                    for j, train_path in enumerate(train_paths):
                        train_id = train_ids[j]
                        train_extrinsics = extrinsics_w2c_final[all_ids.index(train_id)]
                        K_train = checker.intrinsics_from_params(
                            fx_final, fy_final, cx_final, cy_final
                        )

                        train_rel_path = Path(train_path).relative_to(
                            scene_output_dir
                        ).as_posix()
                        train_depth = depth_cache.get(train_rel_path)
                        if train_depth is None:
                            logger.warning(
                                "Could not find depth for train image %s; skipping pair.",
                                train_rel_path,
                            )
                            continue

                        test_depth = cv2.resize(test_depth, (orig_image_size[1], orig_image_size[0]), interpolation=cv2.INTER_LINEAR)
                        train_depth = cv2.resize(train_depth, (orig_image_size[1], orig_image_size[0]), interpolation=cv2.INTER_LINEAR)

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
                        test_rgb = Image.open(test_path).convert("RGB")
                        train_rgb = Image.open(train_path).convert("RGB")

                        h, w = test_depth.shape
                        test_rgb = test_rgb.resize((w, h), Image.BILINEAR)
                        train_rgb = train_rgb.resize((w, h), Image.BILINEAR)

                        # Save visualization of individual pair mask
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

                    # Intersect with the official DTU submission (object) mask so
                    # the saved canonical mask is `covisible AND object`, matching
                    # the DTU evaluation protocol. Frames lacking a submission mask
                    # are dropped (no mask written), mirroring the old
                    # extract_dtu_submission_masks.py behavior.
                    if submission_masks_dir is not None:
                        # Load at the pre-crop frame so we can apply the same
                        # center-square crop as the photos before intersecting.
                        sub_mask_target = (
                            pre_crop_image_size
                            if getattr(args, "square_crop", False)
                            else orig_image_size
                        )
                        sub_mask = load_submission_mask(
                            Path(submission_masks_dir),
                            scene_id,
                            test_id,
                            sub_mask_target,
                        )
                        if sub_mask is not None and getattr(args, "square_crop", False):
                            ph, pw = pre_crop_image_size
                            s, off_y, off_x = square_crop_geometry(ph, pw)
                            sub_mask = sub_mask[off_y:off_y + s, off_x:off_x + s]
                            # Match the (possibly resized) image / covisible-mask size.
                            if sub_mask.shape[:2] != orig_image_size:
                                sub_mask = cv2.resize(
                                    sub_mask.astype(np.uint8),
                                    (orig_image_size[1], orig_image_size[0]),
                                    interpolation=cv2.INTER_NEAREST,
                                ).astype(bool)
                        if sub_mask is None:
                            logger.warning(
                                "No submission mask for scene %s test %s; "
                                "skipping (view dropped).",
                                scene_id,
                                test_id,
                            )
                            continue
                        aggregated_mask = np.logical_and(aggregated_mask, sub_mask)

                    # Save aggregated mask for the test image
                    final_mask_img = Image.fromarray(
                        (aggregated_mask * 255).astype(np.uint8)
                    )
                    mask_path = masks_dir / f"{test_id:06d}_mask.png"
                    final_mask_img.save(mask_path)
                    logger.info(
                        "Saved aggregated mask for test image %s to %s",
                        test_id,
                        mask_path,
                    )

                print(f"Visibility masks saved to: {masks_dir}")

        print(
            f"Saved {len(filtered_images)} images and camera parameters for scene {scene_id}"
        )
        print(f"Output directory: {scene_output_dir}")
    else:
        print(f"No images found for scene {scene_id}")


def main():
    args = parse_args()

    if not Path(args.json_file).exists():
        print(f"Error: JSON file not found: {args.json_file}")
        sys.exit(1)

    if not Path(args.data_dir).exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        sys.exit(1)

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    model, device = None, None
    if args.compute_visibility_masks or args.camera_source == "dust3r":
        device_str = (
            args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        device = torch.device(device_str)
        logger.info("Using device: %s", device)

        model = load_model(args.dust3r_model_path, device=device)
        model.eval()

    # Process the scene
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
        args.submission_masks_dir,
        model,
        device,
        args,
    )


if __name__ == "__main__":
    main()
