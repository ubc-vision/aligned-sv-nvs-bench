# Stage 2: canonical scene + video-diffusion clip -> pseudo scene (DUSt3R sparse/0).
import argparse
import os
import shutil
from typing import Union
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import cv2
import torch
from types import SimpleNamespace

from src.data.utils.visibility_mask_utils import load_model
from src.data.utils.dust3r_depth import estimate_depth_with_dust3r_blind, Dust3RDepthResult
from src.data.utils.sfm_utils import save_intrinsics, save_extrinsic, save_points3D
from src.data.utils.colmap_utils import (
    Camera as ColmapCamera,
    Image as ColmapImage,
    write_cameras_text,
    write_cameras_binary,
    write_images_text,
    write_images_binary,
)

try:
    torch.serialization.add_safe_globals([argparse.Namespace])
except:
    pass


def write_colmap_model(cameras, images, sparse_dir: Path) -> None:
    """Persist COLMAP cameras and images along with empty points3D files."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_text(cameras, sparse_dir / "cameras.txt")
    write_cameras_binary(cameras, sparse_dir / "cameras.bin")
    write_images_text(images, sparse_dir / "images.txt")
    write_images_binary(images, sparse_dir / "images.bin")
    save_points3D(sparse_dir, {})

def parse_unified_dataset(unified_dataset_path, output_path, video_path, dust3r_model_path=None, args=None):
    """
    Parse unified dataset format and extract test components only.
    
    Args:
        unified_dataset_path: Path to the unified dataset
        output_path: Path to save the extracted test components
        video_path: Path of the extracted test videos
        dust3r_model_path: Path to dust3r model checkpoint (optional)
        args: Namespace with dust3r parameters (optional)
    """
    is_video_extraction = video_path is not None

    unified_path = Path(unified_dataset_path)
    output_path = Path(output_path)
    if is_video_extraction:
        video_path = Path(video_path)

    need_resize = not (args.target_height is None or args.target_width is None)

    # Find all scene folders
    scene_folders = sorted(f for f in unified_path.iterdir() if f.is_dir())
    scene_filter = getattr(args, "scene", None)
    if scene_filter:
        wanted = set(scene_filter)
        scene_folders = [f for f in scene_folders if f.name in wanted]
        missing = wanted - {f.name for f in scene_folders}
        if missing:
            raise SystemExit(f"Requested scenes not found under {unified_path}: {sorted(missing)}")
    
    for scene_folder in tqdm(scene_folders, desc="Processing scenes"):
        scene_name = scene_folder.name
        
        # Check if train_test_split.json exists
        split_file = scene_folder / "train_test_split.json"
        if not split_file.exists():
            print(f"Warning: train_test_split.json not found in {scene_folder}")
            continue
            
        # Load train/test split
        with open(split_file, 'r') as f:
            split_data = json.load(f)

        train_ids = split_data.get("train_ids", [])
        test_ids = split_data.get("test_ids", [])
        if not test_ids:
            print(f"Warning: No test IDs found in {scene_folder}")
            continue
            
        scene_output = output_path / scene_name
        scene_output.mkdir(parents=True, exist_ok=True)

        scene_images_dir = scene_output / "images"
        scene_images_dir.mkdir(exist_ok=True)

        sparse_dir = scene_output / "sparse"
        sparse_dir.mkdir(exist_ok=True)

        train_sparse_dir = sparse_dir / args.sparse_subdir
        test_sparse_dir = sparse_dir / "1"

        # Process test images into shared images directory
        test_image_name_map: dict[int, str] = {}
        images_dir = scene_folder / "images"
        if images_dir.exists():
            image_files = [
                f for f in images_dir.glob("*")
                if f.is_file() and f.suffix.lower() in ['.png', '.jpg', '.jpeg']
            ]
            image_dict = {natural_key(p): p for p in sorted(image_files, key=natural_key)}

            for test_id in sorted(test_ids):
                img_file = image_dict.get(test_id)
                if img_file is None:
                    continue
                new_name = f"1_{test_id:06d}.png"
                dest_path = scene_images_dir / new_name
                if need_resize:
                    img = Image.open(img_file)
                    img = img.resize((args.target_width, args.target_height), Image.Resampling.BILINEAR)
                    img.save(dest_path)
                else:
                    shutil.copy2(img_file, dest_path)
                test_image_name_map[test_id] = new_name

            for train_id in sorted(train_ids):
                # This is intentional
                test_image_name_map[train_id] = f"1_{train_id:06d}.png" # placeholder who shouldn't exist

        # Process test cameras into sparse/1 COLMAP model
        sparse_source_dir = scene_folder / "sparse" / "0"
        # Without sparse/1 the trainer finds no test views, so fail loudly.
        if not (sparse_source_dir / "cameras.txt").exists():
            raise SystemExit(f"Canonical cameras not found: {sparse_source_dir} (re-run build_canonical)")
        if sparse_source_dir.exists():
            cameras_file = sparse_source_dir / "cameras.txt"
            images_file = sparse_source_dir / "images.txt"

            if cameras_file.exists() and images_file.exists() and test_image_name_map:
                cameras = parse_cameras_file(cameras_file, args.target_height, args.target_width)
                test_camera_entries, used_camera_ids = parse_test_cameras(
                    images_file, cameras, train_ids, test_ids, test_image_name_map
                )

                if test_camera_entries:
                    cameras_dict = {
                        cam_id: ColmapCamera(
                            id=cam_id,
                            model=cam_info["model"],
                            width=cam_info["width"],
                            height=cam_info["height"],
                            params=np.array(cam_info["params"], dtype=np.float64),
                        )
                        for cam_id, cam_info in cameras.items()
                        if cam_id in used_camera_ids
                    }

                    images_dict = {
                        idx: ColmapImage(
                            id=idx,
                            qvec=entry["qvec"],
                            tvec=entry["tvec"],
                            camera_id=entry["camera_id"],
                            name=entry["name"],
                            xys=np.empty((0, 2), dtype=np.float64),
                            point3D_ids=np.empty((0,), dtype=int),
                        )
                        for idx, entry in enumerate(test_camera_entries, start=1)
                    }

                    write_colmap_model(cameras_dict, images_dict, test_sparse_dir)

        # Process test masks into "covisible"
        masks_dir = scene_folder / "masks"
        if masks_dir.exists():
            test_covisible_dir = scene_output / "test_covisible"
            test_covisible_dir.mkdir(exist_ok=True)
            
            # Get all mask files and sort them naturally
            mask_files = [f for f in masks_dir.glob("*") 
                         if f.is_file() and f.suffix.lower() == '.png']
            mask_dict = {natural_key(p): p for p in sorted(mask_files, key=natural_key)}

            for test_id in test_ids:
                # Look for mask files with this ID
                mask_file = mask_dict.get(test_id, None)
                if mask_file:
                    # Resize mask to match the corresponding image size
                    img_file = image_dict.get(test_id)
                    if img_file:
                        img = Image.open(img_file)
                        img_size = img.size
                        mask = Image.open(mask_file)
                        mask_resized = mask.resize(img_size, Image.Resampling.NEAREST)
                        new_name = f"1_{mask_file.stem}.png"
                        mask_resized.save(test_covisible_dir / new_name)

        if not is_video_extraction:
            continue
        

        # The following is the extraction of the generated video: one clip per scene,
        # <video_path>/<scene>.mp4 (the exact clip behind the paper's pseudo scene).
        video_file = video_path / f"{scene_name}.mp4"
        if not video_file.exists():
            raise SystemExit(f"Video not found for scene {scene_name}: {video_file}")
        extract_video_frames(video_file, scene_images_dir, args.target_height, args.target_width, args.bg_mask)

        train_sparse_dir.mkdir(parents=True, exist_ok=True)

        # Run dust3r to get camera poses
        run_dust3r_and_save_poses(scene_images_dir, train_sparse_dir, dust3r_model_path, args)

def natural_key(p: Union[Path, str]) -> int:
    """Sort using a natural key so that, e.g., 2 < 10 for names like frame_2.png"""
    import re
    if isinstance(p, str):
        p = Path(p)
    s = p.stem
    parts = re.split(r"(\d+)", s)
    return next((int(t) for t in parts if t.isdigit()), -1)

def parse_cameras_file(cameras_file, target_height=None, target_width=None):
    """Parse COLMAP cameras.txt file."""
    cameras = {}

    is_resize = not (target_height is None or target_width is None)
    with open(cameras_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 8:
                camera_id, model, width, height, fx, fy, cx, cy = parts[:8]
                width, height, fx, fy, cx, cy = map(float, [width, height, fx, fy, cx, cy])
                if is_resize:
                    fx = float(fx) * target_width / width
                    fy = float(fy) * target_height / height
                    cx = float(cx) * target_width / width
                    cy = float(cy) * target_height / height
                    width = target_width
                    height = target_height

                cameras[int(camera_id)] = {
                    "model": model,
                    "width": int(width),
                    "height": int(height),
                    "params": [float(fx), float(fy), float(cx), float(cy)]
                }
    
    return cameras

def parse_test_cameras(images_file, cameras, train_ids, test_ids, id_to_filename):
    """Extract test camera poses and associate them with renamed images."""
    entries = []
    used_camera_ids: set[int] = set()

    with open(images_file, 'r') as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith('#') or not line.strip():
                continue

            parts = line.strip().split()
            if len(parts) < 10:
                continue

            # Skip following line containing 2D observations (may be empty)
            _ = f.readline()

            img_camera_id = int(parts[8])
            image_name = parts[9]
            frame_num = natural_key(image_name)

            if frame_num not in test_ids and frame_num not in train_ids:
                continue

            new_name = id_to_filename.get(frame_num)
            if new_name is None:
                continue

            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])

            entries.append({
                "camera_id": img_camera_id,
                "qvec": np.array([qw, qx, qy, qz], dtype=np.float64),
                "tvec": np.array([tx, ty, tz], dtype=np.float64),
                "name": new_name,
            })
            used_camera_ids.add(img_camera_id)

    return entries, used_camera_ids

def extract_video_frames(video_file: Path | None, output_dir: Path, target_height=None, target_width=None, bg_mask=False):
    """
    Extract frames from a video file and save them as images.
    
    Args:
        video_file: Path to the video file
        output_dir: Directory to save extracted frames
    """
    if video_file is None or not video_file.exists():
        print(f"Warning: Video file not found: {video_file}")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(str(video_file))
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_file}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Extracting frames from {video_file.name}: {total_frames} frames at {fps:.2f} FPS")
    
    frame_count = 0
    
    with tqdm(total=total_frames, desc=f"Extracting {video_file.name}") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Save frame as PNG
            frame_filename = f"0_{frame_count:06d}.png"
            frame_path = output_dir / frame_filename
            
            # Convert to PIL Image and save
            pil_image = Image.fromarray(frame_rgb)
            if target_width is not None and target_height is not None:
                pil_image = pil_image.resize((target_width, target_height), Image.Resampling.BILINEAR)
            pil_image.save(frame_path)


            def black_bg_line_to_edge_mask(pil_img, tol=0):
                img_hw3 = np.array(pil_img)
                dark = (img_hw3 <= tol).all(axis=2)
                left  = np.cumprod(dark, axis=1).astype(bool)
                right = np.cumprod(dark[:, ::-1], axis=1)[:, ::-1].astype(bool)
                up    = np.cumprod(dark, axis=0).astype(bool)
                down  = np.cumprod(dark[::-1, :], axis=0)[::-1, :].astype(bool)
                mask = dark & (left | right | up | down)
                return Image.fromarray((mask.astype(np.uint8) * 255), mode="L") 
            if bg_mask:
                mask_image = black_bg_line_to_edge_mask(pil_image, 15)

                mask_filename = f"0_{frame_count:06d}_mask.png"
                mask_path = output_dir / mask_filename
                mask_image.save(mask_path)

            frame_count += 1
            pbar.update(1)
    
    cap.release()
    print(f"Extracted {frame_count} frames to {output_dir}")


def _save_raw_dust3r_outputs(scene, image_files, result: "Dust3RDepthResult", sparse_output_dir: Path) -> None:
    """Save DUSt3R outputs under sparse_output_dir/raw_dust3r/.

    Files written:
        pointmaps.npy  (N, H, W, 3) float32  – 3-D point per pixel in world space
        depths.npy     (N, H, W)    float32  – DUSt3R depth maps
        conf.npy       (N, H, W)    float32  – per-pixel confidence
        extrinsics.npy (N, 4, 4)   float32  – w2c matrices
        intrinsics.npy (N, 3, 3)   float32  – pinhole K matrices (DUSt3R resolution)
        valid_masks.npy      (N, H, W) bool  – pixels with finite, positive depth
        ff_predicted_masks.npy (N, H, W) bool – DUSt3R confidence mask (conf > min_conf_thr)
        images.npy           (N, H, W, 3) uint8 – RGB frames at DUSt3R resolution
    """
    import torch

    raw_dir = sparse_output_dir / "raw_dust3r"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # --- pointmaps (world-space 3-D points) ---
    pts3d = scene.get_pts3d()  # list of (H*W, 3) or (H, W, 3) tensors
    # Honor result length: single-image mode slices result to 1 frame even
    # though the scene holds the duplicated self-pair (2 frames).
    N = len(result.depthmaps)
    # Determine H, W from the first depthmap
    H, W = result.depthmaps[0].shape[:2]

    pointmaps_np = np.zeros((N, H, W, 3), dtype=np.float32)
    for i in range(N):
        pts = pts3d[i]
        if isinstance(pts, torch.Tensor):
            pts = pts.detach().cpu().numpy()
        pts = pts.reshape(H, W, 3)
        pointmaps_np[i] = pts.astype(np.float32)

    # --- confidence ---
    confs = scene.im_conf  # list of (H, W) tensors
    conf_np = np.zeros((N, H, W), dtype=np.float32)
    for i in range(N):
        c = confs[i]
        if isinstance(c, torch.Tensor):
            c = c.detach().cpu().numpy()
        conf_np[i] = c.astype(np.float32)

    # --- depths ---
    depths_np = np.stack([d.astype(np.float32) for d in result.depthmaps])  # (N, H, W)

    # --- extrinsics / intrinsics ---
    extrinsics_np = np.stack(result.w2c_matrices).astype(np.float32)   # (N, 4, 4)
    intrinsics_np = np.stack(result.intrinsics).astype(np.float32)     # (N, 3, 3)

    # --- valid masks (geometric validity: finite, positive depth) ---
    valid_masks = np.isfinite(depths_np) & (depths_np > 0)             # (N, H, W) bool

    # --- ff_predicted_masks (DUSt3R confidence mask: conf > min_conf_thr) ---
    conf_masks = scene.get_masks()  # list of (H, W) bool tensors
    ff_predicted_masks_np = np.zeros((N, H, W), dtype=bool)
    for i in range(N):
        m = conf_masks[i]
        if isinstance(m, __import__("torch").Tensor):
            m = m.detach().cpu().numpy()
        ff_predicted_masks_np[i] = m.reshape(H, W)

    # --- images at DUSt3R resolution ---
    images_np = np.zeros((N, H, W, 3), dtype=np.uint8)
    for i, img_path in enumerate(image_files):
        img = np.array(Image.open(img_path).convert("RGB").resize((W, H), Image.Resampling.BILINEAR))
        images_np[i] = img

    arrays = {
        "pointmaps.npy": pointmaps_np,
        "depths.npy": depths_np,
        "conf.npy": conf_np,
        "extrinsics.npy": extrinsics_np,
        "intrinsics.npy": intrinsics_np,
        "valid_masks.npy": valid_masks,
        "ff_predicted_masks.npy": ff_predicted_masks_np,
        "images.npy": images_np,
    }
    for fname, arr in arrays.items():
        np.save(raw_dir / fname, arr)

    print(f"Saved raw DUSt3R outputs ({N} frames) → {raw_dir}")


def run_dust3r_and_save_poses(images_dir: Path, sparse_output_dir: Path, model_path: str = None, args=None):
    """
    Run dust3r on extracted frames and save camera poses.
    
    Args:
        images_dir: Directory containing extracted frames
        sparse_output_dir: Directory to save COLMAP sparse model (sparse/0)
        model_path: Path to dust3r model checkpoint (default: None, uses default checkpoint)
        args: Namespace with dust3r parameters (scene_graph, dust3r_batch_size, etc.)
    """
    # Load all images
    image_files = sorted([f for f in images_dir.glob("0_*.png") if f.is_file() and "_mask" not in f.name])
    bg_mask_files = None
    if args.bg_mask:
        bg_mask_files = sorted([f for f in images_dir.glob("0_*_mask.png") if f.is_file()])

    if not image_files:
        print(f"Warning: No images found in {images_dir}")
        return
    
    print(f"Running dust3r on {len(image_files)} frames...")
    
    # Setup device and load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading dust3r model...")
    model = load_model(model_path, device)
    
    # Create args namespace with dust3r parameters if not provided
    if args is None:
        args = SimpleNamespace(
            scene_graph='complete',
            dust3r_batch_size=1,
            dust3r_min_confidence=3.0,
            dust3r_iterations=300,
            dust3r_lr=0.01,
            dust3r_schedule='cosine',
        )
    
    # Run dust3r blind estimation (no known poses)
    save_raw = getattr(args, "save_raw", False)
    print("Running dust3r inference and global alignment...")
    ret = estimate_depth_with_dust3r_blind(
        image_paths=image_files,
        model=model,
        device=device,
        args=args,
        verbose=True,
        save_ply=True,
        ply_path=sparse_output_dir / "points3D.ply",
        bg_mask_path=bg_mask_files,
        return_scene=save_raw,
    )
    if save_raw:
        result, scene = ret
    else:
        result = ret

    if not result.depthmaps:
        print(f"Error: Dust3r failed to estimate cameras")
        return

    # Get original image size
    first_img = Image.open(image_files[0])
    orig_w, orig_h = first_img.size
    dust3r_h, dust3r_w = result.size

    # Scale factors to convert dust3r intrinsics to original image size
    scale_x = orig_w / dust3r_w
    scale_y = orig_h / dust3r_h

    # Save each camera
    scaled_intrinsics = None
    extrinsics_w2c: list[np.ndarray] = []
    depths_list: list[np.ndarray] = []
    for idx, img_file in enumerate(tqdm(image_files, desc="Saving cameras")):
        # Get camera parameters
        K = result.intrinsics[idx]  # 3x3 intrinsics matrix
        w2c = result.w2c_matrices[idx]  # 4x4 world-to-camera matrix

        # Extract intrinsics (scaled to original image size)
        fx = float(K[0, 0]) * scale_x
        fy = float(K[1, 1]) * scale_y
        cx = float(K[0, 2]) * scale_x
        cy = float(K[1, 2]) * scale_y

        if scaled_intrinsics is None:
            scaled_intrinsics = (fx, fy, cx, cy)

        extrinsics_w2c.append(w2c)

        depth = result.depthmaps[idx]

        if isinstance(depth, torch.Tensor):
            depth = depth.detach().cpu().numpy()
        depth_resized = cv2.resize(depth.astype(np.float32), (int(orig_w), int(orig_h)), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        depths_list.append(depth_resized)
    np.save(sparse_output_dir / "depths.npy", np.stack(depths_list))
    print(f"Saved depths to {sparse_output_dir / 'depths.npy'}")

    if scaled_intrinsics is None:
        print("Warning: Unable to determine DUSt3R intrinsics.")
        return

    save_intrinsics(sparse_output_dir, (int(orig_h), int(orig_w)), *scaled_intrinsics)
    save_extrinsic(sparse_output_dir, extrinsics_w2c, [str(p) for p in image_files])
    save_points3D(sparse_output_dir, {})

    print(f"Saved {len(image_files)} camera poses to {sparse_output_dir}")

    # Save raw DUSt3R outputs (training initializes from these point maps)
    if save_raw:
        _save_raw_dust3r_outputs(
            scene=scene,
            image_files=image_files,
            result=result,
            sparse_output_dir=sparse_output_dir,
        )

if __name__ == "__main__":
    # example usage: python -m src.data.datasets.video.extract_to_dust3r --unified_dataset_path assets/data/canonical/re10k --output_path assets/data/pseudo/re10k --video_path assets/videos/re10k --target_height 360 --target_width 640
    # Configuration
    parser = argparse.ArgumentParser()
    parser.add_argument("--unified_dataset_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--dust3r_model_path", type=str, default=None,
                        help="Path to dust3r model checkpoint (default: $DUST3R_CHECKPOINT, else "
                             "assets/raw/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth)")
    parser.add_argument("--bg_mask", action="store_true", help="Enable masking for DTU")

    # DUSt3R options
    dust3r_group = parser.add_argument_group("DUSt3R Options")
    dust3r_group.add_argument("--scene_graph", type=str, default="oneref-0", help="Scene graph strategy for DUSt3R pairing")
    dust3r_group.add_argument("--dust3r_batch_size", type=int, default=1, help="Batch size for DUSt3R inference")
    dust3r_group.add_argument("--dust3r_min_confidence", type=float, default=3.0, help="Minimum confidence threshold for DUSt3R")
    dust3r_group.add_argument("--dust3r_iterations", type=int, default=300, help="Number of global alignment iterations")
    dust3r_group.add_argument("--dust3r_lr", type=float, default=0.01, help="Learning rate for DUSt3R global alignment")
    dust3r_group.add_argument("--dust3r_schedule", type=str, default="cosine", choices=["cosine", "linear"], help="LR schedule for DUSt3R alignment")

    # video extraction options
    parser.add_argument("--target_height", type=int, default=None, help="Target height for video extraction")
    parser.add_argument("--target_width", type=int, default=None, help="Target width for video extraction")
    parser.add_argument("--sparse_subdir", type=str, default="0",
                        help="Subdirectory under sparse/ for DUSt3R train cameras (default: 0).")
    parser.add_argument("--scene", type=str, nargs="+", default=None,
                        help="If set, only process scenes with these names (must exist under --unified_dataset_path).")
    parser.add_argument("--save_raw", action=argparse.BooleanOptionalAction, default=True,
                        help="Save raw DUSt3R outputs (pointmaps, conf, masks, images) under "
                             "sparse/<subdir>/raw_dust3r/. Training initializes from these point "
                             "maps, so keep it on (default).")

    args = parser.parse_args()

    if not args.unified_dataset_path or not args.output_path or not args.video_path:
        raise SystemExit("--unified_dataset_path, --output_path and --video_path are required")
    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)

    # Parse unified dataset
    parse_unified_dataset(args.unified_dataset_path, args.output_path, args.video_path, args.dust3r_model_path, args)

    print(f"Pseudo scenes written to {args.output_path}")
