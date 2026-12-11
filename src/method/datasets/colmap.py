# Adapted from gsplat (https://github.com/nerfstudio-project/gsplat), examples/datasets/colmap.py.
# Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors.
# Licensed under the Apache License, Version 2.0. Modified by the aligned-sv-nvs-bench authors.
import json
import os
from typing import Any, Dict, List, Optional

from src.method.utils import extract_points_from_raw_dir

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData
from pycolmap import SceneManager
from tqdm import tqdm
from typing_extensions import assert_never

from .normalize import (align_principal_axes, similarity_from_cameras,
                        transform_cameras, transform_points)

try:
    torch.set_float32_matmul_precision('high')
except:
    pass


def _center_square_crop(image: np.ndarray) -> np.ndarray:
    """Centre-crop an image (H, W, ...) to a square of side min(H, W)."""
    h, w = image.shape[:2]
    crop = min(h, w)
    y0 = (h - crop) // 2
    x0 = (w - crop) // 2
    return image[y0:y0 + crop, x0:x0 + crop]


def _get_rel_paths(path_dir: str) -> List[str]:
    """Recursively get relative paths of files in a directory."""
    paths = []
    for dp, dn, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths


def _resize_image_folder(image_dir: str, resized_dir: str, factor: int) -> str:
    """Resize image folder."""
    print(f"Downscaling images by {factor}x from {image_dir} to {resized_dir}.")
    os.makedirs(resized_dir, exist_ok=True)

    image_files = _get_rel_paths(image_dir)
    for image_file in tqdm(image_files):
        image_path = os.path.join(image_dir, image_file)
        resized_path = os.path.join(
            resized_dir, os.path.splitext(image_file)[0] + ".png"
        )
        if os.path.isfile(resized_path):
            continue
        image = imageio.imread(image_path)[..., :3]
        resized_size = (
            int(round(image.shape[1] / factor)),
            int(round(image.shape[0] / factor)),
        )
        resized_image = np.array(
            Image.fromarray(image).resize(resized_size, Image.BICUBIC)
        )
        imageio.imwrite(resized_path, resized_image)
    return resized_dir


def _load_ply(ply_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load point positions and colors from a PLY file."""
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"PLY file not found: {ply_path}")
    plydata = PlyData.read(ply_path)
    vertices = plydata["vertex"]
    points = np.stack(
        [vertices["x"], vertices["y"], vertices["z"]], axis=-1
    ).astype(np.float32)
    if {"red", "green", "blue"}.issubset(vertices.data.dtype.names):
        colors = np.stack(
            [vertices["red"], vertices["green"], vertices["blue"]], axis=-1
        ).astype(np.uint8)
    else:
        colors = np.zeros_like(points, dtype=np.uint8)
    return points, colors


class Parser:
    """COLMAP parser with support for InstantSplat-style test evaluation.
    
    Directory structure expected (matches InstantSplat):
    - sparse/0/ or sparse/0.0/: Training COLMAP (for training images)
    - sparse/1/: Test COLMAP (contains test poses AND training camera refs for PnP init)
    - images/: All images (both training and test)
    - test_covisible/: Covisibility masks for test images (optional)
    
    The test COLMAP (sparse/1/) distinguishes between test images and training references:
    - Images that exist in images/ folder are test images (get poses from test COLMAP)
    - Images that DON'T exist in images/ folder are training camera references (stored in gt_train_c2w for PnP)
    """

    def __init__(
        self,
        data_dir: str,
        factor: int = 1,
        normalize: bool = False,
        resize_width: int = 640,
        resize_height: int = 360,
        sfm_mode: str = "dust3r",
        raw_init_dir: Optional[str] = None,
        force_ply_init: bool = False,
        init_source: str = "all",
        raw_apply_valid_mask: bool = False,
        raw_apply_ff_mask: bool = False,
    ):
        self.data_dir = data_dir
        self.factor = factor
        self.normalize = normalize
        self.resize_width = resize_width
        self.resize_height = resize_height
        self.test_covisible_dir = os.path.join(self.data_dir, "test_covisible")

        # Find training COLMAP directory by SfM mode
        _sparse_subdirs = {"dust3r": "0"}
        sparse_subdir = _sparse_subdirs[sfm_mode]
        colmap_dir = os.path.join(data_dir, "sparse", sparse_subdir)
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(data_dir, "sparse")
        assert os.path.exists(
            colmap_dir
        ), f"COLMAP directory {colmap_dir} does not exist."

        # Auto-resolve raw_init_dir convention: <colmap_dir>/raw_dust3r
        # Used when raw_init_dir is not set explicitly.
        # Skipped when force_ply_init=True so the PLY file is always used.
        if not force_ply_init and raw_init_dir is None and os.path.isdir(os.path.join(colmap_dir, "raw_dust3r")):
            raw_init_dir = os.path.join(colmap_dir, "raw_dust3r")
        self.raw_init_dir = None if force_ply_init else raw_init_dir
        # Assign after auto-detect so self.raw_init_dir reflects the resolved path.
        self.raw_init_dir = raw_init_dir
        self.raw_apply_valid_mask = raw_apply_valid_mask
        self.raw_apply_ff_mask = raw_apply_ff_mask

        manager = SceneManager(colmap_dir)
        manager.load_cameras()
        manager.load_images()

        # Extract extrinsic matrices in world-to-camera format.
        imdata = manager.images
        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        params_dict = dict()
        imsize_dict = dict()  # width, height
        mask_dict = dict()
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        for k in imdata:
            im = imdata[k]
            rot = im.R()
            trans = im.tvec.reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            w2c_mats.append(w2c)

            # support different camera intrinsics
            camera_id = im.camera_id
            camera_ids.append(camera_id)

            # camera intrinsics
            cam = manager.cameras[camera_id]
            fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            K[:2, :] /= factor
            Ks_dict[camera_id] = K

            # Get distortion parameters.
            type_ = cam.camera_type
            if type_ == 0 or type_ == "SIMPLE_PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            elif type_ == 1 or type_ == "PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            if type_ == 2 or type_ == "SIMPLE_RADIAL":
                params = np.array([cam.k1, 0.0, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 3 or type_ == "RADIAL":
                params = np.array([cam.k1, cam.k2, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 4 or type_ == "OPENCV":
                params = np.array([cam.k1, cam.k2, cam.p1, cam.p2], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 5 or type_ == "OPENCV_FISHEYE":
                params = np.array([cam.k1, cam.k2, cam.k3, cam.k4], dtype=np.float32)
                camtype = "fisheye"
            assert (
                camtype == "perspective" or camtype == "fisheye"
            ), f"Only perspective and fisheye cameras are supported, got {type_}"

            params_dict[camera_id] = params
            imsize_dict[camera_id] = (cam.width // factor, cam.height // factor)
            mask_dict[camera_id] = None
        print(
            f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras."
        )

        if len(imdata) == 0:
            raise ValueError("No images found in COLMAP.")
        if not (type_ == 0 or type_ == 1):
            print("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")

        w2c_mats = np.stack(w2c_mats, axis=0)

        # Convert extrinsics to camera-to-world.
        camtoworlds = np.linalg.inv(w2c_mats)

        # Image names from COLMAP. No need for permuting the poses according to
        # image names anymore.
        image_names = [imdata[k].name for k in imdata]

        # Previous Nerf results were generated with images sorted by filename,
        # ensure metrics are reported on the same test set.
        inds = np.argsort(image_names)
        image_names = [image_names[i] for i in inds]
        camtoworlds = camtoworlds[inds]
        camera_ids = [camera_ids[i] for i in inds]
        # Sorted COLMAP image IDs (used for "gen" point filtering).
        _imdata_keys = list(imdata.keys())
        sorted_colmap_ids = [_imdata_keys[i] for i in inds]

        # Load extended metadata. Used by Bilarf dataset.
        self.extconf = {
            "spiral_radius_scale": 1.0,
            "no_factor_suffix": False,
        }
        extconf_file = os.path.join(data_dir, "ext_metadata.json")
        if os.path.exists(extconf_file):
            with open(extconf_file) as f:
                self.extconf.update(json.load(f))

        # Load bounds if possible (only used in forward facing scenes).
        self.bounds = np.array([0.01, 1.0])
        posefile = os.path.join(data_dir, "poses_bounds.npy")
        if os.path.exists(posefile):
            self.bounds = np.load(posefile)[:, -2:]

        # Load images from images/ directory (InstantSplat style - all in one folder)
        if factor > 1 and not self.extconf["no_factor_suffix"]:
            image_dir_suffix = f"_{factor}"
        else:
            image_dir_suffix = ""

        colmap_image_dir = os.path.join(data_dir, "images")
        image_dir = os.path.join(data_dir, "images" + image_dir_suffix)
        
        if not os.path.exists(colmap_image_dir):
            raise ValueError(f"Image folder {colmap_image_dir} does not exist.")
        
        # Get all image files
        colmap_image_files = sorted(_get_rel_paths(colmap_image_dir))
        
        # Handle downsampling
        if not os.path.exists(image_dir):
            image_dir = colmap_image_dir
            image_files = colmap_image_files
        else:
            image_files = sorted(_get_rel_paths(image_dir))
            if factor > 1 and image_files and os.path.splitext(image_files[0])[1].lower() == ".jpg":
                image_dir = _resize_image_folder(
                    colmap_image_dir, image_dir + "_png", factor=factor
                )
                image_files = sorted(_get_rel_paths(image_dir))
        
        # Build train split based on COLMAP images
        train_indices = []
        image_paths = []
        
        for idx, img_name in enumerate(image_names):
            # All images in training COLMAP are training images
            if os.path.exists(os.path.join(image_dir, img_name)):
                image_paths.append(os.path.join(image_dir, img_name))
                train_indices.append(idx)
        
        self.train_indices = np.array(train_indices)

        # Initialize test-related attributes
        self.test_image_names = []
        self.test_image_paths = []
        self.test_indices = np.array([])
        self.test_camtoworlds = None  # Will hold test camera poses if available
        self.test_camera_ids = []  # Camera IDs for test images
        self.gt_train_c2w = {}  # Training camera poses from test COLMAP (for PnP init)
        
        # Try to load test COLMAP (sparse/1/) for proper pose initialization
        test_colmap_dir = os.path.join(data_dir, "sparse/1/")
        if not os.path.exists(test_colmap_dir):
            test_colmap_dir = os.path.join(data_dir, "sparse/1")
        
        if os.path.exists(test_colmap_dir):
            self._load_test_colmap(test_colmap_dir, image_dir, colmap_image_dir, factor, image_dir_suffix)
        else:
            print(f"[Parser] Directory-based split: {len(train_indices)} train, 0 test images")


        # 3D points from PLY or raw DUSt3R point maps
        if self.raw_init_dir is not None:
            points, points_rgb = extract_points_from_raw_dir(
                self.raw_init_dir,
                conf_thres_value=0.0,
                max_points_for_colmap=None,
                apply_valid_mask=self.raw_apply_valid_mask,
                apply_ff_predicted_mask=self.raw_apply_ff_mask,
            )
            init_ply_path = os.path.join(colmap_dir, "init_points.ply")
            from plyfile import PlyData, PlyElement

            verts = np.zeros(
                len(points),
                dtype=[
                    ("x", "f4"),
                    ("y", "f4"),
                    ("z", "f4"),
                    ("red", "u1"),
                    ("green", "u1"),
                    ("blue", "u1"),
                ],
            )
            verts["x"], verts["y"], verts["z"] = points[:, 0], points[:, 1], points[:, 2]
            verts["red"], verts["green"], verts["blue"] = (
                points_rgb[:, 0],
                points_rgb[:, 1],
                points_rgb[:, 2],
            )
            PlyData([PlyElement.describe(verts, "vertex")]).write(init_ply_path)
            print(f"[Parser] Saved initial point cloud ({len(points)} pts) → {init_ply_path}")
            ply_path = None
        else:
            # 3D points from PLY (InstantSplat-style)
            ply_path = os.path.join(colmap_dir, "points3D.ply")
            points, points_rgb = _load_ply(ply_path)

        # For init_source="gen": filter out points observed by the first training
        # image (the "real" frame), keeping only generated-view points.
        if init_source == "gen":
            points3d_bin = os.path.join(colmap_dir, "points3D.bin")
            if os.path.exists(points3d_bin):
                manager.load_points3D()
                first_colmap_id = sorted_colmap_ids[0]
                gen_pts, gen_rgb = [], []
                for pt in manager.points3D.values():
                    if first_colmap_id not in pt.image_ids:
                        gen_pts.append(pt.xyz)
                        gen_rgb.append(pt.rgb)
                if gen_pts:
                    points = np.array(gen_pts, dtype=np.float32)
                    points_rgb = np.array(gen_rgb, dtype=np.uint8)
                    print(f"[Parser] init_source=gen: kept {len(points)} / {len(manager.points3D)} points "
                          f"(excluded first training image COLMAP ID {first_colmap_id})")
                else:
                    print("[Parser] init_source=gen: no points remain after filtering; keeping all points")
            else:
                print(f"[Parser] init_source=gen: points3D.bin not found at {points3d_bin}; keeping all points")

        points_err = np.zeros((points.shape[0],), dtype=np.float32)
        point_indices = {}

        # Normalize the world space.
        if normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            points = transform_points(T1, points)

            T2 = align_principal_axes(points)
            camtoworlds = transform_cameras(T2, camtoworlds)
            points = transform_points(T2, points)

            transform = T2 @ T1

            # Fix for up side down. We assume more points towards
            # the bottom of the scene which is true when ground floor is
            # present in the images.
            if np.median(points[:, 2]) > np.mean(points[:, 2]):
                # rotate 180 degrees around x axis such that z is flipped
                T3 = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
                camtoworlds = transform_cameras(T3, camtoworlds)
                points = transform_points(T3, points)
                transform = T3 @ transform
        else:
            transform = np.eye(4)

        depth_path = os.path.join(colmap_dir, "depths.npy")
        try:
            depths = torch.from_numpy(np.load(depth_path)) # (n, h, w)
        except Exception as e:
            depths = torch.zeros((len(image_names), self.resize_height, self.resize_width))
        depths = depths.unsqueeze(1) # (n, 1, h, w)
        if self.resize_width == self.resize_height:
            # Centre-square crop before resize, matching the image preprocessing.
            _, _, dh, dw = depths.shape
            dcrop = min(dh, dw)
            dy0 = (dh - dcrop) // 2
            dx0 = (dw - dcrop) // 2
            depths = depths[:, :, dy0:dy0 + dcrop, dx0:dx0 + dcrop]
        depths = F.interpolate(depths, size=(self.resize_height, self.resize_width), mode='nearest')
        depths = depths.permute(0, 2, 3, 1) # (n, h, w, 1) is what gsplat expects
        self.depths = depths


        self.image_names = image_names  # List[str], (num_images,)
        self.image_paths = image_paths  # List[str], (num_images,)
        self.camtoworlds = camtoworlds  # np.ndarray, (num_images, 4, 4)
        self.camera_ids = camera_ids  # List[int], (num_images,)
        self.Ks_dict = Ks_dict  # Dict of camera_id -> K
        self.params_dict = params_dict  # Dict of camera_id -> params
        self.imsize_dict = imsize_dict  # Dict of camera_id -> (width, height)
        self.mask_dict = mask_dict  # Dict of camera_id -> mask
        self.points = points  # np.ndarray, (num_points, 3)
        self.points_err = points_err  # np.ndarray, (num_points,)
        self.points_rgb = points_rgb  # np.ndarray, (num_points, 3)
        self.point_indices = point_indices  # Dict[str, np.ndarray], image_name -> [M,]
        self.transform = transform  # np.ndarray, (4, 4)
        self.ply_path = ply_path  # str, path to PLY file

        # load one image to check the size. In the case of tanksandtemples dataset, the
        # intrinsics stored in COLMAP corresponds to 2x upsampled images.
        actual_image = imageio.imread(self.image_paths[0])[..., :3]
        actual_height, actual_width = actual_image.shape[:2]
        colmap_width, colmap_height = self.imsize_dict[self.camera_ids[0]]
        s_height, s_width = actual_height / colmap_height, actual_width / colmap_width
        
        # Square targets (e.g. 256x256) use a centre-square crop + uniform resize
        # to avoid distorting the aspect ratio, matching LVSM's preprocessing.
        # Non-square targets keep the original per-axis resize.
        self.square_crop = self.resize_width == self.resize_height

        if self.square_crop:
            # Centre-square crop in actual-image pixels, then uniform resize to
            # the square target. K is brought from COLMAP -> actual pixels
            # (via s_width/s_height, which currently hold actual/colmap), then
            # the crop shifts the principal point, then the uniform resize scales.
            crop_size = min(actual_width, actual_height)
            crop_x0 = (actual_width - crop_size) // 2
            crop_y0 = (actual_height - crop_size) // 2
            scale = self.resize_width / crop_size  # uniform; target is square

            for camera_id, K in self.Ks_dict.items():
                K[0, :] *= s_width
                K[1, :] *= s_height
                K[0, 2] -= crop_x0
                K[1, 2] -= crop_y0
                K[:2, :] *= scale
                self.Ks_dict[camera_id] = K
                self.imsize_dict[camera_id] = (self.resize_width, self.resize_height)
        else:
            # Apply resize scaling
            r_width = self.resize_width / actual_width
            r_height = self.resize_height / actual_height
            s_width *= r_width
            s_height *= r_height

            for camera_id, K in self.Ks_dict.items():
                K[0, :] *= s_width
                K[1, :] *= s_height
                self.Ks_dict[camera_id] = K
                width, height = self.imsize_dict[camera_id]
                self.imsize_dict[camera_id] = (int(width * s_width), int(height * s_height))

        # undistortion
        self.mapx_dict = dict()
        self.mapy_dict = dict()
        self.roi_undist_dict = dict()
        for camera_id in self.params_dict.keys():
            params = self.params_dict[camera_id]
            if len(params) == 0:
                continue  # no distortion
            assert camera_id in self.Ks_dict, f"Missing K for camera {camera_id}"
            assert (
                camera_id in self.params_dict
            ), f"Missing params for camera {camera_id}"
            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]

            if camtype == "perspective":
                K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(
                    K, params, (width, height), 0
                )
                mapx, mapy = cv2.initUndistortRectifyMap(
                    K, params, None, K_undist, (width, height), cv2.CV_32FC1
                )
                mask = None
            elif camtype == "fisheye":
                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]
                grid_x, grid_y = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32),
                    indexing="xy",
                )
                x1 = (grid_x - cx) / fx
                y1 = (grid_y - cy) / fy
                theta = np.sqrt(x1**2 + y1**2)
                r = (
                    1.0
                    + params[0] * theta**2
                    + params[1] * theta**4
                    + params[2] * theta**6
                    + params[3] * theta**8
                )
                mapx = (fx * x1 * r + width // 2).astype(np.float32)
                mapy = (fy * y1 * r + height // 2).astype(np.float32)

                # Use mask to define ROI
                mask = np.logical_and(
                    np.logical_and(mapx > 0, mapy > 0),
                    np.logical_and(mapx < width - 1, mapy < height - 1),
                )
                y_indices, x_indices = np.nonzero(mask)
                y_min, y_max = y_indices.min(), y_indices.max() + 1
                x_min, x_max = x_indices.min(), x_indices.max() + 1
                mask = mask[y_min:y_max, x_min:x_max]
                K_undist = K.copy()
                K_undist[0, 2] -= x_min
                K_undist[1, 2] -= y_min
                roi_undist = [x_min, y_min, x_max - x_min, y_max - y_min]
            else:
                assert_never(camtype)

            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
            self.mask_dict[camera_id] = mask

        # size of the scene measured by cameras
        camera_locations = camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists) if np.max(dists) > 0 else 1.0
        
        # Store first training image's pose and intrinsics for test images
        first_train_idx = train_indices[0]
        self.dummy_camtoworld = camtoworlds[first_train_idx].copy().astype(np.float32)
        first_train_camera_id = camera_ids[first_train_idx]
        self.dummy_K = self.Ks_dict[first_train_camera_id].copy().astype(np.float32)


    def _load_test_colmap(self, test_colmap_dir: str, image_dir: str, colmap_image_dir: str, 
                          factor: int, image_dir_suffix: str):
        """Load test images with COLMAP poses from sparse/1/ directory.
        
        This follows InstantSplat's TestParser pattern:
        - Test images have corresponding poses in test COLMAP and exist in images/
        - Training camera poses in test COLMAP (images NOT in images/) are stored in gt_train_c2w for PnP init
        """
        try:
            test_manager = SceneManager(test_colmap_dir)
            test_manager.load_cameras()
            test_manager.load_images()
        except Exception as e:
            print(f"[Parser] Failed to load test COLMAP from {test_colmap_dir}: {e}")
            return
        
        # Process test COLMAP images
        test_imdata = test_manager.images
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        
        test_w2c_mats = []
        test_camera_ids_local = []
        test_image_names_local = []
        
        for k in test_imdata:
            im = test_imdata[k]
            rot = im.R()
            trans = im.tvec.reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            c2w = np.linalg.inv(w2c)
            
            # Parse camera_id from image name (e.g., "1_000001.png" -> 1)
            # InstantSplat format: {train/test}_{frame_id}.png
            img_name = im.name
            try:
                camera_id = int(img_name.split(".")[0].split("_")[1])
            except (IndexError, ValueError):
                # Fallback: use image index
                camera_id = k
            
            # Check if this image exists in images/ folder (InstantSplat logic)
            # If it exists, it's a test image; otherwise it's a training camera reference
            is_test_image = os.path.exists(os.path.join(image_dir, img_name))
            
            if is_test_image:
                # This is a test image with a pose
                test_w2c_mats.append(w2c)
                test_camera_ids_local.append(camera_id)
                test_image_names_local.append(img_name)
            else:
                # This is a training camera reference (for PnP initialization)
                self.gt_train_c2w[camera_id] = c2w.astype(np.float32)
        
        if len(test_w2c_mats) > 0:
            test_w2c_mats = np.stack(test_w2c_mats, axis=0)
            test_camtoworlds = np.linalg.inv(test_w2c_mats)
            
            # Sort by image name
            inds = np.argsort(test_image_names_local)
            test_image_names_local = [test_image_names_local[i] for i in inds]
            test_camtoworlds = test_camtoworlds[inds]
            test_camera_ids_local = [test_camera_ids_local[i] for i in inds]
            
            self.test_image_names = test_image_names_local
            self.test_image_paths = [os.path.join(image_dir, f) for f in test_image_names_local]
            self.test_camtoworlds = test_camtoworlds.astype(np.float32)
            self.test_camera_ids = test_camera_ids_local
            self.test_indices = np.arange(len(test_image_names_local))
            
            print(f"[Parser] Loaded {len(self.test_image_names)} test images with COLMAP poses")
            print(f"[Parser] Loaded {len(self.gt_train_c2w)} training camera references for PnP")
        else:
            print(f"[Parser] No test images found in test COLMAP")


    def get_closest_train_camera(self, test_camera_id: int) -> Optional[np.ndarray]:
        """Get the closest training camera pose for a test image.
        
        Args:
            test_camera_id: The camera ID of the test image
            
        Returns:
            The camera-to-world pose of the closest training camera, or None
        """
        if len(self.gt_train_c2w) > 0:
            # Find closest training camera by ID (InstantSplat uses sequential IDs)
            sorted_train_ids = sorted(self.gt_train_c2w.keys())
            closest_id = min(sorted_train_ids, key=lambda x: abs(x - test_camera_id))
            return self.gt_train_c2w[closest_id]
        else:
            # Fallback to dummy pose
            return self.dummy_camtoworld
    
    def list_closest_train_cameras(self, test_camera_id: int) -> List[np.ndarray]:
        """List training camera poses sorted by distance to test camera.
        
        Args:
            test_camera_id: The camera ID of the test image
            
        Returns:
            List of camera-to-world poses sorted by camera ID distance
        """
        if len(self.gt_train_c2w) > 0:
            sorted_train_ids = sorted(self.gt_train_c2w.keys(), key=lambda x: abs(x - test_camera_id))
            return [self.gt_train_c2w[cam_id] for cam_id in sorted_train_ids]
        else:
            return []
    
    def get_train_camera_by_id(self, camera_id: int) -> Optional[np.ndarray]:
        """Get a training camera pose by its ID."""
        return self.gt_train_c2w.get(camera_id, None)
    
    def reorder(self, order: Optional[list[int]] = None) -> None:
        """Reorder test data by camera IDs.
        
        Args:
            order: List of camera IDs to reorder by. If None, sorts by camera_id.
        """
        if order is None:
            order = sorted(self.test_camera_ids)

        idx_map = {v: i for i, v in enumerate(self.test_camera_ids)}
        idx = np.array([idx_map[v] for v in order])
        self.test_camera_ids = [self.test_camera_ids[i] for i in idx]
        self.test_image_names = [self.test_image_names[i] for i in idx]
        self.test_image_paths = [self.test_image_paths[i] for i in idx]
        if self.test_camtoworlds is not None:
            self.test_camtoworlds = self.test_camtoworlds[idx]

        self._cam_id_to_idx = {v: i for i, v in enumerate(self.test_camera_ids)}

    def get_idx(self, camera_id: int) -> int:
        """Get the index of a camera ID."""
        return self._cam_id_to_idx.get(camera_id, None)


class Dataset:
    """A simple dataset class."""

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
        use_covisible_mask: bool = True,
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths
        self.use_covisible_mask = use_covisible_mask
        
        # Use pre-computed indices from parser
        # Note: "test" is the official test set from COLMAP sparse/1/.
        if split == "train":
            self.indices = parser.train_indices
        elif split == "test":
            self.indices = parser.test_indices
        else:
            raise ValueError(f"Unknown split: {split}")
        
        print(f"[Dataset] {split} split: {len(self.indices)} images")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        # Handle test split images
        if self.split != "train":
            image_path = self.parser.test_image_paths[item]
            camera_id = self.parser.test_camera_ids[item]
            image_name = self.parser.test_image_names[item]
            camtoworlds = self.parser.test_camtoworlds[item].copy() if self.parser.test_camtoworlds is not None else None
            K = None  # no specific K for test; falls back to dummy_K below

            # Load image
            image = imageio.imread(image_path)[..., :3]

            # Apply resize (centre-square crop first for square targets)
            if self.parser.square_crop:
                image = _center_square_crop(image)
            image = Image.fromarray(image)
            image = np.array(image.resize((self.parser.resize_width, self.parser.resize_height), Image.BICUBIC))
            
            height, width = image.shape[:2]
            
            # Use COLMAP pose if available, otherwise use closest training camera
            if camtoworlds is not None:
                pass # Already set
            else:
                # No test COLMAP pose - use closest training camera pose for PnP init
                closest_pose = self.parser.get_closest_train_camera(camera_id)
                if closest_pose is not None:
                    camtoworlds = closest_pose.copy()
                else:
                    camtoworlds = self.parser.dummy_camtoworld.copy()
            
            if K is None:
                K = self.parser.dummy_K.copy()
            
            # Load test covisible mask:
            # e.g. image: 1_000004.png -> mask: 1_000004_mask.png
            base_name, _ = os.path.splitext(image_name)
            mask_fname = f"{base_name}_mask.png"
            mask_path = os.path.join(self.parser.test_covisible_dir, mask_fname)
            
            mask = None
            if self.use_covisible_mask and os.path.exists(mask_path):
                mask_img = imageio.imread(mask_path)
                if mask_img.ndim == 3:
                    mask_img = mask_img[..., 0]
                if self.parser.square_crop:
                    mask_img = _center_square_crop(mask_img)
                mask = (mask_img > 0)
                if mask.shape[0] != height or mask.shape[1] != width:
                    # Resize mask to match image
                    mask = cv2.resize(mask.astype(np.uint8), (width, height), 
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
            
            data = {
                "K": torch.from_numpy(K).float(),
                "camtoworld": torch.from_numpy(camtoworlds).float(),
                "image": torch.from_numpy(image).float(),
                "image_id": item,  # the index in the test dataset
                "image_name": image_name,  # actual filename
                "camera_id": camera_id,  # camera ID for pose tracking
            }
            if mask is not None:
                data["mask"] = torch.from_numpy(mask).bool()
            
            return data
        
        # Training images have COLMAP poses
        index = self.indices[item]
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        camera_id = self.parser.camera_ids[index]
        K = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        params = self.parser.params_dict[camera_id]
        camtoworlds = self.parser.camtoworlds[index]
        mask = self.parser.mask_dict[camera_id]

        if len(params) > 0:
            # Images are distorted. Undistort them.
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y : y + h, x : x + w]

        # Apply resize (centre-square crop first for square targets)
        if self.parser.square_crop:
            image = _center_square_crop(image)
        image = Image.fromarray(image)
        image = np.array(image.resize((self.parser.resize_width, self.parser.resize_height), Image.BICUBIC))

        if self.patch_size is not None:
            # Random crop.
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.patch_size, 1))
            y = np.random.randint(0, max(h - self.patch_size, 1))
            image = image[y : y + self.patch_size, x : x + self.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y

        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(),
            "image_id": item,  # the index of the image in the dataset
            "image_name": self.parser.image_names[index],  # actual filename
            "camera_id": camera_id,  # camera ID for pose tracking
        }
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        if self.load_depths:
            if self.parser.depths is not None:
                depth = self.parser.depths[index] # (h, w, 1)
                data["depths"] = depth
                return data
            # projected points to image plane to get depths
            worldtocams = np.linalg.inv(camtoworlds)
            image_name = self.parser.image_names[index]
            point_indices = self.parser.point_indices[image_name]
            points_world = self.parser.points[point_indices]
            points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
            points_proj = (K @ points_cam.T).T
            points = points_proj[:, :2] / points_proj[:, 2:3]  # (M, 2)
            depths = points_cam[:, 2]  # (M,)
            # filter out points outside the image
            selector = (
                (points[:, 0] >= 0)
                & (points[:, 0] < image.shape[1])
                & (points[:, 1] >= 0)
                & (points[:, 1] < image.shape[0])
                & (depths > 0)
            )
            points = points[selector]
            depths = depths[selector]
            data["points"] = torch.from_numpy(points).float()
            data["depths"] = torch.from_numpy(depths).float()

        return data


if __name__ == "__main__":
    import argparse

    import imageio.v2 as imageio

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/360_v2/garden")
    parser.add_argument("--factor", type=int, default=4)
    args = parser.parse_args()

    # Parse COLMAP data.
    parser = Parser(
        data_dir=args.data_dir, factor=args.factor, normalize=True
    )
    dataset = Dataset(parser, split="train", load_depths=True)
    print(f"Dataset: {len(dataset)} images.")

    writer = imageio.get_writer("results/points.mp4", fps=30)
    for data in tqdm(dataset, desc="Plotting points"):
        image = data["image"].numpy().astype(np.uint8)
        points = data["points"].numpy()
        depths = data["depths"].numpy()
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 2, (255, 0, 0), -1)
        writer.append_data(image)
    writer.close()
