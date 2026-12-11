# Adapted from InstantSplat (https://github.com/NVlabs/InstantSplat, utils/sfm_utils.py),
# licensed under the Apache License, Version 2.0. Modified by the aligned-sv-nvs-bench
# authors. The DUSt3R-derived image loader that InstantSplat keeps in the same file is
# in dust3r_image.py, under its own license.
import math
import os
import time
from pathlib import Path
from typing import List, Tuple, Union
import collections
import re

import numpy as np
import torch
import cv2
import PIL.Image
from plyfile import PlyData, PlyElement
import torchvision.transforms.functional as tf
from tqdm import tqdm

from dust3r.utils.device import to_numpy

from .colmap_utils import (Camera, write_cameras_text, write_cameras_binary, 
                           write_images_text, write_images_binary, 
                           write_points3D_text, write_points3d_binary, 
                           Image, rotmat2qvec)

def init_filestructure(scene_dir: Union[str, Path]) -> Tuple[Path, Path, Path]:
    """Initialize the COLMAP directory structure."""
    scene_dir = Path(scene_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)
    
    sparse_dir = scene_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)
    
    sparse_0_path = sparse_dir / "0"
    sparse_0_path.mkdir(exist_ok=True)
    
    return scene_dir, sparse_0_path, sparse_dir


def save_intrinsics(sparse_path: Union[str, Path], image_size: Tuple[int, int], fx: float, fy: float, cx: float, cy: float):
    """Save camera intrinsics in COLMAP format (both text and binary).
    
    Args:
        sparse_path: Path to sparse reconstruction directory
        image_size: Tuple of (height, width)
        fx, fy: Focal lengths
        cx, cy: Principal point coordinates
    """
    sparse_path = str(sparse_path)
    
    # Create camera dictionary using colmap_utils Camera structure
    h, w = image_size
    cameras = {
        1: Camera(
            id=1,
            model="PINHOLE", 
            width=w,
            height=h,
            params=np.array([fx, fy, cx, cy])
        )
    }
    
    # Write both text and binary formats
    write_cameras_text(cameras, os.path.join(sparse_path, "cameras.txt"))
    write_cameras_binary(cameras, os.path.join(sparse_path, "cameras.bin"))


def save_extrinsic(sparse_path, extrinsics_w2c, image_files):
    """Save camera extrinsics and images in COLMAP format (both text and binary).
    
    Args:
        sparse_path: Path to sparse reconstruction directory
        extrinsics_w2c: List of world-to-camera transformation matrices
        image_files: List of image file paths
        suffix: Suffix for output files (unused in current implementation)
    """
    sparse_path = str(sparse_path)
    
    # Create images dictionary using colmap_utils Image structure
    images = {}
    for i, (w2c, image_file) in enumerate(zip(extrinsics_w2c, image_files)):
        # COLMAP uses world-to-camera
        # * see: https://github.com/fyusion/llff/blob/master/imgs2poses.py
        
        # Extract rotation and translation
        R = w2c[:3, :3]
        t = w2c[:3, 3]
        
        # Convert rotation matrix to quaternion using colmap_utils
        qvec = rotmat2qvec(R)  # Returns [w, x, y, z]
        
        # Create image entry
        image_name = Path(image_file).name
        images[i+1] = Image(
            id=i+1,
            qvec=qvec,
            tvec=t,
            camera_id=1,
            name=image_name,
            xys=np.empty((0, 2)),  # Empty 2D points
            point3D_ids=np.empty(0, dtype=int)  # Empty 3D point IDs
        )
    
    # Write both text and binary formats for images
    write_images_text(images, os.path.join(sparse_path, "images.txt"))
    write_images_binary(images, os.path.join(sparse_path, "images.bin"))

def save_points3D(sparse_path: Union[str, Path], points3D: dict = {}):
    """Save 3D points in COLMAP format (both text and binary).
    
    Args:
        sparse_path: Path to sparse reconstruction directory
        points3D: Dictionary of 3D points
    """
    sparse_path = str(sparse_path)
    
    # Write both text and binary formats for points3D
    write_points3D_text(points3D, os.path.join(sparse_path, "points3D.txt"))
    write_points3d_binary(points3D, os.path.join(sparse_path, "points3D.bin"))


def save_points3D_dust3r(path, scene, use_masks=True, max_pts_num=150 * 10**10, bg_mask=None):

    points3D_ply_path = Path(path)
    points3D_ply_path.parent.mkdir(parents=True, exist_ok=True)
    points3D_ply_file = str(points3D_ply_path)

    imgs = np.array(scene.imgs)
    pts3d = to_numpy(scene.get_pts3d())
    pts3d = np.array(pts3d)
    values = [param.detach().cpu().numpy() for param in scene.im_conf]
    confs = np.array(values)

    # Convert inputs to numpy arrays
    imgs = to_numpy(imgs)
    pts3d = to_numpy(pts3d)
    confs = to_numpy(confs)

    # Process points and colors
    if bg_mask is not None:
        masks = np.array(bg_mask)
        pts = np.concatenate([p[m['img'][0, 0] == -1] for p, m in zip(pts3d, masks)])
        col = np.concatenate([p[m['img'][0, 0] == -1] for p, m in zip(imgs, masks)])
        confs = np.concatenate([p[m['img'][0, 0] == -1] for p, m in zip(confs, masks)])
        col = col * 255.
    else:
        pts = np.array(pts3d)
        col = np.array(imgs)
        confs = np.array(confs)

        pts = pts.reshape(-1, 3)
        col = col.reshape(-1, 3) * 255.
        confs = confs.reshape(-1, 1)

    if pts.shape[0] > max_pts_num:
        print(f'Downsampling points from {pts.shape[0]} to {max_pts_num}')
        # Normalize confidences to range (0, 1)
        confs_min = np.min(confs)
        confs_max = np.max(confs)
        confs = (confs - confs_min) / (confs_max - confs_min)
        confs = confs + 1
        weights = confs.reshape(-1) / np.sum(confs)        
        indices = np.random.choice(pts.shape[0], max_pts_num, replace=False, p=weights)
        pts = pts[indices]
        col = col[indices]
    storePly(points3D_ply_file, pts, col)
    

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)
