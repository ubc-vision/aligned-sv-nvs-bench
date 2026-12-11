#!/usr/bin/env python3

"""
Camera coordinate system and format conversion utilities.

This module provides functions to convert between different camera coordinate systems
and formats commonly used in computer vision and graphics:
- NeRF format (OpenGL/Blender coordinate system) 
- COLMAP format (OpenCV coordinate system)

Core Functions:
1. transforms_to_colmap - Convert transforms.json to COLMAP format data
2. colmap_to_transforms - Convert COLMAP format data to transforms.json
3. save_transforms - Save transforms.json file
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import torch



def transforms_to_colmap(transforms_file: Union[str, Path]) -> Tuple[np.ndarray, List[str], Tuple[int, int], Tuple[float, float, float, float]]:
    """
    Convert transforms.json file to COLMAP format data.
    
    Args:
        transforms_file: Path to transforms.json file
    
    Returns:
        Tuple of (w2c_matrices, image_files, image_size, intrinsics)
        - w2c_matrices: World-to-camera matrices in COLMAP format (Nx4x4)
        - image_files: List of relative image file paths 
        - image_size: (height, width) tuple
        - intrinsics: (fx, fy, cx, cy) tuple
    """
    # Load transforms.json
    with open(transforms_file, 'r') as f:
        transforms_data = json.load(f)
    
    frames = transforms_data["frames"]
    num_cameras = len(frames)
    
    if num_cameras == 0:
        raise ValueError("No frames found in transforms.json")
    
    # Get image dimensions
    w = transforms_data["w"]
    h = transforms_data["h"]
    image_size = (h, w)
    
    # Extract camera parameters
    c2w_matrices = []
    fx_values = []
    fy_values = []
    cx_values = []
    cy_values = []
    image_files = []
    
    for frame in frames:
        # Camera-to-world matrix from NeRF format
        c2w = np.array(frame["transform_matrix"], dtype=np.float32)
        c2w_matrices.append(c2w)
        
        # Intrinsics
        fx_values.append(frame["fl_x"])
        fy_values.append(frame["fl_y"])
        cx_values.append(frame["cx"])
        cy_values.append(frame["cy"])
        
        # Image file path (keep as relative path)
        image_files.append(frame["file_path"])
    
    # Convert to numpy arrays
    c2w_matrices = np.array(c2w_matrices)
    
    # Use average intrinsics (they should be similar across frames)
    fx = np.mean(fx_values)
    fy = np.mean(fy_values) 
    cx = np.mean(cx_values)
    cy = np.mean(cy_values)
    intrinsics = (fx, fy, cx, cy)
    
    # Convert from NeRF (OpenGL/Blender) to COLMAP (OpenCV) coordinate system
    # NeRF: Y up, -Z forward, COLMAP: Y down, Z forward
    flip_mat = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],  # Flip Y axis
        [0, 0, -1, 0],  # Flip Z axis  
        [0, 0, 0, 1]
    ], dtype=np.float32)
    
    c2w_colmap = np.einsum('bij,jk->bik', c2w_matrices, flip_mat) + 0.0
    
    # Convert camera-to-world to world-to-camera
    w2c_matrices = np.linalg.inv(c2w_colmap)
    
    return w2c_matrices, image_files, image_size, intrinsics


def colmap_to_transforms(w2c_matrices: np.ndarray, image_files: List[str], 
                        image_size: Tuple[int, int], intrinsics: Tuple[float, float, float, float],
                        aabb_scale: float = 1.0) -> Dict:
    """
    Convert COLMAP format data to transforms.json format.
    
    Args:
        w2c_matrices: World-to-camera matrices in COLMAP format (Nx4x4)
        image_files: List of image file paths
        image_size: (height, width) tuple
        intrinsics: (fx, fy, cx, cy) tuple
        aabb_scale: AABB scale factor for NeRF
    
    Returns:
        Dictionary in transforms.json format
    """
    h, w = image_size
    fx, fy, cx, cy = intrinsics
    
    # Convert world-to-camera to camera-to-world
    c2w_colmap = np.linalg.inv(w2c_matrices)
    
    # Convert from COLMAP (OpenCV) to NeRF (OpenGL/Blender) coordinate system
    # This is the inverse of the transformation in transforms_to_colmap
    flip_mat = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],  # Flip Y axis
        [0, 0, -1, 0],  # Flip Z axis  
        [0, 0, 0, 1]
    ], dtype=np.float32)
    
    c2w_nerf = np.einsum('bij,jk->bik', c2w_colmap, flip_mat) + 0.0
    
    # Create transforms data structure
    transforms_data = {
        "w": w,
        "h": h,
        "aabb_scale": aabb_scale,
        "frames": []
    }
    
    for i, image_file in enumerate(image_files):
        # Keep provided image paths if already relative; fall back to folder name when absolute
        image_path = Path(image_file)
        if image_path.is_absolute():
            relative_path = Path("images") / image_path.name
        else:
            relative_path = image_path
        
        frame_data = {
            "file_path": relative_path.as_posix(),
            "transform_matrix": c2w_nerf[i].tolist(),
            "fl_x": fx,
            "fl_y": fy,
            "cx": cx,
            "cy": cy
        }
        transforms_data["frames"].append(frame_data)
    
    return transforms_data


def save_transforms(output_file: Union[str, Path], transforms_data: Dict) -> None:
    """
    Save transforms.json file.
    
    Args:
        output_file: Path to output transforms.json file
        transforms_data: Transforms data dictionary
    """
    with open(output_file, 'w') as f:
        json.dump(transforms_data, f, indent=2)
    
    print(f"Saved transforms.json with {len(transforms_data['frames'])} frames")