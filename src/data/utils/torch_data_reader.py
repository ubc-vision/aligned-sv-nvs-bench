"""
TorchDataReader for RE10K dataset.

This module provides utilities for reading RE10K data from torch files and index.json.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
from PIL import Image
from io import BytesIO


class TorchDataReader:
    """
    Reader for RE10K torch data files with index-based lookup.
    """
    
    def __init__(self, data_dir: str):
        """
        Initialize the TorchDataReader.
        
        Args:
            data_dir: Path to the directory containing index.json and torch files
        """
        self.data_dir = Path(data_dir)
        self.index_file = self.data_dir / "index.json"
        self._index_data = None
        
        if not self.index_file.exists():
            raise FileNotFoundError(f"Index file not found: {self.index_file}")
    
    @property
    def index_data(self) -> Dict[str, str]:
        """Lazy load the index data."""
        if self._index_data is None:
            with open(self.index_file, 'r') as f:
                self._index_data = json.load(f)
        return self._index_data
    
    def get_torch_file_for_scene(self, scene_id: str) -> Path:
        """
        Get the torch file path for a given scene ID.
        
        Args:
            scene_id: Scene identifier (e.g., '00a5a2af678f37d5')
            
        Returns:
            Path to the torch file containing the scene
            
        Raises:
            FileNotFoundError: If scene is not found in index or torch file doesn't exist
        """
        if scene_id not in self.index_data:
            raise FileNotFoundError(f"Scene {scene_id} not found in index")
        
        torch_filename = self.index_data[scene_id]
        torch_file = self.data_dir / torch_filename
        
        if not torch_file.exists():
            raise FileNotFoundError(f"Torch file not found: {torch_file}")
            
        return torch_file
    
    def load_scene_data(self, scene_id: str) -> Dict:
        """
        Load scene data from torch file.
        
        Args:
            scene_id: Scene identifier
            
        Returns:
            Dictionary containing scene data with keys: 'images', 'cameras', 'timestamps', 'url', 'key'
            
        Raises:
            FileNotFoundError: If scene is not found
        """
        torch_file = self.get_torch_file_for_scene(scene_id)
        
        print(f"Loading {torch_file}...")
        scenes_data = torch.load(torch_file)
        
        # Find our specific scene
        for scene in scenes_data:
            if scene['key'] == scene_id:
                print(f"Found scene {scene_id} with {len(scene['images'])} images")
                return scene
        
        raise FileNotFoundError(f"Scene {scene_id} not found in {torch_file.name}")
    
    @staticmethod
    def decode_image(image_tensor: torch.Tensor) -> np.ndarray:
        """
        Decode JPEG-encoded image tensor to numpy array.
        
        Args:
            image_tensor: JPEG-encoded image tensor
        
        Returns:
            Decoded image as numpy array (H, W, 3)
        """
        try:
            # Convert tensor to bytes and decode JPEG
            image_bytes = image_tensor.numpy().tobytes()
            image = Image.open(BytesIO(image_bytes))
            return np.array(image)
        except Exception as e:
            print(f"Warning: Could not decode image tensor of size {image_tensor.shape[0]}: {e}")
            return np.zeros((256, 256, 3), dtype=np.uint8)
    
    def load_scene_images_and_cameras(self, scene_id: str) -> Tuple[List[np.ndarray], np.ndarray, Dict]:
        """
        Load and decode images and camera parameters for a scene.
        
        Args:
            scene_id: Scene identifier
            
        Returns:
            Tuple of (images, cameras, metadata)
            - images: List of decoded image arrays
            - cameras: Camera parameters array (num_cameras, 18)
            - metadata: Dictionary with scene metadata
        """
        scene_data = self.load_scene_data(scene_id)
        
        # Decode images
        images = []
        for img_tensor in scene_data['images']:
            img_array = self.decode_image(img_tensor)
            # Ensure values are in [0, 255] range
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)
            images.append(img_array)
        
        # Extract camera data
        cameras = scene_data['cameras'].numpy()
        
        # Metadata
        metadata = {
            'scene_id': scene_id,
            'num_images': len(images),
            'image_size': images[0].shape[:2] if images else (0, 0),
            'url': scene_data.get('url', ''),
            'timestamps': scene_data['timestamps'].numpy()
        }
        
        return images, cameras, metadata
    
    def filter_data_by_indices(self, images: List[np.ndarray], cameras: np.ndarray, 
                              indices: List[int]) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Filter images and cameras by given indices.
        
        Args:
            images: List of image arrays
            cameras: Camera parameters array
            indices: List of indices to keep
            
        Returns:
            Tuple of (filtered_images, filtered_cameras)
        """
        if not images or max(indices) >= len(images):
            print(f"Warning: Some indices exceed available data")
            # Use all available data if indices are invalid
            return images, cameras
        
        filtered_images = [images[i] for i in indices if i < len(images)]
        filtered_cameras = cameras[indices] if len(cameras) > max(indices) else cameras[:len(indices)]
        
        return filtered_images, filtered_cameras