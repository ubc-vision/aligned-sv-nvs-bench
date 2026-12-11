from collections import OrderedDict
import logging
import math
from pathlib import Path
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from lpips import lpips
from torchmetrics.image import \
    LearnedPerceptualImagePatchSimilarity, \
    StructuralSimilarityIndexMeasure

class Evaluator(nn.Module):
    def __init__(self, crop_border=True):
        super().__init__()

        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg")
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
        self.psnr = lambda pred, gt: -10 * torch.log10(
            torch.mean((pred - gt) ** 2, dim=[1, 2, 3])
        ).mean()

        self.crop_border = crop_border
        self.metrics = {
            "ssim": self.ssim,
            "psnr": self.psnr,
            "lpips": lambda pred, gt: self.lpips(self.norm(pred), self.norm(gt))
        }

    @staticmethod
    def norm(img):
        return (img * 2 - 1).clamp(-1, 1)

    def metric_names(self):
        return self.metrics.keys()
    
    def forward(self, img_pred, img_gt, **kwargs):
        b, c, h, w = img_gt.shape

        if self.crop_border:
            margin = 0.05
            y0 = int(math.ceil(margin * h))
            y1 = int(math.floor((1-margin) * h))
            x0 = int(math.ceil(margin * w))
            x1 = int(math.floor((1-margin) * w))
            img_gt = img_gt[..., y0:y1, x0:x1]
            img_pred = img_pred[..., y0:y1, x0:x1]

        return {
            name: func(img_pred, img_gt).cpu().item() \
                for name, func in self.metrics.items()
        }

class MaskedEvaluator(Evaluator):
    def __init__(self, crop_border=False):
        nn.Module.__init__(self)
        self.crop_border = crop_border
        self.psnr = lambda pred, gt, mask: -10 * torch.log10(
            ((pred - gt)**2 * mask).sum() / mask.sum().clamp_min(1e-6)
        )

        self._ssim = StructuralSimilarityIndexMeasure(data_range=1.0, return_full_image=True)
        self._lpips = lpips.LPIPS(net="vgg", spatial=True)

        self.metrics = {
            "psnr": self.psnr,
            "ssim": self.ssim,
            "lpips": self.lpips
        }

    def ssim(self, pred, gt, mask):
        _ssim_score, _ssim_pixels = self._ssim(pred * mask, gt * mask)
        return (_ssim_pixels * mask).sum() / mask.sum()

    def lpips(self, pred, gt, mask):
        return (self._lpips(self.norm(pred * mask), self.norm(gt * mask)) * mask).sum() / mask.sum()

    def forward(self, img_pred, img_gt, mask=None):
        b, c, h, w = img_gt.shape
        assert b == 1, "batch size must be 1"

        if mask is None:
            mask = torch.ones_like(img_gt)

        mb, mc, mh, mw = mask.shape
        assert mh == h and mw == w, "mask shape must match input shape"

        if self.crop_border:
            margin = 0.05
            y0 = int(math.ceil(margin * h))
            y1 = int(math.floor((1-margin) * h))
            x0 = int(math.ceil(margin * w))
            x1 = int(math.floor((1-margin) * w))
            img_gt = img_gt[..., y0:y1, x0:x1]
            img_pred = img_pred[..., y0:y1, x0:x1]
            mask = mask[..., y0:y1, x0:x1]

        return {
            name: func(img_pred, img_gt, mask).cpu().item() \
                for name, func in self.metrics.items()
        }


class PoseManager:
    """Manages camera poses for evaluation with PnP-based pose refinement.
    
    This class tracks both ground-truth poses and estimated poses in Gaussian world space,
    enabling closest-camera lookup for PnP initialization.
    """
    def __init__(self, parser, poses_path: Optional[str | Path] = None):
        self.parser = parser
        self.camera_ids = []
        self.gt_world_c2w: dict[int, np.ndarray] = {}
        self.gaus_world_c2w: dict[int, np.ndarray] = {}
        self.distance_matrix: np.ndarray | None = None # should be set by calling compute_distance_matrix

        self._load_all_poses()
        self._cam_id_2_idx: dict[int, int] = {camera_id: idx for idx, camera_id in enumerate(self.camera_ids)}
        
        if poses_path is not None and Path(poses_path).exists():
            self.load_gaus_poses(poses_path)

    def get_idx(self, camera_id: int) -> int:
        return self._cam_id_2_idx.get(camera_id, -1)

    def _load_all_poses(self):
        """Load all GT poses.
        """
        try:
            # gt camera is always the first camera in the training set
            for camera_id, c2w in self.parser.gt_train_c2w.items():
                self.gaus_world_c2w[camera_id] = self.parser.camtoworlds[0].astype(np.float32)
                self.gt_world_c2w[camera_id] = c2w.astype(np.float32)
                self.camera_ids.append(camera_id)


            n_test = len(self.parser.test_camtoworlds)
            camera_ids = self.parser.test_camera_ids
            camtoworlds = self.parser.test_camtoworlds
            for i in range(n_test):
                self.gt_world_c2w[camera_ids[i]] = camtoworlds[i].astype(np.float32)

            self.camera_ids += camera_ids
            self.test_ids = set(camera_ids)

        except Exception as e:
            logging.error(f"Failed to load all GT poses: {e}")

    def load_gaus_poses(self, poses_path: str | Path):
        """Load gaussian world poses from npz file.
        
        Args:
            poses_path: path to poses.npz file
        """
        poses_path = Path(poses_path)
        if not poses_path.exists():
            raise FileNotFoundError(f"Poses file not found: {poses_path}")
        
        data = np.load(poses_path, allow_pickle=True)
        pose_data = list(data.values())[0].item()
        for camera_id, pose in pose_data.items():
            camera_id = int(camera_id)
            self.gaus_world_c2w[camera_id] = pose.astype(np.float32)
        
        logging.info(f"Loaded {len(pose_data)} gaussian world poses from {poses_path}")

    def extract_camera_positions(self) -> np.ndarray:
        """Extract camera positions from GT poses for distance computation.
        
        Args:
        Returns:
            positions: array of shape (N, 3) containing camera centers
        """
        positions = np.array([self.gt_world_c2w[camera_id][:3, 3] for camera_id in self.camera_ids])  # Shape: (len(camera_ids), 3)
        return positions
    
    def compute_distance_matrix(self, positions: np.ndarray):
        """Compute pairwise distance matrix for camera positions.
        
        Args:
            positions: array of shape (N, 3) containing camera positions
        """
        N = len(positions)
        self.distance_matrix = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i != j:
                    self.distance_matrix[i, j] = np.linalg.norm(positions[i] - positions[j])
                else:
                    self.distance_matrix[i, j] = np.inf

    def visualize_distance_matrix(
        self,
        save_path: Optional[str | Path] = None,
        show: bool = False,
        vmax: Optional[float] = None,
    ) -> None:
        """Visualize the distance matrix as a heatmap.

        Args:
            save_path: optional path to save the figure (e.g., "distances.png").
            show: whether to display the plot interactively.
            vmax: optional max value for colormap normalization.
        """
        assert self.distance_matrix is not None, "Distance matrix not computed"

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(self.distance_matrix, cmap="viridis", vmax=vmax)
        ax.set_title("Camera Distance Matrix")
        ax.set_xlabel("Camera Index")
        ax.set_ylabel("Camera Index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()

        if save_path is not None:
            fig.savefig(Path(save_path), dpi=200)
        if show:
            plt.show()
        plt.close(fig)
    
    def rolling_nearest_camera_traversal(self, positions: np.ndarray) -> list[int]:
        """Rolling Nearest-Camera Traversal (Prim-style expansion).
        
        Iteratively find and evaluate the next camera that is closest to any camera 
        already visited — effectively performing a rolling minimum-distance traversal.
        
        Args:
            positions: array of shape (N, 3) containing camera positions
            D: optional precomputed distance matrix
            
        Returns:
            order: list of indices in traversal order
        """
        N = len(positions)
        if N <= 1:
            return list(range(N))

        if self.distance_matrix is None:
            self.compute_distance_matrix(positions)
            assert self.distance_matrix is not None, "Distance matrix not computed"
        
        # Step 2: Initialize
        seen = {0}  # start from the reference camera
        order = [0]
        min_dist = self.distance_matrix[0, :].copy()  # distances from camera 0
        min_dist[0] = np.inf  # ignore itself
        
        # Step 3: Iteratively expand
        for _ in range(N - 1):
            # Select j = argmin(min_dist) — the unseen camera closest to the current cluster
            unseen_indices = [k for k in range(N) if k not in seen]
            if not unseen_indices:
                break
                
            j = min(unseen_indices, key=lambda k: min_dist[k])
            
            # Add j to seen and order
            seen.add(j)
            order.append(j)
            
            # For every unseen camera k, update its minimal connection distance
            for k in range(N):
                if k not in seen:
                    min_dist[k] = min(min_dist[k], self.distance_matrix[j, k])
            
            # Mark min_dist[j] = ∞
            min_dist[j] = np.inf
        
        return order
    
    def reorder_by_camera_traversal(self) -> list[int]:
        """Reorder camera indices using Rolling Nearest-Camera Traversal.
        
        Args:
            scene_path: path to scene
            structure_type: type of scene structure
            train_ids: list of training camera indices
            test_ids: list of test camera indices
            train_parser: training data parser
            test_parser: test data parser
            
        Returns:
            reordered_train_ids, reordered_test_ids
        """
        # Extract positions for all cameras (train + test)
        positions = self.extract_camera_positions()
        self.compute_distance_matrix(positions)
        
        # Get traversal order
        traversal_order = self.rolling_nearest_camera_traversal(positions)
        
        traversal_order = [self.camera_ids[i] for i in traversal_order if self.camera_ids[i] in self.test_ids]
        logging.info(f"Reordered {len(traversal_order)} test cameras using spatial traversal")
        return traversal_order
    
    def find_closest_camera(self, q_camera_id: int, return_closest_id: bool = True) -> Tuple[np.ndarray, list[int]] | np.ndarray:
        """Find the closest camera to a target camera among cached Flash3D poses.
        
        Args:
            q_camera_id: camera id to find closest neighbor for
            return_closest_id: whether to return the closest camera id
            
        Returns:
            closest_c2w: camera pose of the closest camera with cached Flash3D pose, or None if not found
            closest_id: id of the closest camera with cached Flash3D pose, or None if not found
        """
        if self.distance_matrix is None:
            self.compute_distance_matrix(self.extract_camera_positions())
            assert self.distance_matrix is not None, "Distance matrix not computed"

        if q_camera_id in self.gaus_world_c2w:
            ret_pose = self.gaus_world_c2w[q_camera_id].astype(np.float32)
            if return_closest_id:
                return ret_pose, q_camera_id
            else:
                return ret_pose
        
        # Get list of camera IDs that have cached Flash3D poses
        target_idx = self.camera_ids.index(q_camera_id)
        
        # Find closest camera among those with cached poses (excluding target itself)
        distances = self.distance_matrix[target_idx, :].copy()
        
        # Set distances to infinity for cameras without cached poses or for target itself
        for idx, cam_id in enumerate(self.camera_ids):
            if cam_id == q_camera_id or self.camera_ids[idx] not in self.gaus_world_c2w:
                distances[idx] = np.inf
        
        closest_idx = np.argmin(distances)
        closest_id = self.camera_ids[closest_idx]

        if closest_id not in self.gaus_world_c2w or np.all(np.isinf(distances)):
            logging.warning(f"No cached Flash3D poses found for camera {q_camera_id} its closest camera {closest_id}")
            existing_ids = list(self.gaus_world_c2w.keys())
            diff = [abs(q_camera_id - _id) for _id in existing_ids]
            closest_id = existing_ids[np.argmin(diff)]
        logging.info(f"Using closest camera {closest_id} for camera {q_camera_id}")
        closest_c2w = self.gaus_world_c2w[closest_id].astype(np.float32)
        if return_closest_id:
            return closest_c2w, closest_id
        else:
            return closest_c2w

    def list_closest_cameras(self, q_camera_id: int, return_closest_ids: bool = True) -> Tuple[list[np.ndarray], list[int]] | list[np.ndarray]:
        """List the closest cameras sorted by distance to the target camera among cached Flash3D poses.
        
        Args:
            q_camera_id: camera id to find closest neighbor for
            return_closest_ids: whether to return the closest camera ids
            
        Returns:
            closest_c2ws: camera poses of the closest cameras with cached Flash3D poses, or None if not found
            closest_ids: ids of the closest cameras with cached Flash3D poses, or None if not found
        """
        if self.distance_matrix is None:
            self.compute_distance_matrix(self.extract_camera_positions())
            assert self.distance_matrix is not None, "Distance matrix not computed"
        
        # Get list of camera IDs that have cached Flash3D poses
        target_idx = self.camera_ids.index(q_camera_id)
        
        distances = self.distance_matrix[target_idx, :].copy()

        closest_ids = np.argsort(distances)

        # zero_idx = np.where(closest_ids == 0)[0][0]
        # closest_ids[0], closest_ids[zero_idx] = closest_ids[zero_idx], closest_ids[0]

        cam_ids = [self.camera_ids[i] for i in closest_ids]
        c2ws = [self.gaus_world_c2w[i] if i in self.gaus_world_c2w else None for i in cam_ids]
        if return_closest_ids:
            return c2ws, closest_ids.tolist()
        else:
            return c2ws
