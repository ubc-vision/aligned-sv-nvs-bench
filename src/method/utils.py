# Adapted from gsplat (https://github.com/nerfstudio-project/gsplat), examples/utils.py.
# Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors.
# Licensed under the Apache License, Version 2.0. Modified by the aligned-sv-nvs-bench authors.
import random
import os
from typing import Optional

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch import Tensor
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import colormaps

def apply_mask(img: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Apply a mask to an image. The tensor dimension follows numpy/gsplat convention rather than torch convention.
    Args:
        img: (B, H, W, C)
        mask: (B, H, W)
    Returns:
        (B, H, W, C)
    """
    if mask is None:
        return img

    assert img.ndim == 4 and mask.ndim == 3, "Image and mask must have 4 and 3 dimensions respectively"
    return img * mask[..., None].to(img.dtype)

class CameraOptModule(torch.nn.Module):
    """Camera pose optimization module."""

    def __init__(self, n: int):
        super().__init__()
        # Delta positions (3D) + Delta rotations (6D)
        self.embeds = torch.nn.Embedding(n, 9)
        # Identity rotation in 6D representation
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def zero_init(self):
        torch.nn.init.zeros_(self.embeds.weight)

    def random_init(self, std: float):
        torch.nn.init.normal_(self.embeds.weight, std=std)

    def forward(self, camtoworlds: Tensor, embed_ids: Tensor) -> Tensor:
        """Adjust camera pose based on deltas.

        Args:
            camtoworlds: (..., 4, 4)
            embed_ids: (...,)

        Returns:
            updated camtoworlds: (..., 4, 4)
        """
        assert camtoworlds.shape[:-2] == embed_ids.shape
        batch_dims = camtoworlds.shape[:-2]
        pose_deltas = self.embeds(embed_ids)  # (..., 9)
        dx, drot = pose_deltas[..., :3], pose_deltas[..., 3:]
        rot = rotation_6d_to_matrix(
            drot + self.identity.expand(*batch_dims, -1)
        )  # (..., 3, 3)
        transform = torch.eye(4, device=pose_deltas.device).repeat((*batch_dims, 1, 1))
        transform[..., :3, :3] = rot
        transform[..., :3, 3] = dx
        return torch.matmul(camtoworlds, transform)


class AppearanceOptModule(torch.nn.Module):
    """Appearance optimization module."""

    def __init__(
        self,
        n: int,
        feature_dim: int,
        embed_dim: int = 16,
        sh_degree: int = 3,
        mlp_width: int = 64,
        mlp_depth: int = 2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.sh_degree = sh_degree
        self.embeds = torch.nn.Embedding(n, embed_dim)
        layers = []
        layers.append(
            torch.nn.Linear(embed_dim + feature_dim + (sh_degree + 1) ** 2, mlp_width)
        )
        layers.append(torch.nn.ReLU(inplace=True))
        for _ in range(mlp_depth - 1):
            layers.append(torch.nn.Linear(mlp_width, mlp_width))
            layers.append(torch.nn.ReLU(inplace=True))
        layers.append(torch.nn.Linear(mlp_width, 3))
        self.color_head = torch.nn.Sequential(*layers)

    def forward(
        self, features: Tensor, embed_ids: Tensor, dirs: Tensor, sh_degree: int
    ) -> Tensor:
        """Adjust appearance based on embeddings.

        Args:
            features: (N, feature_dim)
            embed_ids: (C,)
            dirs: (C, N, 3)

        Returns:
            colors: (C, N, 3)
        """
        from gsplat.cuda._torch_impl import _eval_sh_bases_fast

        C, N = dirs.shape[:2]
        # Camera embeddings
        if embed_ids is None:
            embeds = torch.zeros(C, self.embed_dim, device=features.device)
        else:
            embeds = self.embeds(embed_ids)  # [C, D2]
        embeds = embeds[:, None, :].expand(-1, N, -1)  # [C, N, D2]
        # GS features
        features = features[None, :, :].expand(C, -1, -1)  # [C, N, D1]
        # View directions
        dirs = F.normalize(dirs, dim=-1)  # [C, N, 3]
        num_bases_to_use = (sh_degree + 1) ** 2
        num_bases = (self.sh_degree + 1) ** 2
        sh_bases = torch.zeros(C, N, num_bases, device=features.device)  # [C, N, K]
        sh_bases[:, :, :num_bases_to_use] = _eval_sh_bases_fast(num_bases_to_use, dirs)
        # Get colors
        if self.embed_dim > 0:
            h = torch.cat([embeds, features, sh_bases], dim=-1)  # [C, N, D1 + D2 + K]
        else:
            h = torch.cat([features, sh_bases], dim=-1)
        colors = self.color_head(h)
        return colors


def rotation_6d_to_matrix(d6: Tensor) -> Tensor:
    """
    Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
    using Gram--Schmidt orthogonalization per Section B of [1]. Adapted from pytorch3d.
    Args:
        d6: 6D rotation representation, of size (*, 6)

    Returns:
        batch of rotation matrices of size (*, 3, 3)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def knn(x: Tensor, K: int = 4) -> Tensor:
    x_np = x.cpu().numpy()
    model = NearestNeighbors(n_neighbors=K, metric="euclidean").fit(x_np)
    distances, _ = model.kneighbors(x_np)
    return torch.from_numpy(distances).to(x)


def weighted_downsample(points, num_samples, camera_center, beta=0.5):
    """Downsample points with weighting based on distance to camera center.
    
    Points farther from camera are more likely to be sampled (inverse distance weighting).
    
    Args:
        points: [N, 3] tensor of 3D points
        num_samples: Number of points to sample
        camera_center: [3] tensor of camera center location
        eps: Small epsilon for numerical stability
        
    Returns:
        final_idx: [num_samples] indices of sampled points in original array
    """
    N = len(points)
    max_samples = (1 << 21) + (1 << 20)
    
    if N > max_samples:
        idx = torch.randperm(N, device=points.device)[:max_samples]
        points = points[idx]
        dists = torch.norm(points - camera_center[None, :], dim=-1)
    else:
        idx = torch.arange(N, device=points.device)
        dists = torch.norm(points - camera_center[None, :], dim=-1)
    
    logits = beta * (-dists.squeeze())
    probs = torch.softmax(logits, dim=0)
    sampled_idx = torch.multinomial(probs, num_samples, replacement=False)
    final_idx = idx[sampled_idx]
    
    return final_idx


def rgb_to_sh(rgb: Tensor) -> Tensor:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def set_random_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ref: https://github.com/hbb1/2d-gaussian-splatting/blob/main/utils/general_utils.py#L163
def colormap(img, cmap="jet"):
    W, H = img.shape[:2]
    dpi = 300
    fig, ax = plt.subplots(1, figsize=(H / dpi, W / dpi), dpi=dpi)
    im = ax.imshow(img, cmap=cmap)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.canvas.draw()
    data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    img = torch.from_numpy(data).float().permute(2, 0, 1)
    plt.close()
    return img


def apply_float_colormap(img: torch.Tensor, colormap: str = "turbo") -> torch.Tensor:
    """Convert single channel to a color img.

    Args:
        img (torch.Tensor): (..., 1) float32 single channel image.
        colormap (str): Colormap for img.

    Returns:
        (..., 3) colored img with colors in [0, 1].
    """
    img = torch.nan_to_num(img, 0)
    if colormap == "gray":
        return img.repeat(1, 1, 3)
    img_long = (img * 255).long()
    img_long_min = torch.min(img_long)
    img_long_max = torch.max(img_long)
    assert img_long_min >= 0, f"the min value is {img_long_min}"
    assert img_long_max <= 255, f"the max value is {img_long_max}"
    return torch.tensor(
        colormaps[colormap].colors,  # type: ignore
        device=img.device,
    )[img_long[..., 0]]


def apply_depth_colormap(
    depth: torch.Tensor,
    acc: torch.Tensor = None,
    near_plane: float = None,
    far_plane: float = None,
) -> torch.Tensor:
    """Converts a depth image to color for easier analysis.

    Args:
        depth (torch.Tensor): (..., 1) float32 depth.
        acc (torch.Tensor | None): (..., 1) optional accumulation mask.
        near_plane: Closest depth to consider. If None, use min image value.
        far_plane: Furthest depth to consider. If None, use max image value.

    Returns:
        (..., 3) colored depth image with colors in [0, 1].
    """
    near_plane = near_plane or float(torch.min(depth))
    far_plane = far_plane or float(torch.max(depth))
    depth = (depth - near_plane) / (far_plane - near_plane + 1e-10)
    depth = torch.clip(depth, 0.0, 1.0)
    img = apply_float_colormap(depth, colormap="turbo")
    if acc is not None:
        img = img * acc + (1.0 - acc)
    return img


# ===== Pose Smoothing Functions =====


def gaussian_kernel_1d(window_size: int, sigma: float) -> torch.Tensor:
    """
    Generate 1D Gaussian kernel weights.

    Args:
        window_size: Size of the smoothing window (should be odd)
        sigma: Standard deviation of the Gaussian

    Returns:
        Normalized weights of shape [window_size]
    """
    if window_size % 2 == 0:
        window_size += 1  # Ensure odd window size

    half = window_size // 2
    x = torch.arange(-half, half + 1, dtype=torch.float32)
    weights = torch.exp(-0.5 * (x / sigma) ** 2)
    weights = weights / weights.sum()

    return weights


def slerp_quaternions(q1: torch.Tensor, q2: torch.Tensor, t: float) -> torch.Tensor:
    """
    Spherical linear interpolation between two quaternions.

    Args:
        q1: First quaternion [4]
        q2: Second quaternion [4]
        t: Interpolation parameter [0, 1]

    Returns:
        Interpolated quaternion [4]
    """
    # Ensure unit quaternions
    q1 = F.normalize(q1, dim=-1)
    q2 = F.normalize(q2, dim=-1)

    # Compute dot product
    dot = torch.sum(q1 * q2)

    # If dot product is negative, negate one quaternion to take shorter path
    if dot < 0.0:
        q2 = -q2
        dot = -dot

    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        return F.normalize(result, dim=-1)

    # Calculate angle between quaternions
    theta = torch.acos(torch.clamp(dot, -1.0, 1.0))
    sin_theta = torch.sin(theta)

    # Compute SLERP
    w1 = torch.sin((1.0 - t) * theta) / sin_theta
    w2 = torch.sin(t * theta) / sin_theta

    result = w1 * q1 + w2 * q2
    return F.normalize(result, dim=-1)


# matrix_to_quaternion and quaternion_to_matrix are adapted from pytorch3d
# (pytorch3d/transforms/rotation_conversions.py, commit cbcae09), which is
# Copyright (c) Meta Platforms, Inc. and affiliates, under the BSD-style license at
# https://github.com/facebookresearch/pytorch3d/blob/main/LICENSE. They reproduce
# pytorch3d's results, including its candidate selection and sign convention.
def matrix_to_quaternion(rotation_matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix to quaternion.

    Args:
        rotation_matrix: [..., 3, 3] rotation matrices

    Returns:
        Quaternions [..., 4] in (w, x, y, z) format, with w >= 0
    """
    if rotation_matrix.size(-1) != 3 or rotation_matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {rotation_matrix.shape}.")
    batch_dim = rotation_matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        rotation_matrix.reshape(batch_dim + (9,)), dim=-1
    )
    x = torch.stack([1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
                     1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], dim=-1)
    # sqrt(max(0, x)) with a zero subgradient where x <= 0.
    q_abs = torch.zeros_like(x)
    positive = x > 0
    q_abs[positive] = torch.sqrt(x[positive])
    # The quaternion multiplied by each of w, x, y, z in turn.
    quat_by_rijk = torch.stack([
        torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
    ], dim=-2)
    floor = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(floor))
    # Pick the best-conditioned candidate (largest denominator).
    index = q_abs.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(list(batch_dim) + [1, 4])
    out = torch.gather(candidates, -2, index).squeeze(-2)
    return torch.where(out[..., 0:1] < 0, -out, out)


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix.

    Args:
        quaternion: [..., 4] quaternions in (w, x, y, z) format; need not be unit

    Returns:
        Rotation matrices [..., 3, 3]
    """
    r, i, j, k = torch.unbind(quaternion, -1)
    two_s = 2.0 / (quaternion * quaternion).sum(-1)
    o = torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
    ), -1)
    return o.reshape(quaternion.shape[:-1] + (3, 3))


def gaussian_smooth_poses(all_poses: list, window_size: int = 5, sigma: float = 1.0) -> list:
    """
    Apply Gaussian smoothing to all camera poses in a trajectory.

    Args:
        all_poses: List of all camera poses [4, 4] in temporal order
        window_size: Size of smoothing window
        sigma: Gaussian kernel standard deviation

    Returns:
        List of smoothed poses [4, 4]
    """
    if len(all_poses) == 0:
        return []

    device = all_poses[0].device
    num_poses = len(all_poses)

    # Get Gaussian weights
    weights = gaussian_kernel_1d(window_size, sigma).to(device)
    half_window = window_size // 2

    smoothed_poses = []

    for current_idx in range(num_poses):
        # Determine the range of frames to use
        start_idx = max(0, current_idx - half_window)
        end_idx = min(num_poses, current_idx + half_window + 1)

        # Adjust weights if at trajectory boundaries
        weight_start = half_window - (current_idx - start_idx)
        weight_end = weight_start + (end_idx - start_idx)
        active_weights = weights[weight_start:weight_end]
        active_weights = active_weights / active_weights.sum()  # Renormalize

        # Extract neighboring poses
        neighbor_poses = [all_poses[i] for i in range(start_idx, end_idx)]

        # Smooth translation (simple weighted average)
        translations = torch.stack([p[:3, 3] for p in neighbor_poses])  # [N, 3]
        smooth_translation = torch.sum(translations * active_weights[:, None], dim=0)  # [3]

        # Smooth rotation (quaternion SLERP-based)
        rotations = torch.stack([p[:3, :3] for p in neighbor_poses])  # [N, 3, 3]
        quaternions = matrix_to_quaternion(rotations)  # [N, 4]

        # Weighted quaternion averaging using iterative SLERP
        smooth_quat = quaternions[0].clone()
        cumulative_weight = active_weights[0]

        for i in range(1, len(quaternions)):
            # Interpolate between accumulated result and next quaternion
            t = active_weights[i] / (cumulative_weight + active_weights[i])
            smooth_quat = slerp_quaternions(smooth_quat, quaternions[i], t.item())
            cumulative_weight += active_weights[i]

        smooth_rotation = quaternion_to_matrix(smooth_quat)  # [3, 3]

        # Reconstruct pose matrix
        smooth_pose = torch.eye(4, device=device, dtype=all_poses[0].dtype)
        smooth_pose[:3, :3] = smooth_rotation
        smooth_pose[:3, 3] = smooth_translation

        smoothed_poses.append(smooth_pose)

    return smoothed_poses


def savgol_coefficients(window_size: int, poly_order: int, deriv: int = 0) -> torch.Tensor:
    """
    Compute Savitzky-Golay filter coefficients.

    Args:
        window_size: Size of the smoothing window (must be odd)
        poly_order: Order of the polynomial fit
        deriv: Order of derivative (0 for smoothing)

    Returns:
        Filter coefficients [window_size]
    """
    import math
    
    if window_size % 2 == 0:
        window_size += 1

    half_window = window_size // 2

    # Create Vandermonde matrix
    x = np.arange(-half_window, half_window + 1, dtype=np.float64)
    order = np.arange(poly_order + 1)
    A = x[:, np.newaxis] ** order

    # Compute pseudo-inverse and extract coefficients
    y = np.zeros(poly_order + 1)
    y[deriv] = float(math.factorial(deriv))

    coeffs = np.linalg.pinv(A)[deriv] * float(math.factorial(deriv))

    return torch.from_numpy(coeffs).float()


def savgol_smooth_poses(all_poses: list, window_size: int = 5, poly_order: int = 2) -> list:
    """
    Apply Savitzky-Golay filter to all camera poses in a trajectory.

    Args:
        all_poses: List of all camera poses [4, 4] in temporal order
        window_size: Size of smoothing window (must be odd)
        poly_order: Order of polynomial fit (typically 2 or 3)

    Returns:
        List of smoothed poses [4, 4]
    """
    if len(all_poses) == 0:
        return []

    device = all_poses[0].device
    num_poses = len(all_poses)

    # Get Savitzky-Golay coefficients
    coeffs = savgol_coefficients(window_size, poly_order).to(device)
    half_window = window_size // 2

    smoothed_poses = []

    for current_idx in range(num_poses):
        # Determine the range of frames to use
        start_idx = max(0, current_idx - half_window)
        end_idx = min(num_poses, current_idx + half_window + 1)

        # Adjust coefficients if at trajectory boundaries
        coeff_start = half_window - (current_idx - start_idx)
        coeff_end = coeff_start + (end_idx - start_idx)
        active_coeffs = coeffs[coeff_start:coeff_end]
        active_coeffs = active_coeffs / active_coeffs.sum()  # Renormalize

        # Extract neighboring poses
        neighbor_poses = [all_poses[i] for i in range(start_idx, end_idx)]

        # Smooth translation (polynomial fit)
        translations = torch.stack([p[:3, 3] for p in neighbor_poses])  # [N, 3]
        smooth_translation = torch.sum(translations * active_coeffs[:, None], dim=0)  # [3]

        # Smooth rotation (quaternion with polynomial-weighted SLERP)
        rotations = torch.stack([p[:3, :3] for p in neighbor_poses])  # [N, 3, 3]
        quaternions = matrix_to_quaternion(rotations)  # [N, 4]

        # Handle negative coefficients by using absolute values for quaternion blending
        abs_coeffs = torch.abs(active_coeffs)
        abs_coeffs = abs_coeffs / abs_coeffs.sum()

        # Weighted quaternion averaging
        smooth_quat = quaternions[0].clone()
        cumulative_weight = abs_coeffs[0]

        for i in range(1, len(quaternions)):
            t = abs_coeffs[i] / (cumulative_weight + abs_coeffs[i])
            smooth_quat = slerp_quaternions(smooth_quat, quaternions[i], t.item())
            cumulative_weight += abs_coeffs[i]

        smooth_rotation = quaternion_to_matrix(smooth_quat)  # [3, 3]

        # Reconstruct pose matrix
        smooth_pose = torch.eye(4, device=device, dtype=all_poses[0].dtype)
        smooth_pose[:3, :3] = smooth_rotation
        smooth_pose[:3, 3] = smooth_translation

        smoothed_poses.append(smooth_pose)

    return smoothed_poses


# ===== Multi-View Loss Utility Functions =====


def get_img_grad_weight(img: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    """
    Compute image gradient weight for edge-aware regularization.
    
    Args:
        img: (C, H, W) image tensor
        beta: Gradient scaling factor
        
    Returns:
        Gradient weight map (H, W)
    """
    _, hd, wd = img.shape 
    bottom_point = img[..., 2:hd,   1:wd-1]
    top_point    = img[..., 0:hd-2, 1:wd-1]
    right_point  = img[..., 1:hd-1, 2:wd]
    left_point   = img[..., 1:hd-1, 0:wd-2]
    grad_img_x = torch.mean(torch.abs(right_point - left_point), 0, keepdim=True)
    grad_img_y = torch.mean(torch.abs(top_point - bottom_point), 0, keepdim=True)
    grad_img = torch.cat((grad_img_x, grad_img_y), dim=0)
    grad_img, _ = torch.max(grad_img, dim=0)
    grad_img = (grad_img - grad_img.min()) / (grad_img.max() - grad_img.min())
    grad_img = F.pad(grad_img[None, None], (1, 1, 1, 1), mode='constant', value=1.0).squeeze()
    return grad_img


def patch_offsets(h_patch_size: int, device: torch.device) -> torch.Tensor:
    """
    Generate patch offset grid for sampling.
    
    Args:
        h_patch_size: Half patch size (patch is (2*h_patch_size + 1)^2)
        device: Device for tensor
        
    Returns:
        Patch offsets of shape (1, (2*h_patch_size+1)^2, 2)
    """
    offsets = torch.arange(-h_patch_size, h_patch_size + 1, device=device)
    oy, ox = torch.meshgrid(offsets, offsets, indexing='ij')
    return torch.stack([ox, oy], dim=-1).view(1, -1, 2)


def patch_warp(H: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """
    Warp patch coordinates using homography.
    
    Args:
        H: Homography matrix (B, 3, 3)
        uv: Patch coordinates (B, P, 2)
        
    Returns:
        Warped coordinates (B, P, 2)
    """
    B, P = uv.shape[:2]
    H = H.view(B, 3, 3)
    ones = torch.ones((B, P, 1), device=uv.device)
    homo_uv = torch.cat((uv, ones), dim=-1)
    
    grid_tmp = torch.einsum("bik,bpk->bpi", H, homo_uv)
    grid_tmp = grid_tmp.reshape(B, P, 3)
    grid = grid_tmp[..., :2] / (grid_tmp[..., 2:] + 1e-10)
    return grid


def lncc(ref: torch.Tensor, nea: torch.Tensor) -> tuple:
    """
    Compute local normalized cross-correlation (NCC) loss between patches.
    
    Args:
        ref: Reference patches (batch_size, total_patch_size)
        nea: Nearest view patches (batch_size, total_patch_size)
        
    Returns:
        ncc: NCC loss values (batch_size, 1, 1, 1)
        mask: Valid mask where ncc < 0.9 (batch_size, 1, 1, 1)
    """
    bs, tps = nea.shape
    patch_size = int(np.sqrt(tps))
    
    ref_nea = ref * nea
    ref_nea = ref_nea.view(bs, 1, patch_size, patch_size)
    ref = ref.view(bs, 1, patch_size, patch_size)
    nea = nea.view(bs, 1, patch_size, patch_size)
    ref2 = ref.pow(2)
    nea2 = nea.pow(2)
    
    # sum over kernel
    filters = torch.ones(1, 1, patch_size, patch_size, device=ref.device)
    padding = patch_size // 2
    ref_sum = F.conv2d(ref, filters, stride=1, padding=padding)[:, :, padding, padding]
    nea_sum = F.conv2d(nea, filters, stride=1, padding=padding)[:, :, padding, padding]
    ref2_sum = F.conv2d(ref2, filters, stride=1, padding=padding)[:, :, padding, padding]
    nea2_sum = F.conv2d(nea2, filters, stride=1, padding=padding)[:, :, padding, padding]
    ref_nea_sum = F.conv2d(ref_nea, filters, stride=1, padding=padding)[:, :, padding, padding]
    
    # average over kernel
    ref_avg = ref_sum / tps
    nea_avg = nea_sum / tps
    
    cross = ref_nea_sum - nea_avg * ref_sum
    ref_var = ref2_sum - ref_avg * ref_sum
    nea_var = nea2_sum - nea_avg * nea_sum
    
    cc = cross * cross / (ref_var * nea_var + 1e-8)
    ncc = 1 - cc
    ncc = torch.clamp(ncc, 0.0, 2.0)
    ncc = torch.mean(ncc, dim=1, keepdim=True)
    mask = (ncc < 0.9)
    return ncc, mask


def depth_to_points(depth: torch.Tensor, K: torch.Tensor, camtoworld: torch.Tensor) -> torch.Tensor:
    """
    Convert depth map to 3D points in world space.
    
    Args:
        depth: (H, W) or (1, H, W) depth map
        K: (3, 3) intrinsic matrix
        camtoworld: (4, 4) camera-to-world transformation
        
    Returns:
        points: (H*W, 3) 3D points in world space
    """
    if depth.ndim == 3:
        depth = depth.squeeze(0)
    
    H, W = depth.shape
    
    # Create pixel grid
    y, x = torch.meshgrid(
        torch.arange(H, device=depth.device),
        torch.arange(W, device=depth.device),
        indexing='ij'
    )
    
    # Unproject to camera space
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    x_cam = (x - cx) * depth / fx
    y_cam = (y - cy) * depth / fy
    z_cam = depth
    
    # Stack into points (H, W, 3)
    pts_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)
    
    # Transform to world space (H, W, 3)
    pts_cam_flat = pts_cam.reshape(-1, 3)
    ones = torch.ones(pts_cam_flat.shape[0], 1, device=depth.device)
    pts_cam_hom = torch.cat([pts_cam_flat, ones], dim=1)  # (H*W, 4)
    
    pts_world_hom = pts_cam_hom @ camtoworld.T  # (H*W, 4)
    pts_world = pts_world_hom[:, :3]  # (H*W, 3)
    
    return pts_world


def project_points(pts_world: torch.Tensor, K: torch.Tensor, worldtocam: torch.Tensor) -> tuple:
    """
    Project 3D points to image plane.
    
    Args:
        pts_world: (N, 3) 3D points in world space
        K: (3, 3) intrinsic matrix
        worldtocam: (4, 4) world-to-camera transformation
        
    Returns:
        pixels: (N, 2) pixel coordinates
        depths: (N,) depth values
        valid: (N,) boolean mask for valid projections (positive depth)
    """
    # Transform to camera space
    ones = torch.ones(pts_world.shape[0], 1, device=pts_world.device)
    pts_world_hom = torch.cat([pts_world, ones], dim=1)  # (N, 4)
    pts_cam_hom = pts_world_hom @ worldtocam.T  # (N, 4)
    pts_cam = pts_cam_hom[:, :3]  # (N, 3)
    
    # Project to image plane
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    depths = pts_cam[:, 2]
    x_img = pts_cam[:, 0] * fx / (pts_cam[:, 2] + 1e-8) + cx
    y_img = pts_cam[:, 1] * fy / (pts_cam[:, 2] + 1e-8) + cy
    
    pixels = torch.stack([x_img, y_img], dim=-1)
    valid = depths > 0.01
    
    return pixels, depths, valid

def rotmat2qvec(R):
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def load_raw_mapanything_outputs(raw_dir):
    """Load raw per-frame MapAnything outputs saved by this script."""
    raw_dir = os.path.abspath(raw_dir)
    if os.path.isdir(os.path.join(raw_dir, "raw_mapanything")):
        raw_dir = os.path.join(raw_dir, "raw_mapanything")

    loaded = {
        "pointmaps": np.load(os.path.join(raw_dir, "pointmaps.npy")),
        "depths": np.load(os.path.join(raw_dir, "depths.npy")),
        "conf": np.load(os.path.join(raw_dir, "conf.npy")),
        "extrinsics": np.load(os.path.join(raw_dir, "extrinsics.npy")),
        "intrinsics": np.load(os.path.join(raw_dir, "intrinsics.npy")),
        "ff_predicted_masks": np.load(os.path.join(raw_dir, "ff_predicted_masks.npy")),
        "valid_masks": np.load(os.path.join(raw_dir, "valid_masks.npy")),
        "images": np.load(os.path.join(raw_dir, "images.npy")),
    }
    loaded["raw_dir"] = raw_dir
    return loaded


def create_pixel_coordinate_grid(num_frames, height, width):
    """Create pixel coordinate grid for frame-pixel mapping."""
    y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    xy_grid = np.stack([x_coords, y_coords], axis=-1)  # (H, W, 2)
    
    # Expand to (N, H, W, 2) and add frame indices
    xy_grid = np.tile(xy_grid[None, :, :, :], (num_frames, 1, 1, 1))
    frame_indices = np.arange(num_frames)[:, None, None, None]
    frame_indices = np.tile(frame_indices, (1, height, width, 1))
    
    # Combine to get (N, H, W, 3) where last dim is (x, y, frame_id)
    xyf_grid = np.concatenate([xy_grid, frame_indices], axis=-1)
    return xyf_grid


def randomly_limit_trues(mask, max_count):
    """Randomly limit the number of True values in a boolean mask."""
    if max_count is None:
        return mask
    
    true_indices = np.where(mask.flatten())[0]
    if len(true_indices) <= max_count:
        return mask
    
    # Randomly select max_count indices
    selected_indices = np.random.choice(true_indices, size=max_count, replace=False)
    
    # Create new mask
    new_mask = np.zeros_like(mask.flatten(), dtype=bool)
    new_mask[selected_indices] = True
    return new_mask.reshape(mask.shape)


def extract_points_from_raw_dir(
    raw_dir,
    conf_thres_value=0.0,
    max_points_for_colmap=None,
    apply_valid_mask=True,
    apply_ff_predicted_mask=True,
):
    """
    Extract 3D points and colors from raw MapAnything outputs for Gaussian Splatting initialization.

    Args:
        raw_dir: Directory containing raw MapAnything outputs
        conf_thres_value: Confidence threshold for filtering points
        max_points_for_colmap: Maximum number of points to extract (random sampling)
        apply_valid_mask: Whether to apply validity masks
        apply_ff_predicted_mask: Whether to apply the network-predicted foreground mask

    Returns:
        tuple: (points_3d, colors) where:
            - points_3d: np.ndarray of shape (N, 3) with 3D world coordinates
            - colors: np.ndarray of shape (N, 3) with RGB colors [0-255]
    """
    raw_outputs = load_raw_mapanything_outputs(raw_dir)

    pointmaps = raw_outputs["pointmaps"]  # (N, H, W, 3)
    depth_maps = raw_outputs["depths"]    # (N, H, W)
    depth_conf = raw_outputs["conf"]      # (N, H, W)
    valid_masks = raw_outputs["valid_masks"]  # (N, H, W)
    ff_predicted_masks = raw_outputs["ff_predicted_masks"]  # (N, H, W)
    images = raw_outputs["images"]        # (N, H, W, 3)

    # Create confidence masks
    confidence_masks = depth_conf >= conf_thres_value

    # Create export mask by combining all masks
    export_mask = confidence_masks.copy()
    if apply_valid_mask:
        export_mask &= valid_masks
    if apply_ff_predicted_mask:
        export_mask &= ff_predicted_masks
    
    # Randomly limit points if requested
    if max_points_for_colmap is not None:
        export_mask = randomly_limit_trues(export_mask, max_points_for_colmap)

    return pointmaps[export_mask], images[export_mask]


# Backward-compat alias — prefer extract_points_from_raw_dir for new code.
extract_points_from_raw_mapanything = extract_points_from_raw_dir