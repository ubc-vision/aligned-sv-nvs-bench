"""Agnostic geometric consistency checking.

This module provides a lightweight geometric consistency checker and a
convenience visualization method for inspecting pairwise results.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import cv2
import matplotlib.pyplot as plt

@dataclass
class ConsistencyResult:
    """Stores the results of a pairwise geometric consistency check."""
    mask_src: np.ndarray
    depth_src_to_tgt: np.ndarray
    depth_reprojected: np.ndarray
    pixel_error: np.ndarray
    depth_error: np.ndarray
    z_tgt: np.ndarray
    x_tgt: np.ndarray
    y_tgt: np.ndarray
    x_reprojected: np.ndarray
    y_reprojected: np.ndarray

class GeometricConsistency:
    """Computes geometric consistency between image pairs."""

    def __init__(self, pixel_threshold: float = 1.0, rel_depth_threshold: float = 0.01):
        self.pixel_threshold = pixel_threshold
        self.rel_depth_threshold = rel_depth_threshold

    def intrinsics_from_params(self, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        """Constructs a 3x3 intrinsics matrix."""
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    def evaluate_pair(
        self,
        depth_src: np.ndarray,
        K_src: np.ndarray,
        E_src_w2c: np.ndarray,
        depth_tgt: np.ndarray,
        K_tgt: np.ndarray,
        E_tgt_w2c: np.ndarray,
    ) -> ConsistencyResult:
        """Evaluates geometric consistency (src → tgt → src) following the prior pipeline.

        - Projects source pixels to the target view using source depths.
        - Samples target depths at those projected locations.
        - Cycles back to the source view using sampled target depths.
        - Computes pixel and relative depth errors on the source grid.
        """
        h, w = depth_src.shape
        ht, wt = depth_tgt.shape

        # Build source pixel grid
        xs, ys = np.meshgrid(np.arange(w), np.arange(h))
        xs_f = xs.astype(np.float32)
        ys_f = ys.astype(np.float32)
        ones = np.ones_like(xs_f)

        # Back-project source pixels (in camera coordinates)
        K_src_inv = np.linalg.inv(K_src)
        homog_src = np.stack([xs_f, ys_f, ones], axis=0).reshape(3, -1)
        depths_flat = depth_src.reshape(-1)
        xyz_src_cam = (K_src_inv @ (homog_src * depths_flat))  # (3, N)

        # Transform source camera points to target camera coordinates
        T_src2tgt = E_tgt_w2c @ np.linalg.inv(E_src_w2c)
        R = T_src2tgt[:3, :3]
        t = T_src2tgt[:3, 3:4]
        xyz_tgt_cam = (R @ xyz_src_cam) + t  # (3, N)

        # Project to target pixels
        proj_tgt = K_tgt @ xyz_tgt_cam  # (3, N)
        z_tgt_flat = proj_tgt[2]
        xy_tgt = proj_tgt[:2] / np.clip(z_tgt_flat, 1e-8, None)
        x_tgt = xy_tgt[0].reshape(h, w).astype(np.float32)
        y_tgt = xy_tgt[1].reshape(h, w).astype(np.float32)
        z_tgt = xyz_tgt_cam[2].reshape(h, w).astype(np.float32)

        # Sample target depth at projected positions (bilinear)
        sampled_depth_tgt = cv2.remap(
            depth_tgt.astype(np.float32),
            x_tgt,
            y_tgt,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

        # Splat source->target depths into a target-shaped map for visualization
        u_tgt = np.round(x_tgt).astype(np.int32)
        v_tgt = np.round(y_tgt).astype(np.int32)
        valid_proj = (
            (u_tgt >= 0)
            & (u_tgt < wt)
            & (v_tgt >= 0)
            & (v_tgt < ht)
            & (z_tgt > 0)
        )
        depth_src_to_tgt = np.zeros((ht, wt), dtype=np.float32)
        depth_src_to_tgt[v_tgt[valid_proj], u_tgt[valid_proj]] = z_tgt[valid_proj]

        # Cycle back: target -> source using sampled target depths
        K_tgt_inv = np.linalg.inv(K_tgt)
        homog_tgt = np.stack([x_tgt, y_tgt, np.ones_like(x_tgt)], axis=0).reshape(3, -1)
        xyz_tgt_sampled = (K_tgt_inv @ (homog_tgt * sampled_depth_tgt.reshape(1, -1)))  # (3, N)
        T_tgt2src = E_src_w2c @ np.linalg.inv(E_tgt_w2c)
        R2 = T_tgt2src[:3, :3]
        t2 = T_tgt2src[:3, 3:4]
        xyz_src_cam_reproj = (R2 @ xyz_tgt_sampled) + t2  # (3, N)

        depth_reprojected = xyz_src_cam_reproj[2].reshape(h, w).astype(np.float32)
        proj_src = K_src @ xyz_src_cam_reproj
        xy_src_reproj = proj_src[:2] / np.clip(proj_src[2], 1e-8, None)
        x_reprojected = xy_src_reproj[0].reshape(h, w).astype(np.float32)
        y_reprojected = xy_src_reproj[1].reshape(h, w).astype(np.float32)

        # Errors on source grid
        pixel_error = np.sqrt((x_reprojected - xs_f) ** 2 + (y_reprojected - ys_f) ** 2)
        depth_error = np.abs(depth_reprojected - depth_src) / np.clip(depth_src, 1e-8, None)

        mask = (
            (pixel_error < float(self.pixel_threshold))
            & (depth_error < float(self.rel_depth_threshold))
            & valid_proj
            & (sampled_depth_tgt > 0)
        )

        return ConsistencyResult(
            mask_src=mask.astype(bool),
            depth_src_to_tgt=depth_src_to_tgt,
            depth_reprojected=depth_reprojected,
            pixel_error=pixel_error,
            depth_error=depth_error,
            z_tgt=z_tgt,
            x_tgt=x_tgt,
            y_tgt=y_tgt,
            x_reprojected=x_reprojected,
            y_reprojected=y_reprojected,
        )

    def create_individual_visualization(
        self,
        src_depth: np.ndarray,
        src_rgb: np.ndarray,
        tgt_depth: np.ndarray,
        tgt_rgb: np.ndarray,
        mask_src: np.ndarray,
        depth_src_to_tgt: np.ndarray,
        depth_reprojected: np.ndarray,
        pixel_error: np.ndarray,
        depth_error: np.ndarray,
        z_tgt: np.ndarray,
        x_tgt: np.ndarray,
        y_tgt: np.ndarray,
        x_reprojected: np.ndarray,
        y_reprojected: np.ndarray,
        src_view_idx: int,
        tgt_view_idx: int,
        src_view_id: int,
        tgt_view_id: int,
        output_path: Path,
        pixel_threshold: Optional[float] = None,
        rel_depth_threshold: Optional[float] = None,
    ) -> None:
        """Render a 4×4 grid of RGB/depth/error panels for a view pair.

        Uses the instance thresholds by default unless overrides are provided.
        """
        # Use instance thresholds if not overridden
        if pixel_threshold is None:
            pixel_threshold = float(self.pixel_threshold)
        if rel_depth_threshold is None:
            rel_depth_threshold = float(self.rel_depth_threshold)

        orig_height, orig_width = src_rgb.shape[:2]
        tgt_orig_height, tgt_orig_width = tgt_rgb.shape[:2]
        dust_height, dust_width = src_depth.shape[:2]

        # Prepare RGB projections in DUSt3R resolution
        src_rgb_resized = cv2.resize(src_rgb, (dust_width, dust_height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x_tgt_map = x_tgt.astype(np.float32)
        y_tgt_map = y_tgt.astype(np.float32)
        x_reprojected_map = x_reprojected.astype(np.float32)
        y_reprojected_map = y_reprojected.astype(np.float32)

        u_tgt = np.round(x_tgt_map).astype(np.int32)
        v_tgt = np.round(y_tgt_map).astype(np.int32)
        valid_proj = (
            (u_tgt >= 0)
            & (u_tgt < tgt_depth.shape[1])
            & (v_tgt >= 0)
            & (v_tgt < tgt_depth.shape[0])
            & (z_tgt > 0)
        )
        rgb_src_to_tgt_flat = np.zeros((tgt_depth.shape[0] * tgt_depth.shape[1], 3), dtype=np.float32)
        depth_buffer_flat = np.full(tgt_depth.shape[0] * tgt_depth.shape[1], np.inf, dtype=np.float32)
        src_colors_flat = src_rgb_resized.reshape(-1, 3)
        z_tgt_flat = z_tgt.reshape(-1)
        u_tgt_flat = u_tgt.reshape(-1)
        v_tgt_flat = v_tgt.reshape(-1)
        valid_indices = np.flatnonzero(valid_proj.reshape(-1))
        if valid_indices.size:
            depth_order = valid_indices[np.argsort(z_tgt_flat[valid_indices])]
            for idx in depth_order:
                dest_x = u_tgt_flat[idx]
                dest_y = v_tgt_flat[idx]
                dest_flat = dest_y * tgt_depth.shape[1] + dest_x
                depth_value = z_tgt_flat[idx]
                if depth_value < depth_buffer_flat[dest_flat]:
                    depth_buffer_flat[dest_flat] = depth_value
                    rgb_src_to_tgt_flat[dest_flat] = src_colors_flat[idx]
        src_to_tgt_rgb_small = rgb_src_to_tgt_flat.reshape(tgt_depth.shape[0], tgt_depth.shape[1], 3)

        u_reproj = np.round(x_reprojected_map).astype(np.int32)
        v_reproj = np.round(y_reprojected_map).astype(np.int32)
        valid_cycle = (
            (u_reproj >= 0)
            & (u_reproj < dust_width)
            & (v_reproj >= 0)
            & (v_reproj < dust_height)
            & valid_proj
            & (depth_reprojected > 0)
        )
        rgb_cycle_flat = np.zeros((dust_height * dust_width, 3), dtype=np.float32)
        depth_cycle_flat = np.full(dust_height * dust_width, np.inf, dtype=np.float32)
        depth_reproj_flat = depth_reprojected.reshape(-1)
        u_reproj_flat = u_reproj.reshape(-1)
        v_reproj_flat = v_reproj.reshape(-1)
        test_train_indices = np.flatnonzero(valid_cycle.reshape(-1))
        if test_train_indices.size:
            depth_cycle_order = test_train_indices[np.argsort(depth_reproj_flat[test_train_indices])]
            target_colors_flat = src_to_tgt_rgb_small.reshape(-1, 3)
            is_valid = (depth_buffer_flat > 0) & (depth_buffer_flat < np.inf)
            for idx in depth_cycle_order:
                dest_x = u_reproj_flat[idx]
                dest_y = v_reproj_flat[idx]
                dest_flat = dest_y * dust_width + dest_x
                depth_value = depth_reproj_flat[idx]

                if not is_valid[dest_flat]:
                    continue
                
                if depth_value < depth_cycle_flat[dest_flat]:
                    depth_cycle_flat[dest_flat] = depth_value
                    target_flat_idx = v_tgt_flat[idx] * tgt_depth.shape[1] + u_tgt_flat[idx]
                    rgb_cycle_flat[dest_flat] = target_colors_flat[target_flat_idx]
        test_train_test_rgb_small = rgb_cycle_flat.reshape(dust_height, dust_width, 3)

        src_to_tgt_rgb = cv2.resize(src_to_tgt_rgb_small, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)
        src_to_tgt_rgb = np.clip(src_to_tgt_rgb, 0, 255).astype(np.uint8)
        test_train_test_rgb = cv2.resize(test_train_test_rgb_small, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)
        test_train_test_rgb = np.clip(test_train_test_rgb, 0, 255).astype(np.uint8)

        src_to_tgt_mask = cv2.resize((np.linalg.norm(src_to_tgt_rgb_small, axis=2) > 0).astype(np.float32),
                                     (orig_width, orig_height),
                                     interpolation=cv2.INTER_NEAREST)
        test_train_test_mask = cv2.resize((np.linalg.norm(test_train_test_rgb_small, axis=2) > 0).astype(np.float32),
                                          (orig_width, orig_height),
                                          interpolation=cv2.INTER_NEAREST)

        tint_color = np.array([255, 255, 255], dtype=np.float32)

        src_to_tgt_rgb_filled = src_to_tgt_rgb.copy().astype(np.float32)
        invalid_src_to_tgt = src_to_tgt_mask <= 0
        if np.any(invalid_src_to_tgt):
            src_to_tgt_rgb_filled[~invalid_src_to_tgt] = src_to_tgt_rgb_filled[~invalid_src_to_tgt]  * 0.7 + tint_color * 0.3
        target_overlay_rgb = tgt_rgb.astype(np.float32).copy()
        target_overlay_rgb[~invalid_src_to_tgt] = target_overlay_rgb[~invalid_src_to_tgt] * 0.5 + src_to_tgt_rgb_filled[~invalid_src_to_tgt] * 0.5
        target_overlay_rgb = np.clip(target_overlay_rgb, 0, 255).astype(np.uint8)

        test_train_test_rgb_filled = test_train_test_rgb.copy().astype(np.float32)
        invalid_cycle = test_train_test_mask <= 0
        if np.any(invalid_cycle):
            test_train_test_rgb_filled[~invalid_cycle] = test_train_test_rgb_filled[~invalid_cycle] * 0.7 + tint_color * 0.3

        overlay_tinted = src_rgb.astype(np.float32).copy() 
        overlay_tinted[~invalid_cycle] = test_train_test_rgb_filled[~invalid_cycle] * 0.5 + src_rgb[~invalid_cycle] * 0.5
        source_overlay_rgb = np.clip(overlay_tinted, 0, 255).astype(np.uint8)

        # Resize DUSt3R outputs to original image resolution
        src_depth_resized = cv2.resize(src_depth, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)
        tgt_depth_resized = cv2.resize(tgt_depth, (tgt_orig_width, tgt_orig_height), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask_src.astype(np.uint8), (orig_width, orig_height), interpolation=cv2.INTER_NEAREST).astype(bool)
        depth_src_to_tgt_resized = cv2.resize(depth_src_to_tgt, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)
        depth_reprojected_resized = cv2.resize(depth_reprojected, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)
        pixel_error_resized = cv2.resize(pixel_error, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)
        depth_error_resized = cv2.resize(depth_error, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR)

        fig, axes = plt.subplots(4, 4, figsize=(24, 20))

        axes[0, 0].imshow(src_rgb)
        axes[0, 0].set_title(f'Source/Test RGB (View {src_view_idx}, ID {src_view_id})')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(tgt_rgb)
        axes[0, 1].set_title(f'Target/Input RGB (View {tgt_view_idx}, ID {tgt_view_id})')
        axes[0, 1].axis('off')

        im_src_depth = axes[0, 2].imshow(src_depth_resized, cmap='viridis')
        axes[0, 2].set_title(f'Source/Test Depth (View {src_view_idx})')
        axes[0, 2].axis('off')
        plt.colorbar(im_src_depth, ax=axes[0, 2], shrink=0.8)

        im_tgt_depth = axes[0, 3].imshow(tgt_depth_resized, cmap='viridis')
        axes[0, 3].set_title(f'Target/Train Depth (View {tgt_view_idx})')
        axes[0, 3].axis('off')
        plt.colorbar(im_tgt_depth, ax=axes[0, 3], shrink=0.8)

        axes[1, 0].imshow(test_train_test_rgb)
        axes[1, 0].set_title('B. Test → Train → Test (RGB)')
        axes[1, 0].axis('off')

        im_cycle_depth = axes[1, 1].imshow(depth_reprojected_resized, cmap='viridis')
        axes[1, 1].set_title('B. Test → Train → Test (Depth)')
        axes[1, 1].axis('off')
        plt.colorbar(im_cycle_depth, ax=axes[1, 1], shrink=0.8)

        axes[1, 2].imshow(src_to_tgt_rgb)
        axes[1, 2].set_title('A. Source/Test → Target/Input (RGB)')
        axes[1, 2].axis('off')

        im_intermediate = axes[1, 3].imshow(depth_src_to_tgt_resized, cmap='viridis')
        axes[1, 3].set_title('A. Source/Test → Target/Input (Depth)')
        axes[1, 3].axis('off')
        plt.colorbar(im_intermediate, ax=axes[1, 3], shrink=0.8)

        axes[2, 0].imshow(source_overlay_rgb)
        axes[2, 0].set_title('Source RGB + Test→Train→Test Overlay')
        axes[2, 0].axis('off')

        im_pixel_error = axes[2, 1].imshow(pixel_error_resized, cmap='hot', vmax=np.percentile(pixel_error_resized, 95))
        axes[2, 1].set_title('Pixel Displacement Error')
        axes[2, 1].axis('off')
        plt.colorbar(im_pixel_error, ax=axes[2, 1], shrink=0.8)

        axes[2, 2].imshow(target_overlay_rgb)
        axes[2, 2].set_title('Target RGB + Source→Target Overlay')
        axes[2, 2].axis('off')

        im_depth_error = axes[2, 3].imshow(depth_error_resized, cmap='hot', vmax=np.percentile(depth_error_resized, 95))
        axes[2, 3].set_title('Relative Depth Error')
        axes[2, 3].axis('off')
        plt.colorbar(im_depth_error, ax=axes[2, 3], shrink=0.8)

        src_rgb_norm = src_rgb.astype(np.float32) / 255.0
        pixel_error_binary = pixel_error_resized > pixel_threshold
        pixel_overlay = src_rgb_norm.copy()
        pixel_overlay[:, :, 0] = np.clip(pixel_overlay[:, :, 0] + pixel_error_binary.astype(np.float32) * 0.5, 0, 1)
        axes[3, 0].imshow(pixel_overlay)
        axes[3, 0].set_title('High Pixel Error Overlay (Binary)')
        axes[3, 0].axis('off')

        depth_error_binary = depth_error_resized > rel_depth_threshold
        depth_overlay = src_rgb_norm.copy()
        depth_overlay[:, :, 0] = np.clip(depth_overlay[:, :, 0] + depth_error_binary.astype(np.float32) * 0.5, 0, 1)
        axes[3, 1].imshow(depth_overlay)
        axes[3, 1].set_title('High Depth Error Overlay (Binary)')
        axes[3, 1].axis('off')

        axes[3, 2].imshow(mask_resized, cmap='gray')
        axes[3, 2].set_title('Consistency Mask (Source Frame)')
        axes[3, 2].axis('off')

        mask_overlay = src_rgb_norm.copy()
        mask_overlay[:, :, 0] = np.clip(mask_overlay[:, :, 0] + (~mask_resized).astype(np.float32) * 0.4, 0, 1)
        axes[3, 3].imshow(mask_overlay)
        axes[3, 3].set_title('Consistency Overlay (Binary)')
        axes[3, 3].axis('off')

        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
