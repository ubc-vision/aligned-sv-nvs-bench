import cv2
import torch
import torch.nn.functional as F
from fused_ssim import FusedSSIMMap
from typing import Optional


def add_label(img, label, position="top"):
    img_labeled = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    color = (255, 255, 0)  # Yellow in RGB

    (text_w, text_h), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )

    if position == "top":
        # Add black background for text
        cv2.rectangle(
            img_labeled,
            (5, 5),
            (text_w + 10, text_h + baseline + 10),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            img_labeled,
            label,
            (10, text_h + 10),
            font,
            font_scale,
            color,
            thickness,
        )

    return img_labeled


class LossModule:
    """Loss helpers shared by the training loop (SSIM residual computation)."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def compute_per_pixel_ssim_residual(
        self, colors: torch.Tensor, pixels: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-pixel (1-SSIM) residual using fused_ssim."""
        pred = colors.permute(0, 3, 1, 2).contiguous()
        target = pixels.permute(0, 3, 1, 2).contiguous()

        C1 = 0.01**2
        C2 = 0.03**2
        ssim_map = FusedSSIMMap.apply(C1, C2, pred, target, "same")
        return (1.0 - ssim_map).mean(dim=1)
