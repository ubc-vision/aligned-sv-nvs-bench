from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def _image_to_numpy(image):
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    else:
        image = np.asarray(image)

    if image.ndim == 2:
        image = image[..., None]
    if (
        image.ndim == 3
        and image.shape[0] in (1, 3, 4)
        and image.shape[-1] not in (1, 3, 4)
    ):
        image = np.moveaxis(image, 0, -1)

    return image


def images_are_close(image_a, image_b, atol=5.0, rtol=0.0):
    image_a = _image_to_numpy(image_a)
    image_b = _image_to_numpy(image_b)

    if image_b.shape[:2] != image_a.shape[:2]:
        image_b_t = torch.from_numpy(image_b).permute(2, 0, 1)[None].float()
        image_b = F.interpolate(
            image_b_t,
            size=image_a.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0].permute(1, 2, 0).numpy()

    return np.allclose(image_a, image_b, atol=atol, rtol=rtol)


def image_mean_abs_diff(image_a, image_b):
    image_a = _image_to_numpy(image_a).astype(np.float64)
    image_b = _image_to_numpy(image_b).astype(np.float64)

    if image_b.shape[:2] != image_a.shape[:2]:
        image_b_t = torch.from_numpy(image_b).permute(2, 0, 1)[None].float()
        image_b = F.interpolate(
            image_b_t,
            size=image_a.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0].permute(1, 2, 0).numpy()

    return float(np.abs(image_a - image_b).mean())


def closest_image(image, candidates):
    """
    Find the candidate image closest to `image` by mean abs diff (0-255 scale).

    Args:
        image: the image to verify
        candidates: a list of images to compare against

    Returns:
        (index, error) of the closest candidate
    """
    errors = [image_mean_abs_diff(image, c) for c in candidates]
    index = int(np.argmin(errors))
    return index, errors[index]


def overlay_red_mask(
    img: torch.Tensor,
    mask: Optional[torch.Tensor],
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Overlay a red mask on an image for visualization.

    Args:
        img:  (B, H, W, 3) in [0, 1]
        mask: (B, H, W) bool or float
        alpha: opacity of the red overlay in [0, 1]

    Returns:
        (B, H, W, 3) image with red overlay
    """
    if mask is None:
        return img

    assert img.ndim == 4 and img.shape[-1] == 3
    assert mask.ndim == 3
    
    # The overlay is red where the mask is 0 (transparent)
    m = (1 - mask.to(dtype=img.dtype)).clamp(0, 1)[..., None] * alpha
    red = img.new_tensor([1.0, 0.0, 0.0])  # broadcasted

    return img * (1 - m) + red * m


def apply_black_mask(
    img: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Set pixels to black where mask is 0 (invalid regions).

    Args:
        img:  (B, H, W, 3) in [0, 1]
        mask: (B, H, W) bool or float; 1 = valid, 0 = invalid

    Returns:
        (B, H, W, 3) image with invalid regions set to black
    """
    if mask is None:
        return img

    assert img.ndim == 4 and img.shape[-1] == 3
    assert mask.ndim == 3

    m = mask.to(dtype=img.dtype).clamp(0, 1)[..., None]
    return img * m
