"""PSNR / SSIM / LPIPS evaluators used for every reported number.

``Evaluator(crop_border=True)`` scores the unmasked cells; it drops a 5% border
on every side. ``MaskedEvaluator(crop_border=False)`` scores the masked cells:
each metric is averaged over the pixels where ``mask`` is 1.
"""
import math

import lpips
import torch
import torch.nn as nn
from torchmetrics.image import (
    LearnedPerceptualImagePatchSimilarity,
    StructuralSimilarityIndexMeasure,
)


def _crop_border(*tensors, margin=0.05):
    h, w = tensors[0].shape[-2:]
    y0 = int(math.ceil(margin * h))
    y1 = int(math.floor((1 - margin) * h))
    x0 = int(math.ceil(margin * w))
    x1 = int(math.floor((1 - margin) * w))
    return [t[..., y0:y1, x0:x1] for t in tensors]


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
            "lpips": lambda pred, gt: self.lpips(self.norm(pred), self.norm(gt)),
        }

    @staticmethod
    def norm(img):
        return (img * 2 - 1).clamp(-1, 1)

    def metric_names(self):
        return self.metrics.keys()

    def forward(self, img_pred, img_gt, **kwargs):
        if self.crop_border:
            img_gt, img_pred = _crop_border(img_gt, img_pred)

        return {
            name: func(img_pred, img_gt).cpu().item()
            for name, func in self.metrics.items()
        }


class MaskedEvaluator(Evaluator):
    def __init__(self, crop_border=False):
        nn.Module.__init__(self)
        self.crop_border = crop_border
        self.psnr = lambda pred, gt, mask: -10 * torch.log10(
            ((pred - gt) ** 2 * mask).sum() / mask.sum().clamp_min(1e-6)
        )

        self._ssim = StructuralSimilarityIndexMeasure(data_range=1.0, return_full_image=True)
        self._lpips = lpips.LPIPS(net="vgg", spatial=True)

        self.metrics = {
            "psnr": self.psnr,
            "ssim": self.ssim,
            "lpips": self.lpips,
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
            img_gt, img_pred, mask = _crop_border(img_gt, img_pred, mask)

        return {
            name: func(img_pred, img_gt, mask).cpu().item()
            for name, func in self.metrics.items()
        }
