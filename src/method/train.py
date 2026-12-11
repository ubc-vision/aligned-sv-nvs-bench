# Adapted from gsplat (https://github.com/nerfstudio-project/gsplat), examples/simple_trainer.py.
# Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors.
# Licensed under the Apache License, Version 2.0. Modified by the aligned-sv-nvs-bench authors.
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import tqdm
import tyro
import yaml
from src.method.config import Config, DataSource
from src.method.datasets.colmap import Dataset, Parser
from src.method.datasets.traj import (
    generate_dolly_in_path,
    generate_dolly_out_path,
    generate_ellipse_path_z,
    generate_interpolated_path,
    generate_named_view_pose,
    generate_novel_view_poses,
    generate_orbit_360_path,
    generate_spiral_path,
)
from fused_ssim import fused_ssim
from src.method.losses import LossModule, add_label
from src.method.model import create_splats_with_optimizers
from src.method import pose
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal, assert_never
from src.method.visual.image import apply_black_mask
from src.method.utils import CameraOptModule, apply_mask, set_random_seed, rotmat2qvec
from src.method.evaluator import MaskedEvaluator, PoseManager

from gsplat import export_splats
from gsplat.compression import PngCompression
from gsplat.distributed import cli
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy

# Dynamically import viewer (optional dependency)
try:
    import viser
    from gsplat_viewer import GsplatViewer, GsplatRenderTabState
    from nerfview import CameraState, RenderTabState, apply_float_colormap
    VIEWER_AVAILABLE = True
except ImportError:
    GsplatViewer = None
    GsplatRenderTabState = None
    VIEWER_AVAILABLE = False
    print("Warning: gsplat_viewer not available. Viewer functionality will be disabled.")

def _set_grad(x, value: bool):
    if isinstance(x, torch.nn.Parameter):
        x.requires_grad_(value)
    elif isinstance(x, torch.nn.ParameterDict):
        for k in x.keys():
            x[k].requires_grad_(value)
    elif isinstance(x, torch.nn.Module):
        for p in x.parameters():
            p.requires_grad_(value)
    else:
        raise ValueError(f"Unknown type: {type(x)}")


def grad_on_(x: Union[torch.nn.Parameter, torch.nn.ParameterDict, torch.nn.Module]):
    _set_grad(x, True)


def grad_off_(x: Union[torch.nn.Parameter, torch.nn.ParameterDict, torch.nn.Module]):
    _set_grad(x, False)

# Optimizer-key groups for experiment routing.
# Geometry group: Gaussian positions, scales, and rotations.
_GEOM_OPTIMIZER_KEYS: List[str] = ["means", "scales", "quats"]
# Appearance group: spherical-harmonic color coefficients and opacity.
_APP_OPTIMIZER_KEYS: List[str] = ["sh0", "shN", "opacities"]

class Runner:
    """Engine for training and testing."""

    def __init__(
        self, local_rank: int, world_rank, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42 + local_rank)

        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"

        self.render_mode = "RGB"
        if cfg.depth_loss:
            self.render_mode = "RGB+ED"

        self.step = -1

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)

        # dump original command line arguments
        with open(f"{cfg.result_dir}/run.sh", "w") as f:
            f.write(" ".join([sys.executable, *sys.argv]))
            f.write("\n")

        # Setup output directories.
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)
        self.ply_dir = f"{cfg.result_dir}/ply"
        os.makedirs(self.ply_dir, exist_ok=True)

        # Tensorboard
        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            resize_width=cfg.resize_width,
            resize_height=cfg.resize_height,
            sfm_mode=cfg.sfm_mode,
            raw_init_dir=cfg.raw_init_dir,
            force_ply_init=cfg.force_ply_init,
            init_source=cfg.init_source,
            raw_apply_valid_mask=cfg.raw_apply_valid_mask,
            raw_apply_ff_mask=cfg.raw_apply_ff_mask,
        )
        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=True, # cfg.depth_loss,
        )
        self.testset = Dataset(self.parser, split="test", use_covisible_mask=cfg.use_covisible_mask)

        # Build real index pool for experiment routing.
        n_train = len(self.trainset)
        real_ids: List[int] = (
            cfg.real_train_ids if cfg.real_train_ids is not None else [0]
        )
        real_ids = [i for i in real_ids if 0 <= i < n_train]
        if not real_ids:
            real_ids = [0]
        self.real_indices: List[int] = real_ids
        print(
            f"[Runner] Experiment mode: {cfg.experiment_mode} | "
            f"real indices: {self.real_indices}"
        )

        if cfg.debug_residual_image_id < 0:
            n = len(self.trainset)
            cfg.debug_residual_image_id = random.randint(1, n - 1) if n > 1 else 0
        data_dir_path = Path(cfg.data_dir)
        self._is_dtu_scene = (
            data_dir_path.name.startswith("scan") and data_dir_path.parent.name.lower() == "dtu"
        )
        self._submission_mask_dir: Optional[Path] = None
        if cfg.use_dtu_submission_masks:
            raise ValueError(
                "use_dtu_submission_masks is deprecated and must be False. "
                "DTU submission masks are now AND-combined into the dataset "
                "covisible masks at assets/data/canonical/dtu/<scene>/masks/ (and "
                "assets/data/pseudo/dtu/<scene>/test_covisible/) via "
                "method/data_processing/extract_dtu_submission_masks.py — "
                "the runtime override is no longer needed and was causing "
                "ours to score on a different mask set than the baselines."
            )
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        # Model
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            means_lr=cfg.means_lr,
            scales_lr=cfg.scales_lr,
            opacities_lr=cfg.opacities_lr,
            quats_lr=cfg.quats_lr,
            sh0_lr=cfg.sh0_lr,
            shN_lr=cfg.shN_lr,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            visible_adam=cfg.visible_adam,
            batch_size=cfg.batch_size,
            feature_dim=None,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
            point_downsample_percent=cfg.point_downsample_percent,
            point_downsample_beta=cfg.point_downsample_beta,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        # Save the actual init point cloud (post-filter, post-normalize, post-downsample).
        # Skip in eval-only mode (cfg.ckpt set): the init splats are overwritten by the
        # loaded checkpoint, so this ~25 MB file would be meaningless and is pure disk
        # bloat across the eval factorial (issue #264).
        if cfg.ckpt is None:
            init_means = self.splats["means"].detach().cpu().numpy()
            init_sh0 = self.splats["sh0"].detach().cpu().numpy()  # [N, 1, 3] SH coeffs
            init_rgb = (init_sh0[:, 0, :] * 0.28209479177387814 + 0.5).clip(0, 1)  # SH0 → linear RGB
            init_rgb_u8 = (init_rgb * 255).astype(np.uint8)
            from plyfile import PlyData, PlyElement
            verts = np.zeros(
                len(init_means),
                dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                       ("red", "u1"), ("green", "u1"), ("blue", "u1")],
            )
            verts["x"], verts["y"], verts["z"] = init_means[:, 0], init_means[:, 1], init_means[:, 2]
            verts["red"], verts["green"], verts["blue"] = init_rgb_u8[:, 0], init_rgb_u8[:, 1], init_rgb_u8[:, 2]
            init_ply_path = f"{cfg.result_dir}/init_points.ply"
            PlyData([PlyElement.describe(verts, "vertex")]).write(init_ply_path)
            print(f"[Trainer] Saved init point cloud ({len(init_means)} pts) → {init_ply_path}")

        # Densification Strategy
        self.cfg.strategy.check_sanity(self.splats, self.optimizers)

        if isinstance(self.cfg.strategy, DefaultStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        elif isinstance(self.cfg.strategy, MCMCStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state()
        else:
            assert_never(self.cfg.strategy)

        # Compression Strategy
        self.compression_method = None
        if cfg.compression is not None:
            if cfg.compression == "png":
                self.compression_method = PngCompression()
            else:
                raise ValueError(f"Unknown compression strategy: {cfg.compression}")

        # Losses & Metrics.
        self.evaluator = MaskedEvaluator(crop_border=False).to(self.device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.loss_module = LossModule(cfg)

        if cfg.lpips_net == "alex":
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="alex", normalize=True
            ).to(self.device)
        elif cfg.lpips_net == "vgg":
            # The 3DGS official repo uses lpips vgg, which is equivalent with the following:
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="vgg", normalize=False
            ).to(self.device)
        else:
            raise ValueError(f"Unknown LPIPS network: {cfg.lpips_net}")

        # Viewer
        if not self.cfg.disable_viewer:
            if not VIEWER_AVAILABLE:
                print("Warning: Viewer is not available. Disabling viewer.")
                self.cfg.disable_viewer = True
            else:
                self.server = viser.ViserServer(port=cfg.port, verbose=False)
                self.viewer = GsplatViewer(
                    server=self.server,
                    render_fn=self._viewer_render_fn,
                    output_dir=Path(cfg.result_dir),
                    mode="training",
                )
        
        self.pose_manager = PoseManager(self.parser)
        reordered_test_ids = self.pose_manager.reorder_by_camera_traversal()
        self.testset.parser.reorder(reordered_test_ids)

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        rasterize_mode: Optional[Literal["classic", "antialiased"]] = None,
        camera_model: Optional[Literal["pinhole", "ortho", "fisheye"]] = None,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        C = camtoworlds.shape[0]
        means = self.splats["means"]  # [N, 3]
        
        # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
        # rasterization does normalization internally
        quats = self.splats["quats"]  # [N, 4]
        
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]

        image_ids = kwargs.pop("image_ids", None)
        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        if rasterize_mode is None:
            rasterize_mode = "antialiased" if self.cfg.antialiased else "classic"
        if camera_model is None:
            camera_model = self.cfg.camera_model
        if self.cfg.bg_color == "white":
            kwargs.update(backgrounds=torch.ones(C, 3, device=self.device)) # [C, 3]
        elif self.cfg.bg_color == "grey":
            kwargs.update(backgrounds=torch.full((C, 3), 0.5, device=self.device)) # [C, 3]

        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode=rasterize_mode,
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            **kwargs,
        )
        return render_colors, render_alphas, info

    def rasterize_positions(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        **kwargs,
    ) -> Tensor:
        """Rasterize Gaussian splats but output the 3D positions instead of colors."""
        means = self.splats["means"]  # [N, 3]
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]
        
        # Use positions directly as colors
        position_colors = means  # [N, 3]
        
        rasterize_mode = "antialiased" if self.cfg.antialiased else "classic"
        render_positions, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=position_colors,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode=rasterize_mode,
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            **kwargs,
        )
        
        return render_positions

    def _resize_mask(self, mask: Optional[torch.Tensor], target_hw: Tuple[int, int]) -> Optional[torch.Tensor]:
        """Resize a (B,H,W) or (H,W) mask to target size using nearest neighbor."""
        if mask is None:
            return None
        if mask.shape[-2:] == target_hw:
            return mask
        if mask.ndim == 2:
            mask_in = mask[None, None, ...]
        elif mask.ndim == 3:
            mask_in = mask[:, None, ...]
        else:
            raise ValueError(f"Unsupported mask shape: {mask.shape}")
        resized = F.interpolate(mask_in.float(), size=target_hw, mode="nearest")
        return resized.squeeze(1).to(dtype=torch.bool)

    def _next_trainloader_batch(self) -> Dict[str, Tensor]:
        try:
            return next(self.trainloader_iter)
        except StopIteration:
            self.trainloader_iter = iter(self.trainloader)
            return next(self.trainloader_iter)

    def _next_real_batch(self) -> Dict[str, Tensor]:
        """Return the next batch from the real-image subset loader."""
        try:
            return next(self.real_loader_iter)
        except StopIteration:
            self.real_loader_iter = iter(self.real_loader)
            return next(self.real_loader_iter)

    def _batch_for(self, source: DataSource) -> Dict[str, Tensor]:
        if source == "all":
            return self._next_trainloader_batch()
        if source == "real":
            return self._next_real_batch()
        raise ValueError(f"Unknown data source: {source!r}")

    def _loss_weight_for(self, source: DataSource) -> float:
        if source in ("all", "real"):
            return self.cfg.real_loss_weight
        raise ValueError(f"Unknown data source: {source!r}")

    def _step_selected_optimizers(
        self,
        optimizer_keys: Optional[List[str]],
        visibility_mask=None,
    ) -> None:
        """Step (and zero grad) only the specified optimizers.

        Parameters
        ----------
        optimizer_keys:
            Keys of ``self.optimizers`` to step.  ``None`` means step *all*
            non-deform optimizers.
        visibility_mask:
            Passed through to SelectiveAdam when ``cfg.visible_adam`` is True.
        """
        keys = optimizer_keys if optimizer_keys is not None else list(self.optimizers.keys())
        for key in keys:
            optimizer = self.optimizers.get(key)
            if optimizer is None:
                continue
            if self.cfg.visible_adam and visibility_mask is not None:
                optimizer.step(visibility_mask)
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    def train_iter(
        self,
        step: int,
        data: Dict[str, Tensor],
        pbar,
        schedulers,
        max_steps: int,
        global_tic: float,
        tic: Optional[float] = None,
        optimizer_keys: Optional[List[str]] = None,
        loss_weight: float = 1.0,
        run_strategy: bool = True,
        step_schedulers: bool = True,
        release_viewer_lock: bool = True,
        run_housekeeping: bool = True,
    ) -> None:
        """Single training iteration.

        Parameters
        ----------
        optimizer_keys:
            Which optimizers to step after backward.  ``None`` → step all.
        loss_weight:
            Scalar multiplier applied to the total loss before ``.backward()``.
        run_strategy:
            Whether to call ``strategy.step_pre_backward`` /
            ``step_post_backward``.  Set to ``False`` for the geometry-only
            sub-pass in ``rgb_1img_geom_all``.
        step_schedulers:
            Whether to advance LR schedulers.  Set to ``False`` for all but
            the last sub-pass in a multi-pass step (e.g., the geometry pass
            in ``rgb_1img_geom_all``) to avoid over-decaying the learning rate.
        release_viewer_lock:
            Whether to release the viewer lock at the end of this call.  Set
            to ``False`` for the first sub-pass in ``rgb_1img_geom_all`` so the lock
            is only released once per training step.
        run_housekeeping:
            Whether to run per-step housekeeping (checkpoint saving, PLY
            export, periodic eval, compression).  Set to ``False`` for all but
            the last sub-pass in ``rgb_1img_geom_all`` to avoid duplicate I/O.
        """
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [1, 4, 4]
        Ks = data["K"].to(device)  # [1, 3, 3]
        pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
        num_train_rays_per_step = pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
        image_ids = data["image_id"].to(device)
        masks = data["mask"].to(device) if "mask" in data else None  # [1, H, W]
        if cfg.depth_loss:
            points = data["points"].to(device)  # [1, M, 2]
            depths_gt = data["depths"].to(device)  # [1, M]

        height, width = pixels.shape[1:3]

        base_mask = None
        if masks is not None:
            base_mask = self._resize_mask(masks, (height, width))
            if base_mask is not None:
                first_mask = image_ids == 0
                if first_mask.any():
                    base_mask[first_mask] = True

        # sh schedule
        sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

        is_first = image_ids[0].item() == 0

        if is_first:
            gt_cam_id = next(iter(self.testset.parser.gt_train_c2w.keys()))
            self.pose_manager.gaus_world_c2w[gt_cam_id] = (
                camtoworlds_gt[0].cpu().numpy().astype(np.float32)
            )

        # forward
        renders, alphas, info = self.rasterize_splats(
            camtoworlds=camtoworlds,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=sh_degree_to_use,
            near_plane=cfg.near_plane,
            far_plane=cfg.far_plane,
            image_ids=image_ids,
            render_mode=self.render_mode,
        )
        colors = renders[..., :3]
        depths = renders[..., -1:] if renders.shape[-1] >= 4 else None

        if cfg.random_bkgd:
            bkgd = torch.rand(1, 3, device=device)
            colors = colors + bkgd * (1.0 - alphas)

        self.cfg.strategy.step_pre_backward(
            params=self.splats,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=step,
            info=info,
        ) if run_strategy else None

        # loss
        photo_residual = F.l1_loss(colors, pixels, reduction="none").mean(dim=-1)
        if base_mask is not None:
            mask_sum = base_mask.sum()
            if mask_sum.item() < 1:
                photo_loss = photo_residual.mean()
            else:
                photo_loss = (photo_residual * base_mask).sum() / mask_sum
        else:
            photo_loss = photo_residual.mean()

        ssim_colors = colors
        ssim_pixels = pixels
        if base_mask is not None:
            ssim_colors = apply_mask(colors, base_mask)
            ssim_pixels = apply_mask(pixels, base_mask)
        ssimloss = 1.0 - fused_ssim(
            ssim_colors.permute(0, 3, 1, 2),
            ssim_pixels.permute(0, 3, 1, 2),
            padding="valid",
        )
        rgb_loss = photo_loss

        loss = rgb_loss + ssimloss * cfg.ssim_lambda

        if cfg.depth_loss:
            # query depths from depth map
            points = torch.stack(
                [
                    points[:, :, 0] / (width - 1) * 2 - 1,
                    points[:, :, 1] / (height - 1) * 2 - 1,
                ],
                dim=-1,
            )  # normalize to [-1, 1]
            grid = points.unsqueeze(2)  # [1, M, 1, 2]
            depths = F.grid_sample(
                depths.permute(0, 3, 1, 2), grid, align_corners=True
            )  # [1, 1, M, 1]
            depths = depths.squeeze(3).squeeze(1)  # [1, M]
            # calculate loss in disparity space
            disp = torch.where(depths > 0.0, 1.0 / depths, torch.zeros_like(depths))
            disp_gt = 1.0 / depths_gt  # [1, M]
            depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
            loss += depthloss * cfg.depth_lambda

        # regularizations
        scale_reg_loss = None
        if cfg.opacity_reg > 0.0:
            loss += cfg.opacity_reg * torch.sigmoid(self.splats["opacities"]).mean()
        if cfg.scale_reg > 0.0:
            scale_reg_loss = torch.exp(self.splats["scales"]).mean()
            loss += cfg.scale_reg * scale_reg_loss

        (loss * loss_weight).backward()

        desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
        desc += f"rgb={rgb_loss.item():.6f}| "

        if cfg.depth_loss:
            desc += f"depth loss={depthloss.item():.6f}| "

        pbar.set_description(desc)

        if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
            mem = torch.cuda.max_memory_allocated() / 1024**3
            self.writer.add_scalar("train/loss", loss.item(), step)
            self.writer.add_scalar("train/photo_loss", photo_loss.item(), step)
            self.writer.add_scalar("train/rgb_loss", rgb_loss.item(), step)
            self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
            self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
            self.writer.add_scalar("train/mem", mem, step)
            if cfg.depth_loss:
                self.writer.add_scalar("train/depthloss", depthloss.item(), step)
            if scale_reg_loss is not None:
                self.writer.add_scalar("train/scale_reg_loss", scale_reg_loss.item(), step)
            self.writer.flush()

        # save checkpoint before updating the model
        if run_housekeeping and (
            step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1
        ):
            mem = torch.cuda.max_memory_allocated() / 1024**3
            stats = {
                "mem": mem,
                "ellipse_time": time.time() - global_tic,
                "num_GS": len(self.splats["means"]),
            }
            print("Step: ", step, stats)
            with open(
                f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                "w",
            ) as f:
                json.dump(stats, f)
            ckpt_data = {"step": step, "splats": self.splats.state_dict()}
            torch.save(
                ckpt_data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
            )
        if run_housekeeping and (
            step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
        ) and cfg.save_ply:

            sh0 = self.splats["sh0"]
            shN = self.splats["shN"]

            means = self.splats["means"]
            scales = self.splats["scales"]
            quats = self.splats["quats"]
            opacities = self.splats["opacities"]
            export_splats(
                means=means,
                scales=scales,
                quats=quats,
                opacities=opacities,
                sh0=sh0,
                shN=shN,
                format="ply",
                save_to=f"{self.ply_dir}/point_cloud_{step}.ply",
            )

        # Turn Gradients into Sparse Tensor before running optimizer
        if cfg.sparse_grad:
            assert cfg.packed, "Sparse gradients only work with packed mode."
            gaussian_ids = info["gaussian_ids"]
            for k in self.splats.keys():
                grad = self.splats[k].grad
                if grad is None or grad.is_sparse:
                    continue
                self.splats[k].grad = torch.sparse_coo_tensor(
                    indices=gaussian_ids[None],  # [1, nnz]
                    values=grad[gaussian_ids],  # [nnz, ...]
                    size=self.splats[k].size(),  # [N, ...]
                    is_coalesced=len(Ks) == 1,
                )

        # optimize
        visibility_mask = (info["radii"] > 0).any(0) if cfg.visible_adam else None
        self._step_selected_optimizers(optimizer_keys, visibility_mask=visibility_mask)

        for scheduler in schedulers:
            if step_schedulers:
                scheduler.step()

        # Run post-backward steps after backward and optimizer
        # Only run when run_strategy=True; step_pre_backward must have been
        # called first (it calls retain_grad on means2d), so skipping here
        # when run_strategy=False avoids the NoneType.grad crash in the first
        # sub-pass of rgb_1img_geom_all.
        if run_strategy:
            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )
            else:
                assert_never(self.cfg.strategy)

        # eval train set at eval_steps if requested
        if run_housekeeping and cfg.eval_train and step in [i - 1 for i in cfg.eval_steps]:
            self.eval(step, stage="train")

        # run compression
        if run_housekeeping and cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
            self.run_compression(step=step)

        if not cfg.disable_viewer and release_viewer_lock:
            self.viewer.lock.release()
            if tic is not None:
                num_train_steps_per_sec = 1.0 / (max(time.time() - tic, 1e-10))
                num_train_rays_per_sec = num_train_rays_per_step * num_train_steps_per_sec
                # Update the viewer state.
                self.viewer.render_tab_state.num_train_rays_per_sec = (
                    num_train_rays_per_sec
                )
            # Update the scene.
            self.viewer.update(step, num_train_rays_per_step)
    
    def train(self):
        cfg = self.cfg
        world_rank = self.world_rank

        # Dump cfg.
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]
        if world_rank == 0:
            print("=" * 80)
            print("=== GAUSSIAN TRAINING STAGE ===")
            print("=" * 80)

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=1,
            persistent_workers=True,
            pin_memory=True,
        )
        
        self.trainloader = trainloader
        self.trainloader_iter = iter(trainloader)

        # Build real subset loader for experiment routing.
        _loader_kwargs = dict(
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=1,
            persistent_workers=True,
            pin_memory=True,
        )
        real_subset = torch.utils.data.Subset(self.trainset, self.real_indices)
        self.real_loader = torch.utils.data.DataLoader(real_subset, **_loader_kwargs)
        self.real_loader_iter = iter(self.real_loader)

        # Optimizer-key groups used by experiment routing -------
        # (module-level constants _GEOM_OPTIMIZER_KEYS / _APP_OPTIMIZER_KEYS)
        # --------------------------------------------------------

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            self.step = step
            tic = None
            if not cfg.disable_viewer:
                while self.viewer.state == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            app_source = cfg.app_source
            geom_source = cfg.geom_source
            updates: List[Tuple[Dict[str, Tensor], Optional[List[str]], float]] = []

            if geom_source != "none" and geom_source != app_source:
                updates.append(
                    (
                        self._batch_for(geom_source),
                        _GEOM_OPTIMIZER_KEYS,
                        self._loss_weight_for(geom_source),
                    )
                )

            if app_source != "none":
                optimizer_keys = None if app_source == geom_source else _APP_OPTIMIZER_KEYS
                updates.append(
                    (
                        self._batch_for(app_source),
                        optimizer_keys,
                        self._loss_weight_for(app_source),
                    )
                )

            for i, (data, optimizer_keys, loss_weight) in enumerate(updates):
                is_last = i == len(updates) - 1
                self.train_iter(
                    step=step,
                    data=data,
                    pbar=pbar,
                    schedulers=schedulers,
                    max_steps=max_steps,
                    global_tic=global_tic,
                    tic=tic,
                    optimizer_keys=optimizer_keys,
                    loss_weight=loss_weight,
                    run_strategy=is_last,
                    step_schedulers=is_last,
                    release_viewer_lock=is_last,
                    run_housekeeping=is_last,
                )

    @torch.no_grad()
    def eval(self, step: int, stage: str = "test"):
        """Entry for evaluation."""
        print(f"Running evaluation on {stage} set...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        # Select dataset based on stage
        if stage == "train":
            dataset = self.trainset
        elif stage == "test":
            dataset = self.testset
        else:
            raise ValueError(f"Unknown stage: {stage}")

        valloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=0
        )
        if len(dataset) == 0:
            print(f"No samples found in {stage} split; skipping evaluation.")
            return

        # Create subdirectories for GT and renders like InstantSplat
        render_dir = Path(f"{cfg.result_dir}/{stage}/ours_{step}")
        render_dir.mkdir(parents=True, exist_ok=True)
        (render_dir / "gt").mkdir(exist_ok=True)
        (render_dir / "renders").mkdir(exist_ok=True)
        if cfg.depth_loss:
            (render_dir / "renders_vis").mkdir(exist_ok=True)
        if stage == "test":
            (render_dir / "mask").mkdir(exist_ok=True)
            (render_dir / "masked_render_vs_gt").mkdir(exist_ok=True)

        ellipse_time = 0
        metrics = defaultdict(list)
        dropped_submission_views = []
        processed_views = 0
        

        grad_off_(self.splats)
        if cfg.use_pnp_refinement and cfg.debug:
            debug_dir = Path(f"{cfg.result_dir}/debug/pnp_matches")
            debug_dir.mkdir(parents=True, exist_ok=True)

        train_cam_id = next(iter(self.testset.parser.gt_train_c2w.keys()))
        self.pose_manager.gaus_world_c2w = {
            train_cam_id: self.pose_manager.gaus_world_c2w[train_cam_id]
        }

        # Add progress bar for evaluation
        eval_pbar = tqdm.tqdm(valloader, desc=f"Evaluating {stage} set", leave=False)
        for i, data in enumerate(eval_pbar):
            image_id = data["image_id"]
            image_name = data["image_name"][0]
            camera_id = data["camera_id"].item() if "camera_id" in data else image_id.item()
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            masks = data["mask"].to(device) if "mask" in data else None
            height, width = pixels.shape[1:3]

            if stage == "test" and cfg.use_dtu_submission_masks and self._is_dtu_scene:
                submission_mask_path = self._resolve_submission_mask_path(image_name, camera_id)
                if submission_mask_path is None:
                    dropped_submission_views.append(
                        {
                            "image_name": image_name,
                            "camera_id": int(camera_id),
                            "reason": "not_in_submission_masks",
                        }
                    )
                    continue
                mask_img = imageio.imread(submission_mask_path)
                if mask_img.ndim == 3:
                    mask_img = mask_img[..., 0]
                submission_mask = (mask_img > 127)
                # Center crop to 1280x1024, then resize to match image (no override)
                h, w = submission_mask.shape[:2]
                if w >= 1280 and h >= 1024:
                    left = (w - 1280) // 2
                    top = (h - 1024) // 2
                    submission_mask = submission_mask[top : top + 1024, left : left + 1280]
                submission_mask = cv2.resize(
                    submission_mask.astype(np.uint8), (width, height),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                masks = torch.from_numpy(submission_mask).unsqueeze(0).to(device)

            pose_refine_mask = self._resize_mask(masks, (height, width))
            if pose_refine_mask is None:
                pose_refine_mask = torch.ones(
                    (pixels.shape[0], height, width),
                    device=device,
                    dtype=torch.bool,
                )
            else:
                pose_refine_mask = pose_refine_mask.to(device=device, dtype=torch.bool)

            torch.cuda.synchronize()
            tic = time.time()

            initial_colors = None
            is_need_pnp_refinement = cfg.use_pnp_refinement and stage == "test"
            is_need_tto = cfg.eval_pose_opt and stage == "test"

            closest_cam_id = next(iter(self.testset.parser.gt_train_c2w.keys()))
            refined_camtoworld = None
            pnp_status = PNP_FAIL = 0
            PNP_SUCCESS = 1
            debug_rendered_pts = None
            debug_gt_pts = None
            if is_need_pnp_refinement:
                camtoworld_list, cam_ids = self.pose_manager.list_closest_cameras(
                    q_camera_id=camera_id
                )
                pixels_rgb = pixels.permute(0, 3, 1, 2)
                for cam_idx in range(len(camtoworld_list)):
                    cam = camtoworld_list[cam_idx]
                    if cam is None:
                        continue
                    camtoworlds = torch.from_numpy(cam).to(device).unsqueeze(0)
                    initial_colors, _, _ = self.rasterize_splats(
                        camtoworlds=camtoworlds,
                        Ks=Ks,
                        width=width,
                        height=height,
                        sh_degree=cfg.sh_degree,
                        near_plane=cfg.near_plane,
                        far_plane=cfg.far_plane,
                    )
                    initial_colors = torch.clamp(initial_colors, 0.0, 1.0)
                    initial_colors_rgb = initial_colors.permute(0, 3, 1, 2)
                    rendered_pts, gt_pts = pose.find_2d_2d_correspondences(
                        cfg,
                        initial_colors_rgb,
                        pixels_rgb,
                        gt_mask=pose_refine_mask[0],
                    )
                    has_2d_2d_correspondences = rendered_pts is not None and gt_pts is not None
                    if has_2d_2d_correspondences:
                        debug_rendered_pts = rendered_pts
                        debug_gt_pts = gt_pts
                    if not has_2d_2d_correspondences:
                        continue
                    position_map = self.rasterize_positions(
                        camtoworlds=camtoworlds,
                        Ks=Ks,
                        width=width,
                        height=height,
                    ).permute(0, 3, 1, 2)
                    K_np = Ks[0].cpu().numpy()
                    position_map = position_map.cpu().numpy()
                    refined_camtoworld, inlier_indices = pose.solve_pnp_for_camera_pose(
                        cfg,
                        rendered_pts, gt_pts, position_map, K_np, (height, width)
                    )
                    if refined_camtoworld is not None:
                        camtoworlds = refined_camtoworld.to(device).unsqueeze(0)
                        self.pose_manager.gaus_world_c2w[camera_id] = (
                            camtoworlds[0].cpu().numpy().astype(np.float32)
                        )
                        closest_cam_id = self.pose_manager.camera_ids[cam_ids[cam_idx]]
                        pnp_status = PNP_SUCCESS
                        break
                if pnp_status == PNP_FAIL:
                    camtoworlds = data["camtoworld"].to(device)
                    is_need_tto = False
                    print(
                        f"PnP failed for frame {i} (camera_id={camera_id}), using dataset pose or initialization"
                    )

                if cfg.debug:
                    match_dir = Path(cfg.result_dir) / "debug" / "pnp_matches" / f"{step}"
                    match_dir.mkdir(parents=True, exist_ok=True)

                    pnp_render_out = self.rasterize_splats(
                        camtoworlds=camtoworlds,
                        Ks=Ks,
                        width=width,
                        height=height,
                        sh_degree=cfg.sh_degree,
                        near_plane=cfg.near_plane,
                        far_plane=cfg.far_plane,
                    )
                    _pnp_color, _pnp_alpha, _pnp_info = pnp_render_out
                    _pnp_np = (torch.clamp(_pnp_color, 0.0, 1.0).squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                    _gt_np = (pixels.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                    if pose_refine_mask is not None:
                        mask_np = ~pose_refine_mask[0].cpu().numpy()
                        overlay = _gt_np.copy()
                        cyan = np.array([0, 255, 255], dtype=np.uint8)
                        overlay[mask_np] = (0.5 * _gt_np[mask_np] + 0.5 * cyan).astype(np.uint8)
                        _gt_np = overlay
                    if initial_colors is not None:
                        _initial_np = (initial_colors.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                    else:
                        _initial_np = np.zeros_like(_gt_np)

                    if closest_cam_id is not None and refined_camtoworld is not None:
                        # Attempt to find closest_cam_id in trainset, otherwise testset
                        if stage == "test":
                            testset_idx = self.testset.parser.get_idx(closest_cam_id)
                            closest_cam_rgb = (
                                self.trainset[0]["image"]
                                if testset_idx is None
                                else self.testset[testset_idx]["image"]
                            )
                        closest_cam_rgb_np = (
                            closest_cam_rgb.cpu().numpy().astype(np.uint8)
                        )
                        orig_h, orig_w = _pnp_np.shape[:2]
                        x, y = (closest_cam_rgb_np.shape[1] - orig_w) // 2, (closest_cam_rgb_np.shape[0] - orig_h) // 2
                        closest_cam_rgb_np = closest_cam_rgb_np[y : y + orig_h, x : x + orig_w].copy()
                    else:
                        closest_cam_rgb_np = np.zeros_like(_gt_np)

                    gt_labeled = add_label(_gt_np, "Ground Truth Test Frame")
                    pnp_labeled = add_label(_pnp_np, "(After) PnP Render")
                    closest_labeled = add_label(closest_cam_rgb_np, f"Closest Cam RGB frame {closest_cam_id}")
                    initial_labeled = add_label(_initial_np, "Initial Render")

                    top_row = np.concatenate([gt_labeled, pnp_labeled], axis=1)
                    bottom_row = np.concatenate([closest_labeled, initial_labeled], axis=1)
                    grid = np.concatenate([top_row, bottom_row], axis=0)

                    if debug_rendered_pts is not None and debug_gt_pts is not None:
                        n_pts = len(debug_gt_pts)
                        step_pts = max(1, n_pts // 80)
                        for idx in range(0, n_pts, step_pts):
                            x1, y1 = int(debug_gt_pts[idx, 0]), int(debug_gt_pts[idx, 1])
                            x2, y2 = int(debug_rendered_pts[idx, 0]), int(debug_rendered_pts[idx, 1])
                            x2 += width
                            y2 += height
                            cv2.line(grid, (x1, y1), (x2, y2), (0, 255, 0), 1)

                    cv2.imwrite(
                        str(match_dir / f"{i:02d}_{image_name}_comparison.png"),
                        cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
                    )

                    # Save the pre-PnP (initial) and post-PnP renders as individual PNGs,
                    # reusing the renders already computed above (no extra rasterization).
                    pnp_render_dir = Path(cfg.result_dir) / "debug" / "pnp_renders" / f"{step}"
                    pnp_render_dir.mkdir(parents=True, exist_ok=True)
                    frame_stem = f"{i:04d}_{image_name}"
                    if initial_colors is not None:
                        cv2.imwrite(
                            str(pnp_render_dir / f"pnp_pre_{frame_stem}.png"),
                            cv2.cvtColor(_initial_np, cv2.COLOR_RGB2BGR),
                        )
                    cv2.imwrite(
                        str(pnp_render_dir / f"pnp_post_{frame_stem}.png"),
                        cv2.cvtColor(_pnp_np, cv2.COLOR_RGB2BGR),
                    )

            # Test-time pose optimization (TTO)
            if is_need_tto:
                pose_opt_mask = pose_refine_mask.to(dtype=pixels.dtype)
                valid_pose_opt_pixels = pose_opt_mask.sum()
                if valid_pose_opt_pixels.item() < 1:
                    is_need_tto = False
                    print(
                        f"No valid mask pixels for TTO on frame {i} (camera_id={camera_id}), skipping TTO"
                    )
            if is_need_tto:
                with torch.enable_grad():
                    pose_adjust = CameraOptModule(1).to(device)
                    pose_adjust.zero_init()
                    pose_optimizer = torch.optim.Adam(
                        pose_adjust.parameters(),
                        lr=cfg.eval_tto_lr,
                        weight_decay=1e-4,
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        pose_optimizer, T_max=cfg.test_time_pose_opt_iter, eta_min=1e-4
                    )

                    best_loss = float("inf")
                    best_params = None
                    dummy_ids = torch.zeros_like(data["image_id"].to(device))

                    for _ in range(cfg.test_time_pose_opt_iter):
                        adjusted_camtoworlds = pose_adjust(camtoworlds, dummy_ids)

                        colors_iter, _, _ = self.rasterize_splats(
                            camtoworlds=adjusted_camtoworlds,
                            Ks=Ks,
                            width=width,
                            height=height,
                            sh_degree=cfg.sh_degree,
                            near_plane=cfg.near_plane,
                            far_plane=cfg.far_plane,
                        )

                        loss_map = F.l1_loss(colors_iter, pixels, reduction="none").mean(
                            dim=-1
                        )
                        loss = (loss_map * pose_opt_mask).sum() / valid_pose_opt_pixels

                        loss.backward()
                        pose_optimizer.step()
                        pose_optimizer.zero_grad(set_to_none=True)
                        scheduler.step()

                        if loss.item() < best_loss:
                            best_loss = loss.item()
                            best_params = {
                                k: v.clone()
                                for k, v in pose_adjust.state_dict().items()
                            }

                    pose_adjust.load_state_dict(best_params)
                    camtoworlds = pose_adjust(camtoworlds, dummy_ids).detach()
                    self.pose_manager.gaus_world_c2w[camera_id] = (
                        camtoworlds[0].cpu().numpy().astype(np.float32)
                    )

            # Final render with optimized pose
            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode=self.render_mode,
            )  # [1, H, W, 3] or more channels
            if stage == "test":
                self.pose_manager.gaus_world_c2w[camera_id] = (
                    camtoworlds[0].cpu().numpy()
                )
            torch.cuda.synchronize()
            ellipse_time += max(time.time() - tic, 1e-10)

            colors = torch.clamp(renders[..., 0:3], 0.0, 1.0)

            if world_rank == 0:
                # Save GT and renders separately (InstantSplat style)
                pixels_p = pixels.permute(0, 3, 1, 2)
                colors_p = colors.permute(0, 3, 1, 2)
                
                torchvision.utils.save_image(pixels_p, f"{render_dir}/gt/{image_name}")
                torchvision.utils.save_image(colors_p, f"{render_dir}/renders/{image_name}")
                if cfg.depth_loss:
                    vis_list = []
                    
                    # 1. GT Image
                    gt_np = (pixels.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                    vis_list.append(add_label(gt_np, "GT Image"))

                    # 2. Image Render
                    rend_np = (colors.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                    vis_list.append(add_label(rend_np, "Render"))

                    # 3. Depth (optional)
                    if cfg.depth_loss:
                        depths = renders[..., 3:4]
                        depths = (depths - depths.min()) / (
                            depths.max() - depths.min()
                        )
                        depth_np = (depths.repeat(1, 1, 1, 3).squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                        vis_list.append(add_label(depth_np, "Depth"))
                    
                    canvas = np.concatenate(vis_list, axis=1)
                    imageio.imwrite(
                        str(render_dir / "renders_vis" / image_name),
                        canvas,
                    )
                if stage == "test" and masks is not None:
                    torchvision.utils.save_image(
                        masks.to(torch.float32), f"{render_dir}/mask/{image_name}"
                    )
                    # Invalid regions are shown as black so the viewer can
                    # distinguish masked-out areas from actual image content.
                    masked_gt_np = apply_black_mask(pixels, masks).squeeze(0).cpu().numpy()
                    masked_rend_np = apply_black_mask(colors, masks).squeeze(0).cpu().numpy()

                    masked_gt_vis = add_label(
                        (masked_gt_np * 255).astype(np.uint8), "Masked GT"
                    )
                    masked_rend_vis = add_label(
                        (masked_rend_np * 255).astype(np.uint8), "Masked Render"
                    )
                    masked_compare = np.concatenate(
                        [masked_rend_vis, masked_gt_vis], axis=1
                    )
                    imageio.imwrite(
                        str(render_dir / "masked_render_vs_gt" / image_name),
                        masked_compare,
                    )
                
                # Compute metrics
                eval_mask = None
                if masks is not None:
                    if masks.sum() < 1:
                        continue 
                    eval_mask = masks.unsqueeze(1).expand_as(pixels_p).float()
                eval_results = self.evaluator(colors_p, pixels_p, mask=eval_mask)

                metrics["psnr"].append(torch.tensor(eval_results["psnr"]))
                metrics["ssim"].append(torch.tensor(eval_results["ssim"]))
                metrics["lpips"].append(torch.tensor(eval_results["lpips"]))
                processed_views += 1
                
                # Update progress bar with current metrics
                if len(metrics["psnr"]) > 0:
                    avg_psnr = torch.stack(metrics["psnr"]).mean().item()
                    avg_ssim = torch.stack(metrics["ssim"]).mean().item()
                    eval_pbar.set_postfix({
                        "PSNR": f"{avg_psnr:.2f}",
                        "SSIM": f"{avg_ssim:.4f}"
                    })

        if world_rank == 0:
            if stage == "test" and cfg.use_dtu_submission_masks and self._is_dtu_scene:
                with open(f"{cfg.result_dir}/submission_mask_drop_log_step{step:04d}.json", "w") as f:
                    json.dump(
                        {
                            "step": step,
                            "scene": Path(cfg.data_dir).name,
                            "dropped_count": len(dropped_submission_views),
                            "dropped_views": dropped_submission_views,
                        },
                        f,
                        indent=2,
                    )

            if len(metrics["psnr"]) == 0:
                print(f"No evaluated views for {stage} set at step {step}.")
                return

            ellipse_time /= max(processed_views, 1)

            stats = {k: torch.stack(v).nanmean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": len(self.splats["means"]),
                }
            )
            
            # Print results (InstantSplat style)
            print(f"\n{stage.capitalize()} Set Metrics:")
            print(f"  PSNR : {stats['psnr']:>12.7f}")
            print(f"  SSIM : {stats['ssim']:>12.7f}")
            print(f"  LPIPS: {stats['lpips']:>12.7f}")
            print(f"  Time : {stats['ellipse_time']:>12.7f} s/image")
            
            # save stats as json
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)
            # save stats to tensorboard
            for k, v in stats.items():
                self.writer.add_scalar(f"{stage}/{k}", v, step)
            self.writer.flush()

        if self.cfg.is_zero_grad_eval:
            self.splats.zero_grad()
        else:
            raise ValueError("is_zero_grad_eval must be True, comment this out to experiment with false")
            pass
        grad_on_(self.splats)

    def _resolve_submission_mask_path(self, image_name: str, camera_id: int) -> Optional[str]:
        if self._submission_mask_dir is None or not self._submission_mask_dir.exists():
            return None

        candidates = [
            f"{camera_id:03d}.png",
            f"{camera_id}.png",
            image_name,
        ]
        stem = Path(image_name).stem
        candidates.append(f"{stem}.png")
        for token in re.findall(r"\d+", stem):
            token_int = int(token)
            candidates.append(f"{token_int:03d}.png")
            candidates.append(f"{token_int}.png")

        seen = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            candidate_path = self._submission_mask_dir / candidate
            if candidate_path.exists():
                return str(candidate_path)
        return None

    def _write_colmap_debug_model(
        self,
        output_dir: Path,
        camtoworlds: np.ndarray,
        K: np.ndarray,
        width: int,
        height: int,
        image_names: List[str],
    ):
        """Write generated poses as a minimal COLMAP text model."""
        output_dir.mkdir(parents=True, exist_ok=True)

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])

        with open(output_dir / "cameras.txt", "w") as f:
            f.write("# Camera list with one line of data per camera:\n")
            f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            f.write("# Number of cameras: 1\n")
            f.write(f"1 PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")

        with open(output_dir / "images.txt", "w") as f:
            f.write("# Image list with two lines of data per image:\n")
            f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
            f.write(f"# Number of images: {len(image_names)}\n")
            for image_id, (c2w, image_name) in enumerate(zip(camtoworlds, image_names), start=1):
                w2c = np.linalg.inv(c2w)
                qvec = rotmat2qvec(w2c[:3, :3])
                tvec = w2c[:3, 3]
                qvec_str = " ".join(str(float(value)) for value in qvec)
                tvec_str = " ".join(str(float(value)) for value in tvec)
                f.write(f"{image_id} {qvec_str} {tvec_str} 1 {image_name}\n\n")

        with open(output_dir / "points3D.txt", "w") as f:
            f.write("# 3D point list with one line of data per point:\n")
            f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
            f.write("# Number of points: 0\n")

    @torch.no_grad()
    def render_traj(self, step: int):
        """Entry for trajectory rendering.

        Supports two rendering modes controlled by ``cfg.render_traj_path``:

        * ``"novel_views"`` – renders a fixed set of side views not used during
          training (+15°, +30°, +45° azimuth offsets and a top-down view).
          Each view is saved as an individual PNG under
          ``<result_dir>/novel_views/ours_<step>/``.  A JSON summary is written
          to ``<stats_dir>/novel_views_step<step>.json`` for later metric
          aggregation.

        * ``"side_left_45"``, ``"side_right_45"``, ``"tilt_up"``, and
          ``"near_train_left"`` render individual PNG snapshots under the same
          output directory.

          .. todo::
              Add zoomed crop visualisation for high-frequency detail comparison
              (text, edges, foliage) across rgb_all_geom_all / rgb_1img_geom_all.

        * All other supported paths (``"train"``, ``"interp"``, ``"ellipse"``,
          ``"spiral"``, ``"orbit_360"``, ``"dolly_in"``, ``"dolly_out"``)
          produce videos.
        """
        if self.cfg.disable_video:
            return
        cfg = self.cfg
        device = self.device
        K = torch.from_numpy(list(self.parser.Ks_dict.values())[0]).float().to(device)
        width, height = list(self.parser.imsize_dict.values())[0]
        K_np = K.cpu().numpy()

        # ------------------------------------------------------------------
        # Novel-view rendering mode
        # ------------------------------------------------------------------
        single_view_paths = {
            "side_left_45",
            "side_right_45",
            "tilt_up",
            "near_train_left",
        }
        if cfg.render_traj_path == "novel_views" or cfg.render_traj_path in single_view_paths:
            print("Running novel-view rendering...")
            train_indices = self.trainset.indices
            train_poses = self.parser.camtoworlds[train_indices]  # [N, 3, 4]

            if cfg.render_traj_path == "novel_views":
                novel_views = generate_novel_view_poses(train_poses)
            else:
                novel_views = [
                    (
                        generate_named_view_pose(train_poses, cfg.render_traj_path),
                        cfg.render_traj_path,
                    )
                ]
            if len(novel_views) == 0:
                print("No camera poses available for novel-view rendering; skipping.")
                return

            novel_dir = Path(f"{cfg.result_dir}/novel_views/ours_{step}")
            novel_dir.mkdir(parents=True, exist_ok=True)
            debug_colmap_dir = (
                Path(cfg.result_dir) / "debug_colmap" / f"{cfg.render_traj_path}_{step}"
            )

            bottom_row = np.array([[0.0, 0.0, 0.0, 1.0]])
            saved_files: List[str] = []
            debug_camtoworlds: List[np.ndarray] = []
            debug_image_names: List[str] = []
            for c2w_34, label in tqdm.tqdm(novel_views, desc="Rendering novel views"):
                # Build [1, 4, 4] camera-to-world matrix.
                c2w_44 = np.concatenate([c2w_34, bottom_row], axis=0)
                debug_camtoworlds.append(c2w_44)
                debug_image_names.append(f"{label}.png")
                camtoworlds = (
                    torch.from_numpy(c2w_44).float().to(device).unsqueeze(0)
                )
                Ks = K[None]

                renders, _, _ = self.rasterize_splats(
                    camtoworlds=camtoworlds,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane,
                    far_plane=cfg.far_plane,
                    render_mode=self.render_mode,
                )
                colors = torch.clamp(renders[..., 0:3], 0.0, 1.0)
                img = (colors.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                out_path = novel_dir / f"{label}.png"
                imageio.imwrite(str(out_path), img)
                saved_files.append(str(out_path))

            self._write_colmap_debug_model(
                output_dir=debug_colmap_dir,
                camtoworlds=np.stack(debug_camtoworlds, axis=0),
                K=K_np,
                width=width,
                height=height,
                image_names=debug_image_names,
            )

            # Save JSON summary to stats dir for metric aggregation.
            summary = {
                "step": step,
                "scene": Path(cfg.data_dir).name,
                "experiment_mode": cfg.experiment_mode,
                "novel_views": [
                    {"label": lbl, "file": str(novel_dir / f"{lbl}.png")}
                    for _, lbl in novel_views
                ],
                "num_gaussians": len(self.splats["means"]),
            }
            summary_path = (
                f"{self.stats_dir}/novel_views_step{step:04d}.json"
            )
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"Novel views saved to {novel_dir}  "
                f"({len(novel_views)} images).  "
                f"Summary: {summary_path}"
            )
            return

        # ------------------------------------------------------------------
        # Orbit / trajectory video mode (existing behaviour)
        # ------------------------------------------------------------------
        print("Running trajectory rendering...")
        if cfg.render_traj_path == "train":
            # Use training camera poses directly
            train_indices = self.trainset.indices
            camtoworlds_all = self.parser.camtoworlds[train_indices]  # [N, 3, 4]
        else:
            all_poses = self.parser.camtoworlds
            # Keep center cameras only when we can retain at least a few views.
            camtoworlds_all = all_poses[5:-5] if len(all_poses) > 12 else all_poses
            if len(camtoworlds_all) == 0:
                print("No camera poses available for trajectory rendering; skipping.")
                return
            if cfg.render_traj_path == "interp":
                if len(camtoworlds_all) < 2:
                    print(
                        "Not enough camera poses for interpolated trajectory; "
                        "skipping video rendering."
                    )
                    return
                camtoworlds_all = generate_interpolated_path(
                    camtoworlds_all, 1
                )  # [N, 3, 4]
            elif cfg.render_traj_path == "ellipse":
                height = camtoworlds_all[:, 2, 3].mean()
                camtoworlds_all = generate_ellipse_path_z(
                    camtoworlds_all, height=height
                )  # [N, 3, 4]
            elif cfg.render_traj_path == "spiral":
                camtoworlds_all = generate_spiral_path(
                    camtoworlds_all,
                    bounds=self.parser.bounds * self.scene_scale,
                    spiral_scale_r=self.parser.extconf["spiral_radius_scale"],
                )
            elif cfg.render_traj_path == "orbit_360":
                camtoworlds_all = generate_orbit_360_path(camtoworlds_all)
            elif cfg.render_traj_path == "dolly_in":
                camtoworlds_all = generate_dolly_in_path(camtoworlds_all)
            elif cfg.render_traj_path == "dolly_out":
                camtoworlds_all = generate_dolly_out_path(camtoworlds_all)
            else:
                raise ValueError(
                    f"Render trajectory type not supported: {cfg.render_traj_path}"
                )

        camtoworlds_all = np.concatenate(
            [
                camtoworlds_all,
                np.repeat(
                    np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds_all), axis=0
                ),
            ],
            axis=1,
        )  # [N, 4, 4]
        self._write_colmap_debug_model(
            output_dir=Path(cfg.result_dir) / "debug_colmap" / f"{cfg.render_traj_path}_{step}",
            camtoworlds=camtoworlds_all,
            K=K_np,
            width=width,
            height=height,
            image_names=[f"frame_{index:04d}.png" for index in range(len(camtoworlds_all))],
        )

        camtoworlds_all = torch.from_numpy(camtoworlds_all).float().to(device)

        # save to video
        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        writer = None
        for i in tqdm.trange(len(camtoworlds_all), desc="Rendering trajectory"):
            camtoworlds = camtoworlds_all[i : i + 1]
            Ks = K[None]

            renders, _, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode=self.render_mode,
            )  # [1, H, W, 3+] depending on render_mode
            colors = torch.clamp(renders[..., 0:3], 0.0, 1.0)  # [1, H, W, 3]
            canvas_list = [colors]
            if cfg.depth_loss:
                depths = renders[..., 3:4]
                depths = (depths - depths.min()) / (depths.max() - depths.min())
                canvas_list.append(depths.repeat(1, 1, 1, 3))
            # write images
            canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
            canvas = (canvas * 255).astype(np.uint8)
            if writer is None:
                video_path = f"{video_dir}/traj_{step}.mp4"
                writer = imageio.get_writer(
                    video_path, fps=30, codec="libx264", pixelformat="yuv420p"
                )
            writer.append_data(canvas)
        if writer is not None:
            writer.close()
        print(f"Video saved to {video_dir}/traj_{step}.mp4")

    @torch.no_grad()
    def run_compression(self, step: int):
        """Entry for running compression."""
        print("Running compression...")
        world_rank = self.world_rank

        compress_dir = f"{cfg.result_dir}/compression/rank{world_rank}"
        os.makedirs(compress_dir, exist_ok=True)

        self.compression_method.compress(compress_dir, self.splats)

        # evaluate compression
        splats_c = self.compression_method.decompress(compress_dir)
        for k in splats_c.keys():
            self.splats[k].data = splats_c[k].to(self.device)
        self.eval(step=step, stage="compress")

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state, render_tab_state
    ):
        if VIEWER_AVAILABLE:
            assert isinstance(render_tab_state, GsplatRenderTabState)
        else:
            raise RuntimeError("Viewer is not available but viewer render function was called.")
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = camera_state.c2w
        K = camera_state.get_K((width, height))
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)

        RENDER_MODE_MAP = {
            "rgb": "RGB",
            "depth(accumulated)": "D",
            "depth(expected)": "ED",
            "alpha": "RGB",
        }

        render_colors, render_alphas, info = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=min(render_tab_state.max_sh_degree, self.cfg.sh_degree),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=self.device)
            / 255.0,
            render_mode=RENDER_MODE_MAP[render_tab_state.render_mode],
            rasterize_mode=render_tab_state.rasterize_mode,
            camera_model=render_tab_state.camera_model,
        )  # [1, H, W, 3]
        render_tab_state.total_gs_count = len(self.splats["means"])
        render_tab_state.rendered_gs_count = (info["radii"] > 0).all(-1).sum().item()

        if render_tab_state.render_mode == "rgb":
            # colors represented with sh are not guranteed to be in [0, 1]
            render_colors = render_colors[0, ..., 0:3].clamp(0, 1)
            renders = render_colors.cpu().numpy()
        elif render_tab_state.render_mode in ["depth(accumulated)", "depth(expected)"]:
            # normalize depth to [0, 1]
            depth = render_colors[0, ..., 0:1]
            if render_tab_state.normalize_nearfar:
                near_plane = render_tab_state.near_plane
                far_plane = render_tab_state.far_plane
            else:
                near_plane = depth.min()
                far_plane = depth.max()
            depth_norm = (depth - near_plane) / (far_plane - near_plane + 1e-10)
            depth_norm = torch.clip(depth_norm, 0, 1)
            if render_tab_state.inverse:
                depth_norm = 1 - depth_norm
            renders = (
                apply_float_colormap(depth_norm, render_tab_state.colormap)
                .cpu()
                .numpy()
            )
        elif render_tab_state.render_mode == "alpha":
            alpha = render_alphas[0, ..., 0:1]
            if render_tab_state.inverse:
                alpha = 1 - alpha
            renders = (
                apply_float_colormap(alpha, render_tab_state.colormap).cpu().numpy()
            )
        return renders


def main(local_rank: int, world_rank, world_size: int, cfg: Config):
    if world_size > 1 and not cfg.disable_viewer:
        cfg.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    runner = Runner(local_rank, world_rank, world_size, cfg)

    if cfg.ckpt is not None:
        # run eval only
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True)
            for file in cfg.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]
        runner.eval(step=step)
        if cfg.eval_train:
            runner.eval(step=step, stage="train")
        runner.render_traj(step=step)
        if cfg.compression is not None:
            runner.run_compression(step=step)
    else:
        runner.train()
        if cfg.train_only:
            # Decoupled mode (issue #264): training already saved the checkpoint
            # at `ckpts/ckpt_{max_steps-1}_rank0.pt`; skip eval/render so cheap
            # eval jobs can load it via `--ckpt` and apply each strategy post-hoc.
            print("train_only set: skipping post-training eval/render_traj.")
        else:
            runner.eval(step=cfg.max_steps)
            runner.render_traj(step=cfg.max_steps)

    if not cfg.disable_viewer:
        runner.viewer.complete()
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)


if __name__ == "__main__":
    """
    Usage:

    ```bash
    # Single GPU training
    CUDA_VISIBLE_DEVICES=9 python -m examples.simple_trainer default

    # Distributed training on 4 GPUs: Effectively 4x batch size so run 4x less steps.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python simple_trainer.py default --steps_scaler 0.25

    """

    # Config objects we can choose between.
    # Each is a tuple of (CLI description, config object).
    configs = {
        "default": (
            "Gaussian splatting training using densification heuristics from the original paper.",
            Config(
                strategy=DefaultStrategy(
                    refine_start_iter=20,
                    refine_stop_iter=600,
                    reset_every=600,
                    refine_every=20,
                    verbose=True,
                ),
            ),
        ),
        "mcmc": (
            "Gaussian splatting training using densification from the paper '3D Gaussian Splatting as Markov Chain Monte Carlo'.",
            Config(
                init_opa=0.5,
                init_scale=0.1,
                opacity_reg=0.01,
                scale_reg=0.01,
                strategy=MCMCStrategy(
                    refine_start_iter=20,
                    refine_stop_iter=3000,
                    refine_every=20,
                    verbose=True),
            ),
        ),
    }
    cfg, unknown_args = tyro.cli(
        tyro.extras.subcommand_type_from_defaults(
            defaults={k: configs[k][1] for k in configs.keys()},
            descriptions={k: configs[k][0] for k in configs.keys()},
        ),
        config=(tyro.conf.AvoidSubcommands,),
        return_unknown_args=True,
    )
    if unknown_args:
        print(
            "[train.py] Ignoring unknown CLI args:",
            " ".join(unknown_args),
        )
    cfg.adjust_steps(cfg.steps_scaler)

    # try import extra dependencies
    if cfg.compression == "png":
        try:
            import plas
            import torchpq
        except:
            raise ImportError(
                "To use PNG compression, you need to install "
                "torchpq (instruction at https://github.com/DeMoriarty/TorchPQ?tab=readme-ov-file#install) "
                "and plas (via 'pip install git+https://github.com/fraunhoferhhi/PLAS.git') "
            )

    if cfg.with_ut:
        assert cfg.with_eval3d, "Training with UT requires setting `with_eval3d` flag."

    cli(main, cfg, verbose=True)
