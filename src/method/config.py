# Adapted from gsplat (https://github.com/nerfstudio-project/gsplat), examples/simple_trainer.py.
# Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors.
# Licensed under the Apache License, Version 2.0. Modified by the aligned-sv-nvs-bench authors.
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

from gsplat.strategy import DefaultStrategy, MCMCStrategy
from torch import Tensor
from typing_extensions import Literal, assert_never

DataSource = Literal["all", "real", "none"]
_VALID_DATA_SOURCES = {"all", "real", "none"}

InitSource = Literal["all", "real", "gen"]
_VALID_INIT_SOURCES = {"all", "real", "gen"}


@dataclass
class Config:
    is_zero_grad_eval: bool = True  # Preserved for experimental use

    # Data source for point cloud initialization.
    # "all"  – use all reconstructed points from the selected sfm_mode.
    # "real" – legacy alias that keeps all reconstructed points.
    # "gen"  – exclude points observed by the first training frame.
    init_source: InitSource = "all"

    # Data source for appearance and geometry updates.
    app_source: DataSource = "real"
    geom_source: DataSource = "real"

    # Dataset item indices (0-based position in the *train* split) that are
    # treated as the "real" photo(s).  None → defaults to [0].
    real_train_ids: Optional[List[int]] = None

    # Loss weight applied when training on real views.
    real_loss_weight: float = 1.0
    # Disable viewer
    disable_viewer: bool = True
    # Path to the .pt files. If provide, it will skip training and run evaluation only.
    ckpt: Optional[List[str]] = None
    # Train only: optimize and save the checkpoint, then skip the post-training
    # eval/render. Used to decouple training from evaluation (issue #264): one
    # train job produces a reusable checkpoint that many cheap eval jobs load via
    # `--ckpt` to apply each (pose, mask, resolution) strategy post-hoc.
    train_only: bool = False
    # Name of compression strategy to use
    compression: Optional[Literal["png"]] = None
    # Render trajectory path.
    # "novel_views": render fixed side views (+15°/+30°/+45° azimuth + top-down)
    #                and save as individual PNGs with a JSON summary.
    # Single-view PNG options: "side_left_45", "side_right_45", "tilt_up",
    #                          "near_train_left".
    # Video options: "train", "interp", "ellipse", "spiral", "orbit_360",
    #                "dolly_in", "dolly_out".
    render_traj_path: str = "interp"

    # Path to the Mip-NeRF 360 dataset
    data_dir: str = "data/360_v2/garden"
    # The defaults below are the paper's "Ours" init ("d3ru"): DUSt3R geometry from
    # sparse/0, initialized from the raw DUSt3R point maps with no validity mask and
    # no far-field mask.
    # SfM mode: dust3r (sparse/0). The research code's MapAnything modes (sparse/apache,
    # sparse/cc) are not shipped: no paper result uses them and nothing here builds them.
    sfm_mode: Literal["dust3r"] = "dust3r"
    # Optional path to raw depth/pointmap outputs for point cloud init.
    # DUSt3R point maps (raw_dust3r/, written with --save_raw).
    # If None and <colmap_dir>/raw_dust3r/ exists, it is used automatically.
    raw_init_dir: Optional[str] = None
    # If True, always use the PLY file for init (disables raw_init_dir auto-resolve and any explicit path).
    force_ply_init: bool = False
    # Whether to apply the threshold (valid-depth) mask when loading raw init points.
    raw_apply_valid_mask: bool = False
    # Whether to apply the feed-forward predicted mask when loading raw init points.
    raw_apply_ff_mask: bool = False

    # Downsample factor for the dataset
    data_factor: int = 1
    # Optional path to DTU submission masks root.
    # Accepts either submission_data/ or submission_data/idrmasks.
    submission_masks_root: Optional[str] = None
    # If True, DTU val views without submission masks are dropped before evaluation
    use_dtu_submission_masks: bool = False
    # Directory to save results
    result_dir: str = "results/garden"
    # Random crop size for training  (experimental)
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0
    # Normalize the world space
    normalize_world_space: bool = False
    # Camera model
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"

    # Port for the viewer server
    port: int = 8080

    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0

    # Number of training steps
    max_steps: int = 7_000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [2000, 4000, 6000, 7000])
    # Whether to evaluate training set as well
    eval_train: bool = False
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [])
    # Whether to save ply file (storage size can be large)
    save_ply: bool = False
    # Steps to save the model as ply
    ply_steps: List[int] = field(default_factory=lambda: [])
    # Whether to disable video generation during training and evaluation
    disable_video: bool = False

    # Initialization strategy
    init_type: str = "sfm"
    # Initial number of GSs. Ignored if using sfm
    init_num_pts: int = 100_000
    # Initial extent of GSs as a multiple of the camera extent. Ignored if using sfm
    init_extent: float = 3.0
    # Point cloud downsampling percentage (100 means keep all points)
    point_downsample_percent: float = 10.0
    # Beta for weighted downsampling
    point_downsample_beta: float = 0
    # Degree of spherical harmonics
    sh_degree: int = 1
    # Turn on another SH degree every this steps
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.1
    # Initial scale of GS
    init_scale: float = 1.0
    # Weight for SSIM loss
    ssim_lambda: float = 0.4

    # Near plane clipping distance
    near_plane: float = 1e-2
    # Far plane clipping distance
    far_plane: float = 1e2

    # Strategy for GS densification
    strategy: Union[DefaultStrategy, MCMCStrategy] = field(
        default_factory=DefaultStrategy
    )
    # Use packed mode for rasterization, this leads to less memory usage but slightly slower.
    packed: bool = False
    # Use sparse gradients for optimization. (experimental)
    sparse_grad: bool = False
    # Use visible adam from Taming 3DGS. (experimental)
    visible_adam: bool = False
    # Anti-aliasing in rasterization. Might slightly hurt quantitative metrics.
    antialiased: bool = False

    # Use random background for training to discourage transparency
    random_bkgd: bool = False
    # Use the specified background color
    bg_color: Literal["white", "black", "grey"] = "grey"

    # LR for 3D point positions
    means_lr: float = 1.6e-4
    # LR for Gaussian scale factors
    scales_lr: float = 5e-3
    # LR for alpha blending weights
    opacities_lr: float = 5e-2
    # LR for orientation (quaternions)
    quats_lr: float = 1e-3
    # LR for SH band 0 (brightness)
    sh0_lr: float = 2.5e-3
    # LR for higher-order SH (detail)
    shN_lr: float = 2.5e-3 / 20

    # Opacity regularization
    opacity_reg: float = 0.0
    # Scale regularization weight (penalizes mean of all actual scales)
    scale_reg: float = 0.0

    # Enable camera optimization.
    pose_opt: bool = False
    # Learning rate for camera optimization
    pose_opt_lr: float = 1e-5 # or 3e-5
    # Regularization for camera optimization as weight decay
    pose_opt_reg: float = 1e-6
    # Add noise to camera extrinsics. This is only to test the camera pose optimization.
    pose_noise: float = 0.0
    # Start camera optimization after this step
    pose_opt_start_iter: int = 2000
    # Number of pose optimization iterations when pose refinement runs
    n_opt_iter: int = 1000
    # Stop camera optimization after this step
    pose_opt_stop_iter: int = 6000
    # Run pose optimization every N steps
    opt_step_every: int = 250

    # Temporal smoothness regularization for pose optimization
    # Weight for translation velocity (1st order) smoothness
    pose_smooth_trans_velocity: float = 0.5
    # Weight for rotation velocity (1st order) smoothness
    pose_smooth_rot_velocity: float = 1.0
    # Weight for translation acceleration (2nd order) smoothness
    pose_smooth_trans_accel: float = 0.5
    # Weight for rotation acceleration (2nd order) smoothness
    pose_smooth_rot_accel: float = 1.0
    pre_train_pose_steps: int = 2000

    # Enable appearance optimization. (experimental)
    app_opt: bool = False
    # Appearance embedding dimension
    app_embed_dim: int = 16
    # Learning rate for appearance optimization
    app_opt_lr: float = 1e-3
    # Regularization for appearance optimization as weight decay
    app_opt_reg: float = 1e-6

    # Enable bilateral grid. (experimental)
    use_bilateral_grid: bool = False
    # Shape of the bilateral grid (X, Y, W)
    bilateral_grid_shape: Tuple[int, int, int] = (16, 16, 8)

    # Enable depth loss. (experimental)
    depth_loss: bool = False
    # Weight for depth loss
    depth_lambda: float = 1e-2

    # Enable normal consistency loss. (experimental)
    normal_consistency_loss: bool = False
    # Start applying normal consistency loss after this iteration
    normal_consistency_start_iter: int = 2000
    # Depth mode for normal consistency loss
    depth_mode: Literal["expected", "unbiased"] = "expected"

    # Dump information to tensorboard every this steps
    tb_every: int = 100
    # Save training images to tensorboard
    tb_save_image: bool = False

    lpips_net: Literal["vgg", "alex"] = "vgg"

    # 3DGUT (uncented transform + eval 3D)
    with_ut: bool = False
    with_eval3d: bool = False

    # Whether use fused-bilateral grid
    use_fused_bilagrid: bool = False

    # Whether to apply co-visible masks during evaluation.
    # Set False for conventional protocol (no vis mask).
    use_covisible_mask: bool = True

    # PnP-based pose refinement for test images
    use_pnp_refinement: bool = True
    # RANSAC reprojection threshold for PnP
    pnp_ransac_threshold: float = 4.0
    # RANSAC iterations for PnP
    pnp_ransac_iterations: int = 1000
    # RANSAC confidence for PnP
    pnp_ransac_confidence: float = 0.99
    # Minimum number of inliers for PnP
    pnp_min_inliers: int = 6
    # LightGlue feature extractor
    lightglue_feature: str = "superpoint"
    # Maximum keypoints for LightGlue
    lightglue_max_keypoints: int = 2048

    # Test-time pose optimization (TTO) after PnP
    eval_pose_opt: bool = True
    # Number of iterations for test-time pose optimization
    test_time_pose_opt_iter: int = 100
    # Learning rate for test-time pose optimization
    eval_tto_lr: float = 5e-3

    # Image resize dimensions
    resize_width: int = 640
    resize_height: int = 360

    debug: bool = False
    # Log debug residual maps (gt, rgb_render, residual maps) when image_id matches this. -1 = disabled.
    debug_residual_image_id: int = -1

    def __post_init__(self) -> None:
        if self.init_source not in _VALID_INIT_SOURCES:
            raise ValueError(f"Unknown init data source: {self.init_source!r}")
        if self.app_source not in _VALID_DATA_SOURCES:
            raise ValueError(f"Unknown app data source: {self.app_source!r}")
        if self.geom_source not in _VALID_DATA_SOURCES:
            raise ValueError(f"Unknown geometry data source: {self.geom_source!r}")

    @property
    def experiment_mode(self) -> str:
        return f"rgb_{self.app_source}_geom_{self.geom_source}"

    def adjust_steps(self, factor: float) -> None:
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.ply_steps = [int(i * factor) for i in self.ply_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)

        strategy = self.strategy
        if isinstance(strategy, DefaultStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.reset_every = int(strategy.reset_every * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        elif isinstance(strategy, MCMCStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        else:
            assert_never(strategy)

        s = self.max_steps / 30_000
        self.strategy.reset_every = int(3000 * s)
        self.strategy.refine_every = int(100 * s)
        self.strategy.refine_start_iter = int(500 * s)
        self.strategy.refine_stop_iter = int(15_000 * s)
