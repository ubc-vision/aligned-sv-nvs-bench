"""
NoPoSplat (NoPoNoProb) evaluation on canonical train test split datasets — P3 and P4 protocols.

Protocol definitions:
  P3  : TTO on, no PnP, no mask, 256×256
        TTO starts from GT target extrinsics.  This is NoPoSplat's native mode.
  P4  : TTO on, PnP on, co-visible mask, 256×256
        PnP estimates initial target pose from Gaussian means + LightGlue feature
        matching between context[0] and target.  TTO then refines from that pose.

Data format (canonical train test split):
  <scene>/
    sparse/0/cameras.txt + images.txt  (COLMAP PINHOLE)
    train_test_split.json              {"train_ids": [0], "test_ids": [4, 13, ...]}
    images/<frame_id:06d>.png
    test_covisible/<colmap_img_id>_<frame_id:06d>_mask.png  (P4 only)

Context view selection (matches MVSplat / Flash3D convention):
  context[0] = train_ids[0]   (the single reference frame)
  context[1] = test_ids[0]    (first test frame — gives meaningful baseline)
  target     = test_ids[1:]   (remaining test frames)

Output layout (legacy flat, consumed by metrics_unifi.py):
  <result-base>/<scene>/renders/<frame_id:06d>.png
  <result-base>/<scene>/gt/<frame_id:06d>.png
  <result-base>/<scene>/mask/<frame_id:06d>.png  (P4 only)

Usage (gen_jobs.sh writes these commands; see README.md):
  <env>/bin/python baselines/noposplat/evaluate_unifi.py \\
      --ckpt assets/pretrained/noposplat/re10k.ckpt \\
      --dataset assets/data/canonical/re10k \\
      --result-base results/baselines/noposplat/masked_pnp_tto_square/re10k \\
      --mode masked_pnp_tto_square --use-pnp --use-mask

Drop --use-pnp and --use-mask (and use --mode unmasked_tto_square) for the TTO-only cell.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

# ---------------------------------------------------------------------------
# NoPoSplat upstream checkout: scripts/baselines/clone_upstreams.sh noposplat clones it at the
# pinned commit and applies patches/0001-noposplat.patch (adds config/inference.yaml).
# ---------------------------------------------------------------------------

NOPOSPLAT_REPO = Path(__file__).resolve().parent / "upstream" / "NoPoSplat"


def _ensure_noposplat_on_path():
    p = str(NOPOSPLAT_REPO)
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_noposplat(ckpt_path: str, device: str):
    _ensure_noposplat_on_path()
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(NOPOSPLAT_REPO / "config"), version_base=None
    ):
        cfg = compose("inference")
    cfg.model.decoder.background_color = [0.5, 0.5, 0.5]

    from src.global_cfg import set_cfg
    set_cfg(cfg)

    from src.model.encoder import get_encoder
    from src.model.decoder import get_decoder

    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    encoder.load_state_dict(
        {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")},
        strict=False,
    )
    decoder.load_state_dict(
        {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")},
        strict=False,
    )
    encoder = encoder.to(device).eval()
    decoder = decoder.to(device).eval()
    n_enc = sum(p.numel() for p in encoder.parameters())
    print(f"Loaded {ckpt_path}  ({n_enc:,} encoder params)")
    return encoder, decoder


# ---------------------------------------------------------------------------
# COLMAP + sv-nvs scene loader
# ---------------------------------------------------------------------------

def _quat_to_rotmat(qw, qx, qy, qz):
    """COLMAP quaternion (qw, qx, qy, qz) → 3×3 rotation matrix (w2c convention)."""
    n = (qw*qw + qx*qx + qy*qy + qz*qz) ** 0.5
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
    return torch.tensor([
        [1-2*(qy*qy+qz*qz),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [  2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz),   2*(qy*qz-qx*qw)],
        [  2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)],
    ], dtype=torch.float32)


def _center_crop_resize(img_pil: Image.Image, image_size):
    """Center-crop to square (min(W,H)), resize to image_size. Returns (tensor, crop_size, left, top)."""
    W, H = img_pil.size
    crop_size = min(W, H)
    left = (W - crop_size) // 2
    top  = (H - crop_size) // 2
    img_cropped = img_pil.crop((left, top, left + crop_size, top + crop_size))
    img_tensor = T.Resize(image_size, antialias=True)(T.ToTensor()(img_cropped))
    return img_tensor, crop_size, left, top


def _load_scene_colmap(scene_dir: Path, image_size):
    cam_params = {}
    with open(scene_dir / "sparse/0/cameras.txt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            cam_id = int(parts[0])
            W, H = int(parts[2]), int(parts[3])
            fx, fy, cx, cy = (
                float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            )
            cam_params[cam_id] = (W, H, fx, fy, cx, cy)

    frames_by_id: dict = {}
    colmap_id_by_frame: dict = {}
    with open(scene_dir / "sparse/0/images.txt") as f:
        lines = [l for l in f if not l.startswith("#")]
    for line in lines:
        parts = line.split()
        if len(parts) != 10:
            continue
        img_id = int(parts[0])
        qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
        cam_id = int(parts[8])
        fname = parts[9]

        digits = re.search(r'\d+', Path(fname).stem)
        if digits is None:
            continue
        frame_id = int(digits.group())

        img_pil = Image.open(scene_dir / "images" / fname).convert("RGB")
        img, crop_size, crop_left, crop_top = _center_crop_resize(img_pil, image_size)

        R_w2c = _quat_to_rotmat(qw, qx, qy, qz)
        t_w2c = torch.tensor([tx, ty, tz], dtype=torch.float32)
        w2c = torch.eye(4)
        w2c[:3, :3] = R_w2c
        w2c[:3,  3] = t_w2c
        c2w = torch.linalg.inv(w2c)

        W_orig, H_orig, fx, fy, cx_px, cy_px = cam_params[cam_id]
        # Normalised intrinsics after center-crop: divide by crop_size, shift principal point
        K = torch.zeros(3, 3)
        K[0, 0] = fx / crop_size
        K[1, 1] = fy / crop_size
        K[0, 2] = (cx_px - crop_left) / crop_size
        K[1, 2] = (cy_px - crop_top)  / crop_size
        K[2, 2] = 1.0

        frames_by_id[frame_id] = {"img": img, "c2w": c2w, "K": K, "frame_id": frame_id}
        colmap_id_by_frame[frame_id] = img_id

    return frames_by_id, colmap_id_by_frame


def _load_scene_transforms(scene_dir: Path, image_size):
    with open(scene_dir / "transforms.json") as f:
        tf = json.load(f)
    W_orig, H_orig = tf["w"], tf["h"]
    frames_by_id: dict = {}
    for fr in tf["frames"]:
        fname = Path(fr["file_path"]).name
        digits = re.search(r'\d+', fname.split(".")[0])
        if digits is None:
            continue
        frame_id = int(digits.group())
        img_pil = Image.open(scene_dir / "images" / fname).convert("RGB")
        img, crop_size, crop_left, crop_top = _center_crop_resize(img_pil, image_size)
        c2w = torch.tensor(fr["transform_matrix"], dtype=torch.float32)
        # Normalised intrinsics after center-crop: divide by crop_size, shift principal point
        K = torch.zeros(3, 3)
        K[0, 0] = fr["fl_x"] / crop_size
        K[1, 1] = fr["fl_y"] / crop_size
        K[0, 2] = (fr["cx"] - crop_left) / crop_size
        K[1, 2] = (fr["cy"] - crop_top)  / crop_size
        K[2, 2] = 1.0
        frames_by_id[frame_id] = {"img": img, "c2w": c2w, "K": K, "frame_id": frame_id}
    return frames_by_id, {}


def _force_256_if_square(scene_dir: Path, image_size):
    """When the input frames are square (canonical_square output), force the
    target to 256x256 — the resolution every NoPoSplat/Mvsplat/DepthSplat/LVSM
    checkpoint was trained on."""
    sample = next(iter((scene_dir / "images").glob("*.png")), None)
    if sample is not None:
        with Image.open(sample) as im:
            w, h = im.size
        if w == h:
            return (256, 256)
    return image_size


def load_scene(scene_dir: Path, image_size=(256, 256)):
    image_size = _force_256_if_square(scene_dir, image_size)
    with open(scene_dir / "train_test_split.json") as f:
        split = json.load(f)

    if (scene_dir / "sparse/0/cameras.txt").exists():
        frames_by_id, colmap_id_by_frame = _load_scene_colmap(scene_dir, image_size)
    else:
        frames_by_id, colmap_id_by_frame = _load_scene_transforms(scene_dir, image_size)

    return frames_by_id, split["train_ids"], split["test_ids"], colmap_id_by_frame


def load_covisible_mask(
    scene_dir: Path,
    colmap_id: int,
    target_frame_id: int,
    image_size=(256, 256),
) -> torch.Tensor | None:
    """Load co-visible mask → float32 [1, H, W] with 1=include, 0=exclude.

    Checks two locations in order:
      1. test_covisible/<colmap_id>_<frame_id:06d>_mask.png  (pseudo-data layout)
      2. masks/<frame_id:06d>_mask.png                       (canonical layout)
    """
    candidates = [
        scene_dir / "test_covisible" / f"{colmap_id}_{target_frame_id:06d}_mask.png",
        scene_dir / "masks" / f"{target_frame_id:06d}_mask.png",
    ]
    mask_path = next((p for p in candidates if p.exists()), None)
    if mask_path is None:
        return None
    mask_pil = Image.open(mask_path).convert("L")
    W_m, H_m = mask_pil.size
    crop_size = min(W_m, H_m)
    left = (W_m - crop_size) // 2
    top  = (H_m - crop_size) // 2
    mask_pil = mask_pil.crop((left, top, left + crop_size, top + crop_size))
    mask = mask_pil.resize((image_size[1], image_size[0]), Image.NEAREST)
    arr = torch.from_numpy(np.array(mask)).float() / 255.0
    return arr.unsqueeze(0)


# ---------------------------------------------------------------------------
# Image normalisation  (NoPoSplat: mean=0.5 std=0.5)
# ---------------------------------------------------------------------------

_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
_STD  = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def normalize_image(imgs: torch.Tensor) -> torch.Tensor:
    """[..., 3, H, W] in [0,1] → normalised for NoPoSplat backbone."""
    return (imgs - _MEAN.to(imgs.device)) / _STD.to(imgs.device)


# ---------------------------------------------------------------------------
# Pose update helper (wraps NoPoSplat cam_utils.update_pose)
# ---------------------------------------------------------------------------

def update_pose_single(rot_delta: torch.Tensor, trans_delta: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
    """Apply rot/trans deltas to a single c2w [4,4]."""
    _ensure_noposplat_on_path()
    from src.misc.cam_utils import update_pose as _nps_update_pose
    return _nps_update_pose(
        rot_delta.unsqueeze(0), trans_delta.unsqueeze(0), c2w.unsqueeze(0)
    ).squeeze(0)


# ---------------------------------------------------------------------------
# PnP target-pose estimation (P4 only)
# Uses LightGlue to match context[0] ↔ target view, then unprojects context
# keypoints via the nearest Gaussian mean for PnP-RANSAC.
# ---------------------------------------------------------------------------

_extractor = _matcher = None


def _get_lightglue(device):
    global _extractor, _matcher
    if _extractor is None:
        from lightglue import LightGlue, SuperPoint
        _extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
        _matcher   = LightGlue(features="superpoint").eval().to(device)
    return _extractor, _matcher


def estimate_target_pose_pnp(
    ctx0_img: torch.Tensor,       # [3, H, W]  context[0] image in [0,1]
    tgt_img: torch.Tensor,        # [3, H, W]  target image in [0,1]
    tgt_K: torch.Tensor,          # [3, 3]     normalised intrinsics for target
    gaussian_means: torch.Tensor, # [G, 3]     world-space Gaussian means (encoder output)
    H: int,
    W: int,
    device: str,
    covis_mask: torch.Tensor | None = None,  # [1, H, W]  1=include, 0=exclude
) -> tuple[torch.Tensor | None, int]:
    """
    Estimate target c2w using:
      1. LightGlue matching between context[0] and target.
      2. Unproject matched context keypoints via nearest Gaussian mean
         (Gaussians for view 0 occupy the first H*W slots, row-major).
      3. PnP-RANSAC on (3D world point, 2D target pixel) pairs.

    Returns (c2w_target [4,4], n_inliers) or (None, 0) on failure.
    """
    from lightglue.utils import rbd

    extractor, matcher = _get_lightglue(device)

    with torch.no_grad():
        f0 = extractor.extract(ctx0_img.unsqueeze(0).to(device))
        f1 = extractor.extract(tgt_img.unsqueeze(0).to(device))
        m  = matcher({"image0": f0, "image1": f1})
        f0, f1, m = [rbd(x) for x in [f0, f1, m]]

    kpts0 = f0["keypoints"].cpu().numpy()   # [N0, 2]  pixel coords in ctx0
    kpts1 = f1["keypoints"].cpu().numpy()   # [N1, 2]  pixel coords in target
    pairs = m["matches"].cpu().numpy()      # [M, 2]
    scores = m["scores"].cpu().numpy()      # [M]

    # keep score > 0 and require min match count
    valid = scores > 0
    pairs = pairs[valid]
    scores = scores[valid]
    if pairs.ndim != 2 or len(pairs) < 6:
        return None, 0

    mkpts0 = kpts0[pairs[:, 0]]   # [M, 2]  matched context pixels
    mkpts1 = kpts1[pairs[:, 1]]   # [M, 2]  matched target pixels

    # Step 3: mask filter — keep only matches whose GT pixel falls inside Omega_c
    if covis_mask is not None:
        mask_np = covis_mask.squeeze(0).cpu().numpy()   # [H, W]
        keep = []
        for i, (u, v) in enumerate(mkpts1):
            xi = int(np.clip(round(float(u)), 0, W - 1))
            yi = int(np.clip(round(float(v)), 0, H - 1))
            if mask_np[yi, xi] > 0:
                keep.append(i)
        if len(keep) < 6:
            return None, 0
        keep = np.array(keep)
        mkpts0 = mkpts0[keep]
        mkpts1 = mkpts1[keep]

    # Unproject matched context[0] keypoints via Gaussian means.
    # NoPoSplat generates one Gaussian per pixel per view, view-0 first.
    means_v0 = gaussian_means[:H*W].reshape(H, W, 3).cpu().numpy()   # [H, W, 3]

    pts3d_list = []
    for u, v in mkpts0:
        xi = int(np.clip(round(float(u)), 0, W - 1))
        yi = int(np.clip(round(float(v)), 0, H - 1))
        pts3d_list.append(means_v0[yi, xi])
    pts3d = np.array(pts3d_list, dtype=np.float32)   # [M, 3]

    K_px = np.array([
        [tgt_K[0,0].item() * W,  0,                     tgt_K[0,2].item() * W],
        [0,                       tgt_K[1,1].item() * H,  tgt_K[1,2].item() * H],
        [0,                       0,                      1                     ],
    ], dtype=np.float64)

    res = cv2.solvePnPRansac(
        pts3d, mkpts1.astype(np.float32), K_px, None,
        iterationsCount=1000, reprojectionError=4.0, confidence=0.99,
    )
    success, rvec, tvec, inliers = res
    if not success or inliers is None or len(inliers) < 6:
        return None, 0

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    R_c2w = R.T.astype(np.float32)
    t_c2w = (-R.T @ t).astype(np.float32)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = R_c2w
    c2w[:3, 3] = t_c2w
    return torch.from_numpy(c2w).float(), len(inliers)


# ---------------------------------------------------------------------------
# TTO: optimise target extrinsics via photometric rendering loss
# ---------------------------------------------------------------------------

def tto_target(
    encoder,
    decoder,
    ctx_batch: dict,
    tgt_c2w: torch.Tensor,   # [T, 4, 4]  initial target extrinsics
    tgt_K: torch.Tensor,     # [T, 3, 3]  normalised target intrinsics
    tgt_imgs: torch.Tensor,  # [T, 3, H, W]  GT target images in [0,1]
    near: float,
    far: float,
    H: int,
    W: int,
    device: str,
    steps: int = 100,
    lr: float = 0.005,
    masks: list = None,       # [T] list of [1, H, W] mask tensors or None per view
    # legacy aliases kept so existing callers don't break
    rot_lr: float = None,
    trans_lr: float = None,
) -> torch.Tensor:
    """
    Encode once, then optimise per-target-view pose deltas via masked L1 on renders.
    Returns refined tgt_c2w [T, 4, 4].
    """
    if rot_lr is not None or trans_lr is not None:
        lr = rot_lr if rot_lr is not None else lr
    T = tgt_c2w.shape[0]

    with torch.no_grad():
        gaussians = encoder(ctx_batch)

    for p in encoder.parameters():
        p.requires_grad_(False)

    rot_deltas   = [torch.zeros(3, device=device, requires_grad=True) for _ in range(T)]
    trans_deltas = [torch.zeros(3, device=device, requires_grad=True) for _ in range(T)]
    optimizer = torch.optim.Adam(
        rot_deltas + trans_deltas,
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=1e-4
    )

    extrinsics = tgt_c2w.clone().to(device)   # [T, 4, 4]
    near_t  = torch.full((1, T), near,  device=device)
    far_t   = torch.full((1, T), far,   device=device)
    tgt_K_d = tgt_K.unsqueeze(0).to(device)   # [1, T, 3, 3]
    gt_d    = tgt_imgs.to(device)             # [T, 3, H, W]

    # Build mask tensors: [T, 1, H, W], ones where mask is None
    mask_d = []
    for ti in range(T):
        if masks is not None and masks[ti] is not None:
            m = masks[ti].to(device)           # [1, H, W]
            if m.dim() == 2:
                m = m.unsqueeze(0)
        else:
            m = torch.ones(1, H, W, device=device)
        mask_d.append(m)

    best_loss = float("inf")
    best_extrinsics = extrinsics.clone()

    for _ in range(steps):
        optimizer.zero_grad()

        updated = torch.stack([
            update_pose_single(rot_deltas[i], trans_deltas[i], extrinsics[i])
            for i in range(T)
        ])   # [T, 4, 4]

        output = decoder.forward(
            gaussians,
            updated.unsqueeze(0),   # [1, T, 4, 4]
            tgt_K_d,
            near_t,
            far_t,
            (H, W),
        )

        # Masked L1 loss: weighted mean over all views
        total_loss = 0.0
        for ti in range(T):
            pred_ti = output.color[0][ti]   # [3, H, W]
            gt_ti   = gt_d[ti]              # [3, H, W]
            m_ti    = mask_d[ti]            # [1, H, W]
            l1_map  = F.l1_loss(pred_ti, gt_ti, reduction="none")  # [3, H, W]
            total_loss = total_loss + (l1_map * m_ti).sum() / m_ti.sum().clamp(min=1)
        loss = total_loss / T

        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            for i in range(T):
                extrinsics[i] = update_pose_single(
                    rot_deltas[i].detach(), trans_deltas[i].detach(), extrinsics[i]
                )
            for d in rot_deltas + trans_deltas:
                d.data.zero_()

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_extrinsics = extrinsics.clone()

    return best_extrinsics.detach()


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_eval(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  Mode: {args.mode}")

    # Legacy --rot-lr / --trans-lr override --tto-lr for backwards compatibility
    if args.rot_lr is not None:
        args.tto_lr = args.rot_lr
    elif args.trans_lr is not None:
        args.tto_lr = args.trans_lr

    encoder, decoder = load_noposplat(args.ckpt, device)

    dataset_root = Path(args.dataset)
    result_base  = Path(args.result_base)

    scenes = sorted([d for d in dataset_root.iterdir() if d.is_dir()])
    if args.scene:
        wanted = set(args.scene)
        scenes = [d for d in scenes if d.name in wanted]
    if args.max_scenes > 0:
        scenes = scenes[:args.max_scenes]
    print(f"Evaluating {len(scenes)} scenes from {dataset_root}")

    H, W = args.image_size

    n_scenes_done = 0
    t0 = time.time()

    for idx, scene_dir in enumerate(scenes):
        scene_name = scene_dir.name
        try:
            frames, train_ids, test_ids, colmap_id_by_frame = load_scene(
                scene_dir, (H, W)
            )
        except Exception as e:
            print(f"  [{idx+1}/{len(scenes)}] {scene_name}: load error: {e}")
            continue

        if not train_ids or len(test_ids) < 1:
            print(f"  [{idx+1}/{len(scenes)}] {scene_name}: skip (no test frames)")
            continue

        # Match the single-view-NVS protocol of the other baselines: use only the
        # train frame as context (duplicated to satisfy NoPoSplat's 2-view input)
        # and score every test_id as a target.
        ctx_ids = [train_ids[0], train_ids[0]]
        tgt_ids = list(test_ids)

        if any(i not in frames for i in ctx_ids + tgt_ids):
            print(f"  [{idx+1}/{len(scenes)}] {scene_name}: skip (missing frames)")
            continue

        ctx_imgs = torch.stack([frames[i]["img"] for i in ctx_ids])   # [2, 3, H, W]
        tgt_imgs = torch.stack([frames[i]["img"] for i in tgt_ids])   # [T, 3, H, W]
        ctx_K    = torch.stack([frames[i]["K"]   for i in ctx_ids])   # [2, 3, 3]
        tgt_K    = torch.stack([frames[i]["K"]   for i in tgt_ids])   # [T, 3, 3]
        tgt_c2w  = torch.stack([frames[i]["c2w"] for i in tgt_ids])   # [T, 4, 4]

        # NoPoSplat uses fixed near/far (pose-free: no scene-scale normalisation)
        near, far = 0.1, 100.0
        near_c = torch.full((1, 2), near, device=device)
        far_c  = torch.full((1, 2), far,  device=device)

        # Context batch — no extrinsics (encoder is pose-free)
        ctx_batch = {
            "image":      normalize_image(ctx_imgs).unsqueeze(0).to(device),   # [1, 2, 3, H, W]
            "intrinsics": ctx_K.unsqueeze(0).to(device),                        # [1, 2, 3, 3]
            "near": near_c,
            "far":  far_c,
        }

        # Load co-visible masks (always loaded for saving; also used by PnP/TTO when --use-mask)
        ctx0_colmap_id = colmap_id_by_frame.get(ctx_ids[0])
        masks = []
        for tid in tgt_ids:
            m = None
            if ctx0_colmap_id is not None:
                m = load_covisible_mask(scene_dir, ctx0_colmap_id, tid, (H, W))
            masks.append(m)

        # Encode to get Gaussians (also needed for P4 PnP)
        with torch.no_grad():
            gaussians = encoder(ctx_batch)

        def _render_at(c2w_poses):
            """Render target views at given c2w poses; returns [T, 3, H, W] float32 in [0,1]."""
            T = len(tgt_ids)
            near_d = torch.full((1, T), near, device=device)
            far_d  = torch.full((1, T), far,  device=device)
            with torch.no_grad():
                g = encoder(ctx_batch)
                out = decoder.forward(g, c2w_poses.unsqueeze(0).to(device),
                                      tgt_K.unsqueeze(0).to(device), near_d, far_d, (H, W))
            return out.color[0]  # [T, 3, H, W]

        def _save_debug_renders(renders, prefix, dbg_dir, frame_ids):
            """Save renders as individual PNGs."""
            dbg_dir.mkdir(parents=True, exist_ok=True)
            for ti, tid in enumerate(frame_ids):
                img = renders[ti].permute(1, 2, 0).cpu().numpy()
                img = (img.clip(0, 1) * 255).astype(np.uint8)
                Image.fromarray(img).save(dbg_dir / f"{prefix}_{tid:06d}.png")

        scene_out   = result_base / scene_name

        # Initial target poses
        if args.use_pnp:
            means_g = gaussians.means[0]   # [G, 3]  world-space Gaussian centres
            tgt_c2w_init = tgt_c2w.clone()

            if args.pnp_debug:
                pre_renders = _render_at(tgt_c2w)
                _save_debug_renders(pre_renders, "pnp_pre", scene_out / "debug" / "pnp_renders", tgt_ids)

            for ti, tid in enumerate(tgt_ids):
                c2w_pnp, n_inliers = estimate_target_pose_pnp(
                    ctx_imgs[0], tgt_imgs[ti],
                    tgt_K[ti], means_g, H, W, device,
                    covis_mask=masks[ti] if args.use_mask else None,
                )
                if c2w_pnp is not None:
                    tgt_c2w_init[ti] = c2w_pnp
                    print(f"    PnP target {tid}: OK (inliers={n_inliers})")
                else:
                    print(f"    PnP target {tid}: failed, using GT")

            if args.pnp_debug:
                post_renders = _render_at(tgt_c2w_init)
                _save_debug_renders(post_renders, "pnp_post", scene_out / "debug" / "pnp_renders", tgt_ids)
                print(f"[pnp_debug] saved pre/post renders to {scene_out / 'debug' / 'pnp_renders'}")
        else:
            tgt_c2w_init = tgt_c2w.clone()

        # TTO: refine target poses (masks used in TTO loss only when --use-mask)
        tgt_c2w_refined = tto_target(
            encoder=encoder,
            decoder=decoder,
            ctx_batch=ctx_batch,
            tgt_c2w=tgt_c2w_init,
            tgt_K=tgt_K,
            tgt_imgs=tgt_imgs,
            near=near,
            far=far,
            H=H,
            W=W,
            device=device,
            steps=args.tto_steps,
            lr=args.tto_lr,
            masks=masks if args.use_mask else None,
        )

        # Final render with refined poses
        T_tgt = len(tgt_ids)
        near_t = torch.full((1, T_tgt), near,  device=device)
        far_t  = torch.full((1, T_tgt), far,   device=device)

        with torch.no_grad():
            gaussians = encoder(ctx_batch)
            output = decoder.forward(
                gaussians,
                tgt_c2w_refined.unsqueeze(0).to(device),
                tgt_K.unsqueeze(0).to(device),
                near_t, far_t,
                (H, W),
            )

        pred = output.color[0]   # [T, 3, H, W]

        n_scenes_done += 1

        print(
            f"  [{idx+1}/{len(scenes)}] {scene_name}: "
            f"rendered {T_tgt} views  "
            f"[{time.time()-t0:.1f}s]"
        )

        # Save renders
        renders_dir = scene_out / "renders"
        gt_dir      = scene_out / "gt"
        renders_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        to_pil = T.ToPILImage()
        for ti, tid in enumerate(tgt_ids):
            fname = f"{tid:06d}.png"
            to_pil(pred[ti].clamp(0, 1).cpu()).save(renders_dir / fname)
            to_pil(tgt_imgs[ti].clamp(0, 1).cpu()).save(gt_dir / fname)
            mask_dir = scene_out / "mask"
            mask_dir.mkdir(parents=True, exist_ok=True)
            if masks[ti] is not None:
                mask_img = masks[ti].squeeze(0)  # [H, W]
                if mask_img.shape != (H, W):
                    mask_img_pil = Image.fromarray((mask_img.cpu().numpy() * 255).astype(np.uint8)).resize(
                        (W, H), Image.LANCZOS
                    )
                else:
                    mask_img_pil = Image.fromarray((mask_img.cpu().numpy() * 255).astype(np.uint8))
            else:
                # No covisible mask available — write all-ones placeholder so
                # metrics_unifi.py --use_eval_mask can score all pixels.
                mask_img_pil = Image.fromarray(np.ones((H, W), dtype=np.uint8) * 255)
            mask_img_pil.save(mask_dir / fname)

    # Summary
    print("\n" + "=" * 60)
    print(f"Mode={args.mode}  N={n_scenes_done} scenes rendered")
    print("=" * 60)

    summary_path = result_base / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump({
            "mode": args.mode,
            "dataset": str(dataset_root),
            "n_scenes": n_scenes_done,
        }, f, indent=2)
    print(f"Saved → {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NoPoSplat sv-nvs evaluation (P3 / P4 protocol)"
    )
    parser.add_argument(
        "--ckpt", required=True,
        help="Path to NoPoSplat checkpoint (.ckpt)",
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path to canonical dataset root (e.g. .../assets/data/canonical/re10k)",
    )
    parser.add_argument(
        "--result-base", required=True,
        help="Output root: renders saved to <result-base>/<scene>/renders/",
    )
    parser.add_argument(
        "--mode", default="unmasked_tto_256",
        help="Protocol label, recorded in summary.json (e.g. masked_pnp_tto_256). "
             "Toggle behaviour with --use-pnp / --use-mask.",
    )
    parser.add_argument("--use-pnp", action="store_true",
                        help="Enable PnP-RANSAC target-pose init before TTO.")
    parser.add_argument("--use-mask", action="store_true",
                        help="Use co-visible masks for PnP filtering, TTO loss, and save.")
    parser.add_argument("--image-size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--tto-steps",  type=int,   default=100)
    parser.add_argument("--tto-lr",     type=float, default=0.005,
                        help="TTO learning rate (canonical: 5e-3)")
    parser.add_argument("--rot-lr",     type=float, default=None,
                        help="[legacy alias] overrides --tto-lr if set")
    parser.add_argument("--trans-lr",   type=float, default=None,
                        help="[legacy alias] overrides --tto-lr if set")
    parser.add_argument("--max-scenes", type=int,   default=0, help="0 = all")
    parser.add_argument("--scene", action="append", default=[],
                        help="Restrict to named scenes (repeatable). Matches scene_dir.name; "
                             "scenes not present in dataset_root are silently skipped. "
                             "Defaults to all scenes when omitted.")
    parser.add_argument("--pnp-debug", action="store_true",
                        help="Save pnp_pre_*.png / pnp_post_*.png renders to <out>/debug/pnp_renders/")
    args = parser.parse_args()
    run_eval(args)
