#!/usr/bin/env python
"""PF3plat single-view NVS wrapper: inference -> alignment -> PnP+TTO -> canonical renders.

Conditioning convention (mirrors DepthSplat's src/model/model_wrapper.py:538-545
and mvsplat/src/model/model_wrapper.py:475-482): the ONE real train frame from
train_test_split.json is duplicated as both context views. PF3plat's pose-free module
(encoder_costvolume.py:349-363) then recovers an identity relative pose between the two
identical views — which is exactly correct — and its PnP falls back to torch.eye(4) on
degenerate matches, so N=1 is safe by construction. Never feed pseudo (0_*) frames.

Coordinate frame: Gaussians live in the first-context-camera frame (world = train cam,
flow_util.py:715-718 center_first_camera) at UniDepthV2 metric scale. Target COLMAP
poses are mapped in as T_g = c2w0_est @ inv(T0_colmap) @ T_i_colmap with the translation
scaled by s = median(pred_depth / dust3r_depth) so init renders overlap, then DepthSplat-
style PnP (SuperPoint+LightGlue -> solvePnPRansac on the model's predicted context depth)
+ TTO (Adam on per-view se(3) deltas, masked L1, C3G merge) resolve the pose exactly.

Rendering note: the pf3plat env ships the MonoGS/C3G-style 'w_pose' rasterizer (same as
the noposplat/depthsplat envs: settings require projmatrix_raw, forward returns a
5-tuple, covariances as triu-6, and analytic pose-delta gradients via theta/rho), which
is NOT call-compatible with PF3plat's vendored render_cuda. We therefore render through
a local `render_gaussians` adapted from NoPoSplat's src/model/decoder/
cuda_splatting.py:46-140, and TTO optimizes camera-side se(3) deltas natively (theta/rho
into the rasterizer + C3G merge via update_pose) with all DepthSplat hyperparameters
(_run_tto, depthsplat model_wrapper.py:1795).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "assets" / "pretrained" / "hf_home"))
os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "assets" / "pretrained" / "torch_hub"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(BASE / "upstream" / "PF3plat"))

from cam_utils import update_pose  # noqa: E402  (se(3) pose update, written for this repo)
from colmap_txt import frame_id_of, intrinsics_px, load_scene_poses  # noqa: E402

RES = 256  # PF3plat inference resolution (config/experiment/re10k_test.yaml image_shape)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--dataset", default="re10k")
    p.add_argument("--data-root", default=str(REPO_ROOT / "assets" / "data" / "canonical"))
    p.add_argument("--output-dir", required=True, help="cell dir; renders go to <output-dir>/<scene>/{gt,renders,mask}")
    p.add_argument("--ckpt", default=str(REPO_ROOT / "assets" / "pretrained" / "pf3plat" / "realestate.ckpt"))
    p.add_argument("--pose", default="pnp_tto", choices=["init", "tto", "pnp_tto"])
    p.add_argument("--mask", default="masked", choices=["unmasked", "masked"])
    p.add_argument("--tto-steps", type=int, default=100)
    p.add_argument("--tto-lr", type=float, default=5e-3)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_image(path):
    return Image.open(path).convert("RGB")


def square_crop_params(w, h):
    s = min(w, h)
    return (w - s) // 2, (h - s) // 2, s


def to_square_tensor(img, resample=Image.BICUBIC):
    w, h = img.size
    left, top, s = square_crop_params(w, h)
    img = img.crop((left, top, left + s, top + s)).resize((RES, RES), resample)
    return torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)


def square_intrinsics_norm(K_px, w, h):
    left, top, s = square_crop_params(w, h)
    K = K_px.copy()
    K[0, 2] -= left
    K[1, 2] -= top
    K[:2] *= RES / s
    K_norm = K.copy()
    K_norm[:2] /= RES
    return K, K_norm  # (pixel K at 256x256, normalized K)


def save_png(t, path):
    """t: [3,H,W] or [H,W] float in [0,1]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    a = (t.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    if a.ndim == 3:
        a = a.transpose(1, 2, 0)
    Image.fromarray(a).save(path)


def main():
    args = parse_args()
    device = torch.device(args.device)
    t_start = time.time()

    # ---- upstream config + model (mirrors src/main.py:141-147 minus Lightning) ----
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(BASE / "upstream" / "PF3plat" / "config"), version_base=None):
        cfg_dict = compose(config_name="main", overrides=[
            "+experiment=re10k_test", "mode=test", "wandb.mode=disabled",
            "dataset.image_shape=[256,256]", "test.compute_scores=false",
        ])
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)

    from src.model.decoder.cuda_splatting import get_projection_matrix
    from src.geometry.projection import get_fov
    from src.model.LightGlue.lightglue import match_pair
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
    from einops import rearrange
    from math import isqrt
    from src.model.unidepth import UniDepthV2

    # The vendored UniDepthV2 expects the OLD config layout (config["data"]
    # ["shape_constraints"], unidepthv2.py:380); the HF repo's current main
    # moved it under data.augmentations. Pin the matching revision — actual
    # UniDepth weights are overwritten by the PF3plat ckpt anyway (frozen
    # uni_depth.* tensors are stored in it).
    UNIDEPTH_REVISION = "7f1db1a68a7a8b65abcc43c1a16a12f745252db7"
    _orig_fp = UniDepthV2.from_pretrained.__func__
    UniDepthV2.from_pretrained = classmethod(
        lambda cls, model_id, *a, **kw: _orig_fp(
            cls, model_id, *a, revision=UNIDEPTH_REVISION, **kw))

    from src.model.encoder import get_encoder

    encoder, _ = get_encoder(cfg.model.encoder)
    print(f"matcher: {type(encoder.matcher).__name__}")  # must say LightGlue
    assert type(encoder.matcher).__name__ == "LightGlue"

    sd = torch.load(args.ckpt, map_location="cpu")["state_dict"]
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
    print(f"ckpt loaded: {len(enc_sd)} enc tensors, missing={len(missing)}, unexpected={len(unexpected)}")
    del sd, enc_sd
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # ---- scene data (COLMAP sparse/0 + train_test_split.json) ----
    scene_dir = Path(args.data_root) / args.dataset / args.scene
    split = json.loads((scene_dir / "train_test_split.json").read_text())
    train_id = split["train_ids"][0]
    test_ids = split["test_ids"]

    cams, c2w_by_id, cam_of_id = load_scene_poses(scene_dir / "sparse" / "0")
    img_by_id = {frame_id_of(p): p for p in sorted((scene_dir / "images").glob("*"))}
    cam = cams[cam_of_id[train_id]]
    W, H = cam["width"], cam["height"]
    K_px_native = intrinsics_px(cam)
    K_px, K_norm = square_intrinsics_norm(K_px_native, W, H)

    train_img = to_square_tensor(load_image(img_by_id[train_id])).to(device)
    gt_imgs = [to_square_tensor(load_image(img_by_id[i])).to(device) for i in test_ids]

    def load_covis_mask(fid):
        p = scene_dir / "masks" / f"{fid:06d}_mask.png"
        if not p.exists():
            return torch.ones(RES, RES, device=device)
        m = Image.open(p).convert("L")
        m = to_square_tensor(m.convert("RGB"), resample=Image.NEAREST)[0]
        return (m >= 0.5).float().to(device)

    covis = [load_covis_mask(i) for i in test_ids]

    # ---- inference: single real frame duplicated as both context views ----
    K_t = torch.from_numpy(K_norm).float().to(device)
    context = {
        "image": train_img[None, None].repeat(1, 2, 1, 1, 1),
        "intrinsics": K_t[None, None].repeat(1, 2, 1, 1),
        "extrinsics": torch.eye(4, device=device)[None, None].repeat(1, 2, 1, 1),
        "near": torch.full((1, 2), 1.0, device=device),
        "far": torch.full((1, 2), 100.0, device=device),
        "index": torch.tensor([[train_id, train_id]], device=device),
    }
    t0 = time.time()
    with torch.no_grad():
        gaussians, c2w_ret, depth_ret, _, _ = encoder(context, 0, deterministic=False)
    print(f"encoder: {time.time() - t0:.1f}s, {gaussians.means.shape[1]} gaussians")

    w2c0_est = c2w_ret[1][0, 0]  # refine_sync_abspose is w2c (decoder gets .inverse())
    c2w0_est = torch.linalg.inv(w2c0_est)
    pred_depth = depth_ret[0][0, 0]  # [H,W] view-0 refined metric depth

    # ---- scale alignment: COLMAP/DUSt3R units -> UniDepth metric units ----
    d3r_path = scene_dir / "dust3r_depths" / "images" / f"{img_by_id[train_id].stem}.npy"
    d3r = np.load(d3r_path)
    d3r_t = torch.from_numpy(d3r).float()[None, None]
    d3r_t = F.interpolate(d3r_t, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    left, top, s = square_crop_params(W, H)
    d3r_sq = d3r_t[top:top + s, left:left + s][None, None]
    d3r_sq = F.interpolate(d3r_sq, size=(RES, RES), mode="bilinear", align_corners=False)[0, 0].to(device)
    valid = d3r_sq > 1e-6
    scale = (pred_depth[valid] / d3r_sq[valid]).median().item()
    print(f"scale (unidepth/dust3r): {scale:.4f}")

    # ---- init poses: relative COLMAP c2w, translation rescaled, in gaussian frame ----
    T0_inv = np.linalg.inv(c2w_by_id[train_id])
    init_c2w = []
    for fid in test_ids:
        T_rel = T0_inv @ c2w_by_id[fid]
        T_rel[:3, 3] *= scale
        T_g = c2w0_est.cpu().numpy() @ T_rel
        init_c2w.append(torch.from_numpy(T_g).float())
    init_c2w = torch.stack(init_c2w).to(device)  # [V,4,4]
    V = len(test_ids)

    # Local renderer for the installed w_pose rasterizer (adapted from
    # NoPoSplat's src/model/decoder/cuda_splatting.py:46-140). near=1
    # makes the upstream scale_invariant trick a no-op, so it is omitted.
    means_g = gaussians.means[0]
    cov_g = gaussians.covariances[0]
    sh_g = rearrange(gaussians.harmonics[0], "g xyz n -> g n xyz").contiguous()
    op_g = gaussians.opacities[0]
    sh_degree = isqrt(gaussians.harmonics.shape[-1]) - 1
    triu_row, triu_col = torch.triu_indices(3, 3)
    cov_triu = cov_g[:, triu_row, triu_col].contiguous()

    def render_gaussians(c2w_v, theta=None, rho=None):
        """c2w_v: [V,4,4] gaussian-frame c2w -> [V,3,H,W]; theta/rho: [V,3] se(3) deltas."""
        v = c2w_v.shape[0]
        near_v = torch.full((v,), 1.0, device=device)
        far_v = torch.full((v,), 100.0, device=device)
        K_v = K_t[None].expand(v, 3, 3)
        fov_x, fov_y = get_fov(K_v).unbind(dim=-1)
        proj = get_projection_matrix(near_v, far_v, fov_x, fov_y)
        proj = rearrange(proj, "b i j -> b j i")
        view = rearrange(c2w_v.inverse(), "b i j -> b j i")
        full_proj = view @ proj
        images = []
        for i in range(v):
            settings = GaussianRasterizationSettings(
                image_height=RES,
                image_width=RES,
                tanfovx=(0.5 * fov_x[i]).tan().item(),
                tanfovy=(0.5 * fov_y[i]).tan().item(),
                bg=torch.zeros(3, device=device),
                scale_modifier=1.0,
                viewmatrix=view[i],
                projmatrix=full_proj[i],
                projmatrix_raw=proj[i],
                sh_degree=sh_degree,
                campos=c2w_v[i, :3, 3],
                prefiltered=False,
                debug=False,
            )
            rasterizer = GaussianRasterizer(settings)
            mean_gradients = torch.zeros_like(means_g, requires_grad=True)
            image, _, _, _, _ = rasterizer(
                means3D=means_g,
                means2D=mean_gradients,
                shs=sh_g,
                opacities=op_g[..., None],
                cov3D_precomp=cov_triu,
                theta=theta[i] if theta is not None else None,
                rho=rho[i] if rho is not None else None,
            )
            images.append(image)
        return torch.stack(images)

    def render_at(c2w_v):
        with torch.no_grad():
            return render_gaussians(c2w_v)

    out_scene = Path(args.output_dir) / args.scene
    dbg = Path(args.output_dir) / "pnp_refined" / args.scene
    init_renders = render_at(init_c2w)
    for vi in range(V):
        save_png(init_renders[vi], dbg / "debug" / "pnp_renders" / f"pnp_pre_{vi:04d}.png")

    # ---- PnP (DepthSplat _compute_pnp_poses_rendered_depth, model_wrapper.py:1326+) ----
    pose_c2w = init_c2w.clone()
    if args.pose == "pnp_tto":
        # world-space position map from predicted context depth (cam0 frame -> world)
        ys, xs = torch.meshgrid(torch.arange(RES), torch.arange(RES), indexing="ij")
        xs = xs.float().to(device) + 0.5
        ys = ys.float().to(device) + 0.5
        z = pred_depth
        X = (xs - K_px[0, 2]) / K_px[0, 0] * z
        Y = (ys - K_px[1, 2]) / K_px[1, 1] * z
        pts_cam0 = torch.stack([X, Y, z], dim=-1)  # [H,W,3]
        pos_map = (c2w0_est[:3, :3] @ pts_cam0.reshape(-1, 3).T).T + c2w0_est[:3, 3]
        pos_map = pos_map.reshape(RES, RES, 3).cpu().numpy()

        n_ok = 0
        for vi in range(V):
            feats0, feats1, matches01 = match_pair(
                encoder.extractor, encoder.matcher, train_img, gt_imgs[vi])
            # match_pair moves outputs cuda->cpu with non_blocking=True
            # (lightglue utils.batch_to_device) — sync before reading, else
            # the numpy views contain uninitialized memory.
            if device.type == "cuda":
                torch.cuda.synchronize()
            matches = matches01["matches"].cpu().numpy()
            if len(matches) < 6:
                print(f"[PnP] view {vi}: only {len(matches)} matches -> init pose")
                continue
            kp0 = feats0["keypoints"].cpu().numpy()[matches[:, 0]]
            kp1 = feats1["keypoints"].cpu().numpy()[matches[:, 1]]
            if args.mask == "masked":
                m = covis[vi].cpu().numpy()
                xi = np.clip(kp1[:, 0].round().astype(int), 0, RES - 1)
                yi = np.clip(kp1[:, 1].round().astype(int), 0, RES - 1)
                keep = m[yi, xi] > 0.5
                if keep.sum() >= 6:
                    kp0, kp1 = kp0[keep], kp1[keep]
                else:
                    print(f"[PnP] view {vi}: covisible filter leaves {int(keep.sum())} -> unfiltered")
            x0 = np.clip(kp0[:, 0].round().astype(int), 0, RES - 1)
            y0 = np.clip(kp0[:, 1].round().astype(int), 0, RES - 1)
            obj = pos_map[y0, x0].astype(np.float64)
            imgp = kp1.astype(np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj, imgp, K_px.astype(np.float64), None,
                iterationsCount=1000, reprojectionError=4.0, confidence=0.99)
            if not ok or inliers is None or len(inliers) < 6:
                print(f"[PnP] view {vi}: rejected (inliers={0 if inliers is None else len(inliers)}) -> init pose")
                continue
            R, _ = cv2.Rodrigues(rvec)
            if abs(np.linalg.det(R) - 1) > 0.1:
                print(f"[PnP] view {vi}: bad rotation -> init pose")
                continue
            c2w = np.eye(4)
            c2w[:3, :3] = R.T
            c2w[:3, 3] = (-R.T @ tvec).ravel()
            pose_c2w[vi] = torch.from_numpy(c2w).float().to(device)
            n_ok += 1
            print(f"[PnP] view {vi}: accepted ({len(inliers)}/{len(obj)} inliers)")
        print(f"[PnP] {n_ok}/{V} views accepted")

    pnp_renders = render_at(pose_c2w)
    for vi in range(V):
        save_png(pnp_renders[vi], dbg / "debug" / "pnp_renders" / f"pnp_post_{vi:04d}.png")
        save_png(pnp_renders[vi], dbg / f"before_tto_{vi:04d}.png")

    # ---- TTO (DepthSplat _run_tto: camera-side se(3) deltas via the w_pose
    # rasterizer's theta/rho + C3G merge with update_pose) ----
    if args.pose in ("tto", "pnp_tto"):
        tto_mask = torch.stack(covis) if args.mask == "masked" else torch.ones(V, RES, RES, device=device)
        for vi in range(V):
            if tto_mask[vi].mean() < 0.05:
                tto_mask[vi] = torch.ones_like(tto_mask[vi])
        gt_stack = torch.stack(gt_imgs)

        c2w_cur = pose_c2w.clone().detach()
        theta = torch.nn.Parameter(torch.zeros(V, 3, device=device))
        rho = torch.nn.Parameter(torch.zeros(V, 3, device=device))
        opt = torch.optim.Adam([rho, theta], lr=args.tto_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.tto_steps, eta_min=1e-4)

        best_loss, best_c2w = float("inf"), c2w_cur.clone()
        prev_loss, patience = None, 0
        t0 = time.time()
        with torch.set_grad_enabled(True):
            for it in range(args.tto_steps):
                opt.zero_grad()
                color = render_gaussians(c2w_cur, theta=theta, rho=rho)
                m = tto_mask[:, None].expand_as(color)
                loss = (torch.abs(color - gt_stack) * m).sum() / m.sum().clamp(min=1.0)
                loss.backward()
                opt.step()
                sched.step()
                # C3G merge: fold the updated delta into the base pose, reset to zero
                with torch.no_grad():
                    c2w_cur = update_pose(rho, theta, c2w_cur).detach()
                    theta.data.zero_()
                    rho.data.zero_()
                lv = loss.item()
                if lv < best_loss:
                    best_loss, best_c2w = lv, c2w_cur.clone()
                if prev_loss is not None and abs(lv - prev_loss) < 1e-5:
                    patience += 1
                    if patience >= 10 and it >= 10:
                        print(f"[TTO] early stop at step {it + 1}")
                        break
                else:
                    patience = 0
                prev_loss = lv
                if it % 10 == 0:
                    print(f"[TTO] step {it} loss {lv:.6f}")
        print(f"[TTO] done in {time.time() - t0:.1f}s, best loss {best_loss:.6f}")
        pose_c2w = best_c2w

    # ---- final renders + canonical layout ----
    final_renders = render_at(pose_c2w)
    for vi in range(V):
        save_png(final_renders[vi], out_scene / "renders" / f"{vi:04d}.png")
        save_png(gt_imgs[vi], out_scene / "gt" / f"{vi:04d}.png")
        save_png(covis[vi], out_scene / "mask" / f"{vi:04d}.png")
        trip = torch.cat([init_renders[vi], final_renders[vi], gt_imgs[vi]], dim=-1)
        save_png(trip, dbg / f"refined_{vi:04d}.png")

    if device.type == "cuda":
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"total wall time: {time.time() - t_start:.1f}s")
    print(f"DONE {args.dataset}/{args.scene}: {V} views -> {out_scene}")


if __name__ == "__main__":
    main()
