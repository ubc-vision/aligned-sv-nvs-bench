"""
Lyra baseline, stages 4 and 5 for one scene: pose the test cameras in Lyra's Gaussian frame
and render them.

Stages 1 to 3 (video diffusion, then the Lyra decoder) run inside the container through
run_sdg.sh and leave, under --sdg-dir:

    diffusion_output_generated/0/intrinsics/<input stem>.npz   MoGe intrinsics of the input
                                                                view at 704x1280 (frame 0)
    decode/static_view_indices_fixed_5_0_1_2_3_4/lyra_static_demo_generated/gaussians/
        gaussians_0.ply   a torch.save'd [1, N, 14] tensor, not a PLY file: 0:3 xyz,
                          3 opacity in [0, 1], 4:7 scales (linear), 7:11 quaternion,
                          11:14 rgb in [0, 1]

Lyra's Gaussians live in the input camera's frame (identity pose) at MoGe's metric scale.
Test views use the MoGe intrinsics too, rescaled to the GT resolution, which keeps them
consistent with the Gaussians (upstream renders novel views the same way). Per test view:

  - pnp_tto: SuperPoint + LightGlue match the rendered input view against the GT test image;
    the matched input-view pixels are back-projected with the rendered depth and
    cv2.solvePnPRansac gives the test pose. With --mask masked, only matches inside the
    co-visible mask are used. PnP failures fall back to the identity pose.
  - tto: start from the identity pose.
  - then TTO: Adam on an se(3) twist that left-multiplies world-to-camera, L1 loss (inside
    the co-visible mask with --mask masked, over the full image otherwise), gradients
    through gsplat's viewmats.

Renders go to <output-dir>/<scene>/{renders,gt,mask}/<i:04d>.png, i = test view order. Scores
come from src/eval/metrics_unifi.py, not from here.
"""
import argparse
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from gsplat.rendering import rasterization
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

from cam_utils import se3_exp

REPO_ROOT = Path(__file__).resolve().parents[2]
GAUSSIANS = "decode/static_view_indices_fixed_5_0_1_2_3_4/lyra_static_demo_generated/gaussians/gaussians_0.ply"
INTRINSICS_DIR = "diffusion_output_generated/0/intrinsics"
# Frame 0 of every diffusion trajectory is the input view, rendered at this size.
REF_H, REF_W = 704, 1280


def natural_key(name):
    return [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", name)]


def render(g, w2c, K, h, w, bg):
    """g [N, 14], w2c [4, 4] OpenCV, K [3, 3] in pixels -> rgb [3, h, w], depth [1, h, w]."""
    means, opac, scales, quats, rgb = g[:, 0:3], g[:, 3], g[:, 4:7], g[:, 7:11], g[:, 11:14]
    bg_t = torch.full((1, 3), bg, device=g.device, dtype=torch.float32)
    out, _, _ = rasterization(
        means=means, quats=quats, scales=scales, opacities=opac, colors=rgb,
        viewmats=w2c[None], Ks=K[None], width=w, height=h,
        near_plane=0.01, far_plane=500.0, packed=False,
        backgrounds=bg_t, render_mode="RGB+ED",
    )
    img = out[0]
    return img[..., :3].permute(2, 0, 1), img[..., 3:].permute(2, 0, 1)


def match_lightglue(extractor, matcher, ref_rgb, tgt_rgb, device):
    """rgb [3, H, W] in [0, 1] -> matched pixels (ref Nx2, tgt Nx2), or (None, None)."""
    with torch.no_grad():
        f0 = extractor.extract(ref_rgb[None].to(device))
        f1 = extractor.extract(tgt_rgb[None].to(device))
        if f0["keypoints"].size(1) < 6 or f1["keypoints"].size(1) < 6:
            return None, None
        m = matcher({"image0": f0, "image1": f1})
    f0, f1, m = rbd(f0), rbd(f1), rbd(m)
    matches = m["matches"]
    if matches.size(0) < 6:
        return None, None
    p_ref = f0["keypoints"][matches[:, 0]].cpu().numpy().astype(np.float32)
    p_tgt = f1["keypoints"][matches[:, 1]].cpu().numpy().astype(np.float32)
    return p_ref, p_tgt


def solve_pnp(pts3d, pts2d, K_px, min_inliers=6, rep_err=4.0, conf=0.99):
    """-> (w2c [4, 4], inlier count), or None."""
    if len(pts3d) < min_inliers:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d.astype(np.float32), pts2d.astype(np.float32), K_px, None,
        iterationsCount=1000, reprojectionError=rep_err, confidence=conf)
    n = int(inliers.size) if inliers is not None else 0
    if not ok or n < min_inliers:
        return None
    R, _ = cv2.Rodrigues(rvec)
    det = np.linalg.det(R)
    if not np.isfinite(det) or abs(det - 1.0) > 0.1:
        return None
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = tvec.reshape(3)
    return w2c, n


def run_tto(g, w2c_init, K, gt, mask, h, w, bg, steps=100, lr=5e-3, wd=1e-4, patience=10):
    """Photometric pose refinement; returns the lowest-loss world-to-camera [4, 4]."""
    device = g.device
    w2c_base = torch.tensor(w2c_init, device=device, dtype=torch.float32)
    tau = nn.Parameter(torch.zeros(6, device=device))
    opt = torch.optim.Adam([tau], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    m = mask.to(device)[None]
    gt = gt.to(device)
    best_loss, best = float("inf"), w2c_base.clone()
    prev, pc = None, 0
    for i in range(steps):
        opt.zero_grad()
        w2c = se3_exp(tau) @ w2c_base
        rgb, _ = render(g, w2c, K, h, w, bg)
        loss = (torch.abs(rgb - gt) * m).sum() / m.sum().clamp(min=1.0)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            # Fold the twist into the base pose and reset it.
            w2c_base = (se3_exp(tau) @ w2c_base).detach()
            tau.zero_()
            lv = loss.item()
            if lv < best_loss:
                best_loss, best = lv, w2c_base.clone()
            if prev is not None:
                if abs(lv - prev) < 1e-5:
                    pc += 1
                    if pc >= patience and i >= min(10, steps - 1):
                        break
                else:
                    pc = 0
            prev = lv
    return best.cpu().numpy()


def load_mask(path, h, w):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return (torch.from_numpy(m).float() / 255.0 >= 0.5).float()


def save_png(chw, path):
    arr = (chw.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--dataset", default="re10k")
    p.add_argument("--data-root", default=str(REPO_ROOT / "assets" / "data" / "canonical"))
    p.add_argument("--sdg-dir", required=True, help="this scene's run_sdg.sh output dir")
    p.add_argument("--output-dir", required=True, help="cell dir; renders go to <output-dir>/<scene>/{gt,renders,mask}")
    p.add_argument("--mask", default="masked", choices=["unmasked", "masked"])
    p.add_argument("--pose", default="pnp_tto", choices=["init", "tto", "pnp_tto"])
    p.add_argument("--bg", type=float, default=0.5, help="background colour in [0, 1]; the paper used 0.5")
    p.add_argument("--tto-steps", type=int, default=100)
    p.add_argument("--debug", action="store_true", help="also save the init, PnP and TTO renders")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda"
    scene_dir = Path(args.data_root) / args.dataset / args.scene
    sdg_dir = Path(args.sdg_dir)

    split = json.load(open(REPO_ROOT / "assets" / "splits" / args.dataset / f"{args.scene}.json"))
    test_ids = split["test_ids"]

    # The canonical images/ holds exactly the split frames, so a split id's GT is the image at
    # its rank among the sorted split ids (as in metrics_unifi). The mask id is the trailing
    # integer of that image's stem.
    img_dir = scene_dir / "images"
    all_imgs = sorted([p for p in os.listdir(img_dir) if p.lower().endswith((".png", ".jpg"))],
                      key=natural_key)
    all_ids_sorted = sorted(split["train_ids"] + test_ids)

    def resolve_gt(tid):
        fn = all_imgs[all_ids_sorted.index(tid)]
        return img_dir / fn, int(re.findall(r"\d+", fn)[-1])

    g = torch.load(sdg_dir / GAUSSIANS, map_location=device).float()[0]

    # Input view: identity pose, MoGe intrinsics at 704x1280. The .npz is named after the
    # input image's stem.
    (intr_path,) = sorted((sdg_dir / INTRINSICS_DIR).glob("*.npz"))
    sdg = np.load(intr_path)
    fx_r, fy_r, cx_r, cy_r = [float(x) for x in np.asarray(sdg[list(sdg.keys())[0]])[0]]
    K_ref = torch.tensor([[fx_r, 0, cx_r], [0, fy_r, cy_r], [0, 0, 1]],
                         device=device, dtype=torch.float32)
    w2c_ref = torch.eye(4, device=device)

    ref_rgb, ref_depth = render(g, w2c_ref, K_ref, REF_H, REF_W, args.bg)
    ref_depth_np = ref_depth[0].detach().cpu().numpy()

    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)

    out = Path(args.output_dir) / args.scene
    for sub in ["renders", "gt", "mask"] + (["debug"] if args.debug else []):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # Back-projected input-view pixels; the world frame is the input camera's.
    ys, xs = np.meshgrid(np.arange(REF_H), np.arange(REF_W), indexing="ij")
    pos_map = np.stack([(xs - cx_r) / fx_r * ref_depth_np,
                        (ys - cy_r) / fy_r * ref_depth_np,
                        ref_depth_np], -1)

    log = []
    for vidx, tid in enumerate(test_ids):
        gt_path, cnum = resolve_gt(tid)
        gt_bgr = cv2.imread(str(gt_path))
        gt_rgb = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0
        Hc, Wc = gt_rgb.shape[1:]
        # MoGe intrinsics rescaled from 704x1280 to the GT size, per axis.
        sx, sy = Wc / REF_W, Hc / REF_H
        K_test = torch.tensor([[fx_r * sx, 0, cx_r * sx], [0, fy_r * sy, cy_r * sy], [0, 0, 1]],
                              device=device, dtype=torch.float32)
        K_test_np = K_test.cpu().numpy()
        mask = load_mask(scene_dir / "masks" / f"{cnum:06d}_mask.png", Hc, Wc)
        if mask is None:
            mask = torch.ones(Hc, Wc)

        p_ref, p_tgt = (match_lightglue(extractor, matcher, ref_rgb.detach(), gt_rgb, device)
                        if args.pose == "pnp_tto" else (None, None))
        w2c_pnp, n_in = None, 0
        if p_ref is not None:
            pts3d, pts2d = [], []
            mnp = mask.numpy()
            for (xr, yr), (xt, yt) in zip(p_ref, p_tgt):
                xi, yi = int(round(xr)), int(round(yr))
                xti, yti = int(round(xt)), int(round(yt))
                if not (0 <= xi < REF_W and 0 <= yi < REF_H):
                    continue
                d = ref_depth_np[yi, xi]
                if d <= 0 or not np.isfinite(d):
                    continue
                if args.mask == "masked" and 0 <= xti < Wc and 0 <= yti < Hc and mnp[yti, xti] < 0.5:
                    continue
                pts3d.append(pos_map[yi, xi])
                pts2d.append([xt, yt])
            if len(pts3d) >= 6:
                res = solve_pnp(np.array(pts3d), np.array(pts2d), K_test_np)
                if res is not None:
                    w2c_pnp, n_in = res

        # No test-pose prior in the single-view setting: init is the input camera.
        w2c_init = np.eye(4, dtype=np.float32)
        w2c_start = w2c_pnp if w2c_pnp is not None else w2c_init

        tto_mask = mask if args.mask == "masked" else torch.ones(Hc, Wc)
        w2c_tto = (w2c_start if args.pose == "init" else
                   run_tto(g, w2c_start, K_test, gt_rgb, tto_mask, Hc, Wc, args.bg, steps=args.tto_steps))

        r_tto, _ = render(g, torch.tensor(w2c_tto, device=device), K_test, Hc, Wc, args.bg)
        save_png(r_tto, out / "renders" / f"{vidx:04d}.png")
        save_png(gt_rgb, out / "gt" / f"{vidx:04d}.png")
        cv2.imwrite(str(out / "mask" / f"{vidx:04d}.png"), (mask.numpy() * 255).astype(np.uint8))
        if args.debug:
            r_init, _ = render(g, torch.tensor(w2c_init, device=device), K_test, Hc, Wc, args.bg)
            r_pnp, _ = render(g, torch.tensor(w2c_start, device=device), K_test, Hc, Wc, args.bg)
            save_png(r_init, out / "debug" / f"render_init_{vidx}.png")
            save_png(r_pnp, out / "debug" / f"render_pnp_{vidx}.png")
            save_png(r_tto, out / "debug" / f"render_tto_{vidx}.png")
        pnp_str = f"PnP inliers={n_in}" if w2c_pnp is not None else "no PnP pose, TTO from identity"
        log.append(f"  view {vidx} (id {tid}): {pnp_str}")
        print(log[-1], flush=True)

    print(f"DONE {args.dataset}/{args.scene}: {len(test_ids)} views -> {out}", flush=True)


if __name__ == "__main__":
    main()
