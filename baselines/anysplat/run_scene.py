"""AnySplat single-view NVS wrapper for one canonical scene.

Flow: single real train frame (assets/splits/<dataset>/<scene>.json) -> AnySplat
inference (Gaussians + predicted input pose, model frame) -> similarity alignment
of our COLMAP cameras into the model frame (rotation/translation from the
train-frame pose pair; scale from canonical dust3r depth vs rendered model
depth) -> render at COLMAP target poses (pose=init) -> optional PnP + TTO pose
refinement mirroring DepthSplat's src/model/model_wrapper.py
(_compute_pnp_poses_and_save_matches / _run_tto) -> canonical
<scene>/{gt, renders, mask}/ output. No metrics are computed here (scored
post-hoc with `python -m src.eval.metrics_unifi`).

Single-view conditioning convention: like DepthSplat/MVSplat
(depthsplat/src/dataset/view_sampler/view_sampler_custom.py:75-76 selects
train_ids[0] as the only context view), we feed exactly the one real train
frame. AnySplat accepts K>=1 views natively (no duplication needed — the
2-view duplication in depthsplat model_wrapper.py:539-545 exists only because
its encoder is fixed to 2 views).

Run from inside baselines/anysplat/.
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

UPSTREAM = Path(__file__).resolve().parent / "upstream" / "AnySplat"
sys.path.insert(0, str(UPSTREAM))

from src.model.model.anysplat import AnySplat  # noqa: E402
from cam_utils import se3_exp  # noqa: E402  (se(3) exponential map, written for this repo)


# ---------------------------------------------------------------------------
# COLMAP text parsing (canonical sparse/0 — cameras.txt + images.txt only)
# ---------------------------------------------------------------------------

def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def load_colmap_scene(sparse_dir):
    cameras = {}
    for line in (sparse_dir / "cameras.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        cam_id, model = int(tok[0]), tok[1]
        assert model == "PINHOLE", f"unexpected camera model {model}"
        w, h, fx, fy, cx, cy = map(float, tok[2:8])
        cameras[cam_id] = dict(w=int(w), h=int(h), fx=fx, fy=fy, cx=cx, cy=cy)

    frames = {}  # frame_id (trailing int of stem) -> dict(c2w, cam, name)
    for line in (sparse_dir / "images.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if len(tok) < 10:
            continue
        q = list(map(float, tok[1:5]))
        t = np.array(list(map(float, tok[5:8])))
        cam_id = int(tok[8])
        name = tok[9]
        m = re.search(r"(\d+)$", Path(name).stem)
        if m is None:
            continue
        frame_id = int(m.group(1))
        R = qvec2rotmat(q)  # w2c
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        frames[frame_id] = dict(c2w=c2w, cam=cameras[cam_id], name=name)
    return frames


def input_shape_for(h, w, short_side=448, patch=14):
    """Full-frame input size: short side ~short_side, both sides multiples of patch."""
    if w >= h:
        nh = short_side
        nw = int(round(w * short_side / h))
    else:
        nw = short_side
        nh = int(round(h * short_side / w))
    return max(patch, round(nh / patch) * patch), max(patch, round(nw / patch) * patch)


def normalized_K(cam):
    K = np.array([
        [cam["fx"] / cam["w"], 0.0, cam["cx"] / cam["w"]],
        [0.0, cam["fy"] / cam["h"], cam["cy"] / cam["h"]],
        [0.0, 0.0, 1.0],
    ])
    return K


def square_crop_K(cam):
    """Normalized intrinsics for a centre-square crop of the native image."""
    s = min(cam["w"], cam["h"])
    left = (cam["w"] - s) / 2.0
    top = (cam["h"] - s) / 2.0
    return np.array([
        [cam["fx"] / s, 0.0, (cam["cx"] - left) / s],
        [0.0, cam["fy"] / s, (cam["cy"] - top) / s],
        [0.0, 0.0, 1.0],
    ])


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_views(model, gaussians, c2w, K_norm, hw):
    """c2w: (V,4,4) torch, K_norm: (V,3,3) torch. Returns (imgs (V,3,H,W), depth (V,H,W), alpha (V,H,W))."""
    device = gaussians.means.device
    V = c2w.shape[0]
    near = torch.full((1, V), 0.01, device=device)
    far = torch.full((1, V), 100.0, device=device)
    out = model.decoder.forward(
        gaussians,
        c2w.unsqueeze(0).to(device=device, dtype=torch.float32),
        K_norm.unsqueeze(0).to(device=device, dtype=torch.float32),
        near, far, hw,
    )
    imgs = out.color[0]
    depth = out.depth[0]
    alpha = out.alpha[0] if hasattr(out, "alpha") and out.alpha is not None else None
    if depth.dim() == 2:  # V==1 squeezes the view dim
        depth = depth.unsqueeze(0)
        if alpha is not None and alpha.dim() == 2:
            alpha = alpha.unsqueeze(0)
    if alpha is not None:
        depth = depth / alpha.clamp(min=1e-6)  # RGB+D is alpha-accumulated depth
    return imgs, depth, alpha


def save_img(t, path):
    """t: (3,H,W) in [0,1]."""
    arr = (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


# ---------------------------------------------------------------------------
# PnP — mirrored from depthsplat model_wrapper._compute_pnp_poses_and_save_matches
# ---------------------------------------------------------------------------

class Matcher:
    def __init__(self, device):
        from lightglue import LightGlue, SuperPoint
        self.extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
        self.matcher = LightGlue(features="superpoint").eval().to(device)
        self.device = device
        print("matcher: LightGlue (SuperPoint, max_num_keypoints=2048)")

    @torch.no_grad()
    def match(self, img0, img1):
        """img0, img1: (3,H,W) float [0,1]. Returns (N,2),(N,2) pixel coords."""
        from lightglue.utils import rbd
        f0 = self.extractor.extract(img0.to(self.device))
        f1 = self.extractor.extract(img1.to(self.device))
        m = self.matcher({"image0": f0, "image1": f1})
        f0, f1, m = rbd(f0), rbd(f1), rbd(m)
        idx = m["matches"]
        if idx.numel() == 0:
            return None, None
        k0 = f0["keypoints"][idx[:, 0]].cpu().numpy()
        k1 = f1["keypoints"][idx[:, 1]].cpu().numpy()
        return k0, k1


def backproject_depth(depth, K_px, c2w):
    """depth (H,W) torch, K_px 3x3 np, c2w 4x4 np -> pos_map (H,W,3) np in world frame."""
    H, W = depth.shape
    d = depth.detach().cpu().numpy()
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (us - K_px[0, 2]) / K_px[0, 0] * d
    y = (vs - K_px[1, 2]) / K_px[1, 1] * d
    pts_cam = np.stack([x, y, d], axis=-1)
    Rw = c2w[:3, :3]
    tw = c2w[:3, 3]
    return pts_cam @ Rw.T + tw


def solve_pnp(pts3d, pts2d, K_px, init_c2w, min_inliers=6, rep_err=4.0, conf=0.99):
    """Returns (c2w 4x4 np, ok bool, n_inliers)."""
    import cv2
    if pts3d.shape[0] < min_inliers:
        return init_c2w, False, 0
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d.astype(np.float64), pts2d.astype(np.float64), K_px.astype(np.float64),
        None, iterationsCount=1000, reprojectionError=rep_err, confidence=conf,
    )
    n_inl = 0 if inliers is None else len(inliers)
    if not ok or n_inl < min_inliers:
        return init_c2w, False, n_inl
    R, _ = cv2.Rodrigues(rvec)
    if abs(np.linalg.det(R) - 1.0) > 0.1:
        return init_c2w, False, n_inl
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = (-R.T @ tvec).squeeze()
    return c2w, True, n_inl


# ---------------------------------------------------------------------------
# TTO — mirrored from depthsplat model_wrapper._run_tto (per-view, interleaved)
# ---------------------------------------------------------------------------

def run_tto_single_view(model, gaussians, c2w_init, K_norm, gt, mask, hw,
                        steps=100, lr=5e-3, weight_decay=1e-4, patience=10):
    device = gaussians.means.device
    w2c = torch.linalg.inv(
        torch.as_tensor(c2w_init, dtype=torch.float32, device=device))
    theta = torch.nn.Parameter(torch.zeros(3, device=device))
    rho = torch.nn.Parameter(torch.zeros(3, device=device))
    opt = torch.optim.Adam([theta, rho], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    gt = gt.to(device)
    mask = mask.to(device)
    m = mask.unsqueeze(0).expand_as(gt)
    best_loss, best_w2c, stall = None, w2c.clone(), 0
    for it in range(steps):
        opt.zero_grad()
        tau = torch.cat([rho, theta])
        w2c_step = se3_exp(tau) @ w2c
        c2w_step = torch.linalg.inv(w2c_step)
        imgs, _, _ = render_views(model, gaussians, c2w_step[None], K_norm[None], hw)
        loss = ((imgs[0] - gt).abs() * m).sum() / m.sum().clamp(min=1.0)
        loss.backward()
        if it == 0:
            # Zero/NaN pose gradients mean nothing renders into this view (all
            # Gaussians culled) — the loss is a constant background, so TTO has
            # no signal. Keep the PnP pose rather than stepping on noise.
            gnorm = theta.grad.abs().sum() + rho.grad.abs().sum()
            if not torch.isfinite(gnorm) or gnorm.item() == 0.0:
                return c2w_init, None
        opt.step()
        sched.step()
        with torch.no_grad():
            w2c = se3_exp(torch.cat([rho, theta])) @ w2c  # merge delta, zero params
            theta.zero_()
            rho.zero_()
        cur = loss.item()
        if best_loss is None or cur < best_loss - 1e-5:
            best_loss, best_w2c, stall = cur, w2c.clone(), 0
        else:
            stall += 1
            if stall >= patience:
                break
    return torch.linalg.inv(best_w2c).cpu().numpy(), best_loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--data-root", required=True, help="assets/data/canonical")
    ap.add_argument("--splits-root", required=True, help="assets/splits")
    ap.add_argument("--output-dir", required=True,
                    help="results/baselines/anysplat/<cell>/<dataset>")
    ap.add_argument("--shape", choices=["native", "square"], default="native")
    ap.add_argument("--square-size", type=int, default=256)
    ap.add_argument("--pose", choices=["init", "tto", "pnp_tto"], default="pnp_tto")
    ap.add_argument("--mask", choices=["unmasked", "masked"], default="masked")
    ap.add_argument("--bg", choices=["white", "gray"], default="white",
                    help="gsplat render background color. white is the checkpoint "
                         "default ([1,1,1], paper cell); gray overrides the decoder "
                         "background buffer to [0.5,0.5,0.5] for every render "
                         "(targets, PnP reference depth, TTO loss).")
    ap.add_argument("--intrinsics", choices=["colmap", "pred"], default="colmap",
                    help="colmap: FOV-correct the cloud to COLMAP K and render with "
                         "COLMAP K (paper cell). pred: keep the cloud as estimated "
                         "and render every view with AnySplat's predicted K.")
    ap.add_argument("--save-debug", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    scene_dir = Path(args.data_root) / args.dataset / args.scene
    split = json.loads((Path(args.splits_root) / args.dataset / f"{args.scene}.json").read_text())
    train_id = split["train_ids"][0]
    test_ids = split["test_ids"]

    frames = load_colmap_scene(scene_dir / "sparse" / "0")

    # Split ids address frames by the trailing integer of the file stem on
    # re10k / re10k-viewcrafter / dl3dv10 / dtu, but tnt-viewcrafter numbers its
    # files from 1 while its split ids start at 0 — there, ids are positional
    # indices into the sorted frame list. Detect rather than hard-code.
    sorted_keys = sorted(frames)
    if set([train_id] + test_ids) <= set(frames):
        id_map = {k: k for k in frames}
    else:
        assert max([train_id] + test_ids) < len(sorted_keys), (
            f"split ids are neither stem numbers nor positional indices "
            f"({len(sorted_keys)} frames in COLMAP model)")
        id_map = {i: k for i, k in enumerate(sorted_keys)}
        print(f"id convention: positional (split id 0 -> stem {sorted_keys[0]})")
    cam = frames[id_map[train_id]]["cam"]
    if args.shape == "native":
        hw = (cam["h"], cam["w"])
        K_norm_np = normalized_K(cam)
    else:
        hw = (args.square_size, args.square_size)
        K_norm_np = square_crop_K(cam)

    device = torch.device("cuda")
    model = AnySplat.from_pretrained("lhjiang/anysplat")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    if args.bg == "gray":
        model.decoder.background_color.fill_(0.5)
        print(f"background override: {model.decoder.background_color.tolist()}")

    # --- inference from the single real train frame -----------------------
    # Upstream's process_image centre-crops to 448x448, which throws away 44% of
    # a 16:9 frame — the discarded periphery can never be reconstructed and
    # renders white. Every other baseline conditions on the full frame, so feed
    # the full frame here too, resized to the nearest ViT-patch multiple (14).
    train_img_path = scene_dir / "images" / frames[id_map[train_id]]["name"]
    pil = Image.open(train_img_path).convert("RGB")
    in_h, in_w = input_shape_for(cam["h"], cam["w"])
    img = torch.from_numpy(
        np.asarray(pil.resize((in_w, in_h), Image.LANCZOS)).copy()
    ).float().permute(2, 0, 1) / 255.0  # [0,1]
    print(f"input: full frame {cam['w']}x{cam['h']} -> {in_w}x{in_h} (no crop)")
    images = img.unsqueeze(0).unsqueeze(0).to(device) * 2.0 - 1.0
    t_inf = time.time()
    gaussians, pred_pose = model.inference((images + 1) * 0.5)
    torch.cuda.synchronize()
    print(f"inference: {time.time()-t_inf:.1f}s, "
          f"{gaussians.means.shape[1]} gaussians, "
          f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")

    c2w_pred = pred_pose["extrinsic"][0, 0].double().cpu().numpy()  # c2w, model frame
    K_pred = pred_pose["intrinsic"][0, 0].cpu().numpy()  # normalized

    if args.intrinsics == "colmap":
        # --- FOV correction -----------------------------------------------
        # AnySplat estimates its own focal length and unprojects the pixel-aligned
        # Gaussians with it. That estimate does not match our COLMAP camera (re10k:
        # predicted 0.959/1.035 vs true 0.696 normalized — a 1.38x overestimate),
        # so the cloud is anisotropically stretched w.r.t. the real camera and
        # re-rendering it with COLMAP intrinsics misprojects everything. Undo it:
        # a point unprojected as x = d*(u-cx)/f_pred should be x = d*(u-cx)/f_true,
        # i.e. scale x,y by f_pred/f_true in the train camera's frame (z is depth
        # and unchanged, so the depth-ratio scale s below stays valid).
        # full-frame input => the true normalized intrinsics are just the COLMAP ones
        fx_true, fy_true = cam["fx"] / cam["w"], cam["fy"] / cam["h"]
        assert abs(cam["cx"] / cam["w"] - 0.5) < 0.02 and abs(cam["cy"] / cam["h"] - 0.5) < 0.02, \
            "FOV correction assumes a centred principal point"
        A = np.diag([K_pred[0, 0] / fx_true, K_pred[1, 1] / fy_true, 1.0])
        print(f"FOV correction: predicted/true focal = "
              f"{A[0,0]:.3f} (x), {A[1,1]:.3f} (y)")
        R_c2w, t_c2w = c2w_pred[:3, :3], c2w_pred[:3, 3]
        R_w2c, t_w2c = R_c2w.T, -R_c2w.T @ t_c2w
        L = R_c2w @ A @ R_w2c                      # world-frame linear part
        b = R_c2w @ A @ t_w2c + t_c2w              # world-frame offset
        Lt = torch.as_tensor(L, dtype=torch.float32, device=device)
        bt = torch.as_tensor(b, dtype=torch.float32, device=device)
        gaussians.means = gaussians.means @ Lt.T + bt
        # gsplat ignores quats/scales when covars is supplied (rendering.py:182),
        # and the decoder always passes covars — so transforming these two is exact.
        gaussians.covariances = Lt @ gaussians.covariances @ Lt.T
        # post-correction the cloud matches the TRUE intrinsics, not K_pred
        K_train_np = np.array([[fx_true, 0.0, 0.5], [0.0, fy_true, 0.5], [0.0, 0.0, 1.0]])
    else:
        # keep the cloud as unprojected with the predicted focal and render
        # every view with K_pred; hw is native but normalized K carries over
        # (the full-frame input resize preserves aspect ratio)
        assert args.shape == "native", "--intrinsics pred is native-only"
        K_norm_np = K_pred.astype(np.float64)
        K_train_np = K_norm_np
        print(f"predicted K (normalized): fx={K_pred[0,0]:.4f} fy={K_pred[1,1]:.4f} "
              f"cx={K_pred[0,2]:.4f} cy={K_pred[1,2]:.4f} | "
              f"colmap fx={cam['fx']/cam['w']:.4f} fy={cam['fy']/cam['h']:.4f}")

    # --- scale: canonical dust3r depth vs rendered model depth ------------
    c2w_pred_t = torch.as_tensor(c2w_pred, dtype=torch.float32)
    K_train_t = torch.as_tensor(K_train_np, dtype=torch.float32)
    _, d_model, a_model = render_views(model, gaussians, c2w_pred_t[None], K_train_t[None],
                                       (in_h, in_w))
    d_model = d_model[0]
    a_model = a_model[0] if a_model is not None else torch.ones_like(d_model)

    depth_path = scene_dir / "dust3r_depths" / "images" / (
        Path(frames[id_map[train_id]]["name"]).stem + ".npy")
    d_canon = torch.from_numpy(np.load(depth_path)).float()[None, None]
    # full-frame input: just match the model's input grid
    d_canon = F.interpolate(d_canon, size=(in_h, in_w), mode="nearest")[0, 0]
    valid = (a_model > 0.5) & (d_model > 1e-6) & (d_canon.to(device) > 1e-6)
    ratio = (d_canon.to(device)[valid] / d_model[valid])
    s = ratio.median().item()
    print(f"scale s (canonical/model) = {s:.4f} "
          f"(mean {ratio.mean().item():.4f}, n={valid.sum().item()})")

    # --- similarity: map COLMAP c2w into the model frame -------------------
    # model->colmap: X_c = s * R_a @ X_m + t_a, with R_a/t_a from the train pose pair
    c2w_train = frames[id_map[train_id]]["c2w"]
    R_a = c2w_train[:3, :3] @ c2w_pred[:3, :3].T
    t_a = c2w_train[:3, 3] - s * R_a @ c2w_pred[:3, 3]

    def colmap_to_model(c2w):
        out = np.eye(4)
        out[:3, :3] = R_a.T @ c2w[:3, :3]
        out[:3, 3] = (1.0 / s) * R_a.T @ (c2w[:3, 3] - t_a)
        return out

    # --- output dirs -------------------------------------------------------
    out_scene = Path(args.output_dir) / args.scene
    for sub in ("renders", "gt", "mask"):
        (out_scene / sub).mkdir(parents=True, exist_ok=True)
    dbg = out_scene / "debug"
    if args.save_debug:
        dbg.mkdir(exist_ok=True)

    (out_scene / "alignment.json").write_text(json.dumps(dict(
        scale=s, R_a=R_a.tolist(), t_a=t_a.tolist(),
        c2w_pred_train=c2w_pred.tolist(), c2w_colmap_train=c2w_train.tolist(),
        n_gaussians=int(gaussians.means.shape[1]),
    ), indent=2))

    K_norm = torch.as_tensor(K_norm_np, dtype=torch.float32)
    K_px = K_norm_np.copy()
    K_px[0] *= hw[1]
    K_px[1] *= hw[0]

    def load_frame_img(fid, size):
        p = scene_dir / "images" / frames[id_map[fid]]["name"]
        im = Image.open(p).convert("RGB")
        if args.shape == "square":
            sq = min(im.size)
            l, t = (im.size[0] - sq) // 2, (im.size[1] - sq) // 2
            im = im.crop((l, t, l + sq, t + sq))
        if im.size != (size[1], size[0]):
            im = im.resize((size[1], size[0]), Image.LANCZOS)
        return torch.from_numpy(np.asarray(im)).float().permute(2, 0, 1) / 255.0

    def load_mask(fid, size):
        # masks are keyed by the frame's stem number, not the split id
        p = scene_dir / "masks" / f"{id_map[fid]:06d}_mask.png"
        if not p.exists():
            return torch.ones(size)
        m = Image.open(p).convert("L")
        if m.size != (size[1], size[0]):
            if args.shape == "square":
                sq = min(m.size)
                l, t = (m.size[0] - sq) // 2, (m.size[1] - sq) // 2
                m = m.crop((l, t, l + sq, t + sq))
            m = m.resize((size[1], size[0]), Image.NEAREST)
        return (torch.from_numpy(np.asarray(m)).float() / 255.0 >= 0.5).float()

    use_mask = args.mask == "masked"
    use_pnp = args.pose == "pnp_tto"
    use_tto = args.pose in ("tto", "pnp_tto")
    matcher = Matcher(device) if use_pnp else None

    # aligned reference pool for PnP: (frame_id, c2w_model, image at native res)
    train_img_full = load_frame_img(train_id, hw)
    aligned = [dict(fid=train_id, c2w=colmap_to_model(c2w_train), img=train_img_full)]

    stats = []
    for vidx, tid in enumerate(test_ids):
        gt = load_frame_img(tid, hw)
        mask = load_mask(tid, hw) if use_mask else torch.ones(hw)
        c2w_init = colmap_to_model(frames[id_map[tid]]["c2w"])

        if args.save_debug:
            imgs, _, _ = render_views(model, gaussians,
                                      torch.as_tensor(c2w_init, dtype=torch.float32)[None],
                                      K_norm[None], hw)
            save_img(imgs[0], dbg / f"init_{vidx:04d}.png")

        c2w_cur, pnp_ok, n_inl = c2w_init, False, 0
        if use_pnp:
            # reference = closest aligned camera by centre distance (depthsplat pnp_ref_mode="closest")
            cands = [(np.linalg.norm(a["c2w"][:3, 3] - c2w_init[:3, 3]), a) for a in aligned]
            ref = min(cands, key=lambda x: x[0])[1]
            k_ref, k_tgt = matcher.match(ref["img"], gt)
            if k_ref is not None:
                _, d_ref, a_ref = render_views(
                    model, gaussians,
                    torch.as_tensor(ref["c2w"], dtype=torch.float32)[None], K_norm[None], hw)
                pos_map = backproject_depth(d_ref[0], K_px, ref["c2w"])
                ui = np.clip(k_ref[:, 0].round().astype(int), 0, hw[1] - 1)
                vi = np.clip(k_ref[:, 1].round().astype(int), 0, hw[0] - 1)
                keep = a_ref[0].detach().cpu().numpy()[vi, ui] > 0.5
                if use_mask:
                    mnp = mask.numpy()
                    tu = np.clip(k_tgt[:, 0].round().astype(int), 0, hw[1] - 1)
                    tv = np.clip(k_tgt[:, 1].round().astype(int), 0, hw[0] - 1)
                    keep &= mnp[tv, tu] >= 0.5
                pts3d = pos_map[vi[keep], ui[keep]]
                pts2d = k_tgt[keep]
                c2w_cur, pnp_ok, n_inl = solve_pnp(pts3d, pts2d, K_px, c2w_init)
            if args.save_debug:
                imgs, _, _ = render_views(model, gaussians,
                                          torch.as_tensor(c2w_cur, dtype=torch.float32)[None],
                                          K_norm[None], hw)
                save_img(imgs[0], dbg / f"pnp_{vidx:04d}.png")

        tto_loss = None
        if use_tto:
            # skip mask if covisible ratio too small (depthsplat min_covisible_ratio=0.05)
            tto_mask = mask if (mask.mean() >= 0.05) else torch.ones(hw)
            c2w_cur, tto_loss = run_tto_single_view(
                model, gaussians, c2w_cur, K_norm, gt, tto_mask, hw)
            if tto_loss is None:
                print(f"  view {vidx:02d}: TTO skipped — no pose gradient "
                      f"(nothing renders into this view)")

        imgs, _, _ = render_views(model, gaussians,
                                  torch.as_tensor(c2w_cur, dtype=torch.float32)[None],
                                  K_norm[None], hw)
        save_img(imgs[0], out_scene / "renders" / f"{vidx:04d}.png")
        save_img(gt, out_scene / "gt" / f"{vidx:04d}.png")
        mask_out = load_mask(tid, hw)
        Image.fromarray((mask_out.numpy() * 255).astype(np.uint8)).save(
            out_scene / "mask" / f"{vidx:04d}.png")
        if args.save_debug:
            save_img(imgs[0], dbg / f"tto_{vidx:04d}.png")

        aligned.append(dict(fid=tid, c2w=c2w_cur, img=gt))
        stats.append(dict(vidx=vidx, test_id=tid, pnp_ok=bool(pnp_ok),
                          pnp_inliers=int(n_inl), tto_loss=tto_loss))
        print(f"view {vidx:02d} (frame {tid}): pnp_ok={pnp_ok} inliers={n_inl} "
              f"tto_loss={tto_loss}")

    (out_scene / "run_stats.json").write_text(json.dumps(dict(
        views=stats, wall_time_s=time.time() - t0,
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
        pose=args.pose, mask=args.mask, shape=args.shape,
        intrinsics=args.intrinsics, bg=args.bg,
    ), indent=2))
    print(f"DONE {args.dataset}/{args.scene}: {len(test_ids)} views, "
          f"{time.time()-t0:.0f}s total, "
          f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
