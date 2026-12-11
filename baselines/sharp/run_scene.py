"""SHARP (apple/ml-sharp) single-view NVS wrapper for one canonical scene.

Flow: single real train frame (assets/splits/<dataset>/<scene>.json) -> SHARP
inference (3D Gaussians in the train-camera frame — upstream unprojects with
identity extrinsics, src/sharp/cli/predict.py:202-204 — at monocular-metric
scale) -> one affine correction for the model's single-focal/centred-pp
unprojection vs our COLMAP PINHOLE camera -> scale from canonical dust3r depth
vs rendered model depth -> render at COLMAP target poses mapped into the
train-camera frame (pose=init) -> optional PnP + TTO pose refinement mirroring
DepthSplat's src/model/model_wrapper.py -> canonical
<scene>/{gt, renders, mask}/ output. No metrics are computed here (scored
post-hoc with `python -m src.eval.metrics_unifi`).

Single-view conditioning convention: SHARP is natively monocular — the one real
train frame is exactly its input. We bypass upstream's EXIF focal heuristic
(src/sharp/utils/io.py:57-61) and feed the COLMAP fx directly.

Run from inside baselines/sharp/.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

UPSTREAM = Path(__file__).resolve().parent / "upstream" / "ml-sharp" / "src"
sys.path.insert(0, str(UPSTREAM))

from sharp.models import PredictorParams, create_predictor  # noqa: E402
from sharp.utils.gaussians import apply_transform, unproject_gaussians  # noqa: E402
from sharp.utils.gsplat import GSplatRenderer  # noqa: E402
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


def square_crop_K_px(cam, size):
    """Pixel intrinsics for a centre-square crop of the native image, resized to size."""
    s = min(cam["w"], cam["h"])
    left = (cam["w"] - s) / 2.0
    top = (cam["h"] - s) / 2.0
    r = size / s
    return np.array([
        [cam["fx"] * r, 0.0, (cam["cx"] - left) * r],
        [0.0, cam["fy"] * r, (cam["cy"] - top) * r],
        [0.0, 0.0, 1.0],
    ])


def native_K_px(cam):
    return np.array([
        [cam["fx"], 0.0, cam["cx"]],
        [0.0, cam["fy"], cam["cy"]],
        [0.0, 0.0, 1.0],
    ])


# ---------------------------------------------------------------------------
# SHARP inference — mirrors upstream predict_image (src/sharp/cli/predict.py:158)
# but takes our COLMAP focal instead of the EXIF heuristic
# ---------------------------------------------------------------------------

@torch.no_grad()
def sharp_predict(predictor, image_np, f_px, device):
    """image_np: (H,W,3) uint8. Returns Gaussians3D in the camera frame."""
    internal_shape = (1536, 1536)
    image_pt = torch.from_numpy(image_np.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width]).float().to(device)

    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)

    intrinsics = torch.tensor(
        [
            [f_px, 0, width / 2, 0],
            [0, f_px, height / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    ).float().to(device)
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height

    return unproject_gaussians(
        gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, internal_shape
    )


# ---------------------------------------------------------------------------
# Scale estimation — canonical dust3r depth vs rendered model depth
# ---------------------------------------------------------------------------

def estimate_scale(d_canon, d_model, a_model, mode):
    """Return (s, info_str). d_canon, d_model, a_model: (H,W) torch on device.

    'train-view' (default): single median of the per-pixel ratio over
    (alpha>0.5, both depths>0). Exactly the historical behaviour.

    'consensus': same per-pixel ratio, but reject sky/far outliers by keeping
    only pixels whose canonical depth lies within the [5,95] percentile band,
    then trim the surviving ratios to their own [5,95] band and take the
    trimmed geometric mean (exp of the mean log-ratio). Deterministic, O(ms):
    no RANSAC, no extra renders. Less sensitive to the long far tail than a
    lone median because it filters on canonical depth first and averages the
    central 90% in log space rather than reading a single order statistic.
    """
    valid = (a_model > 0.5) & (d_model > 1e-6) & (d_canon > 1e-6)
    ratio = d_canon[valid] / d_model[valid]
    if mode == "train-view":
        s = ratio.median().item()
        return s, (f"scale s (canonical/model) = {s:.4f} "
                   f"(mean {ratio.mean().item():.4f}, n={valid.sum().item()})")

    # consensus
    dc = d_canon[valid]
    lo, hi = torch.quantile(dc, torch.tensor([0.05, 0.95], device=dc.device))
    band = (dc >= lo) & (dc <= hi)
    r = ratio[band]
    rlo, rhi = torch.quantile(r, torch.tensor([0.05, 0.95], device=r.device))
    trimmed = r[(r >= rlo) & (r <= rhi)]
    s = torch.exp(torch.log(trimmed).mean()).item()
    return s, (f"scale s (canonical/model, consensus) = {s:.4f} "
               f"(plain median {ratio.median().item():.4f}, "
               f"depth-band n={band.sum().item()}, trimmed n={trimmed.numel()})")


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_views(renderer, gaussians, c2w, K_px, hw, need_grad=False):
    """c2w: (V,4,4) torch, K_px: (3,3) torch. Returns (imgs (V,3,H,W), depth (V,H,W), alpha (V,H,W))."""
    device = gaussians.mean_vectors.device
    imgs, depths, alphas = [], [], []
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        for v in range(c2w.shape[0]):
            w2c = torch.linalg.inv(c2w[v].to(device=device, dtype=torch.float32))
            out = renderer(
                gaussians,
                extrinsics=w2c[None],
                intrinsics=K_px[None].to(device=device, dtype=torch.float32),
                image_width=hw[1],
                image_height=hw[0],
            )
            imgs.append(out.color[0])
            depths.append(out.depth[0, 0])
            alphas.append(out.alpha[0, 0])
    return torch.stack(imgs), torch.stack(depths), torch.stack(alphas)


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

def run_tto_single_view(renderer, gaussians, c2w_init, K_px, gt, mask, hw,
                        steps=100, lr=5e-3, weight_decay=1e-4, patience=10,
                        trans_scale=1.0):
    device = gaussians.mean_vectors.device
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
        # trans_scale reparameterizes the translation delta so the effective
        # step is relative to scene depth: the 5e-3 lr from the DepthSplat
        # recipe assumes ~unit scene scale, but this wrapper's Gaussians live
        # at canonical dust3r scale (re10k median depth ~0.3), where the same
        # absolute step is several times too aggressive.
        tau = torch.cat([rho * trans_scale, theta])
        w2c_step = se3_exp(tau) @ w2c
        c2w_step = torch.linalg.inv(w2c_step)
        imgs, _, _ = render_views(renderer, gaussians, c2w_step[None], K_px, hw,
                                  need_grad=True)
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
            w2c = se3_exp(torch.cat([rho * trans_scale, theta])) @ w2c  # merge delta, zero params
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
                    help="results/baselines/sharp/<cell>/<dataset>")
    ap.add_argument("--checkpoint", required=True,
                    help="assets/pretrained/sharp/sharp_2572gikvuh.pt")
    ap.add_argument("--shape", choices=["native", "square"], default="native")
    ap.add_argument("--square-size", type=int, default=256)
    ap.add_argument("--pose", choices=["init", "tto", "pnp_tto"], default="pnp_tto")
    ap.add_argument("--tto-trans", choices=["abs", "depthnorm"], default="depthnorm")
    ap.add_argument("--mask", choices=["unmasked", "masked"], default="masked")
    ap.add_argument("--scale-mode", choices=["train-view", "consensus"],
                    default="train-view",
                    help="scale estimator: 'train-view' single median (default) "
                         "or 'consensus' depth-band + trimmed geometric mean")
    ap.add_argument("--fpx-mode", choices=["fx", "geomean"], default="fx",
                    help="focal fed to SHARP as f_px: 'fx' = COLMAP fx (default); "
                         "'geomean' = sqrt(fx*fy), splitting anisotropy between axes. "
                         "The intrinsics-correction C generalizes to either choice.")
    ap.add_argument("--bg-color", choices=["black", "gray"], default="black",
                    help="background fill of saved renders: composed over the "
                         "render alpha (gray = 0.5); PnP/TTO stages are "
                         "unaffected (renderer keeps its black background)")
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
        K_px_np = native_K_px(cam)
    else:
        hw = (args.square_size, args.square_size)
        K_px_np = square_crop_K_px(cam, args.square_size)

    device = torch.device("cuda")
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    predictor.eval().to(device)
    for p in predictor.parameters():
        p.requires_grad = False
    # SHARP predicts colors in linearRGB (src/sharp/cli/predict.py:154 saves
    # SceneMetaData color_space="linearRGB"); the renderer converts to sRGB.
    renderer = GSplatRenderer(color_space="linearRGB")

    # --- inference from the single real train frame -----------------------
    # SHARP is natively monocular and full-frame (any aspect; internally
    # stretched to 1536x1536 and unprojected with matching stretched
    # intrinsics). We pass the COLMAP fx as f_px instead of the EXIF heuristic.
    train_img_path = scene_dir / "images" / frames[id_map[train_id]]["name"]
    image_np = np.asarray(Image.open(train_img_path).convert("RGB"))
    assert image_np.shape[:2] == (cam["h"], cam["w"]), (
        f"image {image_np.shape[:2]} vs COLMAP cam {(cam['h'], cam['w'])}")
    if args.fpx_mode == "geomean":
        f_px = float(np.sqrt(cam["fx"] * cam["fy"]))
    else:
        f_px = cam["fx"]
    t_inf = time.time()
    gaussians = sharp_predict(predictor, image_np, f_px, device)
    torch.cuda.synchronize()
    print(f"inference: {time.time()-t_inf:.1f}s, "
          f"{gaussians.mean_vectors.shape[1]} gaussians, "
          f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")

    # --- scale: canonical dust3r depth vs rendered model depth ------------
    # Model frame = train-camera frame (upstream unprojects with identity
    # extrinsics, predict.py:202-204) at SHARP's monocular-metric scale. The
    # depth (z) is unaffected by the intrinsics correction below, so s can be
    # computed first, at the model's own single-focal camera.
    K_model = torch.tensor([
        [f_px, 0.0, cam["w"] / 2.0],
        [0.0, f_px, cam["h"] / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=torch.float32)
    eye = torch.eye(4, dtype=torch.float32)[None]
    _, d_model, a_model = render_views(renderer, gaussians, eye, K_model,
                                       (cam["h"], cam["w"]))
    d_model, a_model = d_model[0], a_model[0]

    depth_path = scene_dir / "dust3r_depths" / "images" / (
        Path(frames[id_map[train_id]]["name"]).stem + ".npy")
    d_canon = torch.from_numpy(np.load(depth_path)).float()[None, None]
    d_canon = F.interpolate(d_canon, size=(cam["h"], cam["w"]), mode="nearest")[0, 0]
    s, scale_info = estimate_scale(d_canon.to(device), d_model, a_model,
                                   args.scale_mode)
    print(scale_info)
    tto_trans_scale = 1.0
    if args.tto_trans == "depthnorm":
        valid = (a_model > 0.5) & (d_model > 1e-6) & (d_canon.to(device) > 1e-6)
        tto_trans_scale = d_canon.to(device)[valid].median().item()
        print(f"tto trans scale (median canonical depth) = {tto_trans_scale:.4f}")

    # --- intrinsics correction + rescale to canonical world scale ----------
    # SHARP unprojects with a single focal f_px and a centred principal point
    # (predict.py:185-196); our COLMAP PINHOLE camera has (fx, fy, cx, cy). A
    # point unprojected as x = z*(u - W/2)/f_px should be x = z*(u - cx)/fx:
    # x_true = (f_px/fx) x + ((W/2 - cx)/fx) z, and likewise for y — a global
    # linear map C on camera-frame coords. Fold the canonical scale s in and
    # apply once: means/covariances <- (s*C) applied via upstream
    # apply_transform (exact for covariances too).
    C = np.array([
        [f_px / cam["fx"], 0.0, (cam["w"] / 2.0 - cam["cx"]) / cam["fx"]],
        [0.0, f_px / cam["fy"], (cam["h"] / 2.0 - cam["cy"]) / cam["fy"]],
        [0.0, 0.0, 1.0],
    ])
    T = np.zeros((3, 4))
    T[:3, :3] = s * C
    gaussians = apply_transform(
        gaussians, torch.as_tensor(T, dtype=torch.float32, device=device))
    print(f"intrinsics correction C diag = ({C[0,0]:.4f}, {C[1,1]:.4f}), "
          f"pp shift = ({C[0,2]:.5f}, {C[1,2]:.5f})")

    # --- map COLMAP c2w into the model (train-camera) frame, canonical scale
    c2w_train = frames[id_map[train_id]]["c2w"]
    w2c_train = np.linalg.inv(c2w_train)

    def colmap_to_model(c2w):
        return w2c_train @ c2w

    # --- output dirs -------------------------------------------------------
    out_scene = Path(args.output_dir) / args.scene
    for sub in ("renders", "gt", "mask"):
        (out_scene / sub).mkdir(parents=True, exist_ok=True)
    dbg = out_scene / "debug"
    if args.save_debug:
        dbg.mkdir(exist_ok=True)

    (out_scene / "alignment.json").write_text(json.dumps(dict(
        scale=s, scale_mode=args.scale_mode, C=C.tolist(), f_px=f_px,
        c2w_colmap_train=c2w_train.tolist(),
        n_gaussians=int(gaussians.mean_vectors.shape[1]),
    ), indent=2))

    K_px = torch.as_tensor(K_px_np, dtype=torch.float32)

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

    # aligned reference pool for PnP: (frame_id, c2w_model, image at output res)
    train_img_full = load_frame_img(train_id, hw)
    aligned = [dict(fid=train_id, c2w=colmap_to_model(c2w_train), img=train_img_full)]

    stats = []
    for vidx, tid in enumerate(test_ids):
        gt = load_frame_img(tid, hw)
        mask = load_mask(tid, hw) if use_mask else torch.ones(hw)
        c2w_init = colmap_to_model(frames[id_map[tid]]["c2w"])

        if args.save_debug:
            imgs, _, _ = render_views(renderer, gaussians,
                                      torch.as_tensor(c2w_init, dtype=torch.float32)[None],
                                      K_px, hw)
            save_img(imgs[0], dbg / f"init_{vidx:04d}.png")

        c2w_cur, pnp_ok, n_inl = c2w_init, False, 0
        if use_pnp:
            # reference = closest aligned camera by centre distance (depthsplat pnp_ref_mode="closest")
            cands = [(np.linalg.norm(a["c2w"][:3, 3] - c2w_init[:3, 3]), a) for a in aligned]
            ref = min(cands, key=lambda x: x[0])[1]
            k_ref, k_tgt = matcher.match(ref["img"], gt)
            if k_ref is not None:
                _, d_ref, a_ref = render_views(
                    renderer, gaussians,
                    torch.as_tensor(ref["c2w"], dtype=torch.float32)[None], K_px, hw)
                pos_map = backproject_depth(d_ref[0], K_px_np, ref["c2w"])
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
                c2w_cur, pnp_ok, n_inl = solve_pnp(pts3d, pts2d, K_px_np, c2w_init)
            if args.save_debug:
                imgs, _, _ = render_views(renderer, gaussians,
                                          torch.as_tensor(c2w_cur, dtype=torch.float32)[None],
                                          K_px, hw)
                save_img(imgs[0], dbg / f"pnp_{vidx:04d}.png")

        tto_loss = None
        if use_tto:
            # skip mask if covisible ratio too small (depthsplat min_covisible_ratio=0.05)
            tto_mask = mask if (mask.mean() >= 0.05) else torch.ones(hw)
            c2w_cur, tto_loss = run_tto_single_view(
                renderer, gaussians, c2w_cur, K_px, gt, tto_mask, hw,
                trans_scale=tto_trans_scale)
            if tto_loss is None:
                print(f"  view {vidx:02d}: TTO skipped — no pose gradient "
                      f"(nothing renders into this view)")

        imgs, _, alphas = render_views(renderer, gaussians,
                                       torch.as_tensor(c2w_cur, dtype=torch.float32)[None],
                                       K_px, hw)
        img_out = imgs[0]
        if args.bg_color == "gray":
            # renderer composes over black: color + (1-alpha)*bg with bg=0
            img_out = img_out + (1.0 - alphas[0])[None] * 0.5
        save_img(img_out, out_scene / "renders" / f"{vidx:04d}.png")
        save_img(gt, out_scene / "gt" / f"{vidx:04d}.png")
        mask_out = load_mask(tid, hw)
        Image.fromarray((mask_out.numpy() * 255).astype(np.uint8)).save(
            out_scene / "mask" / f"{vidx:04d}.png")
        if args.save_debug:
            save_img(img_out, dbg / f"tto_{vidx:04d}.png")

        aligned.append(dict(fid=tid, c2w=c2w_cur, img=gt))
        stats.append(dict(vidx=vidx, test_id=tid, pnp_ok=bool(pnp_ok),
                          pnp_inliers=int(n_inl), tto_loss=tto_loss))
        print(f"view {vidx:02d} (frame {tid}): pnp_ok={pnp_ok} inliers={n_inl} "
              f"tto_loss={tto_loss}")

    (out_scene / "run_stats.json").write_text(json.dumps(dict(
        views=stats, wall_time_s=time.time() - t0,
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
        pose=args.pose, mask=args.mask, shape=args.shape,
    ), indent=2))
    print(f"DONE {args.dataset}/{args.scene}: {len(test_ids)} views, "
          f"{time.time()-t0:.0f}s total, "
          f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
