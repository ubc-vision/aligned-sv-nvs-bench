import math
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import tqdm
from torch import Tensor
from lightglue import DISK, LightGlue, SuperPoint
from lightglue.utils import rbd

from src.method.utils import matrix_to_quaternion


TORCH_COMPILED = 0


def _normalized_quaternion(rotation):
    quaternion = matrix_to_quaternion(rotation)
    return quaternion / quaternion.norm()


def compute_pose_regularization_terms(
    parser, pose_adjust, cfg, device, frame_idx, cam_current
):
    zero = torch.zeros(1, device=device)
    terms = {
        "trans_velocity": zero.clone(),
        "rot_velocity": zero.clone(),
        "trans_accel": zero.clone(),
        "rot_accel": zero.clone(),
    }

    if (
        cfg.pose_smooth_trans_velocity <= 0.0
        and cfg.pose_smooth_rot_velocity <= 0.0
        and cfg.pose_smooth_trans_accel <= 0.0
        and cfg.pose_smooth_rot_accel <= 0.0
    ):
        return terms

    prev_idx = frame_idx - 1
    prev_prev_idx = frame_idx - 2

    prev_adjusted = None
    if prev_idx >= 0:
        prev_camtoworld = torch.from_numpy(parser.camtoworlds[prev_idx]).float().to(device)
        prev_image_id = torch.tensor([prev_idx], device=device)
        prev_adjusted = pose_adjust(prev_camtoworld.unsqueeze(0), prev_image_id)[0]

        if cfg.pose_smooth_trans_velocity > 0.0:
            t_current = cam_current[:3, 3]
            t_prev = prev_adjusted[:3, 3]
            t_smooth_loss = torch.norm(t_current - t_prev, p=2)
            terms["trans_velocity"] = cfg.pose_smooth_trans_velocity * t_smooth_loss

        if cfg.pose_smooth_rot_velocity > 0.0:
            q_current = _normalized_quaternion(cam_current[:3, :3])
            q_prev = _normalized_quaternion(prev_adjusted[:3, :3])
            r_smooth_loss = 1.0 - torch.abs(torch.sum(q_current * q_prev))
            terms["rot_velocity"] = cfg.pose_smooth_rot_velocity * r_smooth_loss

    if (
        prev_adjusted is not None
        and prev_prev_idx >= 0
        and (cfg.pose_smooth_trans_accel > 0.0 or cfg.pose_smooth_rot_accel > 0.0)
    ):
        prev_prev_camtoworld = torch.from_numpy(parser.camtoworlds[prev_prev_idx]).float().to(
            device
        )
        prev_prev_image_id = torch.tensor([prev_prev_idx], device=device)
        prev_prev_adjusted = pose_adjust(
            prev_prev_camtoworld.unsqueeze(0), prev_prev_image_id
        )[0]

        t_current = cam_current[:3, 3]
        t_prev = prev_adjusted[:3, 3]
        t_prev_prev = prev_prev_adjusted[:3, 3]

        if cfg.pose_smooth_trans_accel > 0.0:
            t_smooth_loss_2nd = (
                torch.norm((t_prev_prev - t_prev) - (t_prev - t_current), p=2) ** 2
            )
            terms["trans_accel"] = cfg.pose_smooth_trans_accel * t_smooth_loss_2nd

        if cfg.pose_smooth_rot_accel > 0.0:
            q_current = _normalized_quaternion(cam_current[:3, :3])
            q_prev = _normalized_quaternion(prev_adjusted[:3, :3])
            q_prev_prev = _normalized_quaternion(prev_prev_adjusted[:3, :3])

            v_prev = 1.0 - torch.abs(torch.sum(q_prev * q_prev_prev))
            v_current = 1.0 - torch.abs(torch.sum(q_current * q_prev))
            r_smooth_loss_2nd = (v_current - v_prev) ** 2
            terms["rot_accel"] = cfg.pose_smooth_rot_accel * r_smooth_loss_2nd

    return terms


def compute_pose_regularization_loss(
    parser, pose_adjust, cfg, device, frame_idx, cam_current
):
    loss = torch.zeros(1, device=device)
    terms = compute_pose_regularization_terms(
        parser=parser,
        pose_adjust=pose_adjust,
        cfg=cfg,
        device=device,
        frame_idx=frame_idx,
        cam_current=cam_current,
    )
    for term in terms.values():
        loss = loss + term
    return loss


@torch.no_grad()
def find_2d_2d_correspondences(
    cfg,
    rendered_image,
    gt_image,
    matcher="lightglue",
    gt_mask: Optional[torch.Tensor] = None,
):
    """Find 2D-2D correspondences between rendered image and ground truth."""
    global TORCH_COMPILED

    if matcher == "lightglue":
        extractor_dict = {
            "disk": DISK,
            "superpoint": SuperPoint,
        }
        feature = cfg.lightglue_feature.lower()
        extractor = extractor_dict[feature](
            max_num_keypoints=cfg.lightglue_max_keypoints
        ).eval().to(rendered_image.device)
        matcher = LightGlue(features=feature).eval().to(rendered_image.device)
        if not TORCH_COMPILED:
            matcher.compile(mode="reduce-overhead")
            TORCH_COMPILED = 1

        with torch.no_grad():
            feats0 = extractor.extract(rendered_image)
            feats1 = extractor.extract(gt_image)

            if feats0 is None or feats0["keypoints"].numel() == 0:
                return None, None
            if feats1 is None or feats1["keypoints"].numel() == 0:
                return None, None

            matches01 = matcher({"image0": feats0, "image1": feats1})
            feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]

        matches = matches01["matches"]
        if "scores" in matches01:
            scores = matches01["scores"]
            good = scores > 0
            matches = matches[good]

        if len(matches) < cfg.pnp_min_inliers:
            return None, None
        rendered_pts = feats0["keypoints"][matches[:, 0]].cpu().numpy()
        gt_pts = feats1["keypoints"][matches[:, 1]].cpu().numpy()

        if gt_mask is not None:
            if gt_mask.ndim == 3:
                gt_mask = gt_mask[0]
            if gt_mask.ndim != 2:
                raise ValueError(f"Unsupported gt_mask shape: {gt_mask.shape}")

            gt_mask_np = gt_mask.detach().cpu().numpy() > 0
            mask_h, mask_w = gt_mask_np.shape
            gt_xy = np.rint(gt_pts).astype(np.int32)
            in_bounds = (
                (gt_xy[:, 0] >= 0)
                & (gt_xy[:, 0] < mask_w)
                & (gt_xy[:, 1] >= 0)
                & (gt_xy[:, 1] < mask_h)
            )
            keep_indices = np.where(in_bounds)[0]
            if keep_indices.size > 0:
                inside_mask = gt_mask_np[
                    gt_xy[keep_indices, 1], gt_xy[keep_indices, 0]
                ]
                keep_indices = keep_indices[inside_mask]
            if keep_indices.size < cfg.pnp_min_inliers:
                print(
                    f"Mask filtered correspondences below minimum ({keep_indices.size}), skipping PnP"
                )
                return None, None
            rendered_pts = rendered_pts[keep_indices]
            gt_pts = gt_pts[keep_indices]
    else:
        raise ValueError(f"Unknown matcher: {matcher}")

    return rendered_pts, gt_pts


@torch.no_grad()
def solve_pnp_for_camera_pose(
    cfg,
    rendered_pts,
    gt_pts,
    position_map,
    K_np,
    img_size: Tuple[int, int],
):
    """Solve PnP to get camera pose from 3D-2D correspondences."""
    height, width = img_size

    points_3d = []
    points_2d = []
    valid_indices = []

    for i, ((x_rend, y_rend), (x_gt, y_gt)) in enumerate(zip(rendered_pts, gt_pts)):
        x_int, y_int = int(round(x_rend)), int(round(y_rend))

        if 0 <= x_int < width and 0 <= y_int < height:
            pos = position_map[0, :, y_int, x_int]

            if not np.all(pos == 0):
                points_3d.append(pos)
                points_2d.append([x_gt, y_gt])
                valid_indices.append(i)

    if len(points_3d) < 6:
        print(f"Not enough 3D-2D correspondences ({len(points_3d)}), skipping PnP")
        return None, None

    points_3d = np.array(points_3d, dtype=np.float32)
    points_2d = np.array(points_2d, dtype=np.float32)

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        points_3d,
        points_2d,
        K_np,
        None,
        confidence=cfg.pnp_ransac_confidence,
        reprojectionError=cfg.pnp_ransac_threshold,
        iterationsCount=cfg.pnp_ransac_iterations,
    )

    if not success or inliers is None or len(inliers) < 6:
        print(
            f"PnP failed or too few inliers ({0 if inliers is None else len(inliers)})"
        )
        return None, None

    print(f"PnP successful with {len(inliers)} inliers out of {len(points_3d)} points")

    inlier_original_indices = [valid_indices[idx[0]] for idx in inliers]

    R, _ = cv2.Rodrigues(rvec)
    t = -R.T @ tvec
    R = R.T

    camtoworld = np.eye(4)
    camtoworld[:3, :3] = R
    camtoworld[:3, 3] = t.reshape(3)

    return torch.from_numpy(camtoworld).float(), inlier_original_indices
