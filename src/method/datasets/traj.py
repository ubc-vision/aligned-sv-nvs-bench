# Adapted from gsplat (https://github.com/nerfstudio-project/gsplat), examples/datasets/traj.py.
# Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors.
# Licensed under the Apache License, Version 2.0. Modified by the aligned-sv-nvs-bench authors.
"""
Code borrowed from

https://github.com/google-research/multinerf/blob/5b4d4f64608ec8077222c52fdf814d40acc10bc1/internal/camera_utils.py
"""

from typing import List, Optional, Tuple

import numpy as np
import scipy


def normalize(x: np.ndarray) -> np.ndarray:
    """Normalization helper function."""
    return x / np.linalg.norm(x)


def viewmatrix(lookdir: np.ndarray, up: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Construct lookat view matrix."""
    vec2 = normalize(lookdir)
    vec0 = normalize(np.cross(up, vec2))
    vec1 = normalize(np.cross(vec2, vec0))
    m = np.stack([vec0, vec1, vec2, position], axis=1)
    return m


def focus_point_fn(poses: np.ndarray) -> np.ndarray:
    """Calculate nearest point to all focal axes in poses."""
    directions, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
    m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
    mt_m = np.transpose(m, [0, 2, 1]) @ m
    focus_pt = np.linalg.inv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]
    return focus_pt


def average_pose(poses: np.ndarray) -> np.ndarray:
    """New pose using average position, z-axis, and up vector of input poses."""
    position = poses[:, :3, 3].mean(0)
    z_axis = poses[:, :3, 2].mean(0)
    up = poses[:, :3, 1].mean(0)
    cam2world = viewmatrix(z_axis, up, position)
    return cam2world


def _safe_normalize(x: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Normalize with a fallback for degenerate vectors."""
    norm = np.linalg.norm(x)
    if norm < 1e-6:
        return fallback.astype(np.float64)
    return x / norm


def _pose_statistics(poses: np.ndarray) -> dict:
    """Compute a stable camera frame from a set of poses."""
    avg_pos = poses[:, :3, 3].mean(0).astype(np.float64)
    avg_forward = _safe_normalize(
        poses[:, :3, 2].mean(0).astype(np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )

    avg_up = poses[:, :3, 1].mean(0).astype(np.float64)
    avg_up = avg_up - np.dot(avg_up, avg_forward) * avg_forward
    if np.linalg.norm(avg_up) < 1e-6:
        avg_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(np.dot(avg_up, avg_forward)) > 0.95:
            avg_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        avg_up = avg_up - np.dot(avg_up, avg_forward) * avg_forward
    avg_up = avg_up / np.linalg.norm(avg_up)

    avg_right = np.cross(avg_up, avg_forward)
    if np.linalg.norm(avg_right) < 1e-6:
        avg_right = poses[:, :3, 0].mean(0).astype(np.float64)
    avg_right = _safe_normalize(
        avg_right,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )

    directions = poses[:, :3, 2:3].astype(np.float64)
    origins = poses[:, :3, 3:4].astype(np.float64)
    m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
    mt_m = np.transpose(m, [0, 2, 1]) @ m
    center = np.linalg.pinv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]

    rel = avg_pos - center
    orbit_height = float(np.dot(rel, avg_up))
    orbit_vec = rel - orbit_height * avg_up
    orbit_radius = float(np.linalg.norm(orbit_vec))
    if orbit_radius < 1e-6:
        orbit_vec = avg_right
        orbit_radius = 1.0
    orbit_x = orbit_vec / orbit_radius
    orbit_y = _safe_normalize(
        np.cross(avg_up, orbit_x),
        avg_forward,
    )

    scene_radius = float(
        np.percentile(np.linalg.norm(poses[:, :3, 3] - center, axis=1), 90)
    )
    if scene_radius < 1e-6:
        scene_radius = orbit_radius
    if scene_radius < 1e-6:
        scene_radius = 1.0

    return {
        "center": center,
        "avg_pos": avg_pos,
        "avg_up": avg_up,
        "avg_right": avg_right,
        "avg_forward": avg_forward,
        "rel": rel,
        "orbit_height": orbit_height,
        "orbit_radius": orbit_radius,
        "orbit_x": orbit_x,
        "orbit_y": orbit_y,
        "scene_radius": scene_radius,
    }


def _pose_from_position(
    position: np.ndarray,
    lookat: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
    """Build a camera pose from position, lookat target, and up vector."""
    return viewmatrix(lookat - position, up, position)


def compute_fixed_orientation(
    poses: np.ndarray,
    gaussian_xyz: np.ndarray,
    gaussian_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build one shared camera basis from scene geometry and the first pose."""
    xyz = np.asarray(gaussian_xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("gaussian_xyz must have shape [N, 3]")

    if gaussian_weights is None:
        scene_center = xyz.mean(axis=0)
    else:
        weights = np.asarray(gaussian_weights, dtype=np.float64).reshape(-1)
        weight_sum = float(weights.sum())
        if weights.shape[0] != xyz.shape[0]:
            raise ValueError("gaussian_weights must match gaussian_xyz length")
        if weight_sum < 1e-6:
            scene_center = xyz.mean(axis=0)
        else:
            scene_center = np.sum(xyz * weights[:, None], axis=0) / weight_sum

    cam_pos = poses[0, :3, 3].astype(np.float64)
    forward_fallback = poses[0, :3, 2].astype(np.float64)
    forward = _safe_normalize(scene_center - cam_pos, forward_fallback)

    up = poses[0, :3, 1].astype(np.float64)
    up = up - np.dot(up, forward) * forward
    if np.linalg.norm(up) < 1e-6:
        fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(np.dot(fallback_up, forward)) > 0.95:
            fallback_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = fallback_up - np.dot(fallback_up, forward) * forward
    up = up / np.linalg.norm(up)

    right = _safe_normalize(np.cross(up, forward), poses[0, :3, 0].astype(np.float64))
    up = _safe_normalize(np.cross(forward, right), up)
    return right.astype(np.float32), up.astype(np.float32), forward.astype(np.float32)


def pose_from_position(
    position: np.ndarray,
    orientation: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Build a camera pose from position and a fixed orientation basis."""
    right, up, forward = orientation
    return np.stack([right, up, forward, position], axis=1)


def _align_positions_to_start(
    positions: np.ndarray,
    start_position: np.ndarray,
) -> np.ndarray:
    """Translate a path so frame 0 matches the requested start position."""
    positions = np.asarray(positions, dtype=np.float64)
    if len(positions) == 0:
        return positions
    return positions + (
        np.asarray(start_position, dtype=np.float64) - positions[0]
    )


def generate_orbit_360_path(
    poses: np.ndarray,
    n_frames: int = 120,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a full 360-degree orbit around the scene center."""
    stats = _pose_statistics(poses)
    center = stats["center"]
    avg_up = stats["avg_up"]
    orbit_radius = stats["orbit_radius"]
    orbit_height = stats["orbit_height"]
    orbit_x = stats["orbit_x"]
    orbit_y = stats["orbit_y"]

    positions = []
    for theta in np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False):
        position = (
            center
            + orbit_x * orbit_radius * np.cos(theta)
            + orbit_y * orbit_radius * np.sin(theta)
            + avg_up * orbit_height
        )
        positions.append(position)

    positions = np.stack(positions, axis=0)
    if orientation is None:
        return np.stack(
            [_pose_from_position(position, center, avg_up) for position in positions],
            axis=0,
        )

    if start_position is None:
        start_position = poses[0, :3, 3]
    positions = _align_positions_to_start(positions, start_position)
    return np.stack([pose_from_position(position, orientation) for position in positions], axis=0)


def generate_dolly_in_path(
    poses: np.ndarray,
    n_frames: int = 120,
    start_scale: float = 1.15,
    end_scale: float = 0.65,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a camera push-in toward the scene center."""
    stats = _pose_statistics(poses)
    center = stats["center"]
    avg_up = stats["avg_up"]
    rel = stats["rel"]
    if np.linalg.norm(rel) < 1e-6:
        rel = stats["orbit_x"] * stats["scene_radius"]

    positions = []
    for scale in np.linspace(start_scale, end_scale, n_frames):
        position = center + rel * scale
        positions.append(position)

    positions = np.stack(positions, axis=0)
    if orientation is None:
        return np.stack(
            [_pose_from_position(position, center, avg_up) for position in positions],
            axis=0,
        )

    if start_position is None:
        start_position = poses[0, :3, 3]
    positions = _align_positions_to_start(positions, start_position)
    return np.stack([pose_from_position(position, orientation) for position in positions], axis=0)


def generate_dolly_out_path(
    poses: np.ndarray,
    n_frames: int = 120,
    start_scale: float = 0.65,
    end_scale: float = 1.15,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a camera pull-back away from the scene center."""
    return generate_dolly_in_path(
        poses,
        n_frames=n_frames,
        start_scale=start_scale,
        end_scale=end_scale,
        orientation=orientation,
        start_position=start_position,
    )


def generate_side_view_pose(poses: np.ndarray, azimuth_deg: float) -> np.ndarray:
    """Generate a single side view at the requested azimuth."""
    stats = _pose_statistics(poses)
    theta = np.radians(azimuth_deg)
    position = (
        stats["center"]
        + stats["orbit_x"] * stats["orbit_radius"] * np.cos(theta)
        + stats["orbit_y"] * stats["orbit_radius"] * np.sin(theta)
        + stats["avg_up"] * stats["orbit_height"]
    )
    return _pose_from_position(position, stats["center"], stats["avg_up"])


def generate_tilt_up_pose(poses: np.ndarray, height_scale: float = 0.35) -> np.ndarray:
    """Generate a pose that looks slightly above the scene center."""
    stats = _pose_statistics(poses)
    lookat = stats["center"] + stats["avg_up"] * stats["scene_radius"] * height_scale
    return _pose_from_position(stats["avg_pos"], lookat, stats["avg_up"])


def generate_near_train_left_pose(
    poses: np.ndarray,
    offset_scale: float = 0.1,
) -> np.ndarray:
    """Generate a view near the left-most training camera."""
    stats = _pose_statistics(poses)
    positions = poses[:, :3, 3]
    left_scores = (positions - stats["center"]) @ stats["avg_right"]
    left_idx = int(np.argmin(left_scores))
    position = positions[left_idx] - stats["avg_right"] * stats["scene_radius"] * offset_scale
    return _pose_from_position(position, stats["center"], stats["avg_up"])


def generate_named_view_pose(poses: np.ndarray, name: str) -> np.ndarray:
    """Generate a named single-pose view preset."""
    if name == "side_left_45":
        return generate_side_view_pose(poses, azimuth_deg=-45.0)
    if name == "side_right_45":
        return generate_side_view_pose(poses, azimuth_deg=45.0)
    if name == "tilt_up":
        return generate_tilt_up_pose(poses)
    if name == "near_train_left":
        return generate_near_train_left_pose(poses)
    raise ValueError(f"Single view preset not supported: {name}")


def generate_spiral_path(
    poses,
    bounds,
    n_frames=120,
    n_rots=2,
    zrate=0.5,
    spiral_scale_f=1.0,
    spiral_scale_r=1.0,
    focus_distance=0.75,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
):
    """Calculates a forward facing spiral path for rendering."""
    # Find a reasonable 'focus depth' for this dataset as a weighted average
    # of conservative near and far bounds in disparity space.
    near_bound = bounds.min()
    far_bound = bounds.max()
    # All cameras will point towards the world space point (0, 0, -focal).
    focal = 1 / (((1 - focus_distance) / near_bound + focus_distance / far_bound))
    focal = focal * spiral_scale_f

    # Get radii for spiral path using 90th percentile of camera positions.
    positions = poses[:, :3, 3]
    radii = np.percentile(np.abs(positions), 90, 0)
    radii = radii * spiral_scale_r
    radii = np.concatenate([radii, [1.0]])

    # Generate poses for spiral path.
    positions = []
    cam2world = average_pose(poses)
    up = poses[:, :3, 1].mean(0)
    for theta in np.linspace(0.0, 2.0 * np.pi * n_rots, n_frames, endpoint=False):
        t = radii * [np.cos(theta), -np.sin(theta), -np.sin(theta * zrate), 1.0]
        position = cam2world @ t
        positions.append(position[:3])

    positions = np.stack(positions, axis=0)
    if orientation is None:
        render_poses = []
        lookat = cam2world @ [0, 0, -focal, 1.0]
        for position in positions:
            z_axis = position - lookat[:3]
            render_poses.append(viewmatrix(z_axis, up, position))
        return np.stack(render_poses, axis=0)

    if start_position is None:
        start_position = poses[0, :3, 3]
    positions = _align_positions_to_start(positions, start_position)
    return np.stack([pose_from_position(position, orientation) for position in positions], axis=0)


def generate_ellipse_path_z(
    poses: np.ndarray,
    n_frames: int = 120,
    # const_speed: bool = True,
    variation: float = 0.0,
    phase: float = 0.0,
    height: float = 0.0,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate an elliptical render path based on the given poses."""
    # Calculate the focal point for the path (cameras point toward this).
    center = focus_point_fn(poses)
    # Path height sits at z=height (in middle of zero-mean capture pattern).
    offset = np.array([center[0], center[1], height])

    # Calculate scaling for ellipse axes based on input camera positions.
    sc = np.percentile(np.abs(poses[:, :3, 3] - offset), 90, axis=0)
    # Use ellipse that is symmetric about the focal point in xy.
    low = -sc + offset
    high = sc + offset
    # Optional height variation need not be symmetric
    z_low = np.percentile((poses[:, :3, 3]), 10, axis=0)
    z_high = np.percentile((poses[:, :3, 3]), 90, axis=0)

    def get_positions(theta):
        # Interpolate between bounds with trig functions to get ellipse in x-y.
        # Optionally also interpolate in z to change camera height along path.
        return np.stack(
            [
                low[0] + (high - low)[0] * (np.cos(theta) * 0.5 + 0.5),
                low[1] + (high - low)[1] * (np.sin(theta) * 0.5 + 0.5),
                variation
                * (
                    z_low[2]
                    + (z_high - z_low)[2]
                    * (np.cos(theta + 2 * np.pi * phase) * 0.5 + 0.5)
                )
                + height,
            ],
            -1,
        )

    theta = np.linspace(0, 2.0 * np.pi, n_frames + 1, endpoint=True)
    positions = get_positions(theta)

    # if const_speed:
    #     # Resample theta angles so that the velocity is closer to constant.
    #     lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
    #     theta = stepfun.sample(None, theta, np.log(lengths), n_frames + 1)
    #     positions = get_positions(theta)

    # Throw away duplicated last position.
    positions = positions[:-1]

    # Set path's up vector to axis closest to average of input pose up vectors.
    avg_up = poses[:, :3, 1].mean(0)
    avg_up = avg_up / np.linalg.norm(avg_up)
    ind_up = np.argmax(np.abs(avg_up))
    up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])

    if orientation is None:
        return np.stack([viewmatrix(center - p, up, p) for p in positions])

    if start_position is None:
        start_position = poses[0, :3, 3]
    positions = _align_positions_to_start(positions, start_position)
    return np.stack([pose_from_position(position, orientation) for position in positions])


def generate_ellipse_path_y(
    poses: np.ndarray,
    n_frames: int = 120,
    # const_speed: bool = True,
    variation: float = 0.0,
    phase: float = 0.0,
    height: float = 0.0,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate an elliptical render path based on the given poses."""
    # Calculate the focal point for the path (cameras point toward this).
    center = focus_point_fn(poses)
    # Path height sits at y=height (in middle of zero-mean capture pattern).
    offset = np.array([center[0], height, center[2]])

    # Calculate scaling for ellipse axes based on input camera positions.
    sc = np.percentile(np.abs(poses[:, :3, 3] - offset), 90, axis=0)
    # Use ellipse that is symmetric about the focal point in xy.
    low = -sc + offset
    high = sc + offset
    # Optional height variation need not be symmetric
    y_low = np.percentile((poses[:, :3, 3]), 10, axis=0)
    y_high = np.percentile((poses[:, :3, 3]), 90, axis=0)

    def get_positions(theta):
        # Interpolate between bounds with trig functions to get ellipse in x-z.
        # Optionally also interpolate in y to change camera height along path.
        return np.stack(
            [
                low[0] + (high - low)[0] * (np.cos(theta) * 0.5 + 0.5),
                variation
                * (
                    y_low[1]
                    + (y_high - y_low)[1]
                    * (np.cos(theta + 2 * np.pi * phase) * 0.5 + 0.5)
                )
                + height,
                low[2] + (high - low)[2] * (np.sin(theta) * 0.5 + 0.5),
            ],
            -1,
        )

    theta = np.linspace(0, 2.0 * np.pi, n_frames + 1, endpoint=True)
    positions = get_positions(theta)

    # if const_speed:
    #     # Resample theta angles so that the velocity is closer to constant.
    #     lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
    #     theta = stepfun.sample(None, theta, np.log(lengths), n_frames + 1)
    #     positions = get_positions(theta)

    # Throw away duplicated last position.
    positions = positions[:-1]

    # Set path's up vector to axis closest to average of input pose up vectors.
    avg_up = poses[:, :3, 1].mean(0)
    avg_up = avg_up / np.linalg.norm(avg_up)
    ind_up = np.argmax(np.abs(avg_up))
    up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])

    if orientation is None:
        return np.stack([viewmatrix(p - center, up, p) for p in positions])

    if start_position is None:
        start_position = poses[0, :3, 3]
    positions = _align_positions_to_start(positions, start_position)
    return np.stack([pose_from_position(position, orientation) for position in positions])


def generate_interpolated_path(
    poses: np.ndarray,
    n_interp: int,
    spline_degree: int = 5,
    smoothness: float = 0.03,
    rot_weight: float = 0.1,
    orientation: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    start_position: Optional[np.ndarray] = None,
):
    """Creates a smooth spline path between input keyframe camera poses.

    Spline is calculated with poses in format (position, lookat-point, up-point).

    Args:
      poses: (n, 3, 4) array of input pose keyframes.
      n_interp: returned path will have n_interp * (n - 1) total poses.
      spline_degree: polynomial degree of B-spline.
      smoothness: parameter for spline smoothing, 0 forces exact interpolation.
      rot_weight: relative weighting of rotation/translation in spline solve.

    Returns:
      Array of new camera poses with shape (n_interp * (n - 1), 3, 4).
    """

    def poses_to_points(poses, dist):
        """Converts from pose matrices to (position, lookat, up) format."""
        pos = poses[:, :3, -1]
        lookat = poses[:, :3, -1] - dist * poses[:, :3, 2]
        up = poses[:, :3, -1] + dist * poses[:, :3, 1]
        return np.stack([pos, lookat, up], 1)

    def points_to_poses(points):
        """Converts from (position, lookat, up) format to pose matrices."""
        return np.array([viewmatrix(p - l, u - p, p) for p, l, u in points])

    def interp(points, n, k, s):
        """Runs multidimensional B-spline interpolation on the input points."""
        sh = points.shape
        pts = np.reshape(points, (sh[0], -1))
        k = min(k, sh[0] - 1)
        tck, _ = scipy.interpolate.splprep(pts.T, k=k, s=s)
        u = np.linspace(0, 1, n, endpoint=False)
        new_points = np.array(scipy.interpolate.splev(u, tck))
        new_points = np.reshape(new_points.T, (n, *sh[1:]))
        return new_points

    path_length = n_interp * (poses.shape[0] - 1)
    if orientation is not None:
        positions = interp(poses[:, :3, 3], path_length, k=spline_degree, s=smoothness)
        if start_position is None:
            start_position = poses[0, :3, 3]
        positions = _align_positions_to_start(positions, start_position)
        return np.stack(
            [pose_from_position(position, orientation) for position in positions],
            axis=0,
        )

    points = poses_to_points(poses, dist=rot_weight)
    new_points = interp(points, path_length, k=spline_degree, s=smoothness)
    return points_to_poses(new_points)


def generate_novel_view_poses(
    poses: np.ndarray,
    azimuth_degs: Optional[List[float]] = None,
    include_top_down: bool = True,
    top_down_height_scale: float = 2.0,
) -> List[Tuple[np.ndarray, str]]:
    """Generate novel-view camera poses not seen during training.

    Creates side views by rotating the average training camera position around
    the scene focus point at the given azimuth offsets, plus an optional
    top-down view.  Each returned pose is a (3, 4) camera-to-world matrix.

    Args:
        poses: (N, 3, 4) training camera-to-world matrices.
        azimuth_degs: Azimuth offsets in degrees.  Defaults to [15, 30, 45].
        include_top_down: Whether to append a top-down view.
        top_down_height_scale: Height of the top-down camera expressed as a
            multiple of the average camera-to-center radius.

    Returns:
        List of ``(c2w [3, 4], label)`` tuples, one per novel view.
    """
    if poses.shape[0] == 0:
        return []

    if azimuth_degs is None:
        azimuth_degs = [15, 30, 45]

    avg_pos = poses[:, :3, 3].mean(0)  # mean camera position
    avg_forward = poses[:, :3, 2].mean(0)
    if np.linalg.norm(avg_forward) < 1e-6:
        avg_forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        avg_forward = normalize(avg_forward)
    try:
        center = focus_point_fn(poses)  # [3] scene focal point
    except np.linalg.LinAlgError:
        # Degenerate setup (e.g. very few cameras); fall back to a point along
        # the average forward axis to keep novel-view rendering usable.
        center = avg_pos - avg_forward

    # Stable up vector derived from training poses.
    avg_up = poses[:, :3, 1].mean(0)
    if np.linalg.norm(avg_up) < 1e-6:
        fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(np.dot(fallback_up, avg_forward)) > 0.95:
            fallback_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        avg_up = normalize(fallback_up - np.dot(fallback_up, avg_forward) * avg_forward)
    else:
        avg_up = normalize(avg_up)

    rel = avg_pos - center  # vector from scene center to average camera
    if np.linalg.norm(rel) < 1e-6:
        rel = -avg_forward

    results: List[Tuple[np.ndarray, str]] = []

    for deg in azimuth_degs:
        theta = np.radians(deg)
        # Rodrigues' rotation formula – rotate `rel` around `avg_up` by `theta`.
        # skew is the cross-product matrix of avg_up: skew @ v == avg_up × v.
        u = avg_up
        c, s = float(np.cos(theta)), float(np.sin(theta))
        skew = np.array(
            [[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]], dtype=np.float64
        )
        R = c * np.eye(3) + s * skew + (1.0 - c) * np.outer(u, u)
        new_pos = center + R @ rel
        look_dir = center - new_pos  # camera points toward scene center
        c2w = viewmatrix(look_dir, avg_up, new_pos)
        results.append((c2w, f"az+{int(deg):03d}"))

    if include_top_down:
        # Place camera directly above the scene center.
        radius = float(np.linalg.norm(rel))
        if radius < 1e-6:
            radius = 1.0
        above_pos = center + avg_up * radius * top_down_height_scale
        look_dir = center - above_pos
        # Build a stable "up" for the top-down camera: use the average camera
        # x-axis projected onto the plane perpendicular to the look direction.
        avg_x = poses[:, :3, 0].mean(0)
        if np.linalg.norm(avg_x) < 1e-6:
            avg_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            avg_x = normalize(avg_x)
        if np.linalg.norm(look_dir) < 1e-6:
            look_norm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            look_norm = normalize(look_dir)
        td_up = avg_x - np.dot(avg_x, look_norm) * look_norm
        norm = np.linalg.norm(td_up)
        if norm < 1e-6:
            # Fallback: use z-axis of average pose
            td_up = avg_forward
        else:
            td_up = td_up / norm
        c2w = viewmatrix(look_dir, td_up, above_pos)
        results.append((c2w, "top_down"))

    return results
