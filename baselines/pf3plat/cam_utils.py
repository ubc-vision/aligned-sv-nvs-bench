"""
se(3) pose update for test-time pose optimization (TTO).

Written for this repository from the textbook closed forms of the SO(3) and SE(3)
exponential maps (Rodrigues' formula and the left Jacobian of SO(3); see e.g. Barfoot,
"State Estimation for Robotics", sec. 7.1, or Sola et al., "A micro Lie theory for state
estimation in robotics", 2018). It is not copied from another code base.

Convention, shared with the pose-gradient rasterizer that run_scene.py uses: a twist
tau = [rho, theta] (translation part first, then axis-angle) left-multiplies the
world-to-camera matrix,

    w2c_new = Exp(tau) @ w2c        <=>        c2w_new = c2w @ Exp(-tau)

with Exp(tau) = [[R, J rho], [0, 1]], where, for t = |theta| and K = hat(theta),

    R = I + a K + b K^2          a = sin(t) / t
    J = I + b K + c K^2          b = (1 - cos(t)) / t^2
                                 c = (t - sin(t)) / t^3
"""
import torch
from jaxtyping import Float
from torch import Tensor

# Below this squared angle the coefficients a, b, c come from their Taylor series; the
# closed forms lose all float32 precision there (1 - cos(t) rounds to 0).
_SERIES_BELOW_SQ = 1e-4


def hat(w: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 3 3"]:
    """Cross-product matrix: hat(w) @ v == cross(w, v)."""
    x, y, z = w.unbind(dim=-1)
    o = torch.zeros_like(x)
    rows = [o, -z, y, z, o, -x, -y, x, o]
    return torch.stack(rows, dim=-1).reshape(*w.shape[:-1], 3, 3)


def _exp_coefficients(t_sq: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """a = sin t / t, b = (1 - cos t) / t^2, c = (t - sin t) / t^3, given t^2."""
    small = t_sq < _SERIES_BELOW_SQ
    safe_sq = torch.where(small, torch.ones_like(t_sq), t_sq)
    t = safe_sq.sqrt()
    a = torch.where(small, 1 - t_sq / 6 * (1 - t_sq / 20), t.sin() / t)
    b = torch.where(small, 0.5 - t_sq / 24 * (1 - t_sq / 30), (1 - t.cos()) / safe_sq)
    c = torch.where(small, 1 / 6 - t_sq / 120 * (1 - t_sq / 42), (t - t.sin()) / (safe_sq * t))
    return a, b, c


def se3_exp(tau: Float[Tensor, "*batch 6"]) -> Float[Tensor, "*batch 4 4"]:
    """Exponential map se(3) -> SE(3) for tau = [rho, theta]."""
    rho, theta = tau[..., :3], tau[..., 3:]
    K = hat(theta)
    K2 = K @ K
    a, b, c = (k[..., None, None] for k in _exp_coefficients((theta * theta).sum(dim=-1)))
    eye = torch.eye(3, dtype=tau.dtype, device=tau.device)
    T = torch.zeros(*tau.shape[:-1], 4, 4, dtype=tau.dtype, device=tau.device)
    T[..., :3, :3] = eye + a * K + b * K2
    T[..., :3, 3] = ((eye + b * K + c * K2) @ rho[..., None])[..., 0]
    T[..., 3, 3] = 1
    return T


def update_pose(
    cam_trans_delta: Float[Tensor, "batch 3"],
    cam_rot_delta: Float[Tensor, "batch 3"],
    extrinsics: Float[Tensor, "batch 4 4"],
) -> Float[Tensor, "batch 4 4"]:
    """
    Fold a camera-frame twist into camera-to-world poses.

    Args:
        cam_trans_delta: [B, 3] rho, the translation part of the twist
        cam_rot_delta: [B, 3] theta, the axis-angle part of the twist
        extrinsics: [B, 4, 4] current camera-to-world

    Returns:
        [B, 4, 4] camera-to-world of w2c_new = Exp([rho, theta]) @ w2c, computed as
        c2w @ Exp(-[rho, theta]) so that no matrix is inverted.
    """
    tau = torch.cat([cam_trans_delta, cam_rot_delta], dim=-1)
    return extrinsics @ se3_exp(-tau)
