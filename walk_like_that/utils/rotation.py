"""Rotation utility functions.

Provides conversions between quaternion, 6D continuous, axis-angle,
and rotation matrix representations.
"""

import torch
import numpy as np
from scipy.spatial.transform import Rotation as R


# --------------------------------------------------------------------------- #
# Quaternion utilities (wxyz convention unless noted)
# --------------------------------------------------------------------------- #

def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternions (wxyz) to rotation matrices.

    Args:
        q: (..., 4) quaternion tensor in wxyz order.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(-1)
    mat = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)
    return mat


def rotmat_to_6d(mat: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to 6D continuous representation.

    Following Zhou et al. 'On the Continuity of Rotation Representations
    in Neural Networks' (CVPR 2019).

    Args:
        mat: (..., 3, 3) rotation matrices.

    Returns:
        (..., 6) 6D rotation vectors (first two rows of R, flattened).
    """
    return mat[..., :2, :].reshape(*mat.shape[:-2], 6)


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to rotation matrices.

    Args:
        x: (..., 6) 6D rotation vectors.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    a1 = x[..., :3]
    a2 = x[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-2)


def quat_to_6d(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternions (wxyz) to 6D rotation."""
    return rotmat_to_6d(quat_to_rotmat(q))


def euler_to_quat_np(euler_angles: np.ndarray, order: str = 'XYZ') -> np.ndarray:
    """Convert Euler angles to quaternions (wxyz) using scipy.

    Args:
        euler_angles: (..., 3) Euler angles in radians.
        order: Rotation order string.

    Returns:
        (..., 4) quaternions in wxyz order.
    """
    shape = euler_angles.shape[:-1]
    flat = euler_angles.reshape(-1, 3)
    rot = R.from_euler(order, flat, degrees=False)
    q_xyzw = rot.as_quat()
    q_wxyz = q_xyzw[..., [3, 0, 1, 2]]
    return q_wxyz.reshape(*shape, 4)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternions (wxyz convention).

    Args:
        q1, q2: (..., 4) quaternions.

    Returns:
        (..., 4) product quaternion.
    """
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    """Invert a quaternion (wxyz convention)."""
    conj = q * torch.tensor([1, -1, -1, -1], device=q.device, dtype=q.dtype)
    return conj / q.norm(dim=-1, keepdim=True).clamp(min=1e-8) ** 2


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q (wxyz).

    Args:
        q: (..., 4) quaternion.
        v: (..., 3) vector.

    Returns:
        (..., 3) rotated vector.
    """
    v_quat = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    return quat_mul(quat_mul(q, v_quat), quat_inv(q))[..., 1:]


def slerp(q0: torch.Tensor, q1: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical linear interpolation between quaternions.

    Args:
        q0, q1: (..., 4) quaternions in wxyz.
        t: Interpolation factor in [0, 1].

    Returns:
        (..., 4) interpolated quaternion.
    """
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1, 1)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs()

    omega = torch.acos(dot.clamp(max=1 - 1e-7))
    sin_omega = torch.sin(omega).clamp(min=1e-8)

    s0 = torch.sin((1 - t) * omega) / sin_omega
    s1 = torch.sin(t * omega) / sin_omega

    near = (dot > 0.9995).squeeze(-1)
    result = s0 * q0 + s1 * q1
    if near.any():
        linear = (1 - t) * q0 + t * q1
        linear = linear / linear.norm(dim=-1, keepdim=True)
        result = torch.where(near.unsqueeze(-1), linear, result)

    return result / result.norm(dim=-1, keepdim=True)


def yaw_rotation_matrix_2d(yaw: torch.Tensor) -> torch.Tensor:
    """Create 2D rotation matrix from yaw angle.

    Args:
        yaw: (...,) yaw angles in radians.

    Returns:
        (..., 2, 2) rotation matrices.
    """
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    mat = torch.stack([
        cos_y, -sin_y,
        sin_y, cos_y,
    ], dim=-1).reshape(*yaw.shape, 2, 2)
    return mat
