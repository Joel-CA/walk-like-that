"""Eq. 6: (root position, root rotation, joint rotations, link positions/rotations).

SI units, z up, x forward. All positions/orientations except parent-local joint
rotations are expressed in ONE heading frame per sampled window. 6D rotations
store the first two ROWS. Dimensions are inferred from the BVH topology.
"""
from dataclasses import dataclass
import torch
from ..utils.rotation import rotmat_to_6d, rot6d_to_rotmat


@dataclass(frozen=True)
class MotionLayout:
    joints: int

    @property
    def dim(self):
        return 15 * self.joints + 3

    @property
    def joint_rot(self):
        return slice(9, 9 + 6 * (self.joints - 1))

    @property
    def positions(self):
        start = self.joint_rot.stop
        return slice(start, start + 3 * self.joints)

    @property
    def rotations(self):
        return slice(self.positions.stop, self.dim)

    def split(self, x):
        shape = x.shape[:-1]
        return (x[..., :3], rot6d_to_rotmat(x[..., 3:9]),
                rot6d_to_rotmat(x[..., self.joint_rot].reshape(*shape, self.joints - 1, 6)),
                x[..., self.positions].reshape(*shape, self.joints, 3),
                rot6d_to_rotmat(x[..., self.rotations].reshape(*shape, self.joints, 6)))


def yaw_matrix(yaw):
    c, s = yaw.cos(), yaw.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*yaw.shape, 3, 3)


def heading(rotation):
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def forward_kinematics(local, root, offsets, parents):
    """Differentiable FK; list accumulation avoids autograd in-place version errors."""
    positions, rotations = [root], [local[..., 0, :, :]]
    for j, p in enumerate(parents[1:], 1):
        positions.append(positions[p] + (rotations[p] @ offsets[..., j, :, None]).squeeze(-1))
        rotations.append(rotations[p] @ local[..., j, :, :])
    return torch.stack(positions, -2), torch.stack(rotations, -3)


def pack(root, root_rot, joints, positions, rotations):
    return torch.cat((root, rotmat_to_6d(root_rot),
                      rotmat_to_6d(joints).flatten(-2), positions.flatten(-2),
                      rotmat_to_6d(rotations).flatten(-2)), -1)


def encode_motion(local, root, offsets, parents, anchor):
    positions, rotations = forward_kinematics(local, root, offsets, parents)
    origin = root[anchor].clone()
    origin[2] = 0
    basis = yaw_matrix(heading(local[anchor, 0])).transpose(-1, -2)
    return pack((basis @ (root - origin).unsqueeze(-1)).squeeze(-1),
                basis @ local[:, 0], local[:, 1:],
                (basis @ (positions - origin).unsqueeze(-1)).squeeze(-1),
                basis @ rotations)


def transform_motion(x, layout, origin, yaw, inverse=False):
    """Transform a window between heading and world frames."""
    root, root_rot, joints, positions, rotations = layout.split(x)
    basis = yaw_matrix(yaw)
    if inverse:
        basis = basis.transpose(-1, -2)
        root = (basis @ (root - origin).unsqueeze(-1)).squeeze(-1)
        positions = (basis @ (positions - origin).unsqueeze(-1)).squeeze(-1)
    else:
        root = (basis @ root.unsqueeze(-1)).squeeze(-1) + origin
        positions = (basis @ positions.unsqueeze(-1)).squeeze(-1) + origin
    return pack(root, basis @ root_rot, joints, positions, basis @ rotations)


def motion_differences(x, layout):
    """Position deltas and relative rotations, with a zero first token."""
    root, rot, joints, pos, rots = layout.split(x)
    delta = pack(root[..., 1:, :] - root[..., :-1, :],
                 rot[..., :-1, :, :].transpose(-1, -2) @ rot[..., 1:, :, :],
                 joints[..., :-1, :, :, :].transpose(-1, -2) @ joints[..., 1:, :, :, :],
                 pos[..., 1:, :, :] - pos[..., :-1, :, :],
                 rots[..., :-1, :, :, :].transpose(-1, -2) @ rots[..., 1:, :, :, :])
    return torch.cat((torch.zeros_like(x[..., :1, :]), delta), -2)
