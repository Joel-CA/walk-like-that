"""Dataset-derived topology and differentiable forward kinematics."""
import numpy as np
import torch


class Skeleton:
    def __init__(self, offsets, parent_indices, joint_names):
        self.offsets = np.asarray(offsets, dtype=np.float32)
        self.parent_indices = list(parent_indices)
        self.joint_names = list(joint_names)
        self.num_joints = len(self.joint_names)
        if self.offsets.shape != (self.num_joints, 3) or len(self.parent_indices) != self.num_joints:
            raise ValueError('Offsets, names and parents must describe the same skeleton')
        if self.parent_indices[0] != -1 or any(not 0 <= p < j for j, p in enumerate(self.parent_indices[1:], 1)):
            raise ValueError('Skeleton must have one root and topologically ordered parents')

    def forward_kinematics(self, local_rotations, root_positions, offsets=None):
        from ..data.motion_repr import forward_kinematics
        if offsets is None:
            offsets = torch.as_tensor(self.offsets, device=local_rotations.device, dtype=local_rotations.dtype)
        return forward_kinematics(local_rotations, root_positions, offsets, self.parent_indices)

    def compute_velocities(self, positions, dt=1/30):
        if positions.shape[0] < 2:
            return torch.zeros_like(positions)
        difference = torch.diff(positions, dim=0)/dt
        return torch.cat((difference[:1], difference))
