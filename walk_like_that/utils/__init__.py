"""Shared geometry utilities. Rotation convention: wxyz quaternions, row-based 6D."""
from .rotation import quat_to_rotmat, rotmat_to_6d, rot6d_to_rotmat

__all__ = ['quat_to_rotmat', 'rotmat_to_6d', 'rot6d_to_rotmat']
