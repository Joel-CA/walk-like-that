"""BVH file parser for 100STYLE dataset.

Parses BVH (Biovision Hierarchy) files into joint rotations and
root positions. Compatible with the XSens-based 100STYLE skeleton.
"""

import numpy as np
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class BVHJoint:
    """Parsed BVH joint data."""
    name: str
    offset: np.ndarray        # (3,) bone offset from parent
    channels: List[str]       # Channel names in order
    channel_offset: int       # Index into the flat channel array
    parent_idx: int           # Index of parent joint (-1 for root)
    children_idx: List[int]   # Indices of children


@dataclass
class BVHData:
    """Complete parsed BVH file."""
    joints: List[BVHJoint]
    joint_names: List[str]
    frame_time: float               # Seconds per frame
    num_frames: int
    channel_data: np.ndarray        # (num_frames, total_channels)
    root_positions: np.ndarray      # (num_frames, 3)
    local_rotations_euler: np.ndarray  # (num_frames, num_joints, 3)
    rotation_order: str             # e.g., 'ZYX'


def parse_bvh(filepath: str) -> BVHData:
    """Parse a BVH file.

    Args:
        filepath: Path to .bvh file.

    Returns:
        BVHData with parsed hierarchy and motion data.
    """
    with open(filepath, 'r') as f:
        content = f.read()

    # Split into HIERARCHY and MOTION sections
    hierarchy_end = content.index('MOTION')
    hierarchy_str = content[:hierarchy_end]
    motion_str = content[hierarchy_end:]

    joints, joint_names = _parse_hierarchy(hierarchy_str)
    frame_time, num_frames, channel_data = _parse_motion(motion_str)

    expected_channels = sum(len(j.channels) for j in joints)
    if channel_data.shape != (num_frames, expected_channels) or frame_time <= 0:
        raise ValueError("Invalid BVH frame count, channels, or frame time")
    # Extract root positions and joint rotations
    root_joint = joints[0]
    root_positions = np.zeros((num_frames, 3))
    local_rotations_euler = np.zeros((num_frames, len(joints), 3))
    rotation_order = ''

    for j_idx, joint in enumerate(joints):
        for ch_idx, ch_name in enumerate(joint.channels):
            col = joint.channel_offset + ch_idx
            if j_idx == 0:
                if 'Xposition' in ch_name:
                    root_positions[:, 0] = channel_data[:, col]
                elif 'Yposition' in ch_name:
                    root_positions[:, 1] = channel_data[:, col]
                elif 'Zposition' in ch_name:
                    root_positions[:, 2] = channel_data[:, col]

            if 'rotation' in ch_name.lower():
                axis = ch_name[0].upper()  # X, Y, or Z
                axis_map = {'X': 0, 'Y': 1, 'Z': 2}
                local_rotations_euler[:, j_idx, axis_map[axis]] = channel_data[:, col]
                if j_idx == 0 and axis not in rotation_order:
                    rotation_order += axis

    # Convert degrees to radians
    local_rotations_euler = np.radians(local_rotations_euler)

    return BVHData(
        joints=joints,
        joint_names=joint_names,
        frame_time=frame_time,
        num_frames=num_frames,
        channel_data=channel_data,
        root_positions=root_positions,
        local_rotations_euler=local_rotations_euler,
        rotation_order=rotation_order if rotation_order else 'ZYX',
    )


def _parse_hierarchy(hierarchy_str: str) -> Tuple[List[BVHJoint], List[str]]:
    """Parse the HIERARCHY section of a BVH file."""
    joints = []
    joint_names = []
    parent_stack = [-1]
    channel_offset = 0

    lines = hierarchy_str.strip().split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith('ROOT') or line.startswith('JOINT'):
            name = line.split()[-1]
            joint_idx = len(joints)
            parent_idx = parent_stack[-1]

            # Read offset
            i += 1  # skip {
            while i < len(lines):
                i += 1
                inner = lines[i].strip()
                if inner.startswith('OFFSET'):
                    offset = np.array([float(x) for x in inner.split()[1:4]])
                elif inner.startswith('CHANNELS'):
                    parts = inner.split()
                    num_channels = int(parts[1])
                    channels = parts[2:2 + num_channels]
                    break

            joint = BVHJoint(
                name=name,
                offset=offset,
                channels=channels,
                channel_offset=channel_offset,
                parent_idx=parent_idx,
                children_idx=[],
            )
            channel_offset += num_channels

            if parent_idx >= 0:
                joints[parent_idx].children_idx.append(joint_idx)

            joints.append(joint)
            joint_names.append(name)
            parent_stack.append(joint_idx)

        elif line.startswith('End Site'):
            # Skip End Site block
            i += 1  # {
            while i < len(lines) and '}' not in lines[i]:
                i += 1

        elif line == '}':
            if parent_stack:
                parent_stack.pop()

        i += 1

    return joints, joint_names


def _parse_motion(motion_str: str) -> Tuple[float, int, np.ndarray]:
    """Parse the MOTION section of a BVH file."""
    lines = motion_str.strip().split('\n')
    num_frames = 0
    frame_time = 0.0
    data_start = 0

    for i, line in enumerate(lines):
        if line.startswith('Frames:'):
            num_frames = int(line.split(':')[1].strip())
        elif line.startswith('Frame Time:'):
            frame_time = float(line.split(':')[1].strip())
            data_start = i + 1
            break

    data_lines = lines[data_start:data_start + num_frames]
    channel_data = np.array(
        [[float(x) for x in line.split()] for line in data_lines if line.strip()],
        dtype=np.float32,
    )

    return frame_time, num_frames, channel_data


def bvh_to_joint_data(
    bvh: BVHData,
    target_fps: int = 30,
    position_scale: float = 0.01,
) -> Dict[str, np.ndarray]:
    """Convert parsed BVH to joint rotation and position data.

    Performs FPS resampling if needed and converts Euler rotations
    to quaternions (wxyz).

    Args:
        bvh: Parsed BVH data.
        target_fps: Target frame rate.

    Returns:
        Dictionary with keys:
            'local_joint_rotations': (T, num_joints, 4) quaternions wxyz
            'global_root_positions': (T, 3) root positions
            'joint_names': list of joint name strings
            'offsets': (num_joints, 3) bone offsets
    """
    from scipy.spatial.transform import Rotation as R, Slerp

    if target_fps <= 0 or bvh.frame_time <= 0 or bvh.num_frames < 2:
        raise ValueError("Positive FPS and at least two frames are required")
    # BVH is centimetres, y up, z forward. Internal frame: metres, z up, x forward.
    basis = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    source_time = np.arange(bvh.num_frames) * bvh.frame_time
    times = np.arange(int(np.floor(source_time[-1] * target_fps)) + 1) / target_fps
    root = np.stack([np.interp(times, source_time, bvh.root_positions[:, a])
                     for a in range(3)], -1) * position_scale
    root = (root + bvh.joints[0].offset * position_scale) @ basis.T
    quats = []
    for joint in bvh.joints:
        channels = [(i, ch) for i, ch in enumerate(joint.channels) if "rotation" in ch.lower()]
        order = "".join(ch[0].upper() for _, ch in channels)
        if len(order) != 3:
            raise ValueError(f"Expected three rotation channels for {joint.name}")
        angles = bvh.channel_data[:, [joint.channel_offset + i for i, _ in channels]]
        rotation = Slerp(source_time, R.from_euler(order, angles, degrees=True))(times)
        matrix = basis @ rotation.as_matrix() @ basis.T
        quats.append(R.from_matrix(matrix).as_quat()[:, [3, 0, 1, 2]])
    # Child translation channels cannot be silently discarded.
    for joint in bvh.joints[1:]:
        for i, channel in enumerate(joint.channels):
            if "position" in channel.lower() and np.any(np.abs(bvh.channel_data[:, joint.channel_offset+i]) > 1e-5):
                raise ValueError(f"Animated child translations are unsupported: {joint.name}")
    return {
        "local_joint_rotations": np.stack(quats, 1).astype(np.float32),
        "global_root_positions": root.astype(np.float32),
        "joint_names": bvh.joint_names,
        "offsets": (np.array([j.offset for j in bvh.joints]) @ basis.T * position_scale).astype(np.float32),
        "parent_indices": [j.parent_idx for j in bvh.joints],
    }
