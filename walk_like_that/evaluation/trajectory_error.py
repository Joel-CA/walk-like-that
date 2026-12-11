import numpy as np


def trajectory_error(root, yaw, desired):
    root, yaw, desired = np.asarray(root), np.asarray(yaw), np.asarray(desired)
    if (root.ndim != 2 or root.shape[1] < 2 or len(root) == 0 or
            yaw.shape != (len(root),) or desired.shape != (len(root), 3)):
        raise ValueError('Trajectory arrays must be frame-aligned root xy, yaw, and desired xy/yaw')
    if not all(np.isfinite(a).all() for a in (root, yaw, desired)):
        raise ValueError('Trajectory arrays must be finite')
    delta = yaw-desired[:, 2]
    return dict(position_error_cm=float(np.linalg.norm(root[:, :2]-desired[:, :2], axis=-1).mean()*100),
                yaw_error_deg=float(np.abs(np.arctan2(np.sin(delta), np.cos(delta))).mean()*180/np.pi))
