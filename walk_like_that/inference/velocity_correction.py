"""Eq. 4-5, bounded desired state and past-window averaged yaw feedback."""
from collections import deque
import torch
from ..data.motion_repr import yaw_matrix


def wrap_angle(x):
    return torch.atan2(x.sin(), x.cos())


class VelocityCorrection:
    def __init__(self, position, yaw, future_frames=20, past_frames=10, fps=30):
        self.position, self.yaw = position.clone(), yaw.clone()
        self.errors = deque(maxlen=past_frames)
        self.gain, self.dt = fps/future_frames, 1/fps

    def observe(self, current_position, current_yaw):
        delta = self.position - current_position
        self.position = current_position + delta * (0.5/delta.norm().clamp(min=0.5))
        error = wrap_angle(self.yaw - current_yaw).clamp(-0.5, 0.5)
        self.yaw = current_yaw + error
        self.errors.append(error)

    def correct(self, command, current_position, current_yaw):
        delta = self.position-current_position
        local = yaw_matrix(current_yaw)[:2, :2].T @ delta
        yaw_error = torch.stack(list(self.errors)).mean() if self.errors else wrap_angle(self.yaw-current_yaw)
        return command + self.gain * torch.cat((local, yaw_error.reshape(1)))

    def integrate(self, command):
        self.position += (yaw_matrix(self.yaw)[:2, :2] @ command[:2])*self.dt
        self.yaw += command[2]*self.dt
