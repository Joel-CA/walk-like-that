"""Spherical interpolation of style vectors (unlike quaternions, do not flip sign)."""
import torch
from torch.nn import functional as F


def slerp(a, b, weight):
    if not 0 <= weight <= 1:
        raise ValueError('Interpolation weight must be in [0, 1]')
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    dot = (a*b).sum(-1, keepdim=True).clamp(-1, 1)
    angle = torch.acos(dot)
    tangent = b - dot*a
    # Antipodal vectors have no unique path; select a deterministic orthogonal arc.
    axis = F.one_hot(a.abs().argmin(-1), a.shape[-1]).to(a)
    orthogonal = F.normalize(axis - (axis*a).sum(-1, keepdim=True)*a, dim=-1)
    tangent = torch.where(tangent.norm(dim=-1, keepdim=True) < 1e-6, orthogonal, F.normalize(tangent, dim=-1))
    result = torch.cos(weight*angle)*a + torch.sin(weight*angle)*tangent
    if weight == 0:
        return a
    if weight == 1:
        return b
    return F.normalize(result, dim=-1)
