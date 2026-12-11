"""Humanoid defaults from Appendix A.1; loss weights are reproduction choices."""
from dataclasses import dataclass, asdict
import yaml


@dataclass
class Config:
    fps: int = 30
    past_frames: int = 10
    future_frames: int = 20
    overlap: int = 3
    style_min: int = 30
    style_max: int = 150
    latent_dim: int = 256
    ff_size: int = 1024
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.2
    diffusion_steps: int = 8
    past_mask_prob: float = 0.15
    learning_rate: float = 1e-4
    epochs: int = 100
    batch_size: int = 32
    seed: int = 42
    velocity_weight: float = 0.1
    consistency_weight: float = 0.1
    foot_weight: float = 0.1
    foot_contact_mode: str = 'height'
    loss_version: str = 'legacy_v1'
    geometry_weight: float = 1.0
    foot_joint_names: list[str] | None = None

    def __post_init__(self):
        if self.loss_version not in ('legacy_v1', 'camdm_adapted_v1'):
            raise ValueError('Unknown loss_version')
        if self.loss_version == 'camdm_adapted_v1':
            if self.foot_contact_mode != 'velocity':
                raise ValueError('camdm_adapted_v1 requires velocity contact')
            if not self.foot_joint_names or len(set(self.foot_joint_names)) != len(self.foot_joint_names):
                raise ValueError('camdm_adapted_v1 requires explicit unique foot_joint_names')
        import math
        if any(not math.isfinite(w) or w < 0 for w in
               (self.velocity_weight, self.consistency_weight, self.foot_weight, self.geometry_weight)):
            raise ValueError('Loss weights must be finite and nonnegative')
        if self.foot_contact_mode not in ('height', 'velocity'):
            raise ValueError('foot_contact_mode must be height or velocity')
        if not 0 <= self.past_mask_prob <= 1:
            raise ValueError('past_mask_prob must lie in [0, 1]')
        if not 0 <= self.overlap < self.future_frames / 2:
            raise ValueError("overlap must be less than half the future window")
        if not 0 < self.style_min <= self.style_max:
            raise ValueError("invalid style window range")
        if self.latent_dim % self.num_heads or self.latent_dim % 2:
            raise ValueError("latent_dim must be even and divisible by num_heads")

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        with open(path) as handle:
            return cls(**yaml.safe_load(handle))

    def to_dict(self):
        return asdict(self)
