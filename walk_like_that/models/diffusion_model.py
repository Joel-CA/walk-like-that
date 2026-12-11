import torch
from torch import nn
from .style_encoder import StyleEncoder
from .modules import PositionalEncoding, transformer
from .attention import attention_bias
from ..data.motion_repr import MotionLayout, motion_differences


class MotionModel(nn.Module):
    def __init__(self, joints, config):
        super().__init__()
        self.layout, self.config = MotionLayout(joints), config
        dim = self.layout.dim
        self.style_encoder = StyleEncoder(dim, config)
        self.future = nn.Linear(dim, config.latent_dim)
        self.past = nn.Linear(dim, config.latent_dim)
        self.difference = nn.Linear(dim, config.latent_dim)
        self.trajectory = nn.Linear(4, config.latent_dim)  # xy and sin/cos yaw, no roll/pitch
        self.timestep = nn.Embedding(config.diffusion_steps, config.latent_dim)
        self.position = PositionalEncoding(config.latent_dim)
        self.encoder = transformer(config, additive_bias=True)
        self.output = nn.Linear(config.latent_dim, dim)
        # Scalar scaling keeps geometric losses meaningful and checkpointing self-contained.
        self.register_buffer('scale', torch.tensor(1.0))

    def encode_style(self, reference, mask=None):
        return self.style_encoder(reference / self.scale, mask)

    def forward(self, noisy, timesteps, past, trajectory, style=None, style_mask=None,
                latent=None, style_weight=0., past_weight=0., mask_past=False):
        if latent is None:
            latent = self.encode_style(style, style_mask)
        difference = motion_differences(past, self.layout) / self.scale
        past = past / self.scale
        if self.training or mask_past:
            keep = torch.rand(past.shape[0], 1, 1, device=past.device) >= self.config.past_mask_prob
            if mask_past:
                keep = torch.zeros_like(keep)
            past, difference = past * keep, difference * keep
        p = past.shape[1]
        tokens = torch.cat((self.timestep(timesteps)[:, None], latent[:, None],
                            self.trajectory(trajectory), self.past(past),
                            self.difference(difference), self.future(noisy)), 1)
        past_start = 2 + trajectory.shape[1]
        bias = attention_bias(tokens.shape[1], 1, past_start, past_start+2*p,
                              style_weight, past_weight, device=tokens.device, dtype=tokens.dtype)
        return self.output(self.encoder(self.position(tokens), mask=bias)[:, -noisy.shape[1]:])
