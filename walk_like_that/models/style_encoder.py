import torch
from torch import nn
from torch.nn import functional as F
from .modules import PositionalEncoding, transformer


class StyleEncoder(nn.Module):
    """Variable-length reference -> unit latent using a learned register token."""
    def __init__(self, feature_dim, config):
        super().__init__()
        self.projection = nn.Linear(feature_dim, config.latent_dim)
        self.register = nn.Parameter(torch.randn(1, 1, config.latent_dim) * 0.02)
        self.position = PositionalEncoding(config.latent_dim)
        self.encoder = transformer(config)

    def forward(self, motion, padding_mask=None):
        if padding_mask is not None and padding_mask.all(-1).any():
            raise ValueError('Style references must contain at least one valid frame')
        tokens = torch.cat((self.register.expand(motion.shape[0], -1, -1), self.projection(motion)), 1)
        if padding_mask is not None:
            padding_mask = torch.cat((torch.zeros_like(padding_mask[:, :1]), padding_mask), 1)
        encoded = self.encoder(self.position(tokens), src_key_padding_mask=padding_mask)
        return F.normalize(encoded[:, 0], dim=-1)
