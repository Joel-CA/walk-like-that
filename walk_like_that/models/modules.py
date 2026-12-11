import math
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_length=4096):
        super().__init__()
        positions = torch.arange(max_length).float()[:, None]
        frequencies = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.) / dim))
        pe = torch.zeros(max_length, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(positions*frequencies), torch.cos(positions*frequencies)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        if x.shape[1] > len(self.pe):
            raise ValueError('Motion exceeds positional encoding capacity')
        return x + self.pe[:x.shape[1]]


class AdditiveBiasEncoderLayer(nn.TransformerEncoderLayer):
    """Keep floating attention biases additive during no-grad inference.

    PyTorch 2.5.1's fused TransformerEncoderLayer path interprets nonzero
    float masks as blocked entries. MultiheadAttention's regular float-mask
    path preserves their magnitudes. Keep the same parameters/checkpoint keys.
    """
    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        def attention(x):
            return self.dropout1(self.self_attn(
                x, x, x, attn_mask=src_mask, key_padding_mask=src_key_padding_mask,
                need_weights=False, is_causal=is_causal)[0])

        def feedforward(x):
            return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

        if self.norm_first:
            src = src + attention(self.norm1(src))
            return src + feedforward(self.norm2(src))
        src = self.norm1(src + attention(src))
        return self.norm2(src + feedforward(src))


def transformer(config, additive_bias=False):
    layer_type = AdditiveBiasEncoderLayer if additive_bias else nn.TransformerEncoderLayer
    layer = layer_type(config.latent_dim, config.num_heads, config.ff_size,
                                       config.dropout, activation='gelu', batch_first=True)
    return nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)
