import torch


def attention_bias(length, style_index, past_start, past_end, style_weight=0., past_weight=0., *, device=None, dtype=None):
    """Eq. 3 biases key columns for ALL queries, in every attention head/layer."""
    bias = torch.zeros(length, length, device=device, dtype=dtype)
    bias[:, style_index] = style_weight
    bias[:, past_start:past_end] = past_weight
    return bias
