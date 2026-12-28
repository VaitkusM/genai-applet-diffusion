"""Building blocks written out, for reading.

The models use torch.nn.Conv2d and torch.nn.LayerNorm, which compute the
same things; tests/test_models.py checks that they agree.
"""

import torch
import torch.nn.functional as F


# [snippet:conv2d]
def conv2d(x, weight, bias, padding=1):
    """What nn.Conv2d computes. x: (B, C_in, H, W); weight: (C_out, C_in, k, k); bias: (C_out,)."""
    B, _, H, W = x.shape
    k = weight.shape[-1]
    patches = F.unfold(x, k, padding=padding)  # (B, C_in*k*k, H*W): the k x k neighbourhood of every position
    out = weight.flatten(1) @ patches + bias[:, None]  # the same weights at every position
    return out.view(B, -1, H, W)
# [/snippet]


# [snippet:layer_norm]
def layer_norm(x, eps=1e-5):
    """Normalise the feature vector of every token to zero mean and unit variance. x: (..., dim)."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)


def adaptive_layer_norm(x, emb, to_scale_shift):
    """Layer norm whose scale and shift are computed from the conditioning vector.
    x: (B, N, dim); emb: (B, emb_dim); to_scale_shift: nn.Linear(emb_dim, 2 * dim)."""
    scale, shift = to_scale_shift(emb)[:, None].chunk(2, dim=-1)
    return layer_norm(x) * (1 + scale) + shift
# [/snippet]
