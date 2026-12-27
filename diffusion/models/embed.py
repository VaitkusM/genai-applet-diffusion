"""Embeddings of the scalar time t and of class labels."""

import math

import torch
from torch import nn


# [snippet:timestep_embedding]
def timestep_embedding(t, dim, max_period=10000.0):
    """Sinusoidal features of t in [0, 1]: (B,) -> (B, dim), for even dim.

    A network cannot easily tell t = 0.50 from t = 0.51 from the raw number.
    Sines and cosines at geometrically spaced frequencies give it a vector in
    which nearby times are distinguishable at every scale.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = 1000.0 * t[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)
# [/snippet]


# [snippet:time_embedding]
class TimeEmbedding(nn.Module):
    """Sinusoidal features followed by a small MLP: t -> conditioning vector."""

    def __init__(self, dim, features=128):
        super().__init__()
        self.features = features
        self.mlp = nn.Sequential(nn.Linear(features, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.features))
# [/snippet]


# [snippet:label_embedding]
class LabelEmbedding(nn.Module):
    """One learned vector per class, plus one for "no label" (index num_classes)."""

    def __init__(self, num_classes, dim):
        super().__init__()
        self.null = num_classes
        self.table = nn.Embedding(num_classes + 1, dim)

    def forward(self, labels):
        return self.table(labels)
# [/snippet]
