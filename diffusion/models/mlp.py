"""A small network for 2D data. The in-browser trainer (site/js/core/mlp.js)
implements exactly this architecture, including the layout of the input vector."""

import torch
import torch.nn.functional as F
from torch import nn

from .embed import timestep_embedding


# [snippet:mlp]
class MLP(nn.Module):
    """Predicts eps, x_0 or v for points in the plane.

    The input is the concatenation [x_t, features of t, one-hot label]. The
    label has num_classes + 1 values; the last one means "no label".
    """

    def __init__(self, num_classes=0, hidden=128, layers=3, time_features=32):
        super().__init__()
        self.num_classes, self.time_features = num_classes, time_features
        dims = [2 + time_features + num_classes + 1] + [hidden] * layers + [2]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x, t, label=None):
        if label is None:
            label = torch.full((x.shape[0],), self.num_classes, device=x.device)
        h = torch.cat([x, timestep_embedding(t, self.time_features),
                       F.one_hot(label, self.num_classes + 1).float()], dim=1)
        for layer in self.layers[:-1]:
            h = F.silu(layer(h))
        return self.layers[-1](h)
# [/snippet]
