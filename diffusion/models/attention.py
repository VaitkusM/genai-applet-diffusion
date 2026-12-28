"""Multi-head attention, used for self-, cross- and joint attention."""

import torch
from torch import nn


# [snippet:attention]
class Attention(nn.Module):
    """Multi-head attention from a sequence x (B, N, dim) to a context (B, M, context_dim).

    With context = None the sequence attends to itself (self-attention).
    With a text context it is cross-attention: every image token reads from
    the text tokens.
    """

    def __init__(self, dim, heads=4, context_dim=None):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(context_dim or dim, dim)
        self.to_v = nn.Linear(context_dim or dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.weights = None  # last attention weights, kept for visualisation

    def forward(self, x, context=None):
        context = x if context is None else context
        B, N, D = x.shape
        split = lambda z: z.view(B, -1, self.heads, D // self.heads).transpose(1, 2)
        q, k, v = split(self.to_q(x)), split(self.to_k(context)), split(self.to_v(context))
        weights = torch.softmax(q @ k.transpose(-1, -2) / (D // self.heads) ** 0.5, dim=-1)
        self.weights = weights.detach()  # (B, heads, N, M)
        out = (weights @ v).transpose(1, 2).reshape(B, N, D)
        return self.to_out(out)
# [/snippet]


# [snippet:feedforward]
class FeedForward(nn.Sequential):
    """The MLP of a transformer block: widen, apply a nonlinearity, narrow again.
    It acts on the last axis, so every token is processed separately."""

    def __init__(self, dim, mult=4):
        super().__init__(nn.Linear(dim, mult * dim), nn.GELU(approximate="tanh"), nn.Linear(mult * dim, dim))
# [/snippet]
