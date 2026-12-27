"""A small diffusion transformer (DiT) for 32x32 images.

The image is cut into patches, each patch becomes a token, and a stack of
transformer blocks processes the tokens. Conditioning:
  * time and class label: a vector that sets the scale and shift of every
    layer normalisation (adaptive layer norm, "AdaLN-Zero"),
  * text: either cross-attention, or joint attention over the concatenated
    sequence of text and image tokens.
"""

import torch
from torch import nn

from .attention import Attention, FeedForward
from .embed import LabelEmbedding, TimeEmbedding


# [snippet:patchify]
def patchify(x, p):
    """(B, C, H, W) -> (B, H/p * W/p, C*p*p): one row per p x p patch."""
    B, C, H, W = x.shape
    x = x.view(B, C, H // p, p, W // p, p)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(B, (H // p) * (W // p), C * p * p)


def unpatchify(x, p, channels):
    """Inverse of patchify for a square image."""
    B, N, _ = x.shape
    h = w = int(N**0.5)
    x = x.view(B, h, w, channels, p, p)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(B, channels, h * p, w * p)
# [/snippet]


# [snippet:ditblock]
class DiTBlock(nn.Module):
    """Transformer block whose normalisation layers are modulated by `emb`.

    The layer norms have no learned scale and shift of their own. A linear
    layer maps the conditioning vector to a scale and shift for each norm
    and to a gate on each residual branch. Its weights start at zero, so the
    gates are zero and every block is the identity at initialisation
    (the optional cross-attention branch is not gated).
    """

    def __init__(self, dim, heads, emb_dim, context_dim=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = FeedForward(dim)
        self.modulation = nn.Linear(emb_dim, 6 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        if context_dim is not None:  # optional cross-attention to text tokens
            self.norm_cross = nn.LayerNorm(dim)
            self.cross_attn = Attention(dim, heads, context_dim)

    def forward(self, x, emb, context=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(emb)[:, None].chunk(6, dim=-1)
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1)
        if context is not None:
            x = x + self.cross_attn(self.norm_cross(x), context)
        x = x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)
        return x
# [/snippet]


# [snippet:dit]
class DiT(nn.Module):
    """Patches -> tokens -> transformer blocks -> patches.

    text = None      no text conditioning
    text = "cross"   each block cross-attends to the text tokens
    text = "joint"   text tokens are appended to the image tokens and all
                     blocks attend over the joint sequence
    """

    def __init__(self, in_channels=3, image_size=32, patch=4, dim=128, depth=6, heads=4,
                 num_classes=None, text=None, context_dim=None):
        super().__init__()
        self.patch, self.channels, self.text = patch, in_channels, text
        self.num_patches = (image_size // patch) ** 2
        self.patch_emb = nn.Linear(in_channels * patch * patch, dim)
        self.pos_emb = nn.Parameter(0.02 * torch.randn(self.num_patches, dim))
        self.time_emb = TimeEmbedding(dim)
        self.label_emb = LabelEmbedding(num_classes, dim) if num_classes else None
        if text == "joint":
            self.text_proj = nn.Linear(context_dim, dim)
        cross_dim = context_dim if text == "cross" else None
        self.blocks = nn.ModuleList(DiTBlock(dim, heads, dim, cross_dim) for _ in range(depth))
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation_out = nn.Linear(dim, 2 * dim)
        self.proj_out = nn.Linear(dim, in_channels * patch * patch)
        for layer in (self.modulation_out, self.proj_out):  # the output starts at zero
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, label=None, context=None):
        emb = self.time_emb(t)
        if self.label_emb is not None:
            if label is None:
                label = torch.full((x.shape[0],), self.label_emb.null, device=x.device)
            emb = emb + self.label_emb(label)

        x = self.patch_emb(patchify(x, self.patch)) + self.pos_emb
        if self.text == "joint":  # sequence becomes [image tokens, text tokens]
            x = torch.cat([x, self.text_proj(context)], dim=1)
            context = None
        for block in self.blocks:
            x = block(x, emb, context)
        x = x[:, : self.num_patches]  # drop the text tokens again

        shift, scale = self.modulation_out(emb)[:, None].chunk(2, dim=-1)
        x = self.proj_out(self.norm_out(x) * (1 + scale) + shift)
        return unpatchify(x, self.patch, self.channels)
# [/snippet]
