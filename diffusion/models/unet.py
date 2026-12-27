"""A small U-Net for 32x32 images.

Conditioning enters in three ways:
  * time and class label: a vector that scales and shifts the feature maps
    of every residual block,
  * text: cross-attention from image positions to text tokens,
  * a spatially aligned image (sketch, mask): concatenated to the input.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .attention import Attention
from .embed import LabelEmbedding, TimeEmbedding


# [snippet:resblock]
class ResBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection. The conditioning vector
    `emb` sets a per-channel scale and shift after the second normalisation."""

    def __init__(self, c_in, c_out, emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        nn.init.zeros_(self.conv2.weight)  # the residual branch starts at zero
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return self.skip(x) + h
# [/snippet]


# [snippet:attnblock]
class AttnBlock(nn.Module):
    """Attention over the positions of a feature map: self-attention, then
    (if the model is text-conditioned) cross-attention to the text tokens."""

    def __init__(self, channels, heads=4, context_dim=None):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.self_attn = Attention(channels, heads)
        if context_dim is not None:
            self.norm2 = nn.GroupNorm(8, channels)
            self.cross_attn = Attention(channels, heads, context_dim)

    def forward(self, x, context=None):
        B, C, H, W = x.shape
        tokens = lambda z: z.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, H*W, C)
        image = lambda z: z.transpose(1, 2).reshape(B, C, H, W)
        x = x + image(self.self_attn(tokens(self.norm1(x))))
        if context is not None:
            x = x + image(self.cross_attn(tokens(self.norm2(x)), context))
        return x
# [/snippet]


# [snippet:unet]
class UNet(nn.Module):
    """Encoder, bottleneck, decoder; skip connections between equal resolutions.

    With the defaults and a 32x32 input the feature maps are
    32 channels at 32x32, 64 at 16x16 and 128 at 8x8. Attention runs at
    16x16 and 8x8 only, where the number of positions is small.
    """

    def __init__(self, in_channels=3, out_channels=3, width=32, mult=(1, 2, 4),
                 attn=(False, True, True), num_classes=None, context_dim=None):
        super().__init__()
        emb_dim = 4 * width
        widths = [width * m for m in mult]
        self.time_emb = TimeEmbedding(emb_dim)
        self.label_emb = LabelEmbedding(num_classes, emb_dim) if num_classes else None

        res = lambda c_in, c_out: ResBlock(c_in, c_out, emb_dim)
        att = lambda c, use: AttnBlock(c, context_dim=context_dim) if use else None

        self.conv_in = nn.Conv2d(in_channels, width, 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = width
        for w, use_attn in zip(widths, attn):  # one level of the encoder per resolution
            self.down.append(nn.ModuleList([res(c, w), att(w, use_attn)]))
            c = w
        self.mid = nn.ModuleList([res(c, c), att(c, True), res(c, c)])
        for w, use_attn in zip(reversed(widths), reversed(attn)):  # decoder: input is [x, skip]
            self.up.append(nn.ModuleList([res(c + w, w), att(w, use_attn)]))
            c = w
        self.norm_out = nn.GroupNorm(8, c)
        self.conv_out = nn.Conv2d(c, out_channels, 3, padding=1)

    def forward(self, x, t, label=None, context=None):
        emb = self.time_emb(t)
        if self.label_emb is not None:
            if label is None:
                label = torch.full((x.shape[0],), self.label_emb.null, device=x.device)
            emb = emb + self.label_emb(label)

        def level(blocks, x):  # a residual block, then attention where the level has it
            res, attn = blocks
            x = res(x, emb)
            return attn(x, context) if attn is not None else x

        x = self.conv_in(x)
        skips = []
        for i, blocks in enumerate(self.down):
            if i > 0:
                x = F.avg_pool2d(x, 2)  # halve the resolution
            x = level(blocks, x)
            skips.append(x)
        res1, attn, res2 = self.mid
        x = res2(attn(res1(x, emb), context), emb)
        for i, blocks in enumerate(self.up):
            x = level(blocks, torch.cat([x, skips.pop()], dim=1))
            if i < len(self.up) - 1:
                x = F.interpolate(x, scale_factor=2.0, mode="nearest")  # double it
        return self.conv_out(F.silu(self.norm_out(x)))
# [/snippet]


# [snippet:image_conditioned]
class ImageConditioned(nn.Module):
    """Condition on a spatially aligned image by channel concatenation:
    model(x, t, image). The wrapped network needs in_channels = 3 + image channels."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x, t, image):
        return self.network(torch.cat([x, image], dim=1), t)
# [/snippet]
