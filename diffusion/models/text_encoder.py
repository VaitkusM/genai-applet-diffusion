"""A word-level tokenizer and a small transformer text encoder.

Production text-to-image models use large pretrained encoders (CLIP, T5)
and keep them frozen. The captions here come from a 24-word grammar, so a
two-layer encoder trained jointly with the image model is enough.
"""

import re

import torch
from torch import nn

from .attention import Attention, FeedForward

COLOURS = ["red", "green", "blue", "yellow", "purple", "orange", "white", "black"]
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
VOCAB = ["<pad>", "a", "on", "background", "digit", "thin", "thick"] + DIGITS + COLOURS
PAD = 0
MAX_TOKENS = 8  # "a thick purple seven on a yellow background"


# [snippet:tokenize]
def tokenize(captions):
    """List of strings -> (B, MAX_TOKENS) token ids, padded with PAD.

    Numerals are read as digit words; punctuation and words outside the
    vocabulary are skipped.
    """
    index = {word: i for i, word in enumerate(VOCAB)}
    index.update({str(i): index[word] for i, word in enumerate(DIGITS)})
    rows = []
    for caption in captions:
        ids = [index[w] for w in re.findall(r"[a-z0-9]+", caption.lower()) if w in index][:MAX_TOKENS]
        rows.append(ids + [PAD] * (MAX_TOKENS - len(ids)))
    return torch.tensor(rows)
# [/snippet]


# [snippet:encoder_block]
class EncoderBlock(nn.Module):
    """One transformer block: self-attention, then an MLP, each applied to the
    normalised input and added back to it (a residual connection)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim), FeedForward(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))  # every token reads from all tokens
        return x + self.mlp(self.norm2(x))  # every token is processed on its own
# [/snippet]


# [snippet:text_encoder]
class TextEncoder(nn.Module):
    """Token ids (B, L) -> one vector per token (B, L, dim).

    Self-attention lets every token see the whole caption, so the vector for
    "red" can encode whether it describes the digit or the background.
    """

    def __init__(self, dim=128, depth=2, heads=4):
        super().__init__()
        self.token = nn.Embedding(len(VOCAB), dim)
        self.position = nn.Parameter(0.02 * torch.randn(MAX_TOKENS, dim))
        self.blocks = nn.ModuleList(EncoderBlock(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens):
        x = self.token(tokens) + self.position
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
# [/snippet]


# [snippet:text_conditioned]
class TextConditioned(nn.Module):
    """Text encoder + image network, trained together: model(x, t, tokens).

    A deployed sampler runs the encoder once per prompt and reuses its output
    at every step.
    """

    def __init__(self, encoder, network):
        super().__init__()
        self.encoder, self.network = encoder, network

    def forward(self, x, t, tokens):
        return self.network(x, t, context=self.encoder(tokens))
# [/snippet]
