"""Datasets: 2D point sets and coloured MNIST with captions.

The 2D generators are mirrored in site/js/core/data2d.js.
"""

import math

import torch
import torch.nn.functional as F

from .models.text_encoder import COLOURS, DIGITS, tokenize

# ---------------------------------------------------------------- 2D data

def moons(n):
    """Two interleaved half circles; the class is the half circle."""
    label = torch.randint(0, 2, (n,))
    angle = math.pi * torch.rand(n)
    upper = torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    lower = torch.stack([1 - torch.cos(angle), 0.5 - torch.sin(angle)], dim=1)
    x = torch.where(label[:, None] == 0, upper, lower) - torch.tensor([0.5, 0.25])
    return 1.4 * x + 0.08 * torch.randn(n, 2), label


def ring(n, modes=8):
    """Gaussian blobs on a circle; the class is the blob."""
    label = torch.randint(0, modes, (n,))
    angle = 2 * math.pi * label / modes
    centres = 1.6 * torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    return centres + 0.12 * torch.randn(n, 2), label


def spirals(n):
    """Two spiral arms; the class is the arm."""
    label = torch.randint(0, 2, (n,))
    r = 0.25 + 1.6 * torch.sqrt(torch.rand(n))
    angle = 2.6 * r + math.pi * label
    x = torch.stack([r * torch.cos(angle), r * torch.sin(angle)], dim=1)
    return x + 0.05 * torch.randn(n, 2), label


DATASETS_2D = {"moons": (moons, 2), "ring": (ring, 8), "spirals": (spirals, 2)}  # name -> (generator, classes)


# ---------------------------------------------------------- coloured MNIST

PALETTE = torch.tensor([
    [0.90, 0.15, 0.15],  # red
    [0.15, 0.65, 0.25],  # green
    [0.15, 0.35, 0.90],  # blue
    [0.95, 0.85, 0.15],  # yellow
    [0.60, 0.25, 0.80],  # purple
    [0.95, 0.55, 0.10],  # orange
    [0.95, 0.95, 0.95],  # white
    [0.05, 0.05, 0.05],  # black
])

# (digit, digit colour) pairs that never occur in training. A text-conditioned
# model that still renders them has learned digit and colour as separate
# factors, not memorised their combinations.
HELD_OUT = [(0, 4), (3, 1), (5, 3), (7, 0), (8, 2)]  # purple 0, green 3, yellow 5, red 7, blue 8


def load_mnist(root="data", train=True):
    """MNIST digits as floats in [0, 1], padded to 32x32: (N, 1, 32, 32), and labels (N,)."""
    from torchvision.datasets import MNIST

    data = MNIST(root, train=train, download=True)
    digits = F.pad(data.data.float() / 255.0, (2, 2, 2, 2))
    return digits[:, None], data.targets


# [snippet:caption]
def caption(digit, colour, background, thick, generator=None):
    """A caption for one image. Parts are omitted at random, so that the model
    also learns from partial descriptions such as "blue seven" or "a digit"."""
    keep = lambda p: torch.rand((), generator=generator).item() < p
    words = []
    if keep(0.7):
        words.append("a")
    if keep(0.5):
        words.append("thick" if thick else "thin")
    if keep(0.7):
        words.append(COLOURS[colour])
    words.append(DIGITS[digit] if keep(0.85) else "digit")
    if keep(0.6):
        words += ["on", "a", COLOURS[background], "background"]
    return " ".join(words)
# [/snippet]


class ColouredMNIST:
    """Random batches of coloured digits, generated on the fly on `device`.

    Each image has four attributes: the digit, its colour, the background
    colour (always different from the digit colour) and the stroke (thin =
    original MNIST stroke, thick = dilated).
    """

    def __init__(self, root="data", train=True, device="cpu", held_out=HELD_OUT):
        digits, labels = load_mnist(root, train)
        self.digits, self.labels, self.device = digits.to(device), labels.to(device), device
        self.palette = PALETTE.to(device)
        self.held_out = held_out

    def attributes(self, n, generator=None):
        """Sample digit index, colours and stroke for n images."""
        rand = lambda high: torch.randint(0, high, (n,), generator=generator).to(self.device)
        index = rand(len(self.digits))
        label = self.labels[index]
        colour = rand(len(COLOURS))
        for digit, c in self.held_out:  # move held-out pairs to the next colour (which becomes twice as frequent)
            colour = torch.where((label == digit) & (colour == c), (colour + 1) % len(COLOURS), colour)
        background = (colour + 1 + rand(len(COLOURS) - 1)) % len(COLOURS)  # any other colour
        thick = rand(2).bool()
        return index, label, colour, background, thick

    # [snippet:render]
    def render(self, index, colour, background, thick, generator=None):
        """Compose images in [-1, 1], shape (n, 3, 32, 32), and the stroke masks (n, 1, 32, 32)."""
        stroke = self.digits[index]
        dilated = F.max_pool2d(stroke, 3, stride=1, padding=1)
        stroke = torch.where(thick[:, None, None, None], dilated, stroke)
        jitter = lambda: 0.04 * torch.randn(len(index), 3, generator=generator).to(self.device)
        fg = (self.palette[colour] + jitter()).clamp(0, 1)[:, :, None, None]
        bg = (self.palette[background] + jitter()).clamp(0, 1)[:, :, None, None]
        image = stroke * fg + (1 - stroke) * bg
        return 2 * image - 1, (stroke > 0.5).float()
    # [/snippet]

    def batch(self, n, generator=None):
        """A dict with image, label, caption tokens, sketch (stroke mask) and attributes."""
        index, label, colour, background, thick = self.attributes(n, generator)
        image, sketch = self.render(index, colour, background, thick, generator)
        captions = [caption(d, c, b, k, generator) for d, c, b, k in
                    zip(label.tolist(), colour.tolist(), background.tolist(), thick.tolist())]
        return {"image": image, "label": label, "tokens": tokenize(captions).to(self.device),
                "sketch": sketch, "captions": captions,
                "colour": colour, "background": background, "thick": thick}
