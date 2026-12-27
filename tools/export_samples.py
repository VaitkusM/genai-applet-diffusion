"""Export a few dataset images for the demos that need real data
(noising, SDEdit, inpainting, sketch examples).

    uv run python -m tools.export_samples

Writes site/data/samples.bin (N x 3 x 32 x 32, uint8), site/data/sketches.bin
(N x 32 x 32, uint8 0/1) and site/data/samples.json (labels and captions).
"""

import json
from pathlib import Path

import torch

from diffusion.data import ColouredMNIST
from diffusion.models.text_encoder import COLOURS, DIGITS

OUT = Path("site/data")
N = 40


def main():
    generator = torch.Generator().manual_seed(3)
    data = ColouredMNIST(train=False)
    index, label, colour, background, thick = data.attributes(4000, generator)
    # Four images of every digit, in digit order.
    keep = torch.cat([torch.nonzero(label == d)[: N // 10, 0] for d in range(10)])
    index, label, colour, background, thick = (v[keep] for v in (index, label, colour, background, thick))
    image, sketch = data.render(index, colour, background, thick, generator)
    ((image + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).numpy().tofile(OUT / "samples.bin")
    sketch.to(torch.uint8).numpy().tofile(OUT / "sketches.bin")
    captions = [f"a {'thick' if k else 'thin'} {COLOURS[c]} {DIGITS[d]} on a {COLOURS[b]} background"
                for d, c, b, k in zip(label.tolist(), colour.tolist(), background.tolist(), thick.tolist())]
    (OUT / "samples.json").write_text(json.dumps(dict(count=N, labels=label.tolist(), captions=captions), indent=1) + "\n")
    print(f"wrote {N} samples to {OUT}")


if __name__ == "__main__":
    main()
