"""Measure whether the trained image models follow their conditions.

    uv run python -m scripts.evaluate              # every model with runs/<name>/ema.pt
    uv run python -m scripts.evaluate unet_text

Label models: accuracy of an independent digit classifier on generated
images. Text models: digit accuracy and, measured from the pixels, accuracy
of digit colour and background colour, separately for the (digit, colour)
pairs held out from training. Sketch model: overlap of the generated stroke
with the given sketch. Results go to runs/eval.json and are printed as a
Markdown table (copied into docs/MODELS.md).
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from diffusion.configs import BATCH_KEY, CONFIGS, NULL, build_model
from diffusion.data import HELD_OUT, PALETTE, ColouredMNIST
from diffusion.models.text_encoder import COLOURS, DIGITS, tokenize
from diffusion.paths import get_schedule
from diffusion.samplers import sample

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
STEPS = 30


def classifier(data):
    """A small CNN digit classifier for coloured MNIST, trained once and cached in runs/classifier.pt."""
    net = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10)).to(DEVICE)
    path = Path("runs/classifier.pt")
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=DEVICE))
        return net.eval()
    steps = 8000
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        batch = data.batch(256)
        loss = F.cross_entropy(net(batch["image"]), batch["label"])
        opt.zero_grad(); loss.backward(); opt.step(); decay.step()
    torch.save(net.state_dict(), path)
    return net.eval()


def colours_of(images):
    """Estimate (digit colour, background colour) palette indices and the stroke mask from pixels.

    The background is the median border pixel; the stroke is everything far from it.
    """
    x = (images.clamp(-1, 1) + 1) / 2
    border = torch.cat([x[:, :, 0, :], x[:, :, -1, :], x[:, :, :, 0], x[:, :, :, -1]], dim=2)
    bg = border.median(dim=2).values  # (B, 3)
    distance = (x - bg[:, :, None, None]).norm(dim=1)  # (B, 32, 32)
    mask = distance > 0.5 * distance.flatten(1).max(dim=1).values[:, None, None]
    fg = (x * mask[:, None]).sum(dim=(2, 3)) / mask.sum(dim=(1, 2)).clamp(min=1)[:, None]
    nearest = lambda c: (c[:, None, :] - PALETTE.to(c.device)[None]).norm(dim=2).argmin(dim=1)
    return nearest(fg), nearest(bg), mask.float()


@torch.no_grad()
def evaluate(name, data, net):
    cfg = CONFIGS[name]
    model = build_model(name).to(DEVICE).eval()
    model.load_state_dict(torch.load(Path("runs") / name / "ema.pt", map_location=DEVICE))
    schedule, pred_type, null = get_schedule(cfg["schedule"]), cfg["pred_type"], NULL[cfg["cond"]]
    generator = torch.Generator().manual_seed(0)
    rows = []

    def run(cond, guidance, n):
        x = torch.randn(n, 3, 32, 32, generator=generator).to(DEVICE)
        return sample(model, schedule, pred_type, x, STEPS, cond=cond, null=null, guidance=guidance)

    if cfg["cond"] == "label":
        labels = torch.arange(10).repeat(50).to(DEVICE)
        for w in (1.0, 2.0, 4.0):
            images = run(labels, w, len(labels))
            rows.append(dict(model=name, guidance=w, digit=(net(images).argmax(1) == labels).float().mean().item()))

    elif cfg["cond"] == "text":
        def prompts(pairs, n):
            digit, colour = (torch.tensor(v)[torch.randint(0, len(pairs), (n,), generator=generator)] for v in zip(*pairs))
            background = (colour + 1 + torch.randint(0, len(COLOURS) - 1, (n,), generator=generator)) % len(COLOURS)
            captions = [f"a {COLOURS[c]} {DIGITS[d]} on a {COLOURS[b]} background" for d, c, b in zip(digit.tolist(), colour.tolist(), background.tolist())]
            return tokenize(captions).to(DEVICE), digit.to(DEVICE), colour.to(DEVICE), background.to(DEVICE)

        seen = [(d, c) for d in range(10) for c in range(len(COLOURS)) if (d, c) not in HELD_OUT]
        for subset, pairs in (("seen", seen), ("held out", HELD_OUT)):
            for w in (1.0, 3.0, 5.0):
                tokens, digit, colour, background = prompts(pairs, 400)
                images = run(tokens, w, 400)
                fg, bg, _ = colours_of(images)
                rows.append(dict(model=name, pairs=subset, guidance=w,
                                 digit=(net(images).argmax(1) == digit).float().mean().item(),
                                 colour=(fg == colour).float().mean().item(),
                                 background=(bg == background).float().mean().item()))

    else:  # sketch: intersection over union of the generated stroke with the given one
        batch = data.batch(400, generator)
        for w in (1.0, 2.0):
            images = run(batch["sketch"], w, 400)
            _, _, mask = colours_of(images)
            sketch = batch["sketch"][:, 0]
            iou = ((mask * sketch).sum(dim=(1, 2)) / ((mask + sketch) > 0).float().sum(dim=(1, 2))).mean().item()
            rows.append(dict(model=name, guidance=w, iou=iou, digit=(net(images).argmax(1) == batch["label"]).float().mean().item()))
    return rows


def main():
    names = sys.argv[1:] or [n for n in CONFIGS if (Path("runs") / n / "ema.pt").exists()]
    data = ColouredMNIST(train=False, device=DEVICE)
    net = classifier(ColouredMNIST(train=True, device=DEVICE))

    # Reference values on real test data: the ceiling for the numbers below.
    batch = data.batch(2000, torch.Generator().manual_seed(1))
    fg, bg, mask = colours_of(batch["image"])
    reference = dict(model="real test data", digit=(net(batch["image"]).argmax(1) == batch["label"]).float().mean().item(),
                     colour=(fg == batch["colour"]).float().mean().item(), background=(bg == batch["background"]).float().mean().item(),
                     iou=((mask * batch["sketch"][:, 0]).sum(dim=(1, 2)) / ((mask + batch["sketch"][:, 0]) > 0).float().sum(dim=(1, 2))).mean().item())
    rows = [reference]
    for name in names:
        rows += evaluate(name, data, net)
        print(f"evaluated {name}", flush=True)

    path = Path("runs/eval.json")
    previous = {json.dumps({k: r[k] for k in ("model", "pairs", "guidance") if k in r}): r
                for r in (json.loads(path.read_text()) if path.exists() else [])}
    previous.update({json.dumps({k: r[k] for k in ("model", "pairs", "guidance") if k in r}): r for r in rows})
    path.write_text(json.dumps(list(previous.values()), indent=1))

    columns = ["model", "pairs", "guidance", "digit", "colour", "background", "iou"]
    print("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns))
    for r in previous.values():
        print("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r.get(c), float) and c != "guidance" else str(r.get(c, "")) for c in columns) + " |")


if __name__ == "__main__":
    main()
