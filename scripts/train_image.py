"""Train one of the image models in diffusion/configs.py on coloured MNIST.

    uv run python scripts/train_image.py unet_label --steps 30000

Writes runs/<name>/ema.pt (the averaged weights) and runs/<name>/samples.png.
"""

import argparse
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion.configs import BATCH_KEY, CONFIGS, NULL, build_model
from diffusion.data import ColouredMNIST
from diffusion.paths import get_schedule
from diffusion.samplers import sample
from diffusion.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CONFIGS)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = CONFIGS[args.name]
    schedule, pred_type, cond_key, null = get_schedule(cfg["schedule"]), cfg["pred_type"], BATCH_KEY[cfg["cond"]], NULL[cfg["cond"]]
    data = ColouredMNIST(device=args.device)
    model = build_model(args.name).to(args.device)
    print(f"{args.name}: {sum(p.numel() for p in model.parameters()):,} parameters on {args.device}")

    def batches():
        batch = data.batch(args.batch)
        return batch["image"], batch[cond_key]

    start = time.time()
    ema_model = train(model, batches, schedule, pred_type, args.steps, lr=args.lr, null=null)
    print(f"trained in {(time.time() - start) / 60:.1f} min")

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ema_model.state_dict(), out / "ema.pt")

    batch = data.batch(64)
    x = sample(ema_model, schedule, pred_type, torch.randn_like(batch["image"]), steps=50,
               cond=batch[cond_key], null=null, guidance=2.0)
    save_image((x.clamp(-1, 1) + 1) / 2, out / "samples.png", nrow=8, padding=1)
    if cfg["cond"] == "text":
        (out / "samples.txt").write_text("\n".join(batch["captions"]))


if __name__ == "__main__":
    main()
