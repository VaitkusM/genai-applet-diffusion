"""Train one of the image models in diffusion/configs.py on coloured MNIST.

    uv run python -m scripts.train_image unet_label --steps 30000

Writes runs/<name>/ema.pt (the averaged weights) and runs/<name>/samples.png.

A run can be paused and continued. The state is saved to
runs/<name>/checkpoint.pt every --save-every steps and when the run is paused:

    touch runs/unet_label/PAUSE                                           # pause (or Ctrl-C)
    uv run python -m scripts.train_image unet_label --steps 30000 --resume   # continue

The continued run draws different random numbers than an uninterrupted one
would have, so the two are equivalent but not identical.
"""

import argparse
import signal
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion.configs import BATCH_KEY, CONFIGS, NULL, build_model
from diffusion.data import ColouredMNIST
from diffusion.paths import get_schedule
from diffusion.samplers import sample
from diffusion.train import EMA, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CONFIGS)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-sampling", default="uniform", choices=["uniform", "logit_normal"])
    parser.add_argument("--warmup", type=int, default=0, help="steps over which the learning rate rises linearly from 0")
    parser.add_argument("--save-every", type=int, default=1000, help="steps between checkpoints")
    parser.add_argument("--resume", action="store_true", help="continue from runs/<name>/checkpoint.pt")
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

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, pause = out / "checkpoint.pt", out / "PAUSE"

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / max(1, args.warmup)))
    ema, first_step, minutes = EMA(model), 1, 0.0
    if args.resume:
        state = torch.load(checkpoint, map_location=args.device)
        model.load_state_dict(state["model"])
        ema.model.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        warmup.load_state_dict(state["warmup"])
        first_step, minutes = state["step"] + 1, state["minutes"]
        print(f"resumed after step {state['step']}", flush=True)
    elif checkpoint.exists():
        parser.error(f"{checkpoint} exists: pass --resume to continue that run, or delete the file to start again")
    pause.unlink(missing_ok=True)

    start, stop = time.time(), []
    for sig in (signal.SIGINT, signal.SIGTERM):  # finish the current step, save, exit
        signal.signal(sig, lambda *_: stop.append(True))

    def save(step):
        state = dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(), warmup=warmup.state_dict(),
                     step=step, minutes=minutes + (time.time() - start) / 60)
        torch.save(state, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)  # never leaves a half-written checkpoint

    def after_step(step):
        warmup.step()
        paused = bool(stop) or pause.exists()
        if paused or step % args.save_every == 0:
            save(step)
        if paused and step < args.steps:
            print(f"paused after step {step}; continue with --resume", flush=True)
            stop.append(True)
        return paused

    ema_model = train(model, batches, schedule, pred_type, args.steps, null=null, time_sampling=args.time_sampling,
                      opt=opt, ema=ema, first_step=first_step, after_step=after_step)
    pause.unlink(missing_ok=True)
    if stop:
        return
    print(f"trained in {minutes + (time.time() - start) / 60:.1f} min")
    torch.save(ema_model.state_dict(), out / "ema.pt")
    checkpoint.unlink(missing_ok=True)

    batch = data.batch(64)
    x = sample(ema_model, schedule, pred_type, torch.randn_like(batch["image"]), steps=50,
               cond=batch[cond_key], null=null, guidance=2.0)
    save_image((x.clamp(-1, 1) + 1) / 2, out / "samples.png", nrow=8, padding=1)
    if cfg["cond"] == "text":
        (out / "samples.txt").write_text("\n".join(batch["captions"]))


if __name__ == "__main__":
    main()
