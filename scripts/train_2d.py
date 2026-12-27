"""Train the 2D models that the applet ships as defaults and export their weights.

    uv run python scripts/train_2d.py

For every dataset and for two (schedule, prediction type) pairs this writes
site/models/toy2d/<name>.bin (float32: per layer W (out, in) then b) and a
manifest. The browser can also train these models itself; the shipped
weights only make the sampling demos start instantly.
"""

import json
from pathlib import Path

import numpy as np
import torch

from diffusion.data import DATASETS_2D
from diffusion.models.mlp import MLP
from diffusion.paths import get_schedule
from diffusion.train import train

VARIANTS = [("linear", "v"), ("cosine", "eps")]
OUT = Path("site/models/toy2d")


def export_weights(model, path):
    flat = [p.detach().numpy().ravel() for layer in model.layers for p in (layer.weight, layer.bias)]
    np.concatenate(flat).astype("<f4").tofile(path)


def main(steps=12000, batch=512):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for dataset, (generate, classes) in DATASETS_2D.items():
        for schedule, pred_type in VARIANTS:
            torch.manual_seed(0)
            name = f"{dataset}_{schedule}_{pred_type}"
            print(name)
            model = MLP(num_classes=classes)
            ema = train(model, lambda: generate(batch), get_schedule(schedule), pred_type, steps,
                        lr=2e-3, null=classes, p_drop=0.1, log_every=4000)
            export_weights(ema, OUT / f"{name}.bin")
            manifest[name] = dict(file=f"{name}.bin", dataset=dataset, schedule=schedule, pred_type=pred_type,
                                  num_classes=classes, hidden=128, layers=3)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
