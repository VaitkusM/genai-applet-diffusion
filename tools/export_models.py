"""Export the trained image models to ONNX for the browser.

    uv run python -m tools.export_models            # every model that has runs/<name>/ema.pt
    uv run python -m tools.export_models --random   # untrained weights (to test the pipeline)

Writes site/models/<name>.onnx (text models: also <name>_encoder.onnx),
site/models/manifest.json (what the browser needs to know about each model)
and tests/fixtures/onnx_parity.json (inputs and PyTorch outputs, against which
the browser runtime is tested). Every exported file is checked against
PyTorch with ONNX Runtime before it is accepted.
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from torch import nn

from diffusion.configs import CONFIGS, NULL, build_model
from diffusion.models.text_encoder import DIGITS, MAX_TOKENS, VOCAB

OUT = Path("site/models")
FIXTURE = Path("tests/fixtures/onnx_parity.json")
OPSET = 17


class TextNetwork(nn.Module):
    """The image network of a text-conditioned model, with the text already
    encoded. Also returns, for visualisation, how much every image position
    attends to every text token: (B, positions, tokens), averaged over heads
    and over the blocks listed in `attention_modules`."""

    def __init__(self, network, attention_modules, select):
        super().__init__()
        self.network, self.attention_modules, self.select = network, attention_modules, select

    def forward(self, x, t, context):
        out = self.network(x, t, context=context)
        maps = [self.select(m.weights).mean(dim=1) for m in self.attention_modules]
        return out, torch.stack(maps).mean(dim=0)


class TextEncoderDetails(nn.Module):
    """The text encoder. Besides the context vectors it returns, for
    visualisation, the self-attention weights of every block,
    (B, depth, heads, L, L), and the vectors that enter the first block
    (token embedding + position embedding), (B, L, dim)."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, tokens):
        context = self.encoder(tokens)
        attention = torch.stack([block.attn.weights for block in self.encoder.blocks], dim=1)
        embedded = self.encoder.token(tokens) + self.encoder.position
        return context, attention, embedded


def export_parts(name, model):
    """Split a model into the graphs to export: a list of (file stem, module, inputs dict, output names)."""
    cond = CONFIGS[name]["cond"]
    x, t = torch.randn(2, 3, 32, 32), torch.rand(2)
    if cond == "label":
        return [(name, model, dict(x=x, t=t, label=torch.tensor([3, 10])), ["out"])]
    if cond == "sketch":
        return [(name, model, dict(x=x, t=t, image=(torch.rand(2, 1, 32, 32) > 0.8).float()), ["out"])]
    tokens = torch.randint(0, len(VOCAB), (2, MAX_TOKENS))
    network = model.network
    if CONFIGS[name]["arch"] == "unet":  # cross-attention at 16x16: second encoder level, second decoder level
        modules = [network.down[1][1].cross_attn, network.up[1][1].cross_attn]
        select = lambda w: w  # (B, heads, 256, 8)
    else:  # joint attention: the image -> text part of every block's attention matrix
        modules = [block.attn for block in network.blocks]
        n = network.num_patches
        select = lambda w: w[:, :, :n, n:]  # (B, heads, 64, 8)
    context = model.encoder(tokens).detach()
    return [(f"{name}_encoder", TextEncoderDetails(model.encoder), dict(tokens=tokens), ["context", "attention", "embedded"]),
            (name, TextNetwork(network, modules, select), dict(x=x, t=t, context=context), ["out", "attention"])]


def export_graph(path, module, inputs, output_names):
    """Export one graph with a dynamic batch axis and compare it with PyTorch on a batch of another size."""
    torch.onnx.export(module, tuple(inputs.values()), str(path), input_names=list(inputs), output_names=output_names,
                      dynamic_axes={k: {0: "batch"} for k in list(inputs) + output_names},
                      opset_version=OPSET, dynamo=False)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {k: torch.cat([v, v[:1]]) for k, v in inputs.items()}  # batch of 3: the batch axis must be dynamic
    with torch.no_grad():
        expected = module(*feed.values())
    expected = expected if isinstance(expected, tuple) else (expected,)
    got = session.run(None, {k: v.numpy() for k, v in feed.items()})
    error = max(float(np.abs(g - e.numpy()).max()) for g, e in zip(got, expected))
    assert error < 2e-4, f"{path}: ONNX Runtime differs from PyTorch by {error}"
    return error, feed, expected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, fixture = {}, {}
    for name, cfg in CONFIGS.items():
        weights = Path("runs") / name / "ema.pt"
        if "--random" not in sys.argv and not weights.exists():
            print(f"{name}: no {weights}, skipped")
            continue
        torch.manual_seed(0)
        model = build_model(name).eval().requires_grad_(False)
        if "--random" in sys.argv:
            for p in model.parameters():  # zero-initialised layers would make the comparison vacuous
                if p.abs().max() == 0:
                    nn.init.normal_(p, std=0.02)
        else:
            model.load_state_dict(torch.load(weights, map_location="cpu"))
        files, fixture[name] = {}, {}
        for stem, module, inputs, output_names in export_parts(name, model):
            path = OUT / f"{stem}.onnx"
            error, feed, expected = export_graph(path, module, inputs, output_names)
            role = "encoder" if stem.endswith("_encoder") else "network"
            files[role] = path.name
            fixture[name][role] = dict(
                inputs={k: dict(shape=list(v.shape), data=v.flatten().tolist()) for k, v in feed.items()},
                outputs={k: dict(shape=list(v.shape), data=v.flatten().tolist()) for k, v in zip(output_names, expected)})
            print(f"{path}  {path.stat().st_size / 1e6:.1f} MB  max |onnx - torch| = {error:.1e}")
        manifest[name] = dict(
            **cfg, files=files, null=NULL[cfg["cond"]],
            parameters=sum(p.numel() for p in model.parameters()))
    meta = dict(image_size=32, channels=3, num_classes=10, vocab=VOCAB, digits=DIGITS, max_tokens=MAX_TOKENS)
    (OUT / "manifest.json").write_text(json.dumps(dict(meta=meta, models=manifest), indent=1) + "\n")
    FIXTURE.write_text(json.dumps(fixture))
    print(f"wrote {OUT / 'manifest.json'} and {FIXTURE}")


if __name__ == "__main__":
    main()
