# Shipped models: training and evaluation

Six image models are trained by `scripts/train_image.py`, exported to ONNX by `tools/export_models.py` and run in the browser. All numbers below were measured with `scripts/evaluate.py` on the weights in `site/models/`; rerun it after retraining and update this file.

## Data

Coloured MNIST, 32×32 RGB, generated on the fly by `diffusion/data.py`: an MNIST digit (thin or thick stroke) in one of eight colours on a background of a different colour, with a caption such as `a thick red seven on a blue background`. Five digit–colour pairs never occur in training (`HELD_OUT` in `diffusion/data.py`) and are used to test whether the text models compose attributes.

## Training

The same for all models (`diffusion/train.py`), except where the table says otherwise: Adam, learning rate 3e-4, batch 128, uniform time sampling, condition dropped with probability 0.1, EMA with decay 0.999 (the exported weights are the EMA). One seed (0). Times are for an Apple M4 (MPS).

| Model | Architecture | Condition | Schedule / prediction | Parameters | Steps | Time |
|---|---|---|---|---|---|---|
| `unet_label` | U-Net | label | linear / `v` | 2.03 M | 20 000 | 72 min |
| `unet_label_vp` | U-Net | label | cosine / `eps` | 2.03 M | 20 000 | 68 min |
| `dit_label` | DiT, patch 4 | label | linear / `v` | 1.87 M | 40 000, warm-up 2 000, learning rate 1e-3, logit-normal time sampling | 65 min |
| `unet_text` | U-Net + text encoder | caption, cross-attention | linear / `v` | 2.67 M | 20 000 | 84 min |
| `dit_text` | DiT + text encoder | caption, joint attention | linear / `v` | 2.29 M | 40 000, warm-up 2 000, learning rate 1e-3, logit-normal time sampling | 84 min |
| `unet_sketch` | U-Net, 4 input channels | sketch, concatenated | linear / `v` | 2.02 M | 20 000 | 76 min |

The text encoder (0.4 M parameters, included in the counts) is trained jointly with its network. Architecture sizes are in `diffusion/configs.py`.

Retrain everything with `scripts/train_all.sh` (about seven and a half hours), then `uv run python -m tools.export_models`.

A run can be paused and continued: `touch runs/<name>/PAUSE` (or Ctrl-C) saves `runs/<name>/checkpoint.pt` and stops after the current step; the same command with `--resume` continues. A checkpoint is also written every 1000 steps.

## Evaluation

Samples are generated with 30 DDIM steps (`eta = 0`) and judged by a small CNN digit classifier trained on the real coloured data (98.9 % on real test images). Digit and background colours are read from the pixels: the background is the median border colour, the digit colour the mean of the pixels that differ from it, each mapped to the nearest palette colour (99.9 % and 100 % correct on real images). `w` is the guidance scale; `w = 1` is the conditional model without guidance.

### Label models: fraction of samples classified as the requested digit (500 samples)

| Model | `w = 1` | `w = 2` | `w = 4` |
|---|---|---|---|
| `unet_label` | 0.900 | 0.992 | 1.000 |
| `unet_label_vp` | 0.844 | 0.974 | 0.996 |
| `dit_label` | 0.904 | 0.990 | 0.996 |
| `dit_label`, 150 000 steps, warm-up 2 000, otherwise common settings (not shipped) | 0.902 | 0.994 | 1.000 |
| `dit_label`, 40 000 steps, common settings (not shipped) | 0.718 | 0.974 | 0.990 |

### Text models (400 prompts per row)

| Model | Digit–colour pairs | `w` | Digit | Digit colour | Background colour |
|---|---|---|---|---|---|
| `unet_text` | seen in training | 1 | 0.945 | 0.990 | 1.000 |
| | | 3 | 1.000 | 1.000 | 1.000 |
| | | 5 | 1.000 | 1.000 | 1.000 |
| `unet_text` | held out | 1 | 0.928 | 0.980 | 1.000 |
| | | 3 | 1.000 | 1.000 | 1.000 |
| | | 5 | 1.000 | 1.000 | 1.000 |
| `dit_text` | seen in training | 1 | 0.902 | 0.988 | 1.000 |
| | | 3 | 0.998 | 1.000 | 1.000 |
| | | 5 | 1.000 | 1.000 | 1.000 |
| `dit_text` | held out | 1 | 0.892 | 0.988 | 0.998 |
| | | 3 | 0.998 | 1.000 | 1.000 |
| | | 5 | 1.000 | 1.000 | 1.000 |
| `dit_text`, first version (not shipped) | seen in training | 1 | 0.385 | 0.990 | 1.000 |
| | | 3 | 0.805 | 1.000 | 1.000 |
| | | 5 | 0.855 | 1.000 | 1.000 |
| `dit_text`, first version (not shipped) | held out | 1 | 0.460 | 0.988 | 1.000 |
| | | 3 | 0.860 | 1.000 | 1.000 |
| | | 5 | 0.925 | 1.000 | 1.000 |

### Sketch model (400 test sketches)

IoU is the overlap between the generated stroke and the given sketch (1.000 for real images by construction).

| Model | `w` | IoU | Digit |
|---|---|---|---|
| `unet_sketch` | 1 | 0.962 | 0.990 |
| `unet_sketch` | 2 | 0.996 | 0.993 |

## What the numbers say, and what they do not

- **Guidance.** Every model follows its condition better with guidance; for the U-Nets `w = 2`–`3` is enough to reach the ceiling of the classifier.
- **Composition.** Both text models render held-out digit–colour pairs as well as seen ones.
- **With the U-Net's settings the DiT needs far more training.** With learning rate 3e-4 and uniform time sampling, `dit_label` was clearly behind `unet_label` after 40 000 steps and its loss was still falling; after 150 000 steps (with a 2 000-step warm-up) it matched the U-Net. The U-Net's loss is flat after about 5 000 steps.
- **Learning rate and time sampling matter more for the DiT than the step count.** Both shipped DiTs are trained for 40 000 steps with learning rate 1e-3, a 2 000-step warm-up and logit-normal time sampling (`--lr 1e-3 --warmup 2000 --time-sampling logit_normal`). With these, `dit_label` matches its 150 000-step predecessor and `unet_label` within what another seed could change, and `dit_text` matches `unet_text` from `w = 3`; the first `dit_text` (40 000 steps with the common settings) drew the right colours but often the wrong digit. In a 10 000-step test on `dit_label` (digit accuracy at `w = 2`): 0.22 with the common settings, 0.69 with learning rate 1e-3, 0.94 with learning rate 1e-3 and logit-normal time sampling. One seed each; the three changes were not separated in the full runs, and the U-Nets were not retrained with these settings.
- **`eps`-prediction and the start time.** `unet_label_vp` was first sampled from `t = 0.99` and scored 0.690 / 0.852 / 0.898. Recovering `x_0` from `eps` divides by `alpha_t` (0.016 at `t = 0.99` for the cosine schedule), which amplifies the error of the first steps. From `t = 0.98` the same weights give the numbers above; `T_START` in `diffusion/samplers.py` is set accordingly.
- **Limits.** One training run per model, no confidence intervals: differences of a few percent are within what another seed could change. The metrics measure whether the condition is followed, not sample quality or diversity; no FID was computed.

## Browser

ONNX opset 17, float32, 7.6–9.3 MB per network and 1.6 MB per text encoder (52 MB in total). `tests/test_onnx_browser.py` compares ONNX Runtime Web with PyTorch on fixed inputs (maximum difference about 1e-5). One network evaluation of a single image takes about 35 ms (U-Net) and 10 ms (DiT) with the single-threaded WASM backend, and about 4 ms for the U-Net with WebGPU, measured in Chrome on an Apple M4.

The 2D models in `site/models/toy2d/` are pre-trained MLPs (`scripts/train_2d.py`) used by demos that do not train live.
