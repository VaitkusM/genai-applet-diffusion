# Architecture

## Overview

```
diffusion/ (PyTorch)  ──train──▶  runs/<name>/ema.pt  ──tools.export_models──▶  site/models/*.onnx
      │                                                                              │
      ├─ tools.build_snippets ──▶ site/data/snippets.json ──▶ <gd-code> listings      ▼
      │                                                                     site/js/core/onnx.js
      └─ mirrored by hand in site/js/core/*.js  ◀── checked by tests/test_js_parity.py
```

There are two code bases that must agree: the Python package, which defines the method and trains the models, and the JavaScript in `site/js/core`, which re-implements the parts that run in the browser (schedules, samplers, the 2D MLP and its training). Three mechanisms keep them honest:

1. **Listings are extracted, not copied.** `tools/build_snippets.py` cuts the regions marked `# [snippet:name]` … `# [/snippet]` out of `diffusion/` into `site/data/snippets.json`. `tests/test_site.py` fails if that file is stale.
2. **Parity tests.** `tools/make_fixtures.py` computes reference values with the Python package; `tests/test_js_parity.py` runs the JavaScript in headless Chromium and compares (schedules, conversions, MLP forward/backward, Adam, both samplers).
3. **Model tests.** `tools/export_models.py` checks every ONNX file against PyTorch and stores inputs and outputs; `tests/test_onnx_browser.py` checks that ONNX Runtime Web reproduces them in the browser.

## Formulation

One forward process for everything: `x_t = alpha_t x_0 + sigma_t eps`, `t ∈ [0, 1]`, data at `t = 0`, noise at `t = 1`.

- A **schedule** provides `alpha`, `sigma` and their derivatives (`diffusion/paths.py`: `Linear`, `Cosine`, `LinearBeta`).
- A model predicts one of `eps`, `x0`, `v`; `paths.to_x0_eps` converts any prediction to the pair `(x0, eps)`, and the samplers work on that pair. Adding a schedule or a prediction type therefore touches `paths.py` only (and its mirror `paths.js`).
- Every model is called as `model(x_t, t, cond)`. `cond` is a tensor whose first axis is the batch: class indices, token ids, or an image. The null condition is a scalar fill value (`configs.NULL`), which lets `train.drop_condition` and `samplers.guided` treat all modalities alike.

## Python package

| File | Content |
|---|---|
| `paths.py` | schedules, `add_noise`, `target`, `to_x0_eps`, `to_velocity`, `log_snr` |
| `train.py` | `sample_time`, `drop_condition`, `diffusion_loss`, `EMA`, `train` |
| `samplers.py` | `guided` (CFG), `step` (DDIM/DDPM step with `eta`), `sample`, `sample_heun`, `sdedit`, `inpaint` |
| `models/embed.py` | sinusoidal time embedding, label embedding with null class |
| `models/attention.py` | multi-head attention used for self-, cross- and joint attention |
| `models/unet.py` | `ResBlock`, `AttnBlock`, `UNet`, `ImageConditioned` (channel concatenation) |
| `models/dit.py` | `patchify`, `DiTBlock` (AdaLN-Zero), `DiT` (text by cross- or joint attention) |
| `models/text_encoder.py` | vocabulary, `tokenize`, `TextEncoder`, `TextConditioned` |
| `models/mlp.py` | the 2D model |
| `models/basics.py` | reference implementations shown in the building-block sections (`conv2d`, `layer_norm`, `adaptive_layer_norm`); not used by the models |
| `data.py` | 2D datasets; `ColouredMNIST` with captions and held-out combinations |
| `configs.py` | the six shipped image models and how to build them |

## Website

No framework and no build step: ES modules, one stylesheet, two custom elements.

| Path | Role |
|---|---|
| `index.html`, `js/main.js` | course page: the two block diagrams, the navigation bar and the panel; loads `content/<lang>/<topic>.html` when a block is selected and keeps visited panels (hidden) so that demos keep their state |
| `js/pipeline.js` | the diagrams as data (`PIPELINES`: blocks with positions and topics, wires as point lists) and their rendering. Besides the two page diagrams it holds the schematics shown inside topics by the `diagram` demo (`controlnet`, `imageprompt`) |
| `js/pipeline-art.js` | the picture inside each block (`ART`, keyed by block id): dataset thumbnails and small SVG glyphs |
| `js/math.js` | KaTeX with the page's macros |
| `embed.html`, `js/embed.js` | one demo, for iframes; reports its height with `postMessage` |
| `gallery.html`, `js/gallery.js` | all demos with options and embed code |
| `js/demo.js` | `<gd-demo>` (lazy mounting, options from attributes) and `<gd-code>` (listing with highlighting); the registry `DEMOS` |
| `js/demos/*.js` | one module per demo; `image-common.js` is shared by the image demos |
| `js/core/paths.js`, `samplers.js`, `mlp.js`, `train2d.js`, `data2d.js` | mirrors of the Python package |
| `js/core/toy2d.js` | pretrained 2D models, trajectory helper |
| `js/core/rng.js`, `fetch.js` | seeded random numbers; downloads that fail loudly and caches that retry |
| `js/core/onnx.js`, `imagegen.js`, `image.js`, `tokenizer.js` | image models: loading, sampling, drawing, tokenizing |
| `js/plot.js`, `ui.js`, `theme.js`, `i18n.js` | canvas plots, form controls, colours, translation |
| `js/strings/{en,hu}.js` | all UI text |
| `content/{en,hu}/*.html` | one file per topic (`TOPICS` in `js/main.js`), plus `lead.html` for the page title |
| `models/`, `data/` | exported networks, 2D weights, dataset examples, listings |
| `vendor/` | KaTeX, highlight.js, ONNX Runtime Web (pinned by `tools/fetch_vendor.sh`) |

In the browser a model is a function `model(x, t, cond)` on flat `Float32Array`s that may return a promise. The samplers in `js/core/samplers.js` are async generators that yield after every step; demos draw intermediate states from these. The 2D demos cancel a run with a version counter that is checked after every `await`; the image demos use the job runner in `demos/image-common.js`, which passes each job a `signal` and runs at most one job per demo. A job copies the settings it needs when it starts, because the controls stay live while it runs. Image models run in ONNX Runtime Web, on WebGPU where available and on single-threaded WebAssembly otherwise (static hosts cannot enable WebAssembly threads).

## How to …

**Add or move a block.** Blocks are entries of `PIPELINES` in `js/pipeline.js`: an id, a position in a 1000-unit-wide drawing, and the topic it opens. Add the strings `block.<id>` and `block.<id>.sub` (TeX between `$…$`) in both languages. Several blocks can open the same topic. The picture of a block is the entry with the same id in `ART` in `js/pipeline-art.js`. A schematic inside a topic is another entry of `PIPELINES` whose blocks have no topic, placed with `<gd-demo name="diagram" diagram="<name>">`.

**Add a topic.** Add its id to `TOPICS` in `js/main.js` (the order is the reading order of the navigation bar and of `?view=all`), write `content/en/<id>.html` and `content/hu/<id>.html` (start with an `<h2>`; then text, `<gd-demo>`, `<gd-code>`), add `topic.<id>` to both string files, and point a block at it. Refer to other topics with `<a href="#id">`; do not write "the previous section", since topics are read in any order.

**Add a demo.** Create `site/js/demos/<name>.js` exporting `{ options, mount(body, options) }` (copy `noising.js`), add one line to `DEMOS` in `js/demo.js`, add `demo.<name>.title` and the other strings to both string files, and place `<gd-demo name="<name>">` in a topic file of both languages. Give numeric options `min`/`max` (and `integer`), so that values from a URL cannot put the demo into an invalid state. Register theme redraws with `onTheme(draw, body)`. `tests/test_site.py` then opens the demo in both languages and fails on any console error.

**Add a listing.** Mark the code in `diffusion/` with `# [snippet:name]` / `# [/snippet]`, run `uv run python -m tools.build_snippets`, and use `<gd-code snippet="name">` in both languages.

**Change the mathematics.** Edit `diffusion/` and the mirror in `site/js/core/`, extend the unit tests, regenerate fixtures with `uv run python -m tools.make_fixtures`, run the tests.

**Add or retrain an image model.** Add a line to `CONFIGS` in `diffusion/configs.py` (and a branch in `build_model` if it is a new kind), train with `scripts.train_image`, check with `scripts.evaluate`, export with `tools.export_models`. The export writes the manifest that the browser reads; a new conditioning type also needs a case in `tools/export_models.py::export_parts`, in `js/core/onnx.js::predict` and in `js/core/imagegen.js::nullCondition`. Demos name the models they use (for example `MODELS` in `demos/sampling-image.js`); add the new name there.

**Add a language.** Add `site/content/<lang>/`, `site/js/strings/<lang>.js`, and the language to `LANGUAGES` in `js/i18n.js` and in `tests/test_site.py`.

**Update a vendored library.** Change the version in `tools/fetch_vendor.sh`, run it, run the tests.

## Design decisions

- **No build step, no framework.** The site must stay usable and editable for years without a toolchain; its code is a few thousand lines.
- **Python as the only toolchain.** Training, export, tests (including the browser tests, via Playwright) run through `uv`.
- **Hand-written MLP in JavaScript** for the 2D demos, so that training in the browser is the same algorithm as in the listing and has no dependency.
- **Small models at 32×32 pixels.** They train in about an hour each on a laptop and run in a browser without a GPU, while having the same structure as production models.
- **Text encoder trained from scratch** on a 24-word grammar: a pretrained CLIP or T5 would be hundreds of megabytes in the browser. The text states the difference.
