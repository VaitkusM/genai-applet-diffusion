# Diffusion and flow matching: a teaching applet

An interactive introduction to diffusion and flow-matching generative models for a university course on generative AI, in English and Hungarian.

**Live page:** https://vaitkusm.github.io/genai-applet-diffusion/ · **Demo gallery with embed code:** https://vaitkusm.github.io/genai-applet-diffusion/gallery.html

It consists of

- a small PyTorch package, `diffusion/`: noise schedules, the training loss, samplers, classifier-free guidance, a U-Net, a DiT, a text encoder, and conditioning on labels, text and images. It is written to be read; every code listing on the page is cut from it.
- a static website, `site/`. The page is two block diagrams, one training step and the sampling loop. Selecting a block opens its explanation, a live illustration and the code of that block. Illustrations on 2D point sets train and sample a small MLP in the browser; those on images run the networks trained with `diffusion/` on coloured MNIST (32×32, with generated captions), exported to ONNX.

Topics: noising paths and schedules · training targets (ε, x₀, velocity) · deterministic and stochastic sampling · label conditioning and classifier-free guidance · U-Net and DiT · text conditioning (cross-attention, joint attention) · image conditioning (concatenation, SDEdit, inpainting).

## Run locally

The site is plain HTML, CSS and ES modules. There is no build step.

```sh
git clone https://github.com/VaitkusM/genai-applet-diffusion
cd genai-applet-diffusion
python3 -m http.server -d site 8000      # then open http://localhost:8000
```

Any static file server works. Opening `index.html` from the file system does not, because browsers do not load ES modules from `file://`.

URL parameters of every page: `lang=en|hu`, `theme=light|dark`, `present=1` (larger type for projection), `backend=wasm` (do not use WebGPU). The course page also takes `view=all` (all blocks below each other, for reading and printing), and its address carries the open block, for example `index.html?lang=hu#guidance`.

## Embed a demo in another page

Each demo is available on its own at `embed.html?demo=<name>`. Options of the demo are further query parameters. The [gallery](https://vaitkusm.github.io/genai-applet-diffusion/gallery.html) lists all demos, their options and the HTML to copy.

```html
<iframe src="https://vaitkusm.github.io/genai-applet-diffusion/embed.html?demo=sampling-2d&dataset=spirals&steps=10&lang=en"
        title="Sampling" loading="lazy" style="width:100%;height:600px;border:0"></iframe>
```

To let the iframes take the height of their content, add once to the host page:

```html
<script>
  addEventListener('message', (event) => {
    if (event.data?.type !== 'gd-height') return;
    for (const frame of document.querySelectorAll('iframe'))
      if (frame.contentWindow === event.source) frame.style.height = event.data.height + 'px';
  });
</script>
```

If the host page is served from the same site (for example your own copy of `site/`), demos can also be placed directly, without an iframe:

```html
<link rel="stylesheet" href="css/site.css">
<script type="module" src="js/demo.js"></script>
<gd-demo name="guidance-2d" dataset="ring" guidance="4"></gd-demo>
```

## Host your own copy

Fork the repository and enable GitHub Pages with source "GitHub Actions" (Settings → Pages). The workflow `.github/workflows/pages.yml` publishes `site/` on every push to `main`. Any other static host works the same way: upload `site/`.

## Python package, training and tests

Requires [uv](https://docs.astral.sh/uv/). All commands run from the repository root.

```sh
uv sync --group dev
uv run playwright install chromium        # once, for the browser tests
uv run pytest                             # all tests; -m "not browser" skips the browser

uv run python -m scripts.train_2d                    # 2D models (a few minutes on a CPU)
uv run python -m scripts.train_image unet_label      # one image model (about an hour on an Apple M4)
./scripts/train_all.sh                               # all six image models
uv run python -m scripts.evaluate                    # condition-following metrics -> docs/MODELS.md
uv run python -m tools.export_models                 # runs/*/ema.pt -> site/models/*.onnx
```

The first training run downloads MNIST into `data/`. Trained weights are written to `runs/`; neither directory is tracked by git. The exported models in `site/models/` are tracked.

## Repository layout

```
diffusion/        the PyTorch package (source of the listings on the page)
scripts/          training and evaluation of the shipped models
tools/            export to ONNX, listing extraction, fixtures, vendoring, screenshots
tests/            unit tests, Python <-> JavaScript parity tests, website tests
site/             the website: content/<lang>/ text, js/ code, models/ weights, vendor/ libraries
docs/             ARCHITECTURE.md (how the parts fit, how to extend), MODELS.md (training and evaluation)
```

To change or extend the applet, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Conventions for contributors and coding agents are in [CLAUDE.md](CLAUDE.md).

## Licence

MIT (see `LICENSE`). Third-party libraries in `site/vendor/` keep their own licences. The image models are trained on MNIST. Intended for teaching and research.
