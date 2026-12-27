# Notes for agents (and humans) working on this repository

A teaching applet for diffusion and flow-matching models: a small PyTorch package (`diffusion/`) and a static website (`site/`) with interactive demos. Read `docs/ARCHITECTURE.md` for the full picture; this file lists the rules.

## Commands

All commands run from the repository root. Python is managed by `uv`; there is no JavaScript build step and no Node.

```sh
uv sync --group dev                         # environment
uv run pytest                               # all tests (browser tests need: uv run playwright install chromium)
uv run pytest -m "not browser"              # Python-only tests
python3 -m http.server -d site 8000         # serve the site at http://localhost:8000
uv run python -m tools.build_snippets       # after editing any "# [snippet:...]" block in diffusion/
uv run python -m tools.make_fixtures        # after changing maths in diffusion/paths.py, samplers.py, models/mlp.py
uv run python -m tools.screenshot "embed.html?demo=noising" /tmp/out.png 900 600   # look at a demo
uv run python -m scripts.train_image unet_label   # train an image model (see scripts/train_all.sh)
uv run python -m tools.export_models        # runs/*/ema.pt -> site/models/*.onnx + manifest
```

Scripts are run as modules (`python -m ...`), not as files: the package is not installed into the environment.

## Rules

1. **One formulation.** `x_t = alpha_t x_0 + sigma_t eps`, `t` in `[0, 1]`, `t = 0` is data, `t = 1` is noise. Prediction types are `eps`, `x0`, `v` (the velocity `dx_t/dt`). Do not introduce another time convention or other names.
2. **Python is the source of truth.** `site/js/core/{paths,samplers,mlp,train2d,data2d}.js` mirror `diffusion/` name for name (camelCase in JS). Change both sides together; `tests/test_js_parity.py` compares them numerically.
3. **Listings come from the package.** Code shown on the page is cut from `diffusion/` between `# [snippet:name]` and `# [/snippet]`. Never paste code into the topic text. Keep snippet code short and readable: it is teaching material.
4. **Two languages.** The page is organised by the blocks of two diagrams (`site/js/pipeline.js`); each block opens a topic. Topic text is in `site/content/en/` and `site/content/hu/` (same file names, same sequence of `<gd-demo>`, `<gd-code>` and equations). Topics are read in any order: link to other topics by name (`<a href="#id">`), never by position ("above", "the previous section"). Demo and UI strings are in `site/js/strings/en.js` and `hu.js` with identical keys. No user-visible text in demo modules: always `t('key')`. `tests/test_site.py` checks the correspondence.
5. **Demos.** One module per demo in `site/js/demos/`, registered in `DEMOS` in `site/js/demo.js`. A demo declares its `options` (they become HTML attributes and `embed.html` query parameters) and builds its UI with the helpers in `site/js/ui.js`, `plot.js`, `theme.js`. Demos must work alone in `embed.html`, in both themes, and at 360 px width. No console errors or warnings.
6. **Writing style** (topic text and UI): direct, short, technical; written for CS students. State what something is and why it matters. No filler, no enthusiasm, no rhetorical questions, no "let's", "simply", "powerful", "magic", "dive", "journey", "key insight", no emoji, no exclamation marks. Hungarian text follows the same register and uses established Hungarian terms, keeping the English term in parentheses at first use where the English one is what students will meet in papers.
7. **Design.** Restrained: system fonts, one accent colour, thin rules, no gradients, shadows or animation for its own sake. Colours only via the CSS custom properties in `site/css/site.css` (through `theme.colors()` on canvases). Categorical colours `--c1..--c8` are assigned in fixed order by class index; text is never drawn in a series colour.
8. **Dependencies.** Browser libraries are vendored in `site/vendor/` by `tools/fetch_vendor.sh` at pinned versions. Do not add CDN links or new libraries without need.
9. **Verify.** Run the tests before committing. For anything visual, take a screenshot and look at it.
