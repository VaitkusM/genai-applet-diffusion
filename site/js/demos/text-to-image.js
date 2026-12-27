// Chapter 6: text conditioning. A prompt is tokenized, encoded once, and
// used at every sampling step; the empty (or a negative) prompt plays the
// role of the null condition in classifier-free guidance. Below the images:
// how strongly each image position attends to each prompt token.

import { drawBatch } from '../core/image.js';
import { generate, noiseImages } from '../core/imagegen.js';
import { loadManifest } from '../core/onnx.js';
import { tokenize } from '../core/tokenizer.js';
import { t as tr } from '../i18n.js';
import { colors } from '../theme.js';
import { button, controls, el, select, slider } from '../ui.js';
import { blank, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const BATCH = 4;

/** Draw a (side x side) map as accent-coloured opacity, stretched from its minimum (transparent) to its maximum (opaque). */
function drawMap(canvas, values, side) {
  canvas.width = canvas.height = side;
  const ctx = canvas.getContext('2d');
  const min = Math.min(...values), range = Math.max(Math.max(...values) - min, 1e-12);
  ctx.clearRect(0, 0, side, side);
  ctx.fillStyle = colors().accent;
  for (let i = 0; i < side * side; i++) {
    ctx.globalAlpha = (values[i] - min) / range;
    ctx.fillRect(i % side, Math.floor(i / side), 1, 1);
  }
  ctx.globalAlpha = 1;
}

export default {
  options: {
    prompt: { default: 'a thick yellow seven on a blue background' },
    negative: { default: '' },
    model: { default: 'unet_text', values: ['unet_text', 'dit_text'] },
    guidance: { default: 3, min: 0, max: 8 },
    steps: { default: 20, min: 1, max: 50, integer: true },
    seed: { default: 1, integer: true },
  },

  async mount(body, options) {
    const state = { ...options };
    const { meta } = await loadManifest();
    const results = imageGrid(BATCH, BATCH);
    const maps = el('div', { class: 'image-row' });
    const tokensLine = el('div', { class: 'status' });
    const prompt = el('input', { type: 'text', value: state.prompt, 'aria-label': tr('demo.text-to-image.prompt'), spellcheck: 'false', style: 'flex:1' });
    const negative = el('input', { type: 'text', value: state.negative, 'aria-label': tr('demo.text-to-image.negative'), spellcheck: 'false', style: 'min-width:9rem' });

    function showTokens() {
      const { words, unknown } = tokenize(prompt.value, meta);
      tokensLine.textContent = `${tr('demo.text-to-image.tokens')}: ${words.length ? words.join(' · ') : tr('demo.text-to-image.empty')}`
        + (unknown.length ? `    ${tr('demo.text-to-image.unknown')}: ${unknown.join(', ')}` : '');
      return words;
    }
    prompt.addEventListener('input', showTokens);

    const runner = jobRunner(async (signal, report) => {
      const { steps, guidance, seed } = state; // fixed for this run
      const model = await loadWithStatus(state.model, report);
      blank(results.canvases);
      const words = showTokens();
      const ids = tokenize(prompt.value, meta).ids, nullIds = tokenize(negative.value, meta).ids;
      const cond = await model.encode(Array(BATCH).fill(ids));
      const nullCond = await model.encode(Array(BATCH).fill(nullIds));

      // Accumulate the attention maps of the first image over all conditional evaluations.
      let sum = null, count = 0, shape = null;
      const predict = async (x, t, c) => {
        const out = await model.predict(x, t, c);
        if (c === cond && model.attention) {
          const { data, positions, tokens } = model.attention;
          sum ??= new Float64Array(positions * tokens);
          for (let i = 0; i < sum.length; i++) sum[i] += data[i];
          count += 1; shape = { positions, tokens };
        }
        return out;
      };

      const final = await generate({ ...model, predict }, {
        x: noiseImages(BATCH, seed), steps, guidance, cond, nullCond, seed, signal,
        onStep: ({ i, x0 }) => { report(tr('ui.step', { i: i + 1, n: steps })); drawBatch(results.canvases, x0); },
      });
      if (!final) return '';
      drawBatch(results.canvases, final);

      const side = Math.sqrt(shape.positions);
      maps.replaceChildren(...words.map((word, k) => {
        const canvas = el('canvas', { class: 'pixels', style: 'width:100%;aspect-ratio:1;border:1px solid var(--rule)' });
        drawMap(canvas, Float64Array.from({ length: shape.positions }, (_, p) => sum[p * shape.tokens + k] / count), side);
        return el('div', { style: 'flex:0 0 4.2rem' }, canvas, el('div', { class: 'cell-label' }, word));
      }));
      return '';
    });

    const chips = el('div', { class: 'chips' }, ...meta.vocab.slice(1).map((word) =>
      el('button', { type: 'button', onclick: () => { prompt.value = `${prompt.value.trim()} ${word}`.trim(); showTokens(); } }, word)));
    for (const input of [prompt, negative]) input.addEventListener('keydown', (e) => { if (e.key === 'Enter') runner.start(); });

    body.append(
      el('div', { class: 'controls', style: 'margin-top:0' },
        el('label', { class: 'control', style: 'flex:1 1 18rem' }, tr('demo.text-to-image.prompt'), prompt),
        el('label', { class: 'control' }, tr('demo.text-to-image.negative'), negative)),
      chips, tokensLine,
      el('div', { style: 'max-width:26rem;margin-top:0.6rem' }, results.root),
      el('div', { class: 'panel', style: 'margin-top:0.8rem' },
        el('div', { class: 'panel-title' }, tr('demo.text-to-image.attention')), maps),
      controls(
        runner.button,
        button(tr('ui.new-noise'), () => { state.seed += 1; runner.start(); }),
        select({ label: tr('opt.model'), value: state.model, onChange: (v) => { state.model = v; },
          options: [['unet_text', tr('demo.text-to-image.unet')], ['dit_text', tr('demo.text-to-image.dit')]] }),
        slider({ label: tr('opt.guidance'), min: 0, max: 8, step: 0.5, value: state.guidance, format: (v) => v.toFixed(1), onInput: (v) => { state.guidance = v; } }),
        slider({ label: tr('opt.steps'), min: 5, max: 50, step: 1, value: state.steps, onInput: (v) => { state.steps = v; } })),
      runner.status);
    blank(results.canvases);
    showTokens();
    runner.autostart(body);
  },
};
