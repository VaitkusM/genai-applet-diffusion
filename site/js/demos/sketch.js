// Chapter 7: conditioning on a spatially aligned image. The user draws a
// stroke mask; the model, which receives it as a fourth input channel,
// generates coloured digits that follow it.

import { drawBatch, loadSamples, SIZE } from '../core/image.js';
import { generate, noiseImages, nullCondition } from '../core/imagegen.js';
import { t as tr } from '../i18n.js';
import { colors, onTheme } from '../theme.js';
import { button, controls, el, slider } from '../ui.js';
import { blank, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const BATCH = 4, PLANE = SIZE * SIZE;

export default {
  options: {
    guidance: { default: 1, min: 0, max: 4 },
    steps: { default: 20, min: 1, max: 50, integer: true },
    example: { default: 13, min: 0, integer: true }, // index of the dataset sketch shown first
    seed: { default: 1, integer: true },
  },

  async mount(body, options) {
    const state = { ...options };
    const samples = await loadSamples();
    const mask = new Float32Array(PLANE);
    const pad = el('canvas', { class: 'pixels', width: SIZE, height: SIZE,
      style: 'width:100%;aspect-ratio:1;border:1px solid var(--rule);touch-action:none;cursor:crosshair',
      role: 'img', 'aria-label': tr('demo.sketch.pad') });
    const results = imageGrid(BATCH, 2);

    function drawPad() {
      const ctx = pad.getContext('2d');
      ctx.fillStyle = colors().panel; ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.fillStyle = colors().ink;
      for (let i = 0; i < PLANE; i++) if (mask[i]) ctx.fillRect(i % SIZE, Math.floor(i / SIZE), 1, 1);
    }

    // Drawing: set mask pixels within the brush radius along the pointer path.
    let last = null;
    function paint(event) {
      const rect = pad.getBoundingClientRect();
      const px = (event.clientX - rect.left) / rect.width * SIZE, py = (event.clientY - rect.top) / rect.height * SIZE;
      const [x0, y0] = last ?? [px, py];
      const n = Math.max(1, Math.ceil(2 * Math.hypot(px - x0, py - y0)));
      for (let k = 0; k <= n; k++) {
        const cx = x0 + (px - x0) * k / n, cy = y0 + (py - y0) * k / n;
        for (let y = Math.floor(cy - 2); y <= cy + 2; y++) for (let x = Math.floor(cx - 2); x <= cx + 2; x++) {
          if (x >= 0 && y >= 0 && x < SIZE && y < SIZE && Math.hypot(x + 0.5 - cx, y + 0.5 - cy) <= 1.3) mask[y * SIZE + x] = 1;
        }
      }
      last = [px, py];
      drawPad();
    }
    pad.addEventListener('pointerdown', (e) => { pad.setPointerCapture(e.pointerId); last = null; paint(e); });
    pad.addEventListener('pointermove', (e) => { if (e.buttons) paint(e); });
    pad.addEventListener('pointerup', () => { last = null; runner.start(); });

    const runner = jobRunner(async (signal, report) => {
      const { steps, guidance, seed } = state; // fixed for this run
      const model = await loadWithStatus('unet_sketch', report);
      blank(results.canvases);
      const cond = new Float32Array(BATCH * PLANE);
      for (let b = 0; b < BATCH; b++) cond.set(mask, b * PLANE);
      const final = await generate(model, {
        x: noiseImages(BATCH, seed), steps, guidance, cond, nullCond: nullCondition(model, BATCH), seed, signal,
        onStep: ({ i, x0 }) => { report(tr('ui.step', { i: i + 1, n: steps })); drawBatch(results.canvases, x0); },
      });
      if (!final) return '';
      drawBatch(results.canvases, final);
      return '';
    });

    function loadExample() {
      mask.set(samples.sketches[state.example % samples.count]);
      drawPad();
    }

    body.append(
      el('div', { class: 'stage cols-2', style: 'max-width:30rem' },
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.sketch.pad')), pad),
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.sketch.results')), results.root)),
      controls(
        runner.button,
        button(tr('demo.sketch.clear'), () => { mask.fill(0); drawPad(); }),
        button(tr('demo.sketch.example'), () => { state.example += 7; loadExample(); runner.start(); }),
        button(tr('ui.new-noise'), () => { state.seed += 1; runner.start(); }),
        slider({ label: tr('opt.guidance'), min: 0, max: 4, step: 0.25, value: state.guidance, format: (v) => v.toFixed(2), onInput: (v) => { state.guidance = v; } }),
        slider({ label: tr('opt.steps'), min: 5, max: 50, step: 1, value: state.steps, onInput: (v) => { state.steps = v; } })),
      runner.status);
    blank(results.canvases);
    loadExample();
    onTheme(drawPad, body);
    runner.autostart(body);
  },
};
