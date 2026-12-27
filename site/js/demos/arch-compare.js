// Chapter 5: the U-Net and the DiT, trained on the same data with the same
// objective, sampled from the same noise with the same labels.

import { drawBatch } from '../core/image.js';
import { generate, noiseImages, nullCondition } from '../core/imagegen.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, slider } from '../ui.js';
import { blank, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const LABELS = [0, 2, 3, 5, 7, 9];
const MODELS = [['unet_label', 'U-Net'], ['dit_label', 'DiT']];

export default {
  options: {
    steps: { default: 20, min: 1, max: 50, integer: true },
    guidance: { default: 2, min: 0, max: 6 },
    seed: { default: 1, integer: true },
  },

  async mount(body, options) {
    const state = { ...options };
    const rows = MODELS.map(() => imageGrid(LABELS.length, LABELS.length));
    const notes = MODELS.map(() => el('div', { class: 'cell-label', style: 'text-align:left;margin:2px 0 8px' }));
    const all = rows.flatMap((r) => r.canvases);

    const runner = jobRunner(async (signal, report) => {
      const { steps, guidance, seed } = state; // fixed for this run
      blank(all);
      const x = noiseImages(LABELS.length, seed);
      for (const [r, [name, title]] of MODELS.entries()) {
        const model = await loadWithStatus(name, report);
        const began = performance.now();
        let calls = 0;
        const final = await generate(model, {
          x, steps, guidance, cond: LABELS, nullCond: nullCondition(model, LABELS.length), seed, signal,
          onStep: ({ i, x0 }) => { calls = i + 1; report(`${title}: ${tr('ui.step', { i: i + 1, n: steps })}`); drawBatch(rows[r].canvases, x0); },
        });
        if (!final) return '';
        drawBatch(rows[r].canvases, final);
        const perImage = (performance.now() - began) / (calls * LABELS.length * (guidance === 1 ? 1 : 2));
        notes[r].textContent = tr('demo.arch-compare.note', {
          title, parameters: (model.info.parameters / 1e6).toFixed(2), ms: perImage.toFixed(1) });
      }
      return '';
    });

    body.append(
      el('div', { style: 'max-width:32rem' },
        ...MODELS.flatMap((_, r) => [rows[r].root, notes[r]])),
      controls(
        runner.button,
        button(tr('ui.new-noise'), () => { state.seed += 1; runner.start(); }),
        slider({ label: tr('opt.steps'), min: 5, max: 50, step: 1, value: state.steps, onInput: (v) => { state.steps = v; } }),
        slider({ label: tr('opt.guidance'), min: 1, max: 6, step: 0.5, value: state.guidance, format: (v) => v.toFixed(1), onInput: (v) => { state.guidance = v; } })),
      runner.status);
    blank(all);
    runner.autostart(body);
  },
};
