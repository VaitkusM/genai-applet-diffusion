// Chapter 4: classifier-free guidance on images. One class, several noise
// seeds (columns), several guidance scales (rows); a column shares its noise.

import { drawBatch } from '../core/image.js';
import { generate, noiseImages, nullCondition } from '../core/imagegen.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, select, slider } from '../ui.js';
import { blank, digitOptions, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const COLUMNS = 5;

export default {
  options: {
    label: { default: 8 },
    scales: { default: '0,1,2,4,8' },
    steps: { default: 15 },
    model: { default: 'unet_label', values: ['unet_label', 'dit_label'] },
    seed: { default: 1 },
  },

  async mount(body, options) {
    const state = { ...options };
    const scales = state.scales.split(',').map(Number).filter((w) => Number.isFinite(w));
    const rows = scales.map(() => imageGrid(COLUMNS, COLUMNS));
    const all = rows.flatMap((r) => r.canvases);

    const runner = jobRunner(async (signal, report) => {
      const model = await loadWithStatus(state.model, report);
      blank(all);
      const x = noiseImages(COLUMNS, state.seed);
      const cond = new Array(COLUMNS).fill(state.label), nullCond = nullCondition(model, COLUMNS);
      for (const [r, w] of scales.entries()) {
        // w = 0 is the unconditional model: one evaluation per step instead of two.
        const final = await generate(model, {
          x, steps: state.steps, seed: state.seed, signal,
          ...(w === 0 ? { cond: null } : { cond, nullCond, guidance: w }),
          onStep: ({ i, x0 }) => { report(tr('demo.guidance-image.progress', { w, i: i + 1, n: state.steps })); drawBatch(rows[r].canvases, x0); },
        });
        if (!final) return '';
        drawBatch(rows[r].canvases, final);
      }
      return '';
    });

    const grid = el('div', { style: 'display:grid;grid-template-columns:auto minmax(0,1fr);gap:3px 0.7rem;align-items:center;max-width:30rem' });
    scales.forEach((w, r) => grid.append(el('div', { class: 'cell-label', style: 'text-align:right;white-space:nowrap' }, `w = ${w}`), rows[r].root));

    body.append(grid,
      controls(
        runner.button,
        button(tr('ui.new-noise'), () => { state.seed += 1; runner.start(); }),
        select({ label: tr('opt.label'), value: String(state.label), options: digitOptions(), onChange: (v) => { state.label = Number(v); } }),
        select({ label: tr('opt.model'), value: state.model, onChange: (v) => { state.model = v; },
          options: [['unet_label', 'U-Net'], ['dit_label', 'DiT']] }),
        slider({ label: tr('opt.steps'), min: 5, max: 40, step: 1, value: state.steps, onInput: (v) => { state.steps = v; } })),
      runner.status);
    blank(all);
    runner.start();
  },
};
