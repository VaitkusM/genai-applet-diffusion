// Chapter 7: image-to-image without retraining (SDEdit). A given image is
// noised to t = strength and denoised from there by the label-conditional model.

import { drawBatch, drawImage, imageCanvas, loadSamples, PIXELS } from '../core/image.js';
import { generate, nullCondition } from '../core/imagegen.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, select, slider } from '../ui.js';
import { blank, digitOptions, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const BATCH = 4;

export default {
  options: {
    strength: { default: 0.5, min: 0.05, max: 1 },
    label: { default: -1, min: -1, max: 9, integer: true }, // -1: the digit of the input image
    guidance: { default: 2, min: 1, max: 6 },
    steps: { default: 30, min: 1, max: 50, integer: true },
    image: { default: 12, min: 0, integer: true }, // index of the dataset image
    seed: { default: 1, integer: true },
  },

  async mount(body, options) {
    const state = { ...options };
    const samples = await loadSamples();
    const source = imageCanvas(), noised = imageCanvas();
    const results = imageGrid(BATCH, BATCH);
    const index = () => state.image % samples.count;

    const runner = jobRunner(async (signal, report) => {
      const { strength, steps, guidance, seed } = state, source_ = samples.images[index()]; // fixed for this run
      const label = state.label < 0 ? samples.labels[index()] : state.label; // -1: keep the digit of the source image
      const model = await loadWithStatus('unet_label', report);
      blank([noised, ...results.canvases]);
      drawImage(source, source_);
      const image = new Float32Array(BATCH * PIXELS);
      for (let b = 0; b < BATCH; b++) image.set(source_, b * PIXELS);
      let total = 0;
      const final = await generate(model, {
        mode: 'sdedit', image, strength, steps, guidance,
        cond: new Array(BATCH).fill(label), nullCond: nullCondition(model, BATCH), seed, signal,
        onStep: ({ i, x, x0 }) => {
          if (i < 0) { drawImage(noised, x); return; } // the noised input
          total = Math.max(total, i + 1);
          report(tr('ui.step-count', { i: i + 1 }));
          drawBatch(results.canvases, x0);
        },
      });
      if (!final) return '';
      drawBatch(results.canvases, final);
      return tr('ui.steps-run', { n: total });
    });

    const cell = (title, canvas) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title), canvas);
    for (const c of [source, noised]) c.style.width = '100%';
    body.append(
      el('div', { style: 'display:grid;grid-template-columns:1fr 1fr 4fr;gap:0.8rem;max-width:36rem;align-items:start' },
        cell(tr('demo.sdedit.source'), source), cell(tr('demo.sdedit.noised'), noised), cell(tr('demo.sdedit.results'), results.root)),
      controls(
        runner.button,
        button(tr('ui.next-image'), () => { state.image += 3; runner.start(); }),
        slider({ label: tr('demo.sdedit.strength'), min: 0.05, max: 1, step: 0.05, value: state.strength, format: (v) => v.toFixed(2),
          onInput: (v) => { state.strength = v; } }),
        select({ label: tr('opt.label'), value: String(state.label), onChange: (v) => { state.label = Number(v); },
          options: [['-1', tr('opt.label.same')], ...digitOptions()] }),
        slider({ label: tr('opt.guidance'), min: 1, max: 6, step: 0.5, value: state.guidance, format: (v) => v.toFixed(1), onInput: (v) => { state.guidance = v; } })),
      runner.status);
    drawImage(source, samples.images[index()]);
    blank([noised, ...results.canvases]);
    runner.autostart(body);
  },
};
