// Chapter 7: image-to-image without retraining (SDEdit). A given image is
// noised to t = strength and denoised from there by the label-conditional model.

import { drawBatch, drawImage, imageCanvas, loadSamples, PIXELS } from '../core/image.js';
import { generate, nullCondition } from '../core/imagegen.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, select, slider } from '../ui.js';
import { blank, digitOptions, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const BATCH = 4;

export default {
  options: { strength: { default: 0.5 }, label: { default: -1 }, guidance: { default: 2 }, steps: { default: 30 }, image: { default: 12 }, seed: { default: 1 } },

  async mount(body, options) {
    const state = { ...options };
    const samples = await loadSamples();
    const source = imageCanvas(), noised = imageCanvas();
    const results = imageGrid(BATCH, BATCH);
    const index = () => state.image % samples.count;

    const runner = jobRunner(async (signal, report) => {
      const model = await loadWithStatus('unet_label', report);
      blank([noised, ...results.canvases]);
      drawImage(source, samples.images[index()]);
      const image = new Float32Array(BATCH * PIXELS);
      for (let b = 0; b < BATCH; b++) image.set(samples.images[index()], b * PIXELS);
      const label = state.label < 0 ? samples.labels[index()] : state.label; // -1: keep the digit of the source image
      const final = await generate(model, {
        mode: 'sdedit', image, strength: state.strength, steps: state.steps, guidance: state.guidance,
        cond: new Array(BATCH).fill(label), nullCond: nullCondition(model, BATCH), seed: state.seed, signal,
        onStep: ({ i, x, x0 }) => {
          if (i < 0) { drawImage(noised, x); return; } // the noised input
          report(tr('ui.step', { i: i + 1, n: Math.max(1, Math.round(state.steps * state.strength)) }));
          drawBatch(results.canvases, x0);
        },
      });
      if (!final) return '';
      drawBatch(results.canvases, final);
      return '';
    });

    const cell = (title, canvas) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title), canvas);
    for (const c of [source, noised]) c.style.width = '100%';
    body.append(
      el('div', { style: 'display:grid;grid-template-columns:1fr 1fr 4fr;gap:0.8rem;max-width:36rem;align-items:start' },
        cell(tr('demo.sdedit.source'), source), cell(tr('demo.sdedit.noised'), noised), cell(tr('demo.sdedit.results'), results.root)),
      controls(
        runner.button,
        button(tr('demo.sdedit.next'), () => { state.image += 3; runner.start(); }),
        slider({ label: tr('demo.sdedit.strength'), min: 0.05, max: 1, step: 0.05, value: state.strength, format: (v) => v.toFixed(2),
          onInput: (v) => { state.strength = v; } }),
        select({ label: tr('opt.label'), value: String(state.label), onChange: (v) => { state.label = Number(v); },
          options: [['-1', tr('demo.sdedit.same')], ...digitOptions()] }),
        slider({ label: tr('opt.guidance'), min: 1, max: 6, step: 0.5, value: state.guidance, format: (v) => v.toFixed(1), onInput: (v) => { state.guidance = v; } })),
      runner.status);
    drawImage(source, samples.images[index()]);
    blank([noised, ...results.canvases]);
    runner.start();
  },
};
