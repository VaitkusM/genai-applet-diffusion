// Chapter 7: inpainting without retraining. The region to fill is generated
// by the label-conditional model; after every step the rest is overwritten
// with the given image, noised to the current level.

import { drawBatch, drawImage, imageCanvas, loadSamples, PIXELS, SIZE } from '../core/image.js';
import { generate, nullCondition } from '../core/imagegen.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, select, slider } from '../ui.js';
import { blank, digitOptions, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const BATCH = 4;
// Region to generate: a predicate on pixel coordinates.
const REGIONS = {
  top: (x, y) => y < SIZE / 2,
  bottom: (x, y) => y >= SIZE / 2,
  left: (x, y) => x < SIZE / 2,
  right: (x, y) => x >= SIZE / 2,
  centre: (x, y) => Math.abs(x - 15.5) < 8 && Math.abs(y - 15.5) < 8,
};

export default {
  options: {
    region: { default: 'bottom', values: Object.keys(REGIONS) },
    label: { default: -1, min: -1, max: 9, integer: true }, // -1: the digit of the input image
    eta: { default: 1, min: 0, max: 1 },
    guidance: { default: 2, min: 1, max: 6 },
    steps: { default: 30, min: 1, max: 50, integer: true },
    image: { default: 20, min: 0, integer: true }, // index of the dataset image
    seed: { default: 1, integer: true },
  },

  async mount(body, options) {
    const state = { ...options };
    const samples = await loadSamples();
    const source = imageCanvas(), masked = imageCanvas();
    const results = imageGrid(BATCH, BATCH);
    const index = () => state.image % samples.count;

    function inputs() {
      const image = samples.images[index()], inside = REGIONS[state.region];
      const mask = new Float32Array(PIXELS), preview = Float32Array.from(image);
      for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
        if (!inside(x, y)) continue;
        for (let c = 0; c < 3; c++) { mask[c * SIZE * SIZE + y * SIZE + x] = 1; preview[c * SIZE * SIZE + y * SIZE + x] = 0; } // grey = to be generated
      }
      drawImage(source, image);
      drawImage(masked, preview);
      return { image, mask };
    }

    const runner = jobRunner(async (signal, report) => {
      const { steps, eta, guidance, seed } = state; // fixed for this run
      const { image, mask } = inputs();
      const model = await loadWithStatus('unet_label', report);
      blank(results.canvases);
      const images = new Float32Array(BATCH * PIXELS), masks = new Float32Array(BATCH * PIXELS);
      for (let b = 0; b < BATCH; b++) { images.set(image, b * PIXELS); masks.set(mask, b * PIXELS); }
      const label = state.label < 0 ? samples.labels[index()] : state.label;
      const final = await generate(model, {
        mode: 'inpaint', image: images, mask: masks, steps, eta, guidance,
        cond: new Array(BATCH).fill(label), nullCond: nullCondition(model, BATCH), seed, signal,
        onStep: ({ i, x }) => { report(tr('ui.step', { i: i + 1, n: steps })); drawBatch(results.canvases, x); },
      });
      if (!final) return '';
      drawBatch(results.canvases, final);
      return '';
    });

    const cell = (title, canvas) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title), canvas);
    for (const c of [source, masked]) c.style.width = '100%';
    body.append(
      el('div', { style: 'display:grid;grid-template-columns:1fr 1fr 4fr;gap:0.8rem;max-width:36rem;align-items:start' },
        cell(tr('demo.inpaint.source'), source), cell(tr('demo.inpaint.masked'), masked), cell(tr('demo.inpaint.results'), results.root)),
      controls(
        runner.button,
        button(tr('ui.next-image'), () => { state.image += 3; runner.start(); }),
        button(tr('ui.new-noise'), () => { state.seed += 1; runner.start(); }),
        select({ label: tr('demo.inpaint.region'), value: state.region, onChange: (v) => { state.region = v; inputs(); },
          options: Object.keys(REGIONS).map((k) => [k, tr(`demo.inpaint.region.${k}`)]) }),
        select({ label: tr('opt.label'), value: String(state.label), onChange: (v) => { state.label = Number(v); },
          options: [['-1', tr('opt.label.same')], ...digitOptions()] }),
        slider({ label: tr('opt.eta'), min: 0, max: 1, step: 0.1, value: state.eta, format: (v) => v.toFixed(1), onInput: (v) => { state.eta = v; } })),
      runner.status);
    inputs();
    blank(results.canvases);
    runner.autostart(body);
  },
};
