// Chapter 3: sampling an image. Shows the state x_t and the current estimate
// of x_0 along the trajectory of one image, and a few finished samples.

import { drawBatch, drawImage, imageCanvas, PIXELS } from '../core/image.js';
import { evaluations, generate, noiseImages } from '../core/imagegen.js';
import { T_START } from '../core/samplers.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, select, slider } from '../ui.js';
import { blank, digitOptions, imageGrid, jobRunner, loadWithStatus } from './image-common.js';

const FRAMES = 8, BATCH = 4;
const MODELS = { linear: 'unet_label', cosine: 'unet_label_vp' };

export default {
  options: {
    schedule: { default: 'linear', values: Object.keys(MODELS) },
    sampler: { default: 'ddim', values: ['ddim', 'heun'] },
    steps: { default: 20 },
    eta: { default: 0 },
    label: { default: 3 },
    seed: { default: 1 },
  },

  async mount(body, options) {
    const state = { ...options };
    const noisy = Array.from({ length: FRAMES + 1 }, () => imageCanvas());
    const clean = Array.from({ length: FRAMES + 1 }, () => imageCanvas());
    const times = Array.from({ length: FRAMES + 1 }, () => el('div', { class: 'cell-label' }));
    const results = imageGrid(BATCH, BATCH);

    const runner = jobRunner(async (signal, report) => {
      const model = await loadWithStatus(MODELS[state.schedule], report);
      const { steps } = state, tStart = T_START[model.info.pred_type];
      blank([...noisy, ...clean, ...results.canvases]);
      const x = noiseImages(BATCH, state.seed);
      // Show FRAMES + 1 evenly spaced states of the first image: the noise, then after steps shown[1..].
      const shown = Array.from({ length: FRAMES + 1 }, (_, k) => Math.round(k * steps / FRAMES));
      drawImage(noisy[0], x);
      times[0].textContent = `t = ${tStart.toFixed(2)}`;
      const cond = state.label < 0 ? null : new Array(BATCH).fill(state.label);
      const final = await generate(model, {
        x, steps, eta: state.eta, cond, mode: state.sampler === 'heun' ? 'heun' : 'sample', seed: state.seed, signal,
        onStep: ({ i, s, x, x0 }) => {
          report(tr('ui.step', { i: i + 1, n: steps }));
          shown.forEach((step, k) => {
            if (k > 0 && step === i + 1 && shown.indexOf(step) === k) {
              drawImage(noisy[k], x);
              times[k].textContent = `t = ${s.toFixed(2)}`;
            }
            // The x_0 estimate drawn under state k is the one made from that state, i.e. at step shown[k] + 1.
            if (step === i && shown.indexOf(step) === k) drawImage(clean[k], x0);
          });
        },
      });
      if (!final) return '';
      drawImage(clean[FRAMES], final);
      drawBatch(results.canvases, final);
      return tr('ui.evaluations', { n: evaluations(steps, 1, false, state.sampler) });
    });

    const strip = (title, cells) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title),
      el('div', { class: 'image-grid', style: `grid-template-columns:repeat(${FRAMES + 1},minmax(0,1fr))` }, ...cells));
    const eta = slider({ label: 'η', min: 0, max: 1, step: 0.05, value: state.eta, format: (v) => v.toFixed(2), onInput: (v) => { state.eta = v; } });
    const syncEta = () => { eta.input.disabled = state.sampler === 'heun'; };
    syncEta();

    body.append(
      strip(tr('demo.sampling-image.state'), noisy),
      el('div', { class: 'image-grid', style: `grid-template-columns:repeat(${FRAMES + 1},minmax(0,1fr));margin:2px 0 8px` }, ...times),
      strip(tr('demo.sampling-image.estimate'), clean),
      el('div', { class: 'panel', style: 'margin-top:0.8rem;max-width:22rem' }, el('div', { class: 'panel-title' }, tr('demo.sampling-image.results')), results.root),
      controls(
        runner.button,
        button(tr('ui.new-noise'), () => { state.seed += 1; runner.start(); }),
        select({ label: tr('opt.model'), value: state.schedule, onChange: (v) => { state.schedule = v; },
          options: [['linear', tr('opt.model.linear')], ['cosine', tr('opt.model.cosine')]] }),
        select({ label: tr('opt.label'), value: String(state.label), options: digitOptions(true), onChange: (v) => { state.label = Number(v); } }),
        select({ label: tr('opt.sampler'), value: state.sampler, onChange: (v) => { state.sampler = v; syncEta(); },
          options: [['ddim', tr('opt.sampler.ddim')], ['heun', tr('opt.sampler.heun')]] }),
        slider({ label: tr('opt.steps'), min: 1, max: 50, step: 1, value: state.steps, onInput: (v) => { state.steps = v; } }),
        eta),
      runner.status);
    blank([...noisy, ...clean, ...results.canvases]);
    runner.start();
  },
};
