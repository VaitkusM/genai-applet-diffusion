// Chapter 3: sampling an image. Shows the state x_t and the current estimate
// of x_0 along the trajectory of one image, and a few finished samples.

import { drawBatch, drawImage, imageCanvas } from '../core/image.js';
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
    steps: { default: 20, min: 1, max: 50, integer: true },
    eta: { default: 0, min: 0, max: 1 },
    label: { default: 3, min: -1, max: 9, integer: true }, // -1: no label
    seed: { default: 1, integer: true },
  },

  async mount(body, options) {
    const state = { ...options };
    const noisy = Array.from({ length: FRAMES + 1 }, () => imageCanvas());
    const clean = Array.from({ length: FRAMES + 1 }, () => imageCanvas());
    const times = Array.from({ length: FRAMES + 1 }, () => el('div', { class: 'cell-label' }));
    const results = imageGrid(BATCH, BATCH);

    const runner = jobRunner(async (signal, report) => {
      const { schedule, sampler, steps, eta, label, seed } = state; // fixed for this run
      const model = await loadWithStatus(MODELS[schedule], report);
      const tStart = T_START[model.info.pred_type];
      blank([...noisy, ...clean, ...results.canvases]);
      const x = noiseImages(BATCH, seed);
      // Show up to FRAMES + 1 evenly spaced states of the first image: the noise, then after shown[1], shown[2], ... steps.
      const shown = [...new Set(Array.from({ length: FRAMES + 1 }, (_, k) => Math.round(k * steps / FRAMES)))];
      const last = shown.length - 1;
      [noisy, clean, times].forEach((cells) => cells.forEach((cell, k) => { cell.style.visibility = k <= last ? 'visible' : 'hidden'; }));
      drawImage(noisy[0], x);
      times[0].textContent = `t = ${tStart.toFixed(2)}`;
      const cond = label < 0 ? null : new Array(BATCH).fill(label);
      const final = await generate(model, {
        x, steps, eta, cond, mode: sampler === 'heun' ? 'heun' : 'sample', seed, signal,
        onStep: ({ i, s, x, x0 }) => {
          report(tr('ui.step', { i: i + 1, n: steps }));
          const after = shown.indexOf(i + 1); // this step produced a state that is shown
          if (after > 0) { drawImage(noisy[after], x); times[after].textContent = `t = ${s.toFixed(2)}`; }
          // The estimate under a state is the one computed from that state, i.e. in the step that starts there.
          const from = shown.indexOf(i);
          if (from >= 0) drawImage(clean[from], x0);
        },
      });
      if (!final) return '';
      drawImage(clean[last], final);
      drawBatch(results.canvases, final);
      return tr('ui.evaluations', { n: evaluations(steps, 1, false, sampler) });
    });

    const strip = (title, cells) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title),
      el('div', { class: 'image-grid', style: `grid-template-columns:repeat(${FRAMES + 1},minmax(0,1fr))` }, ...cells));
    const eta = slider({ label: tr('opt.eta'), min: 0, max: 1, step: 0.05, value: state.eta, format: (v) => v.toFixed(2), onInput: (v) => { state.eta = v; } });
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
    runner.autostart(body);
  },
};
