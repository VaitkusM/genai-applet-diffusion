// Chapter 3: sampling on a 2D dataset. Points move from noise (t = 1) to data
// (t = 0); the paths are shown in the plane and, for one coordinate, against time.

import { makeRng } from '../core/rng.js';
import { DATASETS_2D, loadToyModel, trajectory } from '../core/toy2d.js';
import { t as tr } from '../i18n.js';
import { Chart, Plane } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { animate, button, controls, el, select, slider } from '../ui.js';

const N = 300; // points that are sampled
const PATHS = 40; // of which this many are drawn with their whole path
const N_DATA = 500;
const STEPS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100];
const MODELS = { linear: 'v', cosine: 'eps' }; // schedule -> prediction type of the pretrained model
const PLAY_MS = 3000;
// The points are sampled in slices, the drawn paths first, so that the page
// stays responsive during a long run.
const SLICES = [0, PATHS, 105, 170, 235, N];

const pause = () => new Promise((resolve) => setTimeout(resolve));
const nearestSteps = (steps) => STEPS.reduce((best, s) => (Math.abs(s - steps) < Math.abs(best - steps) ? s : best));

export default {
  options: {
    dataset: { default: 'moons', values: Object.keys(DATASETS_2D) },
    schedule: { default: 'linear', values: Object.keys(MODELS) },
    sampler: { default: 'ddim', values: ['ddim', 'heun'] },
    steps: { default: 20, min: 1, max: 100, integer: true },
    eta: { default: 0, min: 0, max: 1 },
  },

  async mount(body, options) {
    const state = { ...options, steps: nearestSteps(options.steps), eta: Math.min(1, Math.max(0, options.eta)), seed: 1 };
    let data = null;
    let result = null; // { times, states: [Float32Array(2N)], done: number of points sampled so far }
    let position = state.steps; // displayed step; fractional while playing
    let version = 0; // of the settings; a run that finds a newer version stops

    const plane = new Plane({ range: 3.2 });
    const chart = new Chart({ xLabel: tr('demo.sampling-2d.axis'), yLabel: 'x₁', yRange: [-3, 3],
      xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [-3, -2, -1, 0, 1, 2, 3] });
    const status = el('div', { class: 'status' });

    // Side by side the two panels have equal height; stacked (narrow screens) they are flatter.
    const narrow = matchMedia('(max-width: 40rem)');
    const shape = () => {
      plane.root.style.aspectRatio = narrow.matches ? '1' : '1.2';
      chart.root.style.aspectRatio = narrow.matches ? '1.25' : '0.8';
    };
    narrow.addEventListener('change', shape);
    shape();

    /** Time and point positions at the displayed (possibly fractional) step. */
    function current() {
      const { times, states, done } = result;
      const p = Math.min(position, times.length - 1); // the result may have fewer steps than the slider position
      const k = Math.min(Math.floor(p), times.length - 2), u = p - k;
      const a = states[k], b = states[k + 1], x = new Float32Array(2 * done);
      for (let i = 0; i < x.length; i++) x[i] = a[i] + u * (b[i] - a[i]);
      return { time: times[k] + u * (times[k + 1] - times[k]), x };
    }

    function draw() {
      const c = colors();
      plane.clear(); plane.axes();
      chart.clear(); chart.axes();
      if (data) plane.points(data.x, { color: c.ink3, radius: 1.4, alpha: 0.55 });
      if (!result) return;
      const { times, states } = result;
      const alpha = state.eta > 0 && times.length > 10 ? 0.22 : 0.4; // noisy paths overlap: draw them fainter
      for (let i = 0; i < PATHS; i++) {
        const xy = new Float32Array(2 * states.length), first = [];
        states.forEach((s, k) => { xy[2 * k] = s[2 * i]; xy[2 * k + 1] = s[2 * i + 1]; first.push(s[2 * i]); });
        plane.path(xy, { color: c.series[0], width: 1, alpha });
        chart.line(times, first, { color: c.series[0], width: 1, alpha: alpha + 0.15 });
      }
      const { time, x } = current();
      plane.points(x, { color: c.series[0], radius: 2.1, alpha: 0.9 });
      chart.cursor(time, { color: c.ink2 });
      for (let i = 0; i < PATHS; i++) {
        chart.ctx.beginPath();
        chart.ctx.arc(chart.px(time), chart.py(Math.max(-3, Math.min(3, x[2 * i]))), 1.8, 0, 2 * Math.PI);
        chart.ctx.fillStyle = c.series[0]; chart.ctx.fill();
      }
      const evaluations = state.sampler === 'heun' ? 2 * state.steps - 1 : state.steps;
      status.textContent = tr('demo.sampling-2d.status', { t: time.toFixed(2), n: evaluations });
    }
    plane.draw = chart.draw = draw;

    /** Sample again with the current settings and show the result. */
    async function recompute() {
      const mine = ++version;
      stopPlaying();
      await pause(); // several changes in a row (dragging a slider): only the last one runs
      if (mine !== version) return;
      const { dataset, schedule, sampler, steps, eta, seed } = state;
      const toy = await loadToyModel(dataset, schedule, MODELS[schedule]);
      if (mine !== version) return;
      data = DATASETS_2D[dataset].generate(N_DATA, makeRng(5));
      const noise = makeRng(seed).normals(2 * N);
      let next = null;
      for (let c = 0; c + 1 < SLICES.length; c++) {
        const from = 2 * SLICES[c], to = 2 * SLICES[c + 1];
        // A fresh generator per run and slice: the same settings give the same picture.
        const part = await trajectory(toy, noise.subarray(from, to), { steps, sampler, eta, rng: makeRng(1000 * seed + c) });
        next ??= { times: part.times, states: part.times.map(() => new Float32Array(2 * N)), done: 0 };
        part.states.forEach((s, k) => next.states[k].set(s, from));
        next.done = SLICES[c + 1];
        if (result !== next) { // first slice: replace the old picture and show the final state
          stopPlaying(); // an animation of the old result would run past the end of the new one
          result = next;
          position = steps;
          step.input.max = steps;
          step.value = steps;
        }
        draw();
        await pause();
        if (mine !== version) return;
      }
    }
    const update = () => recompute().catch((error) => { console.error(error); status.textContent = `${tr('ui.error')}: ${error.message}`; });

    const step = slider({ label: tr('demo.sampling-2d.step'), min: 0, max: state.steps, step: 1, value: state.steps,
      format: (k) => `${k} / ${state.steps}`,
      onInput: (k) => { stopPlaying(); position = k; draw(); } });

    let stop = null;
    function stopPlaying() {
      if (stop) stop();
      stop = null;
      play.textContent = tr('ui.play');
    }
    const play = button(tr('ui.play'), () => {
      if (stop) { stopPlaying(); position = Math.round(position); step.value = position; draw(); return; }
      if (!result) return;
      play.textContent = tr('ui.pause');
      const steps = result.times.length - 1;
      let from = position >= steps ? 0 : position, last = null;
      stop = animate(() => {
        const now = performance.now();
        if (last !== null) from = Math.min(steps, from + steps * (now - last) / PLAY_MS);
        last = now;
        position = from;
        step.value = Math.floor(position);
        draw();
        if (position >= steps) { stopPlaying(); return false; }
        return true;
      });
    });

    const eta = slider({ label: tr('opt.eta'), min: 0, max: 1, step: 0.05, value: state.eta, format: (v) => v.toFixed(2),
      onInput: (v) => { state.eta = v; update(); } });
    const enableEta = () => { eta.input.disabled = state.sampler === 'heun'; };
    enableEta();

    body.append(
      el('div', { class: 'stage side' },
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.sampling-2d.plane', { n: N, paths: PATHS })), plane.root),
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.sampling-2d.chart', { paths: PATHS })), chart.root)),
      controls(
        step, play,
        slider({ label: tr('opt.steps'), min: 0, max: STEPS.length - 1, step: 1, value: STEPS.indexOf(state.steps),
          format: (i) => String(STEPS[i]),
          onInput: (i) => { state.steps = STEPS[i]; update(); } }),
        select({ label: tr('opt.sampler'), value: state.sampler,
          options: [['ddim', tr('opt.sampler.ddim')], ['heun', tr('opt.sampler.heun')]],
          onChange: (v) => { state.sampler = v; enableEta(); update(); } }),
        eta,
        select({ label: tr('opt.model'), value: state.schedule,
          options: Object.keys(MODELS).map((k) => [k, tr(`opt.model.${k}`)]),
          onChange: (v) => { state.schedule = v; update(); } }),
        select({ label: tr('opt.dataset'), value: state.dataset,
          options: Object.keys(DATASETS_2D).map((k) => [k, tr(`opt.dataset.${k}`)]),
          onChange: (v) => { state.dataset = v; update(); } }),
        button(tr('demo.sampling-2d.noise'), () => { state.seed += 1; update(); })),
      status);

    onTheme(draw, body);
    await recompute();
  },
};
