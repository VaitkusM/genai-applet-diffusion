// Chapter on training: fit the 2D model in the browser (core/train2d.js, the
// mirror of diffusion/train.py) and show the loss next to samples drawn from
// the current weights.

import { DATASETS_2D } from '../core/data2d.js';
import { MLP } from '../core/mlp.js';
import { makeRng } from '../core/rng.js';
import { trajectory, wrapToyModel } from '../core/toy2d.js';
import { Trainer2D } from '../core/train2d.js';
import { t as tr } from '../i18n.js';
import { Chart, Plane } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { animate, button, controls, el, legend, select } from '../ui.js';

const N_DATA = 600; // data points drawn in the background
const N_SAMPLES = 400; // points sampled from the model
const SAMPLE_STEPS = 20; // sampler steps per refresh
const REFRESH = 50; // training steps between two refreshes of the samples
const FRAME_MS = 12; // training time per animation frame
const SMOOTHING = 0.98; // factor of the exponential average of the loss

const SCHEDULES = ['linear', 'cosine'];
const PRED_TYPES = ['v', 'x0', 'eps'];
const TIME_SAMPLING = ['uniform', 'logit_normal'];

const STALE = Symbol('stale'); // rejection of a sampling run that is no longer wanted

/** A copy of an MLP with its current weights. */
function copyModel(model) {
  const copy = new MLP({ numClasses: model.numClasses, hidden: model.layers[0].nOut, layers: model.layers.length - 1 });
  copy.layers.forEach((layer, l) => { layer.W.set(model.layers[l].W); layer.b.set(model.layers[l].b); });
  return copy;
}

/** Axis from 0 to at least `max` with a round tick spacing: { top, ticks, digits }. */
function niceAxis(max, intervals = 4) {
  const rough = max / intervals, magnitude = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].find((m) => m * magnitude >= rough * (1 - 1e-9)) * magnitude;
  const count = Math.max(1, Math.ceil(max / step - 1e-9));
  return {
    top: count * step,
    ticks: Array.from({ length: count + 1 }, (_, i) => Number((i * step).toPrecision(12))),
    digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)),
  };
}

export default {
  options: {
    dataset: { default: 'moons', values: Object.keys(DATASETS_2D) },
    schedule: { default: 'linear', values: SCHEDULES },
    pred: { default: 'v', values: PRED_TYPES },
    time: { default: 'uniform', values: TIME_SAMPLING },
    steps: { default: 3000, min: 100, max: 100000, integer: true },
    autostart: { default: false },
  },

  mount(body, options) {
    const state = { dataset: options.dataset, schedule: options.schedule, pred: options.pred, time: options.time };
    const budget = options.steps >= 1 ? Math.round(options.steps) : 3000;

    // The same initial noise for every refresh and every model: the points move as the model improves.
    const noise = makeRng(7).normals(2 * N_SAMPLES);
    let data, labels; // background data; fixed class of every sampled point
    let trainer, seed = 0;
    let raw, smooth, average, maxSmooth; // loss per step, its bias-corrected exponential average
    let target; // step count at which training pauses
    let samples = null, sampledAt = 0; // what the left panel shows, and the step it belongs to
    let running = false, visible = true, stop = null;
    let rate = null, rateTime = 0, rateSteps = 0;

    const plane = new Plane({ range: 3.2, aspect: 1.2 });
    const chart = new Chart({ xLabel: tr('demo.training-2d.step'), aspect: 1 });
    chart.margin.right = 22; // room for the last tick label
    const samplesTitle = el('div', { class: 'panel-title' });
    const status = el('div', { class: 'status' });

    function drawPlane() {
      const c = colors();
      plane.clear(); plane.axes();
      plane.points(data.x, { color: c.ink3, radius: 1.3, alpha: 0.55 });
      if (samples) plane.points(samples, { labels, color: c.series, radius: 2, alpha: 0.85 });
      samplesTitle.textContent = tr('demo.training-2d.samples', { n: N_SAMPLES, step: sampledAt });
    }

    /** The raw loss reduced to its minimum and maximum per horizontal pixel. */
    function envelope(buckets) {
      const n = raw.length, xs = [], ys = [];
      if (n <= 2 * buckets) {
        for (let i = 0; i < n; i++) { xs.push(i + 1); ys.push(raw[i]); }
        return [xs, ys];
      }
      for (let b = 0; b < buckets; b++) {
        const from = Math.floor(b * n / buckets), to = Math.floor((b + 1) * n / buckets);
        let lo = from, hi = from;
        for (let i = from + 1; i < to; i++) {
          if (raw[i] < raw[lo]) lo = i;
          if (raw[i] > raw[hi]) hi = i;
        }
        for (const i of lo < hi ? [lo, hi] : [hi, lo]) { xs.push(i + 1); ys.push(raw[i]); }
      }
      return [xs, ys];
    }

    function drawChart() {
      const c = colors(), n = raw.length;
      const xAxis = niceAxis(Math.max(budget, Math.ceil(n / budget) * budget));
      const yAxis = niceAxis(n ? maxSmooth : 1);
      chart.xRange = [0, Math.max(budget, Math.ceil(n / budget) * budget)];
      chart.xTicks = xAxis.ticks.filter((x) => x <= chart.xRange[1]);
      chart.yRange = [0, yAxis.top];
      chart.yTicks = yAxis.ticks;
      chart.format = (v) => v.toFixed(yAxis.digits);
      chart.clear(); chart.axes();
      if (!n) return;
      const width = Math.max(50, Math.round(chart.w - chart.margin.left - chart.margin.right));
      const [xs, ys] = envelope(width);
      chart.line(xs, ys, { color: c.ink3, width: 1, alpha: 0.7 });
      const stride = Math.max(1, Math.floor(n / (2 * width))), sx = [], sy = [];
      for (let i = 0; i < n; i += stride) { sx.push(i + 1); sy.push(smooth[i]); }
      sx.push(n); sy.push(smooth[n - 1]);
      chart.line(sx, sy, { color: c.accent, width: 2 });
      chart.dot(n, smooth[n - 1], c.accent);
    }

    function drawStatus() {
      const n = raw.length;
      status.textContent = tr('demo.training-2d.status', {
        step: n, target,
        loss: n ? smooth[n - 1].toFixed(3) : '–',
        rate: rate === null ? '–' : Math.round(rate),
      });
    }

    function drawAll() { drawPlane(); drawChart(); drawStatus(); }
    plane.draw = drawPlane;
    chart.draw = drawChart;

    // Sample from a copy of the current weights, one network evaluation per task, so that the page stays
    // responsive and training continues meanwhile. Only one run at a time; a run whose trainer has been
    // replaced is abandoned.
    let sampling = false, again = false;
    async function refresh() {
      if (sampling) { again = true; return; }
      sampling = true;
      try {
        do {
          again = false;
          const current = trainer, step = current.steps, cond = labels;
          const model = copyModel(current.model);
          const toy = wrapToyModel(model, state.dataset, state.schedule, state.pred);
          toy.predict = (x, t, label) => new Promise((resolve, reject) => setTimeout(() => {
            if (current === trainer) resolve(model.forward(x, t, label)); else reject(STALE);
          }, 0));
          try {
            const { states } = await trajectory(toy, noise, { steps: SAMPLE_STEPS, label: cond });
            samples = states[states.length - 1]; sampledAt = step;
            drawPlane();
          } catch (error) {
            if (error !== STALE) throw error;
            again = true;
          }
        } while (again);
      } finally {
        sampling = false;
      }
    }

    function record(loss) {
      const k = raw.length + 1;
      average = SMOOTHING * average + (1 - SMOOTHING) * loss;
      const corrected = average / (1 - SMOOTHING ** k);
      raw.push(loss); smooth.push(corrected);
      if (corrected > maxSmooth) maxSmooth = corrected;
    }

    /** New weights, empty loss history; training keeps running if it was running. */
    function reset() {
      const rng = makeRng(11);
      data = DATASETS_2D[state.dataset].generate(N_DATA, rng);
      labels = Int32Array.from({ length: N_SAMPLES }, () => rng.int(DATASETS_2D[state.dataset].classes));
      trainer = new Trainer2D({
        dataset: state.dataset, schedule: state.schedule, predType: state.pred, timeSampling: state.time, seed,
      });
      raw = []; smooth = []; average = 0; maxSmooth = 0;
      target = budget;
      samples = null; sampledAt = 0;
      rateTime = performance.now(); rateSteps = 0;
      if (!running) rate = null;
      drawAll();
      refresh(); // step 0: what the untrained network produces
    }

    function frame() {
      const start = performance.now();
      while (trainer.steps < target) {
        record(trainer.step());
        if (trainer.steps % REFRESH === 0 || performance.now() - start > FRAME_MS) break;
      }
      const done = trainer.steps >= target;
      if (done || trainer.steps % REFRESH === 0) refresh();
      const now = performance.now();
      if (now - rateTime >= 500 || (done && now > rateTime && rate === null)) {
        rate = 1000 * (trainer.steps - rateSteps) / (now - rateTime);
        rateTime = now; rateSteps = trainer.steps;
      }
      drawChart(); drawStatus();
      if (done) { running = false; stop = null; toggle.textContent = tr('demo.training-2d.train'); }
      return !done;
    }

    /** Start or stop the loop so that it runs exactly while training is on and the demo is on screen. */
    function sync() {
      const want = running && visible;
      if (want && !stop) {
        rateTime = performance.now(); rateSteps = trainer.steps;
        stop = animate(frame);
      } else if (!want && stop) {
        stop(); stop = null;
        refresh(); // show the model as it is now
      }
      toggle.textContent = tr(running ? 'ui.pause' : 'demo.training-2d.train');
    }

    const toggle = button(tr('demo.training-2d.train'), () => {
      running = !running;
      if (running && trainer.steps >= target) target = trainer.steps + budget;
      sync();
      drawStatus();
    }, { primary: true });

    const choice = (key, label, values, prefix) => select({
      label: tr(label), value: state[key],
      options: values.map((v) => [v, tr(`${prefix}.${v}`)]),
      onChange: (v) => { state[key] = v; reset(); },
    });

    body.append(
      el('div', { class: 'stage side' },
        el('div', { class: 'panel' }, samplesTitle, plane.root),
        el('div', { class: 'panel' },
          el('div', { class: 'panel-title' }, tr('demo.training-2d.loss')), chart.root,
          legend([
            ['var(--ink-3)', tr('demo.training-2d.raw')],
            ['var(--accent)', tr('demo.training-2d.smoothed', { factor: SMOOTHING })],
          ]))),
      controls(
        toggle,
        button(tr('demo.training-2d.reset'), () => { seed++; reset(); }),
        choice('dataset', 'opt.dataset', Object.keys(DATASETS_2D), 'opt.dataset'),
        choice('schedule', 'opt.schedule', SCHEDULES, 'opt.schedule'),
        choice('pred', 'opt.pred', PRED_TYPES, 'opt.pred'),
        choice('time', 'opt.time', TIME_SAMPLING, 'opt.time')),
      status);

    reset();
    onTheme(drawAll, body);

    // Do not train while the demo is off screen.
    new IntersectionObserver((entries) => {
      visible = entries[entries.length - 1].isIntersecting;
      sync();
    }).observe(body);

    if (options.autostart) { running = true; sync(); }
  },
};
