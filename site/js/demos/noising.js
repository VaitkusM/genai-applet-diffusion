// Chapter 1: the forward process x_t = alpha_t x_0 + sigma_t eps on a 2D
// dataset and on an image, next to the schedule curves.

import { DATASETS_2D } from '../core/data2d.js';
import { drawImage, imageCanvas, loadSamples, PIXELS } from '../core/image.js';
import { addNoise, getSchedule, SCHEDULES } from '../core/paths.js';
import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { Chart, linspace, Plane } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { animate, button, controls, el, select, slider } from '../ui.js';

const N = 700;

export default {
  options: {
    dataset: { default: 'moons', values: Object.keys(DATASETS_2D) },
    schedule: { default: 'linear', values: Object.keys(SCHEDULES) },
    t: { default: 0.3, min: 0, max: 1 },
  },

  async mount(body, options) {
    const samples = await loadSamples();
    const state = { ...options, image: 5 };
    let data, noise, imageNoise;

    const plane = new Plane({ range: 3.2 });
    const chart = new Chart({ xLabel: 't', xTicks: [0, 0.5, 1], yTicks: [0, 0.5, 1], aspect: 1.35 });
    const picture = imageCanvas();
    picture.style.width = '100%';
    const status = el('div', { class: 'status' });

    function reseed() {
      const rng = makeRng(11);
      data = DATASETS_2D[state.dataset].generate(N, rng);
      noise = rng.normals(2 * N);
      imageNoise = rng.normals(PIXELS);
    }

    function draw() {
      const c = colors(), schedule = getSchedule(state.schedule), t = state.t;
      plane.clear(); plane.axes();
      plane.points(addNoise(schedule, data.x, noise, t), { labels: data.label, color: c.series, radius: 1.8, alpha: 0.75 });

      drawImage(picture, addNoise(schedule, samples.images[state.image], imageNoise, t));

      const ts = linspace(0, 1, 101);
      chart.clear(); chart.axes();
      chart.line(ts, ts.map(schedule.alpha), { color: c.series[0] });
      chart.line(ts, ts.map(schedule.sigma), { color: c.series[1] });
      chart.cursor(t);
      chart.dot(t, schedule.alpha(t), c.series[0]);
      chart.dot(t, schedule.sigma(t), c.series[1]);
      chart.label(0.12, schedule.alpha(0.12), 'αₜ', { color: c.ink, dx: 8, dy: -8 });
      chart.label(0.88, schedule.sigma(0.88), 'σₜ', { color: c.ink, align: 'right', dx: -8, dy: -8 });

      const a = schedule.alpha(t), s = schedule.sigma(t);
      // cos(pi/2) is 1e-17 in floating point, not 0: treat tiny coefficients as zero.
      const ratio = (a * a) / (s * s);
      const snr = s < 1e-9 ? '∞' : a < 1e-9 ? '0' : ratio >= 1000 ? Math.round(ratio).toString() : ratio.toPrecision(3);
      status.textContent = `t = ${t.toFixed(2)}    α = ${a.toFixed(3)}    σ = ${s.toFixed(3)}    SNR = α²/σ² = ${snr}`;
    }
    plane.draw = chart.draw = draw;

    const time = slider({ label: 't', min: 0, max: 1, step: 0.01, value: state.t, format: (v) => v.toFixed(2),
      onInput: (v) => { state.t = v; draw(); } });
    const setTime = (t) => { state.t = t; time.value = t; draw(); };
    // Dragging on the chart moves the cursor.
    chart.canvas.style.cursor = 'ew-resize';
    chart.canvas.style.touchAction = 'pan-y'; // a horizontal drag moves the cursor instead of scrolling
    chart.canvas.addEventListener('pointerdown', (e) => { chart.canvas.setPointerCapture(e.pointerId); setTime(chart.xAt(e)); });
    chart.canvas.addEventListener('pointermove', (e) => { if (e.buttons) setTime(chart.xAt(e)); });

    let stop = null;
    const play = button(tr('ui.play'), () => {
      if (stop) { stop(); stop = null; play.textContent = tr('ui.play'); return; }
      play.textContent = tr('ui.pause');
      let t = state.t >= 1 ? 0 : state.t;
      stop = animate(() => {
        t = Math.min(1, t + 0.006);
        setTime(t);
        if (t >= 1) { stop = null; play.textContent = tr('ui.play'); return false; }
        return true;
      });
    });

    body.append(
      el('div', { class: 'stage cols-3' },
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.noising.points')), plane.root),
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.noising.image')), picture),
        el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.noising.coefficients')), chart.root)),
      controls(
        time, play,
        select({ label: tr('opt.schedule'), value: state.schedule,
          options: Object.keys(SCHEDULES).map((k) => [k, tr(`opt.schedule.${k}`)]),
          onChange: (v) => { state.schedule = v; draw(); } }),
        select({ label: tr('opt.dataset'), value: state.dataset,
          options: Object.keys(DATASETS_2D).map((k) => [k, tr(`opt.dataset.${k}`)]),
          onChange: (v) => { state.dataset = v; reseed(); draw(); } }),
        button(tr('ui.next-image'), () => { state.image = (state.image + 7) % samples.count; draw(); })),
      status);

    reseed();
    onTheme(draw, body);
  },
};
