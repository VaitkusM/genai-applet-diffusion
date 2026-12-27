// Chapter 1: the log signal-to-noise ratio lambda(t) = log(alpha_t^2 / sigma_t^2)
// of the three schedules. A schedule is a way of travelling along the lambda axis.

import { getSchedule, logSnr, SCHEDULES } from '../core/paths.js';
import { t as tr } from '../i18n.js';
import { Chart } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { controls, el, legend, slider } from '../ui.js';

const NAMES = ['linear', 'cosine', 'linear_beta']; // fixed order: series colours 1, 2, 3
const RANGE = 10; // the chart shows lambda in [-RANGE, RANGE]
const GRID = Array.from({ length: 999 }, (_, i) => (i + 1) / 1000); // open grid: lambda is infinite at t = 0 and 1

// Where each curve gets its direct label: [t, align, dx, dy]. Linear and cosine
// run close together; each is labelled on the side where it is the outer curve.
const LABELS = {
  linear: [0.06, 'left', 8, -4],
  cosine: [0.8, 'left', 7, -9],
  linear_beta: [0.42, 'right', -8, 9],
};

const signed = (v) => (v < 0 ? '−' : '') + Math.abs(v);

function formatLambda(v) {
  if (!Number.isFinite(v)) return v > 0 ? '+∞' : '−∞';
  const text = Math.abs(v).toFixed(2);
  return (v < 0 && Number(text) !== 0 ? '−' : '') + text;
}

export default {
  options: {
    t: { default: 0.5, min: 0, max: 1 },
  },

  mount(body, options) {
    const state = { t: Math.min(1, Math.max(0, options.t)) };
    for (const name of NAMES) if (!SCHEDULES[name]) throw new Error(`unknown schedule: ${name}`);
    const curves = NAMES.map((name) => GRID.map((t) => logSnr(getSchedule(name), t)));

    const chart = new Chart({
      yRange: [-RANGE, RANGE], xLabel: 't', yLabel: 'λ(t) = log(αₜ²/σₜ²)',
      xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [-10, -5, 0, 5, 10], format: signed, aspect: 2.2,
    });
    chart.margin.left = 50;
    chart.root.style.minHeight = '13rem'; // on a phone the aspect ratio alone would make the chart too flat
    const status = el('div', { class: 'status' });

    function draw() {
      const c = colors(), t = state.t;
      chart.clear(); chart.axes();
      // The line lambda = 0 (equal signal and noise) is drawn stronger than the grid.
      chart.line([0, 1], [0, 0], { color: c.ink3, width: 1 });
      chart.label(1, RANGE, tr('demo.snr.signal'), { color: c.ink3, align: 'right', dx: -6, dy: 10 });
      chart.label(0, -RANGE, tr('demo.snr.noise'), { color: c.ink3, dx: 6, dy: -10 });

      NAMES.forEach((name, k) => chart.line(GRID, curves[k], { color: c.series[k] }));
      chart.cursor(t);
      // cos(pi/2) is 1e-17 in floating point, not 0: at the ends of the range use the exact limits.
      const values = NAMES.map((name) => {
        const schedule = getSchedule(name);
        if (schedule.sigma(t) < 1e-9) return Infinity;
        if (schedule.alpha(t) < 1e-9) return -Infinity;
        return logSnr(schedule, t);
      });
      values.forEach((v, k) => { if (Math.abs(v) <= RANGE) chart.dot(t, v, c.series[k]); });
      for (const name of NAMES) {
        const [at, align, dx, dy] = LABELS[name];
        chart.label(at, logSnr(getSchedule(name), at), tr(`demo.snr.label.${name}`), { color: c.ink, align, dx, dy });
      }

      // Non-breaking spaces keep each item on one line.
      status.textContent = [`t = ${t.toFixed(2)}`,
        ...NAMES.map((name, k) => `λ (${tr(`demo.snr.label.${name}`)}) = ${formatLambda(values[k])}`),
      ].map((item) => item.replaceAll(' ', '\u00a0')).join('    ');
    }
    chart.draw = draw;

    const time = slider({ label: 't', min: 0, max: 1, step: 0.01, value: state.t, format: (v) => v.toFixed(2),
      onInput: (v) => { state.t = v; draw(); } });
    const setTime = (t) => { state.t = t; time.value = t; draw(); };
    // Dragging on the chart moves the cursor.
    chart.canvas.style.cursor = 'ew-resize';
    chart.canvas.style.touchAction = 'pan-y'; // a horizontal drag moves the cursor, a vertical one scrolls
    chart.canvas.addEventListener('pointerdown', (e) => { chart.canvas.setPointerCapture(e.pointerId); setTime(chart.xAt(e)); });
    chart.canvas.addEventListener('pointermove', (e) => { if (e.buttons) setTime(chart.xAt(e)); });

    body.append(
      el('div', { style: 'max-width:44rem' },
        chart.root,
        legend(NAMES.map((name, k) => [`var(--c${k + 1})`, tr(`opt.schedule.${name}`)]))),
      controls(time),
      status);

    onTheme(draw, body);
  },
};
