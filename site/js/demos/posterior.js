// Chapter 2: what the network should predict. For a finite dataset the
// minimiser of the regression loss has a closed form: given a noisy point x_t,
// the posterior over the data point it came from is
//   w_i ∝ exp(-|x_t - alpha_t x0_i|^2 / (2 sigma_t^2)),
// and the optimal prediction of x_0 is the posterior mean sum_i w_i x0_i.

import { DATASETS_2D } from '../core/data2d.js';
import { getSchedule } from '../core/paths.js';
import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { mathSpan } from '../math.js';
import { linspace, Plane } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { animate, button, checkbox, controls, el, legend, select, slider } from '../ui.js';

const N = 300;
const RANGE = 3.2;
const T_MIN = 0.02, T_MAX = 0.98;
const ARROW_SCALE = 0.35; // the arrow at the probe is -ARROW_SCALE * v ...
const ARROW_MAX = 2; // ... but at most this long (|v| grows without bound as t -> 0)
const FIELD = linspace(-3, 3, 17);
const FIELD_LENGTH = 0.27; // every field arrow has this length; opacity encodes |v|

/**
 * Optimal predictions at the point (x, y) and time t for the dataset `data`
 * (flat Float32Array of points). Returns the posterior mean of x_0, the
 * velocity v = dAlpha E[x_0 | x_t] + dSigma E[eps | x_t], the effective number
 * of data points 1 / sum w_i^2 and the largest weight. If `weights` is given
 * it receives the normalised weights w_i.
 */
export function optimalPrediction(schedule, data, x, y, t, weights = null) {
  const a = schedule.alpha(t), s = schedule.sigma(t), n = data.length / 2;
  const logw = new Float64Array(n);
  let top = -Infinity;
  for (let i = 0; i < n; i++) {
    const dx = x - a * data[2 * i], dy = y - a * data[2 * i + 1];
    logw[i] = -(dx * dx + dy * dy) / (2 * s * s);
    if (logw[i] > top) top = logw[i];
  }
  // Log-sum-exp: subtracting the largest exponent keeps at least one term equal to 1.
  let sum = 0;
  for (let i = 0; i < n; i++) { logw[i] = Math.exp(logw[i] - top); sum += logw[i]; }
  let mx = 0, my = 0, squares = 0;
  for (let i = 0; i < n; i++) {
    const w = logw[i] / sum;
    mx += w * data[2 * i]; my += w * data[2 * i + 1]; squares += w * w;
    if (weights) weights[i] = w;
  }
  const ex = (x - a * mx) / s, ey = (y - a * my) / s; // E[eps | x_t]
  const da = schedule.dAlpha(t), ds = schedule.dSigma(t);
  return { x0: [mx, my], v: [da * mx + ds * ex, da * my + ds * ey], nEff: 1 / squares, wMax: 1 / sum };
}

const signed = (v) => {
  const text = Math.abs(v).toFixed(2);
  return (v < 0 && Number(text) !== 0 ? '−' : '') + text;
};

export default {
  options: {
    dataset: { default: 'ring', values: Object.keys(DATASETS_2D) },
    schedule: { default: 'linear', values: ['linear', 'cosine'] },
    t: { default: 0.5, min: 0.02, max: 0.98 },
    field: { default: false },
  },

  mount(body, options) {
    const state = { ...options, t: Math.min(T_MAX, Math.max(T_MIN, options.t)), probe: [1.0, 1.4] };
    let data;
    const weights = new Float64Array(N);

    const plane = new Plane({ range: RANGE });
    plane.canvas.style.cursor = 'crosshair';
    plane.canvas.style.touchAction = 'none'; // a drag moves the probe, not the page
    const status = el('div', { class: 'status' });

    function reseed() {
      data = DATASETS_2D[state.dataset].generate(N, makeRng(7));
    }

    function drawField(schedule, c) {
      const arrows = [];
      let largest = 0;
      for (const y of FIELD) {
        for (const x of FIELD) {
          const { v } = optimalPrediction(schedule, data.x, x, y, state.t);
          const speed = Math.hypot(v[0], v[1]);
          largest = Math.max(largest, speed);
          arrows.push([x, y, v[0], v[1], speed]);
        }
      }
      for (const [x, y, vx, vy, speed] of arrows) {
        if (speed < 1e-9) continue;
        const ux = -vx / speed * FIELD_LENGTH, uy = -vy / speed * FIELD_LENGTH;
        plane.arrow(x - 0.5 * ux, y - 0.5 * uy, ux, uy,
          { color: c.ink2, width: 1, head: 3.5, alpha: 0.12 + 0.5 * speed / largest });
      }
    }

    function draw() {
      if (!plane.w) return;
      const c = colors(), schedule = getSchedule(state.schedule), { ctx } = plane;
      const [x, y] = state.probe;
      const { x0, v, nEff, wMax } = optimalPrediction(schedule, data.x, x, y, state.t, weights);

      plane.clear(); plane.axes();
      if (state.field) drawField(schedule, c);

      // One line per data point; its opacity is the posterior weight relative to the largest one.
      ctx.strokeStyle = c.ink; ctx.lineWidth = 0.7;
      for (let i = 0; i < N; i++) {
        const alpha = 0.4 * weights[i] / wMax;
        if (alpha < 0.01) continue;
        ctx.globalAlpha = alpha;
        ctx.beginPath(); ctx.moveTo(plane.px(x), plane.py(y)); ctx.lineTo(plane.px(data.x[2 * i]), plane.py(data.x[2 * i + 1]));
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      plane.points(data.x, { labels: data.label, color: c.series, radius: 2, alpha: 0.9 });

      // Posterior mean: a ring.
      plane.marker(x0[0], x0[1], { color: c.ink, radius: 5.5 });
      ctx.beginPath(); ctx.arc(plane.px(x0[0]), plane.py(x0[1]), 3, 0, 2 * Math.PI); ctx.fillStyle = c.bg; ctx.fill();

      // Sampling moves against v, because t decreases. Drawn over the ring: for
      // the linear schedule the arrow points exactly at it and can end on it.
      const speed = Math.hypot(v[0], v[1]);
      const k = -Math.min(ARROW_SCALE, ARROW_MAX / Math.max(speed, 1e-12));
      plane.arrow(x, y, k * v[0], k * v[1], { color: c.ink, width: 2, head: 6 });

      // Probe: a filled disc.
      plane.marker(x, y, { color: c.ink, radius: 4.5 });

      // Non-breaking spaces (and a word joiner after "|") keep each item on one line.
      status.textContent = [
        `t = ${state.t.toFixed(2)}`,
        `${tr('demo.posterior.neff')} = ${nEff.toFixed(1)}`,
        `E[x₀ |\u2060 xₜ] = (${signed(x0[0])}, ${signed(x0[1])})`,
        `|v| = ${speed.toFixed(2)}`,
      ].map((item) => item.replaceAll(' ', '\u00a0')).join('    ');
    }
    plane.draw = draw;

    // The probe follows the pointer while a button is down; a click moves it too.
    const limit = RANGE - 0.1;
    const moveProbe = (e) => {
      state.probe = plane.world(e).map((u) => Math.min(limit, Math.max(-limit, u)));
      draw();
    };
    plane.canvas.addEventListener('pointerdown', (e) => { plane.canvas.setPointerCapture(e.pointerId); moveProbe(e); });
    plane.canvas.addEventListener('pointermove', (e) => { if (e.buttons) moveProbe(e); });

    const time = slider({ label: 't', min: T_MIN, max: T_MAX, step: 0.01, value: state.t, format: (v) => v.toFixed(2),
      onInput: (v) => { state.t = v; draw(); } });
    const setTime = (t) => { state.t = t; time.value = t; draw(); };

    // Play runs in the direction of sampling: from noise (t near 1) to data (t near 0).
    let stop = null;
    const play = button(tr('ui.play'), () => {
      if (stop) { stop(); stop = null; play.textContent = tr('ui.play'); return; }
      play.textContent = tr('ui.pause');
      let t = T_MAX;
      setTime(t);
      stop = animate(() => {
        t = Math.max(T_MIN, t - 0.004);
        setTime(t);
        if (t <= T_MIN) { stop = null; play.textContent = tr('ui.play'); return false; }
        return true;
      });
    });

    const key = legend([
      ['var(--c1)', tr('demo.posterior.legend.data'), 'dot'],
      ['var(--ink-3)', tr('demo.posterior.legend.weight')],
      ['var(--ink)', tr('demo.posterior.legend.probe'), 'dot'],
      ['var(--bg)', tr('demo.posterior.legend.mean'), 'dot'],
      ['var(--ink)', tr('demo.posterior.legend.direction', { scale: ARROW_SCALE, max: ARROW_MAX })],
      ['var(--ink-2)', tr('demo.posterior.legend.field')],
    ]);
    const swatch = (i) => key.children[i].firstChild;
    // The data entry shows three class colours (two for a two-class dataset);
    // the posterior mean is a ring, as on the canvas.
    const third = el('i', { class: 'dot', style: 'background:var(--c3)' });
    swatch(0).after(el('i', { class: 'dot', style: 'background:var(--c2)' }), third);
    swatch(0).style.marginRight = '0.12em';
    swatch(3).style.boxShadow = 'inset 0 0 0 0.16em var(--ink)';
    const fieldEntry = key.children[5];
    function updateLegend() {
      const three = DATASETS_2D[state.dataset].classes >= 3;
      third.style.display = three ? '' : 'none';
      third.previousSibling.style.marginRight = three ? '0.12em' : '';
      fieldEntry.hidden = !state.field;
    }

    // Controls sit under the plane, so that on a phone they stay next to it and the text follows.
    body.append(
      el('div', { class: 'stage side' },
        el('div', { class: 'panel' },
          plane.root,
          controls(
            time, play,
            select({ label: tr('opt.schedule'), value: state.schedule,
              options: ['linear', 'cosine'].map((k) => [k, tr(`opt.schedule.${k}`)]),
              onChange: (v) => { state.schedule = v; draw(); } }),
            select({ label: tr('opt.dataset'), value: state.dataset,
              options: Object.keys(DATASETS_2D).map((k) => [k, tr(`opt.dataset.${k}`)]),
              onChange: (v) => { state.dataset = v; reseed(); updateLegend(); draw(); } }),
            checkbox({ label: tr('demo.posterior.field'), value: state.field,
              onChange: (v) => { state.field = v; updateLegend(); draw(); } })),
          status),
        el('div', { class: 'panel' },
          el('div', { class: 'status', style: 'margin-top:0;white-space:normal' }, mathSpan(tr('demo.posterior.explain'))),
          key)));

    reseed();
    updateLegend();
    onTheme(draw, body);
  },
};
