// Block "time": the two distributions from which training times are drawn
// (mirror of diffusion/train.py::sample_time), as densities and as draws.

import { makeRng } from '../core/rng.js';
import { sampleTime } from '../core/train2d.js';
import { t as tr } from '../i18n.js';
import { Chart, linspace } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { button, controls, el, legend, select } from '../ui.js';

const KINDS = ['uniform', 'logit_normal'];
const DRAWS = 256;

/** Density of t = sigmoid(z), z ~ N(0, 1): the normal density of logit(t) times d logit / dt. */
function logitNormalDensity(t) {
  const z = Math.log(t / (1 - t));
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI) / (t * (1 - t));
}

export default {
  options: { time: { default: 'logit_normal', values: KINDS } },

  mount(body, options) {
    const state = { kind: options.time, seed: 1 };
    const chart = new Chart({ xLabel: 't', yLabel: tr('demo.time-sampling.density'), xTicks: [0, 0.25, 0.5, 0.75, 1],
      yRange: [0, 2], yTicks: [0, 1, 2], aspect: 2.6 });
    chart.root.style.minHeight = '11rem';
    const ts = linspace(0.002, 0.998, 250);
    const status = el('div', { class: 'status' });

    function draw() {
      const c = colors(), rng = makeRng(state.seed);
      chart.clear(); chart.axes();
      // The draws, as ticks along the time axis.
      const { ctx } = chart;
      ctx.strokeStyle = c.series[KINDS.indexOf(state.kind)]; ctx.globalAlpha = 0.45; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < DRAWS; i++) {
        const x = chart.px(sampleTime(state.kind, rng));
        ctx.moveTo(x, chart.py(0)); ctx.lineTo(x, chart.py(0.16));
      }
      ctx.stroke(); ctx.globalAlpha = 1;
      chart.line([0, 1], [1, 1], { color: c.series[0], alpha: state.kind === 'uniform' ? 1 : 0.35 });
      chart.line(ts, ts.map(logitNormalDensity), { color: c.series[1], alpha: state.kind === 'logit_normal' ? 1 : 0.35 });
      status.textContent = tr('demo.time-sampling.draws', { n: DRAWS });
    }
    chart.draw = draw;

    body.append(
      el('div', { style: 'max-width:40rem' }, chart.root),
      legend(KINDS.map((kind, k) => [`var(--c${k + 1})`, tr(`opt.time.${kind}`)])),
      controls(
        select({ label: tr('opt.time'), value: state.kind, options: KINDS.map((k) => [k, tr(`opt.time.${k}`)]),
          onChange: (v) => { state.kind = v; draw(); } }),
        button(tr('demo.time-sampling.again'), () => { state.seed += 1; draw(); })),
      status);
    onTheme(draw, body);
  },
};
