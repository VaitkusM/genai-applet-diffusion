// Building block "(adaptive) layer normalisation": the feature vector of one
// token before normalisation, after it, and after a scale and shift that
// depend on the time. Scale and shift are fixed random linear functions of
// the time embedding here; a model learns them.

import { timestepEmbedding } from '../core/mlp.js';
import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { Surface } from '../plot.js';
import { canvasFont, colors, onTheme } from '../theme.js';
import { button, controls, el, slider } from '../ui.js';

const DIM = 12, EMB = 32, RANGE = 3.2;

export default {
  options: { t: { default: 0.3, min: 0, max: 1 }, seed: { default: 1, integer: true } },

  mount(body, options) {
    const state = { t: options.t, seed: options.seed };
    const surface = new Surface({ aspect: 2.1 });
    surface.root.style.minHeight = '13rem';
    const status = el('div', { class: 'status' });
    // The linear layer emb -> (scale, shift), as in DiTBlock.modulation but with fixed random weights.
    const layer = makeRng(42), toScale = Array.from({ length: DIM * EMB }, () => 0.09 * layer.normal()),
      toShift = Array.from({ length: DIM * EMB }, () => 0.12 * layer.normal());

    function rows() {
      const rng = makeRng(10 + state.seed);
      const offset = 0.8 * rng.normal(), spread = 0.4 + 1.2 * rng.uniform();
      const x = Array.from({ length: DIM }, () => offset + spread * rng.normal());
      const mean = x.reduce((a, b) => a + b) / DIM;
      const std = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / DIM);
      const normalised = x.map((v) => (v - mean) / std);
      const emb = new Float32Array(EMB);
      timestepEmbedding(state.t, EMB, emb, 0);
      const dot = (weights, j) => emb.reduce((sum, e, i) => sum + weights[j * EMB + i] * e, 0);
      const adaptive = normalised.map((v, j) => v * (1 + dot(toScale, j)) + dot(toShift, j));
      return [x, normalised, adaptive];
    }

    function draw() {
      const c = colors(), { ctx, w, h } = surface, data = rows();
      const titles = ['x', 'LayerNorm(x)', 'AdaLN(x, t)'];
      surface.clear();
      ctx.font = canvasFont();
      const column = w / 3, pad = 14, top = 22, bottom = 8, mid = top + (h - top - bottom) / 2, unit = (h - top - bottom) / (2 * RANGE);
      data.forEach((values, k) => {
        const left = k * column + pad, width = column - 2 * pad, bar = width / DIM;
        ctx.fillStyle = c.ink2; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.fillText(titles[k], left + width / 2, 4);
        ctx.strokeStyle = c.rule; ctx.lineWidth = 1;
        ctx.beginPath();
        for (const level of [-1, 0, 1]) { ctx.moveTo(left, mid - level * unit); ctx.lineTo(left + width, mid - level * unit); }
        ctx.stroke();
        values.forEach((v, j) => {
          const clipped = Math.max(-RANGE, Math.min(RANGE, v));
          ctx.fillStyle = c.series[k === 0 ? 2 : k === 1 ? 0 : 1];
          ctx.fillRect(left + j * bar + 1, Math.min(mid, mid - clipped * unit), bar - 2, Math.abs(clipped * unit));
        });
      });
      const stats = data.map((values) => {
        const mean = values.reduce((a, b) => a + b) / DIM;
        return [mean, Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / DIM)];
      });
      status.textContent = stats.map(([mean, std], k) => `${titles[k]}: ${tr('demo.norm-block.mean')} ${mean.toFixed(2)}, ${tr('demo.norm-block.std')} ${std.toFixed(2)}`).join('    ');
    }
    surface.draw = draw;

    body.append(
      el('div', { style: 'max-width:44rem' }, surface.root),
      controls(
        slider({ label: 't', min: 0, max: 1, step: 0.01, value: state.t, format: (v) => v.toFixed(2), onInput: (v) => { state.t = v; draw(); } }),
        button(tr('demo.norm-block.new-input'), () => { state.seed += 1; draw(); })),
      status);
    onTheme(draw, body);
  },
};
