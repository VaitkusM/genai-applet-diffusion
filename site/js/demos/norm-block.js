// Building block "(adaptive) layer normalisation", drawn as a pipeline over a
// grid of numbers: rows are tokens, columns are features.
//
//   x  --(per row: subtract the mean, divide by the deviation)-->  x_hat
//      --(per column: times scale, plus shift)-->  output
//
// Plain layer normalisation uses a learned scale and shift that are the same
// for every input. Adaptive layer normalisation (AdaLN) computes them from the
// conditioning vector, here the embedding of the time plus a label vector.
// The weights of that computation are fixed random numbers in this picture;
// a model learns them (DiTBlock.modulation).

import { timestepEmbedding } from '../core/mlp.js';
import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { Surface } from '../plot.js';
import { canvasFont, colors, onTheme } from '../theme.js';
import { button, controls, el, select, slider } from '../ui.js';

const TOKENS = 6, DIM = 12, EMB = 32, LABELS = 10;
const RANGE = 2.5; // values at +-RANGE get the full colour

/** Mix two "#rrggbb" colours: a + f (b - a). */
function mix(a, b, f) {
  const parse = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const x = parse(a), y = parse(b);
  return `rgb(${x.map((v, i) => Math.round(v + Math.min(1, Math.max(0, f)) * (y[i] - v))).join(',')})`;
}

const mean = (row) => row.reduce((a, b) => a + b) / row.length;
const deviation = (row) => { const m = mean(row); return Math.sqrt(row.reduce((a, b) => a + (b - m) ** 2, 0) / row.length); };

export default {
  options: {
    mode: { default: 'adaptive', values: ['adaptive', 'plain'] },
    t: { default: 0.3, min: 0, max: 1 },
    label: { default: 3, min: 0, max: 9, integer: true },
    seed: { default: 1, integer: true },
  },

  mount(body, options) {
    const state = { ...options, token: 1 };
    const surface = new Surface();
    surface.root.style.aspectRatio = 'auto';
    surface.root.style.height = '21rem';
    surface.canvas.style.touchAction = 'pan-y';
    const status = el('div', { class: 'status' });
    const note = el('div', { class: 'status', style: 'margin-top:0.2rem' });

    // Fixed random weights: emb -> scale and shift (AdaLN), label vectors, and the constants of plain layer norm.
    const fixed = makeRng(42), numbers = (n, s) => Array.from({ length: n }, () => s * fixed.normal());
    const toScale = numbers(DIM * EMB, 0.09), toShift = numbers(DIM * EMB, 0.12);
    const labelVectors = Array.from({ length: LABELS }, () => numbers(EMB, 1));
    const plainScale = numbers(DIM, 0.3), plainShift = numbers(DIM, 0.4);

    function compute() {
      const rng = makeRng(10 + state.seed);
      // Tokens with different offsets and spreads, so that normalisation has something to do.
      const x = Array.from({ length: TOKENS }, () => {
        const offset = 1.1 * rng.normal(), spread = 0.3 + 1.5 * rng.uniform();
        return Array.from({ length: DIM }, () => offset + spread * rng.normal());
      });
      const normalised = x.map((row) => { const m = mean(row), s = deviation(row); return row.map((v) => (v - m) / s); });
      let scale = plainScale, shift = plainShift;
      if (state.mode === 'adaptive') {
        const emb = new Float32Array(EMB);
        timestepEmbedding(state.t, EMB, emb, 0);
        for (let i = 0; i < EMB; i++) emb[i] += 0.5 * labelVectors[state.label][i]; // emb = time embedding + label embedding
        const dot = (weights, j) => emb.reduce((sum, e, i) => sum + weights[j * EMB + i] * e, 0);
        scale = Array.from({ length: DIM }, (_, j) => dot(toScale, j));
        shift = Array.from({ length: DIM }, (_, j) => dot(toShift, j));
      }
      const output = normalised.map((row) => row.map((v, j) => v * (1 + scale[j]) + shift[j]));
      return { grids: [x, normalised, output], scale, shift };
    }

    let layout = null; // geometry of the last drawing, for the pointer

    function draw() {
      const c = colors(), { ctx, w, h } = surface, { grids, scale, shift } = compute();
      const value = (v) => mix(c.bg, c.series[v >= 0 ? 0 : 1], Math.abs(v) / RANGE);
      const stats = w > 560 ? 58 : 0, gap = w > 560 ? 84 : 18, pad = 6;
      const panel = (w - 2 * pad - 2 * gap) / 3, heat = panel - stats, cell = heat / DIM, rowH = 21;
      const top = 70, bars = top + TOKENS * rowH + 30, barsH = h - bars - 8;
      const left = (k) => pad + k * (panel + gap);
      layout = { top, rowH, left, heat };
      surface.clear();
      ctx.font = canvasFont(); ctx.textBaseline = 'middle'; ctx.lineWidth = 1;

      const titles = [tr('demo.norm-block.input'), tr('demo.norm-block.normalised'), tr('demo.norm-block.output')];
      grids.forEach((grid, k) => {
        const x0 = left(k);
        ctx.fillStyle = c.ink; ctx.textAlign = 'left';
        ctx.fillText(titles[k], x0, 9);
        // the grid: rows are tokens, columns are features
        grid.forEach((row, i) => row.forEach((v, j) => {
          ctx.fillStyle = value(v);
          ctx.fillRect(x0 + j * cell, top + i * rowH, cell - 1, rowH - 1);
        }));
        ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5;
        ctx.strokeRect(x0 - 1.5, top + state.token * rowH - 1.5, heat + 2, rowH + 2); // the selected token
        ctx.lineWidth = 1;
        if (stats) { // mean and deviation of every row
          ctx.textAlign = 'right'; ctx.fillStyle = c.ink2;
          ctx.fillText('μ', x0 + heat + 26, top - 9); ctx.fillText('σ', x0 + heat + 54, top - 9);
          grid.forEach((row, i) => {
            ctx.fillStyle = i === state.token ? c.ink : c.ink2;
            ctx.fillText(mean(row).toFixed(1).replace('-0.0', '0.0'), x0 + heat + 28, top + i * rowH + rowH / 2);
            ctx.fillText(deviation(row).toFixed(1), x0 + heat + 56, top + i * rowH + rowH / 2);
          });
        }
        // the selected token as bars
        const mid = bars + barsH / 2, unit = barsH / (2 * 3.2);
        ctx.strokeStyle = c.rule;
        ctx.beginPath(); ctx.moveTo(x0, mid); ctx.lineTo(x0 + heat, mid); ctx.stroke();
        grid[state.token].forEach((v, j) => {
          const clipped = Math.max(-3.2, Math.min(3.2, v));
          ctx.fillStyle = c.series[v >= 0 ? 0 : 1];
          ctx.fillRect(x0 + j * cell + 1, Math.min(mid, mid - clipped * unit), cell - 3, Math.abs(clipped * unit));
        });
      });
      ctx.fillStyle = c.ink2; ctx.textAlign = 'left';
      ctx.fillText(tr('demo.norm-block.token', { n: state.token + 1 }), left(0), bars - 12);

      // scale and shift: one number per feature, drawn on top of the columns they act on
      const x2 = left(2);
      [[scale.map((s) => 1 + s), 34, '×', (v) => mix(c.bg, c.ink, 0.32 * v)], [shift, 50, '+', value]].forEach(([strip, y, sign, colour]) => {
        strip.forEach((v, j) => { ctx.fillStyle = colour(v); ctx.fillRect(x2 + j * cell, y, cell - 1, 13); });
        ctx.strokeStyle = c.ink3; ctx.strokeRect(x2 - 0.5, y - 0.5, heat, 14);
        ctx.fillStyle = c.ink; ctx.textAlign = 'right';
        ctx.fillText(sign, x2 - 5, y + 7);
      });

      // arrows between the grids
      [0, 1].forEach((k) => {
        const x = left(k) + panel + 4, y = top + TOKENS * rowH / 2, x1 = left(k + 1) - 8;
        ctx.strokeStyle = ctx.fillStyle = c.ink3;
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x1, y); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x1 + 5, y); ctx.lineTo(x1 - 1, y - 3.5); ctx.lineTo(x1 - 1, y + 3.5); ctx.fill();
      });
      if (stats) {
        ctx.fillStyle = c.ink2; ctx.textAlign = 'center';
        ctx.fillText('(x − μ) / σ', left(0) + panel + gap / 2, top + TOKENS * rowH / 2 - 12);
        ctx.fillText(tr('demo.norm-block.per-row'), left(0) + panel + gap / 2, top + TOKENS * rowH / 2 + 12);
        ctx.fillText('× , +', left(1) + panel + gap / 2, top + TOKENS * rowH / 2 - 12);
        ctx.fillText(tr('demo.norm-block.per-column'), left(1) + panel + gap / 2, top + TOKENS * rowH / 2 + 12);
      }

      note.textContent = tr(`demo.norm-block.strips.${state.mode}`);
      const s = grids.map((grid) => [mean(grid[state.token]), deviation(grid[state.token])]);
      status.textContent = tr('demo.norm-block.status', {
        n: state.token + 1, m0: s[0][0].toFixed(2), s0: s[0][1].toFixed(2), m2: s[2][0].toFixed(2), s2: s[2][1].toFixed(2) });
    }
    surface.draw = draw;

    // Pointing at a row of any grid selects that token.
    const pick = (event) => {
      if (!layout) return;
      const [, y] = surface.pointer(event), row = Math.floor((y - layout.top) / layout.rowH);
      if (row >= 0 && row < TOKENS && row !== state.token) { state.token = row; draw(); }
    };
    surface.canvas.addEventListener('pointermove', pick);
    surface.canvas.addEventListener('pointerdown', pick);

    const time = slider({ label: 't', min: 0, max: 1, step: 0.01, value: state.t, format: (v) => v.toFixed(2), onInput: (v) => { state.t = v; draw(); } });
    const label = select({ label: tr('opt.label'), value: String(state.label), options: Array.from({ length: LABELS }, (_, d) => [String(d), String(d)]),
      onChange: (v) => { state.label = Number(v); draw(); } });
    const sync = () => { time.input.disabled = label.input.disabled = state.mode === 'plain'; };
    sync();

    body.append(
      el('div', { style: 'max-width:48rem' }, surface.root), note,
      controls(
        select({ label: tr('demo.norm-block.mode'), value: state.mode,
          options: [['adaptive', tr('demo.norm-block.mode.adaptive')], ['plain', tr('demo.norm-block.mode.plain')]],
          onChange: (v) => { state.mode = v; sync(); draw(); } }),
        time, label,
        button(tr('demo.norm-block.new-input'), () => { state.seed += 1; draw(); })),
      status);
    onTheme(draw, body);
  },
};
