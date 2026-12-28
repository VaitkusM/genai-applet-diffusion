// Building block "(adaptive) layer normalisation", as geometry.
//
// Tokens with three features are points in space. The mean of a token's
// features is its height above the plane of zero-mean vectors (drawn as the
// ground). Layer normalisation
//   1. subtracts the mean: the point drops onto that plane;
//   2. divides by the deviation: the point slides along the plane onto the
//      circle of radius sqrt(3);
// and then scale and shift, one number per feature, stretch the circle along
// the feature axes and move it. Plain layer normalisation uses learned
// constants for them; adaptive layer normalisation (AdaLN) computes them from
// the conditioning vector, here the time embedding plus a label vector. The
// weights of that computation are fixed random numbers in this picture; a
// model learns them (DiTBlock.modulation).

import { timestepEmbedding } from '../core/mlp.js';
import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { Surface } from '../plot.js';
import { canvasFont, colors, onTheme } from '../theme.js';
import { animate, button, controls, el, legend, select, slider } from '../ui.js';

const TOKENS = 36, EMB = 32, LABELS = 10, ROOT3 = Math.sqrt(3);
// An orthonormal frame: E3 is the mean direction (1, 1, 1) / sqrt(3); E1 and E2 span the zero-mean plane.
const E1 = [1 / Math.SQRT2, -1 / Math.SQRT2, 0], E2 = [1 / Math.sqrt(6), 1 / Math.sqrt(6), -2 / Math.sqrt(6)], E3 = [1 / ROOT3, 1 / ROOT3, 1 / ROOT3];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const lerp = (a, b, u) => a.map((v, i) => v + u * (b[i] - v));

export default {
  options: {
    mode: { default: 'adaptive', values: ['adaptive', 'plain'] },
    stage: { default: 3, min: 0, max: 3 },
    t: { default: 0.3, min: 0, max: 1 },
    label: { default: 3, min: 0, max: 9, integer: true },
    seed: { default: 1, integer: true },
  },

  mount(body, options) {
    const state = { ...options, yaw: 0.6, pitch: 0.42 };
    const surface = new Surface({ aspect: 1.5 });
    surface.root.style.minHeight = '17rem';
    surface.canvas.style.touchAction = 'none';
    surface.canvas.style.cursor = 'grab';
    const status = el('div', { class: 'status' }), readout = el('div', { class: 'status', style: 'margin-top:0.2rem' });

    // Fixed random weights: emb -> scale and shift (AdaLN), label vectors, and the constants of plain layer norm.
    const fixed = makeRng(11), numbers = (n, s) => Array.from({ length: n }, () => s * fixed.normal());
    const toScale = numbers(3 * EMB, 0.085), toShift = numbers(3 * EMB, 0.13);
    const labelVectors = Array.from({ length: LABELS }, () => numbers(EMB, 1));
    const plainScale = [0.35, -0.3, 0.1], plainShift = [0.5, -0.2, 0.6];

    function scaleShift() {
      if (state.mode === 'plain') return [plainScale, plainShift];
      const emb = new Float32Array(EMB);
      timestepEmbedding(state.t, EMB, emb, 0);
      for (let i = 0; i < EMB; i++) emb[i] += 0.5 * labelVectors[state.label][i]; // emb = time embedding + label embedding
      const apply = (weights) => [0, 1, 2].map((j) => emb.reduce((sum, e, i) => sum + weights[j * EMB + i] * e, 0));
      return [apply(toScale), apply(toShift)];
    }
    const affine = (p, [scale, shift]) => p.map((v, j) => v * (1 + scale[j]) + shift[j]);

    /** Positions of every token at the four stages: input, mean removed, normalised, scaled and shifted. */
    function stages(modulation) {
      const rng = makeRng(20 + state.seed);
      return Array.from({ length: TOKENS }, () => {
        const angle = 2 * Math.PI * rng.uniform(), radius = 0.5 + 2.6 * rng.uniform(), height = 0.3 + 1.2 * rng.normal();
        const x = [0, 1, 2].map((j) => radius * (Math.cos(angle) * E1[j] + Math.sin(angle) * E2[j]) + height * E3[j]);
        const mean = (x[0] + x[1] + x[2]) / 3, centred = x.map((v) => v - mean);
        const deviation = Math.sqrt(dot(centred, centred) / 3), normalised = centred.map((v) => v / deviation);
        return [x, centred, normalised, affine(normalised, modulation)];
      });
    }

    function draw() {
      const c = colors(), { ctx, w, h } = surface, modulation = scaleShift();
      const unit = Math.min(w / 9.5, h / 6.6), cy = h * 0.6, cx = w / 2;
      const cosY = Math.cos(state.yaw), sinY = Math.sin(state.yaw), cosP = Math.cos(state.pitch), sinP = Math.sin(state.pitch);
      // Orthographic view: the zero-mean plane is the ground, the mean direction points up.
      const project = (p) => {
        const a = dot(p, E1), b = dot(p, E2), up = dot(p, E3), depth = a * sinY + b * cosY;
        return [cx + unit * (a * cosY - b * sinY), cy - unit * (up * cosP + depth * sinP)];
      };
      const path = (points, close = false) => {
        ctx.beginPath();
        points.forEach((p, i) => { const [x, y] = project(p); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
        if (close) ctx.closePath();
      };
      const ring = (radius) => Array.from({ length: 73 }, (_, k) => {
        const a = 2 * Math.PI * k / 72;
        return [0, 1, 2].map((j) => radius * (Math.cos(a) * E1[j] + Math.sin(a) * E2[j]));
      });
      surface.clear();
      ctx.font = canvasFont(); ctx.lineWidth = 1; ctx.lineJoin = 'round';

      // ground: the plane of zero-mean vectors
      path(ring(3.4), true); ctx.fillStyle = c.panel; ctx.fill(); ctx.strokeStyle = c.rule; ctx.stroke();
      // the mean direction
      ctx.setLineDash([3, 3]); ctx.strokeStyle = c.ink3;
      path([E3.map((v) => -0.2 * v), E3.map((v) => 3.1 * v)]); ctx.stroke(); ctx.setLineDash([]);
      const text = (p, string, color = c.ink2) => { const [x, y] = project(p); ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(string, x, y); };
      text(E3.map((v) => 3.35 * v), tr('demo.norm-block.mean-axis'));
      // the three feature axes
      ['x₁', 'x₂', 'x₃'].forEach((name, j) => {
        const axis = [0, 0, 0]; axis[j] = 2.6;
        ctx.strokeStyle = c.ink3; path([[0, 0, 0], axis]); ctx.stroke();
        const label = [0, 0, 0]; label[j] = 2.85; text(label, name);
      });
      // the circle that normalisation maps to, and its image under scale and shift
      const circle = ring(ROOT3);
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = c.series[0]; ctx.globalAlpha = state.stage >= 1.5 ? 1 : 0.35; path(circle, true); ctx.stroke();
      ctx.strokeStyle = c.series[1]; ctx.globalAlpha = state.stage >= 2.5 ? 1 : 0.35; path(circle.map((p) => affine(p, modulation)), true); ctx.stroke();
      ctx.globalAlpha = 1; ctx.lineWidth = 1;

      // tokens: where they are at the current stage, with a trace back to the previous stage
      const k = Math.min(2, Math.floor(state.stage)), u = state.stage - k;
      for (const positions of stages(modulation)) {
        const now = lerp(positions[k], positions[k + 1], u);
        if (u > 0) { ctx.strokeStyle = c.ink3; ctx.globalAlpha = 0.5; path([positions[k], now]); ctx.stroke(); ctx.globalAlpha = 1; }
        const [x, y] = project(now);
        ctx.fillStyle = state.stage > 2 ? c.series[1] : state.stage > 1 ? c.series[0] : c.ink2;
        ctx.beginPath(); ctx.arc(x, y, 2.6, 0, 2 * Math.PI); ctx.fill();
      }

      const [scale, shift] = modulation, list = (values) => `(${values.map((v) => v.toFixed(2).replace('-', '−')).join(', ')})`;
      status.textContent = tr(`demo.norm-block.stage.${Math.round(state.stage)}`);
      readout.textContent = tr(`demo.norm-block.values.${state.mode}`, { scale: list(scale.map((s) => 1 + s)), shift: list(shift) });
    }
    surface.draw = draw;

    // Drag to turn the view.
    let grab = null;
    surface.canvas.addEventListener('pointerdown', (e) => { surface.canvas.setPointerCapture(e.pointerId); grab = [e.clientX, e.clientY, state.yaw, state.pitch]; });
    surface.canvas.addEventListener('pointermove', (e) => {
      if (!grab || !e.buttons) return;
      state.yaw = grab[2] + (e.clientX - grab[0]) * 0.01;
      state.pitch = Math.min(Math.PI / 2, Math.max(0, grab[3] + (e.clientY - grab[1]) * 0.01));
      draw();
    });
    surface.canvas.addEventListener('pointerup', () => { grab = null; });

    const stage = slider({ label: tr('demo.norm-block.stage'), min: 0, max: 3, step: 0.02, value: state.stage,
      format: (v) => String(Math.round(v)), onInput: (v) => { stopPlaying(); state.stage = v; draw(); } });
    let stop = null;
    const stopPlaying = () => { if (stop) stop(); stop = null; play.textContent = tr('ui.play'); };
    const play = button(tr('ui.play'), () => {
      if (stop) { stopPlaying(); return; }
      play.textContent = tr('ui.pause');
      let position = state.stage >= 3 ? 0 : state.stage;
      stop = animate(() => {
        position = Math.min(3, position + 0.012);
        state.stage = position; stage.value = position; draw();
        if (position >= 3) { stopPlaying(); return false; }
        return true;
      });
    });
    const time = slider({ label: 't', min: 0, max: 1, step: 0.01, value: state.t, format: (v) => v.toFixed(2), onInput: (v) => { state.t = v; draw(); } });
    const label = select({ label: tr('opt.label'), value: String(state.label), options: Array.from({ length: LABELS }, (_, d) => [String(d), String(d)]),
      onChange: (v) => { state.label = Number(v); draw(); } });
    const sync = () => { time.input.disabled = label.input.disabled = state.mode === 'plain'; };
    sync();

    body.append(
      el('div', { style: 'max-width:40rem' }, surface.root),
      legend([['var(--ink-2)', tr('demo.norm-block.legend.tokens'), 'dot'], ['var(--c1)', tr('demo.norm-block.legend.circle')], ['var(--c2)', tr('demo.norm-block.legend.image')]]),
      controls(stage, play,
        button(tr('demo.norm-block.top'), () => { state.pitch = state.pitch > 1.5 ? 0.42 : Math.PI / 2; draw(); }),
        button(tr('demo.norm-block.new-input'), () => { state.seed += 1; draw(); })),
      controls(
        select({ label: tr('demo.norm-block.mode'), value: state.mode,
          options: [['adaptive', tr('demo.norm-block.mode.adaptive')], ['plain', tr('demo.norm-block.mode.plain')]],
          onChange: (v) => { state.mode = v; sync(); draw(); } }),
        time, label),
      status, readout);
    onTheme(draw, body);
  },
};
