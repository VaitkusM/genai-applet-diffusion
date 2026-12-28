// Building block "MLP": a small fully connected network, 3 -> 5 -> 2, with
// the weights drawn as lines. Pointing at a unit shows the weighted sum it
// computes.

import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, legend } from '../ui.js';

const SVG = 'http://www.w3.org/2000/svg';
const SIZES = [3, 5, 2];
const W = 440, H = 262, RADIUS = 15;
const silu = (z) => z / (1 + Math.exp(-z));

function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

export default {
  options: { seed: { default: 2, integer: true } },

  mount(body, options) {
    const state = { weights: options.seed, input: 1, focus: null }; // focus: [layer, unit] or null
    const holder = el('div', { style: 'max-width:34rem' });
    const status = el('div', { class: 'status' });
    const position = (layer, unit) => [50 + layer * (W - 100) / (SIZES.length - 1), H / 2 + 14 + (unit - (SIZES[layer] - 1) / 2) * 44];

    function compute() {
      const rng = makeRng(100 + state.weights);
      // weights[l][j][i]: from unit i of layer l to unit j of layer l + 1
      const weights = [0, 1].map((l) => Array.from({ length: SIZES[l + 1] }, () => Array.from({ length: SIZES[l] }, () => rng.normal())));
      const biases = [0, 1].map((l) => Array.from({ length: SIZES[l + 1] }, () => 0.3 * rng.normal()));
      const input = Array.from({ length: SIZES[0] }, (_, i) => makeRng(500 + state.input + 7 * i).normal());
      const pre = [null], values = [input];
      for (let l = 0; l < 2; l++) {
        pre.push(weights[l].map((row, j) => row.reduce((sum, w, i) => sum + w * values[l][i], biases[l][j])));
        values.push(l === 0 ? pre[l + 1].map(silu) : pre[l + 1]); // the output layer is linear
      }
      return { weights, biases, pre, values };
    }

    function draw() {
      const { weights, biases, pre, values } = compute();
      const largest = Math.max(...weights.flat(2).map(Math.abs));
      const edges = [], nodes = [];
      for (let l = 0; l < 2; l++) weights[l].forEach((row, j) => row.forEach((w, i) => {
        const [x1, y1] = position(l, i), [x2, y2] = position(l + 1, j);
        const lit = !state.focus || (state.focus[0] === l + 1 && state.focus[1] === j);
        edges.push(svg('line', { x1, y1, x2, y2, 'stroke-width': 0.4 + 3 * Math.abs(w) / largest,
          stroke: `var(--c${w >= 0 ? 1 : 2})`, opacity: lit ? 0.85 : 0.08 }));
      }));
      SIZES.forEach((size, l) => { for (let u = 0; u < size; u++) {
        const [x, y] = position(l, u), value = values[l][u];
        const group = svg('g', { tabindex: 0, role: 'img', 'aria-label': `${value.toFixed(2)}`, style: 'cursor:default;outline:none' },
          svg('circle', { cx: x, cy: y, r: RADIUS, fill: 'var(--bg)', stroke: 'var(--ink-2)', 'stroke-width': state.focus?.[0] === l && state.focus?.[1] === u ? 2.2 : 1 }),
          svg('circle', { cx: x, cy: y, r: RADIUS - 1, fill: `var(--c${value >= 0 ? 1 : 2})`, opacity: Math.min(0.75, 0.3 * Math.abs(value)) }),
          svg('text', { x, y: y + 3.5, 'text-anchor': 'middle', 'font-size': 10.5, fill: 'var(--ink)' }, value.toFixed(1)));
        const focus = () => { state.focus = l > 0 ? [l, u] : null; draw(); };
        group.addEventListener('pointerenter', focus);
        group.addEventListener('focus', focus);
        nodes.push(group);
      } });
      const names = [tr('demo.mlp-block.input'), tr('demo.mlp-block.hidden'), tr('demo.mlp-block.output')].map((name, l) =>
        svg('text', { x: position(l, 0)[0], y: 14, 'text-anchor': 'middle', 'font-size': 11, fill: 'var(--ink-2)' }, name));
      holder.replaceChildren(svg('svg', { viewBox: `0 0 ${W} ${H}`, style: 'width:100%;height:auto;font-family:var(--sans)' }, ...edges, ...nodes, ...names));
      holder.firstChild.addEventListener('pointerleave', () => { if (state.focus) { state.focus = null; draw(); } });

      if (state.focus) {
        const [l, u] = state.focus, z = pre[l][u];
        const terms = weights[l - 1][u].map((w, i) => `${w.toFixed(1)}·${values[l - 1][i].toFixed(1)}`).join(' + ');
        const bias = biases[l - 1][u];
        status.textContent = `z = ${terms} ${bias < 0 ? '−' : '+'} ${Math.abs(bias).toFixed(1)} = ${z.toFixed(2)}`
          + (l === 1 ? `    SiLU(z) = ${silu(z).toFixed(2)}` : `    ${tr('demo.mlp-block.linear')}`);
      } else {
        status.textContent = tr('demo.mlp-block.hint');
      }
    }

    body.append(holder,
      legend([['var(--c1)', tr('demo.mlp-block.positive')], ['var(--c2)', tr('demo.mlp-block.negative')]]),
      controls(
        button(tr('demo.mlp-block.new-input'), () => { state.input += 1; draw(); }),
        button(tr('demo.mlp-block.new-weights'), () => { state.weights += 1; draw(); })),
      status);
    draw();
  },
};
