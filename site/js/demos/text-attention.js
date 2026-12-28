// Text topic: the self-attention weights of the trained text encoder for a
// prompt. Rows are the reading tokens (queries), columns the tokens read.

import { t as tr } from '../i18n.js';
import { controls, el, select } from '../ui.js';
import { encodePrompts, latestOnly } from './text-common.js';

export default {
  options: {
    prompt: { default: 'a red seven on a blue background' },
    layer: { default: 1, min: 1, max: 2, integer: true },
    head: { default: 0, min: 0, max: 4, integer: true }, // 0: mean over the heads
  },

  async mount(body, options) {
    const state = { ...options, query: null };
    const input = el('input', { type: 'text', value: state.prompt, spellcheck: 'false', style: 'flex:1', 'aria-label': tr('demo.text-attention.prompt') });
    const table = el('div', { class: 'matrix' }), status = el('div', { class: 'status' });
    let result = null;

    function draw() {
      if (!result) return;
      const { rows: [{ labels }], details: { attention } } = result;
      const [, , heads, L] = attention.dims;
      // weight[i][j]: how much token i reads from token j, in the chosen block, for one head or averaged over heads
      const weight = (i, j) => {
        const at = (h) => attention.data[((state.layer - 1) * heads + h) * L * L + i * L + j];
        return state.head > 0 ? at(state.head - 1) : Array.from({ length: heads }, (_, h) => at(h)).reduce((a, b) => a + b) / heads;
      };
      const cells = [el('span', { class: 'corner' }), ...labels.map((label) => el('span', { class: 'head top' }, label))];
      labels.forEach((label, i) => {
        cells.push(el('span', { class: `head${state.query === i ? ' selected' : ''}` }, label));
        labels.forEach((_, j) => {
          const w = weight(i, j);
          const cell = el('span', { class: 'cell', style: `background:color-mix(in srgb, var(--accent) ${Math.round(100 * w)}%, var(--bg))`, title: `${label} → ${labels[j]}: ${w.toFixed(2)}` },
            w >= 0.2 ? w.toFixed(2).slice(1) : '');
          cell.addEventListener('pointerenter', () => { state.query = i; describe(); });
          cells.push(cell);
        });
      });
      table.style.gridTemplateColumns = `auto repeat(${L}, minmax(0, 1fr))`;
      table.replaceChildren(...cells);
      describe();

      function describe() {
        if (state.query === null) { status.textContent = tr('demo.text-attention.hint'); return; }
        const i = state.query, order = labels.map((_, j) => j).sort((a, b) => weight(i, b) - weight(i, a)).slice(0, 3);
        status.textContent = tr('demo.text-attention.reads', { token: labels[i],
          list: order.map((j) => `${labels[j]} ${(100 * weight(i, j)).toFixed(0)}%`).join(', ') });
      }
    }

    const encode = latestOnly(() => encodePrompts([input.value]));
    async function update() {
      try {
        const next = await encode();
        if (next) { result = next; state.query = null; draw(); }
      } catch (error) { console.error(error); status.textContent = `${tr('ui.error')}: ${error.message}`; }
    }
    input.addEventListener('input', update);

    body.append(
      el('label', { class: 'control' }, tr('demo.text-attention.prompt'), input),
      el('div', { style: 'max-width:34rem;margin-top:0.7rem' },
        el('div', { class: 'panel-title' }, tr('demo.text-attention.matrix')), table),
      controls(
        select({ label: tr('demo.text-attention.layer'), value: String(state.layer), options: [['1', '1'], ['2', '2']],
          onChange: (v) => { state.layer = Number(v); draw(); } }),
        select({ label: tr('demo.text-attention.head'), value: String(state.head),
          options: [['0', tr('demo.text-attention.mean')], ['1', '1'], ['2', '2'], ['3', '3'], ['4', '4']],
          onChange: (v) => { state.head = Number(v); draw(); } })),
      status);
    status.textContent = tr('ui.loading-model');
    await update();
  },
};
