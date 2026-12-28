// Text topic: what the encoder adds. Cosine similarity between the token
// vectors of two prompts, before the encoder (token + position embedding) and
// after it. The same word in a different role starts out with almost the same
// vector and ends up with a different one.

import { t as tr } from '../i18n.js';
import { controls, el, select } from '../ui.js';
import { encodePrompts, latestOnly } from './text-common.js';

export default {
  options: {
    a: { default: 'a red seven on a blue background' },
    b: { default: 'a blue seven on a red background' },
    stage: { default: 'after', values: ['before', 'after'] },
  },

  async mount(body, options) {
    const state = { ...options };
    const field = (value, label) => el('input', { type: 'text', value, spellcheck: 'false', style: 'flex:1', 'aria-label': label });
    const inputA = field(state.a, tr('demo.text-context.a')), inputB = field(state.b, tr('demo.text-context.b'));
    const table = el('div', { class: 'matrix' }), status = el('div', { class: 'status' });
    let result = null;

    function draw() {
      if (!result) return;
      const { rows: [A, B], details } = result;
      const source = state.stage === 'after' ? { data: details.context, dims: details.embedded.dims } : details.embedded;
      const [, L, D] = source.dims;
      const vector = (prompt, token) => source.data.subarray((prompt * L + token) * D, (prompt * L + token + 1) * D);
      const cosine = (u, v) => {
        let uv = 0, uu = 0, vv = 0;
        for (let k = 0; k < D; k++) { uv += u[k] * v[k]; uu += u[k] * u[k]; vv += v[k] * v[k]; }
        return uv / Math.sqrt(uu * vv);
      };
      const cells = [el('span', { class: 'corner' }), ...B.labels.map((label) => el('span', { class: 'head top' }, label))];
      const same = [];
      A.labels.forEach((label, i) => {
        cells.push(el('span', { class: 'head' }, label));
        B.labels.forEach((other, j) => {
          const c = cosine(vector(0, i), vector(1, j));
          if (label === other && label !== '·') same.push(`${label}: ${c.toFixed(2)}`);
          cells.push(el('span', { class: `cell${label === other ? ' same' : ''}`, title: `${label} / ${other}: ${c.toFixed(2)}`,
            style: `background:color-mix(in srgb, var(--c${c >= 0 ? 1 : 2}) ${Math.round(100 * Math.abs(c))}%, var(--bg))` },
          Math.abs(c) >= 0.3 ? c.toFixed(2).replace('0.', '.') : ''));
        });
      });
      table.style.gridTemplateColumns = `auto repeat(${L}, minmax(0, 1fr))`;
      table.replaceChildren(...cells);
      status.textContent = `${tr(`demo.text-context.status.${state.stage}`)}    ${[...new Set(same)].join('    ')}`;
    }

    const encode = latestOnly(() => encodePrompts([inputA.value, inputB.value]));
    async function update() {
      try {
        const next = await encode();
        if (next) { result = next; draw(); }
      } catch (error) { console.error(error); status.textContent = `${tr('ui.error')}: ${error.message}`; }
    }
    inputA.addEventListener('input', update);
    inputB.addEventListener('input', update);

    body.append(
      el('label', { class: 'control' }, tr('demo.text-context.a'), inputA),
      el('label', { class: 'control', style: 'margin-top:0.4rem' }, tr('demo.text-context.b'), inputB),
      el('div', { style: 'max-width:34rem;margin-top:0.7rem' },
        el('div', { class: 'panel-title' }, tr('demo.text-context.matrix')), table),
      controls(select({ label: tr('demo.text-context.stage'), value: state.stage,
        options: [['before', tr('demo.text-context.before')], ['after', tr('demo.text-context.after')]],
        onChange: (v) => { state.stage = v; draw(); } })),
      status);
    status.textContent = tr('ui.loading-model');
    await update();
  },
};
