// Block "drop condition": train.drop_condition applied to a batch of class
// labels. Each label is replaced by the null label with probability p.

import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { button, controls, el, slider } from '../ui.js';

const BATCH = 32;

export default {
  options: { p: { default: 0.1, min: 0, max: 1 } },

  mount(body, options) {
    const state = { p: options.p, seed: 1 };
    const before = el('div', { class: 'tokens' }), after = el('div', { class: 'tokens' });
    const status = el('div', { class: 'status' });

    function draw() {
      const rng = makeRng(state.seed);
      const labels = Array.from({ length: BATCH }, () => rng.int(10));
      const dropped = labels.map(() => rng.uniform() < state.p); // as in drop_condition: one decision per sample
      before.replaceChildren(...labels.map((label) => el('span', {}, String(label))));
      after.replaceChildren(...labels.map((label, i) => el('span', { class: dropped[i] ? 'dropped' : null }, dropped[i] ? '∅' : String(label))));
      status.textContent = tr('demo.dropout.count', { k: dropped.filter(Boolean).length, n: BATCH });
    }

    body.append(
      el('div', { class: 'panel-title' }, tr('demo.dropout.before')), before,
      el('div', { class: 'panel-title', style: 'margin-top:0.6rem' }, tr('demo.dropout.after')), after,
      controls(
        slider({ label: tr('demo.dropout.p'), min: 0, max: 1, step: 0.05, value: state.p, format: (v) => v.toFixed(2),
          onInput: (v) => { state.p = v; draw(); } }),
        button(tr('demo.dropout.again'), () => { state.seed += 1; draw(); })),
      status);
    draw();
  },
};
