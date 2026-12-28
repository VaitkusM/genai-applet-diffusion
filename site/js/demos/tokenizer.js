// Text topic: from a caption to token ids. Mirror of text_encoder.tokenize,
// shown step by step: words, their ids in the vocabulary, padding.

import { loadManifest } from '../core/onnx.js';
import { tokenize } from '../core/tokenizer.js';
import { t as tr } from '../i18n.js';
import { el } from '../ui.js';

export default {
  options: { prompt: { default: 'A thick red 7 on a shiny blue background!' } },

  async mount(body, options) {
    const { meta } = await loadManifest();
    const input = el('input', { type: 'text', value: options.prompt, spellcheck: 'false', style: 'flex:1', 'aria-label': tr('demo.tokenizer.caption') });
    const words = el('div', { class: 'tokens' }), ids = el('div', { class: 'tokens' }), vocabulary = el('div', { class: 'tokens' });
    const status = el('div', { class: 'status' });
    const digit = new Map(meta.digits.map((word, i) => [String(i), word]));

    function draw() {
      const { ids: padded, unknown } = tokenize(input.value, meta);
      const used = new Set(padded.filter((id) => id > 0));
      // every word of the caption: kept (with the vocabulary word it maps to), skipped, or cut off
      let kept = 0;
      words.replaceChildren(...(input.value.toLowerCase().match(/[a-z0-9]+/g) ?? []).map((word) => {
        const known = meta.vocab.includes(word) || digit.has(word);
        if (!known) return el('span', { class: 'skipped' }, word);
        kept += 1;
        if (kept > meta.max_tokens) return el('span', { class: 'skipped' }, word);
        return el('span', {}, digit.has(word) ? `${word} → ${digit.get(word)}` : word);
      }));
      ids.replaceChildren(...padded.map((id) => el('span', { class: id === 0 ? 'pad' : null }, String(id))));
      vocabulary.replaceChildren(...meta.vocab.map((word, id) => el('span', { class: used.has(id) ? 'used' : null }, `${id} ${word}`)));
      status.textContent = [
        unknown.length ? tr('demo.tokenizer.skipped', { words: unknown.join(', ') }) : '',
        kept > meta.max_tokens ? tr('demo.tokenizer.cut', { n: meta.max_tokens }) : '',
      ].filter(Boolean).join('    ');
    }
    input.addEventListener('input', draw);

    const row = (title, content) => el('div', { style: 'margin-top:0.6rem' }, el('div', { class: 'panel-title' }, title), content);
    body.append(
      el('label', { class: 'control' }, tr('demo.tokenizer.caption'), input),
      row(tr('demo.tokenizer.words'), words),
      row(tr('demo.tokenizer.ids', { n: meta.max_tokens }), ids),
      row(tr('demo.tokenizer.vocabulary', { n: meta.vocab.length }), vocabulary),
      status);
    draw();
  },
};
