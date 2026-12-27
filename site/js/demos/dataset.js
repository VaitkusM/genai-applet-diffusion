// Block "data": examples of coloured MNIST with their three conditions
// (class label, caption, sketch).

import { drawImage, imageCanvas, loadSamples, SIZE } from '../core/image.js';
import { t as tr } from '../i18n.js';
import { colors, onTheme } from '../theme.js';
import { el } from '../ui.js';

export default {
  options: { image: { default: 13, min: 0, integer: true } },

  async mount(body, options) {
    const samples = await loadSamples();
    let selected = options.image % samples.count;
    const big = imageCanvas(), sketch = imageCanvas();
    for (const canvas of [big, sketch]) canvas.style.width = '100%';
    const label = el('span', { class: 'value' }), caption = el('span', { class: 'value' });

    const thumbs = samples.images.map((image, i) => {
      const canvas = imageCanvas();
      drawImage(canvas, image);
      const button = el('button', { type: 'button', class: 'thumb', 'aria-label': samples.captions[i], onclick: () => { selected = i; show(); } }, canvas);
      return button;
    });

    function show() {
      thumbs.forEach((button, i) => button.setAttribute('aria-pressed', String(i === selected)));
      drawImage(big, samples.images[selected]);
      const ctx = sketch.getContext('2d'), mask = samples.sketches[selected];
      ctx.fillStyle = colors().panel; ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.fillStyle = colors().ink;
      for (let i = 0; i < SIZE * SIZE; i++) if (mask[i]) ctx.fillRect(i % SIZE, Math.floor(i / SIZE), 1, 1);
      label.textContent = String(samples.labels[selected]);
      caption.textContent = `“${samples.captions[selected]}”`;
    }

    body.append(
      el('div', { class: 'stage side' },
        el('div', { class: 'panel' },
          el('div', { class: 'thumbs', style: 'grid-template-columns:repeat(10,minmax(0,1fr))' }, ...thumbs),
          el('div', { class: 'status' }, tr('demo.dataset.hint'))),
        el('div', { class: 'panel' },
          el('div', { class: 'stage cols-2', style: 'grid-template-columns:1fr 1fr' },
            el('div', {}, el('div', { class: 'panel-title' }, 'x₀'), big),
            el('div', {}, el('div', { class: 'panel-title' }, tr('demo.dataset.sketch')), sketch)),
          el('div', { class: 'control', style: 'margin-top:0.6rem' }, `${tr('demo.dataset.label')}:`, label),
          el('div', { class: 'control', style: 'align-items:baseline' }, `${tr('demo.dataset.caption')}:`, caption))));
    show();
    onTheme(show, body);
  },
};
