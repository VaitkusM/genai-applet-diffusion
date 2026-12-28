// Image topic: what the network receives when a condition is concatenated.
// The four input channels of the sketch-conditioned model: the three colour
// channels of x_t and the sketch.

import { drawImage, imageCanvas, loadSamples, PIXELS, SIZE } from '../core/image.js';
import { addNoise, getSchedule } from '../core/paths.js';
import { makeRng } from '../core/rng.js';
import { t as tr } from '../i18n.js';
import { colors, onTheme } from '../theme.js';
import { button, controls, el, slider } from '../ui.js';

export default {
  options: { t: { default: 0.7, min: 0, max: 1 }, image: { default: 13, min: 0, integer: true } },

  async mount(body, options) {
    const samples = await loadSamples();
    const state = { ...options };
    const schedule = getSchedule('linear'), noise = makeRng(8).normals(PIXELS), plane = SIZE * SIZE;
    const full = imageCanvas(), channels = [0, 1, 2, 3].map(() => imageCanvas());
    for (const canvas of [full, ...channels]) canvas.style.width = '100%';
    const status = el('div', { class: 'status' });

    function draw() {
      const c = colors(), index = state.image % samples.count;
      const xt = addNoise(schedule, samples.images[index], noise, state.t);
      drawImage(full, xt);
      const gray = (canvas, value) => { // one channel as brightness
        const ctx = canvas.getContext('2d'), out = ctx.createImageData(SIZE, SIZE);
        for (let i = 0; i < plane; i++) {
          const v = Math.round(255 * Math.min(1, Math.max(0, value(i))));
          out.data.set([v, v, v, 255], 4 * i);
        }
        ctx.putImageData(out, 0, 0);
      };
      [0, 1, 2].forEach((k) => gray(channels[k], (i) => (xt[k * plane + i] + 1) / 2));
      gray(channels[3], (i) => samples.sketches[index][i]);
      status.textContent = tr('demo.concat-input.status', { t: state.t.toFixed(2), signal: (100 * schedule.alpha(state.t)).toFixed(0) });
      full.style.outline = `1px solid ${c.rule}`;
    }

    const cell = (title, canvas, accent = false) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title),
      el('div', { style: accent ? 'outline:2px solid var(--accent);outline-offset:1px' : '' }, canvas));
    body.append(
      el('div', { style: 'display:grid;grid-template-columns:1.25fr auto repeat(4,1fr);gap:0.6rem;align-items:end;max-width:44rem' },
        cell(tr('demo.concat-input.xt'), full),
        el('div', { style: 'align-self:center;color:var(--ink-2)' }, '→'),
        cell(tr('demo.concat-input.channel', { n: 1 }), channels[0]), cell(tr('demo.concat-input.channel', { n: 2 }), channels[1]),
        cell(tr('demo.concat-input.channel', { n: 3 }), channels[2]), cell(tr('demo.concat-input.condition'), channels[3], true)),
      controls(
        slider({ label: 't', min: 0, max: 1, step: 0.01, value: state.t, format: (v) => v.toFixed(2), onInput: (v) => { state.t = v; draw(); } }),
        button(tr('ui.next-image'), () => { state.image += 3; draw(); })),
      status);
    draw();
    onTheme(draw, body);
  },
};
