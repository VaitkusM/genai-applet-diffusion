// Building block "attention": one query position reads from all positions.
// The image is cut into 8 x 8 patches. Queries, keys and values are the mean
// colours of the patches (not learned projections), so a patch attends to
// patches of similar colour; the output is the weighted mean of the values.

import { loadSamples, drawImage, SIZE } from '../core/image.js';
import { t as tr } from '../i18n.js';
import { colors, onTheme } from '../theme.js';
import { controls, el, slider } from '../ui.js';

const PATCH = 4, GRID = SIZE / PATCH, N = GRID * GRID;

export default {
  options: {
    sharpness: { default: 3, min: 0, max: 20 },
    image: { default: 13, min: 0, integer: true },
  },

  async mount(body, options) {
    const samples = await loadSamples();
    const state = { sharpness: options.sharpness, query: 3 * GRID + 4 };
    const pixels = samples.images[options.image % samples.count], plane = SIZE * SIZE;

    // Value of a patch: its mean colour. Query and key: the same, minus the mean colour of the image.
    const values = Array.from({ length: N }, (_, n) => {
      const mean = [0, 0, 0], px = (n % GRID) * PATCH, py = Math.floor(n / GRID) * PATCH;
      for (let c = 0; c < 3; c++) {
        for (let y = 0; y < PATCH; y++) for (let x = 0; x < PATCH; x++) mean[c] += pixels[c * plane + (py + y) * SIZE + px + x];
        mean[c] /= PATCH * PATCH;
      }
      return mean;
    });
    const centre = [0, 1, 2].map((c) => values.reduce((sum, v) => sum + v[c], 0) / N);
    const keys = values.map((v) => v.map((x, c) => x - centre[c]));

    /** Attention weights of query i over all patches: softmax_j(sharpness * q_i . k_j). */
    function weights(i) {
      const scores = keys.map((k) => state.sharpness * (keys[i][0] * k[0] + keys[i][1] * k[1] + keys[i][2] * k[2]));
      const top = Math.max(...scores), exp = scores.map((s) => Math.exp(s - top)), total = exp.reduce((a, b) => a + b);
      return exp.map((e) => e / total);
    }

    const picture = el('canvas', { class: 'pixels', width: SIZE, height: SIZE, style: 'width:100%;aspect-ratio:1;cursor:crosshair' });
    const small = () => el('canvas', { class: 'pixels', width: GRID, height: GRID, style: 'width:100%;aspect-ratio:1' });
    const map = small(), result = small();
    const frame = el('div', { style: `position:absolute;box-sizing:border-box;border:2px solid var(--accent);pointer-events:none;width:${100 / GRID}%;height:${100 / GRID}%` });
    const status = el('div', { class: 'status' });
    drawImage(picture, pixels);

    function draw() {
      const c = colors(), a = weights(state.query), largest = Math.max(...a);
      frame.style.left = `${100 * (state.query % GRID) / GRID}%`;
      frame.style.top = `${100 * Math.floor(state.query / GRID) / GRID}%`;
      const ctx = map.getContext('2d');
      ctx.clearRect(0, 0, GRID, GRID);
      ctx.fillStyle = c.accent;
      a.forEach((w, n) => { ctx.globalAlpha = w / largest; ctx.fillRect(n % GRID, Math.floor(n / GRID), 1, 1); });
      ctx.globalAlpha = 1;
      // The output of the layer for every query: the weighted mean of the values.
      const out = result.getContext('2d');
      for (let i = 0; i < N; i++) {
        const w = weights(i), mean = [0, 0, 0];
        w.forEach((wj, j) => { for (let k = 0; k < 3; k++) mean[k] += wj * values[j][k]; });
        out.fillStyle = `rgb(${mean.map((v) => Math.round(127.5 * (Math.min(1, Math.max(-1, v)) + 1))).join(',')})`;
        out.fillRect(i % GRID, Math.floor(i / GRID), 1, 1);
      }
      status.textContent = tr('demo.attention-block.status', {
        self: (100 * a[state.query]).toFixed(0), n: (1 / a.reduce((sum, w) => sum + w * w, 0)).toFixed(1) });
    }

    const pick = (event) => {
      const rect = picture.getBoundingClientRect();
      const x = Math.min(GRID - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * GRID)));
      const y = Math.min(GRID - 1, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * GRID)));
      state.query = y * GRID + x;
      draw();
    };
    picture.addEventListener('pointermove', pick);
    picture.addEventListener('pointerdown', pick);

    const panel = (title, content) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title), content);
    body.append(
      el('div', { class: 'stage cols-3' },
        panel(tr('demo.attention-block.query'), el('div', { style: 'position:relative;touch-action:none' }, picture, frame)),
        panel(tr('demo.attention-block.weights'), map),
        panel(tr('demo.attention-block.output'), result)),
      controls(slider({ label: tr('demo.attention-block.sharpness'), min: 0, max: 20, step: 0.5, value: state.sharpness,
        format: (v) => v.toFixed(1), onInput: (v) => { state.sharpness = v; draw(); } })),
      status);
    draw();
    onTheme(draw, body);
  },
};
