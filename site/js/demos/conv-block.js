// Building block "convolution": a 3 x 3 kernel applied at every position of
// an image. Pointing at the input shows the neighbourhood, the kernel and the
// output value computed from them.

import { loadSamples, SIZE } from '../core/image.js';
import { t as tr } from '../i18n.js';
import { colors, onTheme } from '../theme.js';
import { controls, el, select } from '../ui.js';

// Fixed example kernels (rows top to bottom). A network learns its kernels.
const KERNELS = {
  vertical: [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  horizontal: [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  blur: Array(9).fill(1 / 9),
  sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  identity: [0, 0, 0, 0, 1, 0, 0, 0, 0],
};

/** Mix two "#rrggbb" colours: a + f (b - a). */
function mix(a, b, f) {
  const p = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return `rgb(${x.map((v, i) => Math.round(v + f * (y[i] - v))).join(',')})`;
}

export default {
  options: {
    kernel: { default: 'vertical', values: Object.keys(KERNELS) },
    image: { default: 13, min: 0, integer: true },
  },

  async mount(body, options) {
    const samples = await loadSamples();
    const state = { kernel: options.kernel, x: 15, y: 12 };
    // Input: the brightness of a dataset image, in [0, 1].
    const pixels = samples.images[options.image % samples.count], plane = SIZE * SIZE;
    const input = Float32Array.from({ length: plane }, (_, i) => (pixels[i] + pixels[plane + i] + pixels[2 * plane + i]) / 6 + 0.5);
    const at = (x, y) => (x < 0 || y < 0 || x >= SIZE || y >= SIZE ? 0 : input[y * SIZE + x]); // zero padding

    const canvas = () => el('canvas', { class: 'pixels', width: SIZE, height: SIZE, style: 'width:100%;aspect-ratio:1' });
    const frame = () => el('div', { style: 'position:absolute;box-sizing:border-box;border:2px solid var(--accent);pointer-events:none' });
    const inCanvas = canvas(), outCanvas = canvas(), inFrame = frame(), outFrame = frame();
    const wrap = (c, f) => el('div', { style: 'position:relative;touch-action:none' }, c, f);
    const grids = ['patch', 'kernel', 'product'].map(() => el('div', { class: 'grid3' }));
    const sum = el('span', { class: 'value' });

    function output() {
      const k = KERNELS[state.kernel], out = new Float32Array(plane);
      for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
        let s = 0;
        for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) s += k[3 * j + i] * at(x + i - 1, y + j - 1);
        out[y * SIZE + x] = s;
      }
      return out;
    }

    function draw() {
      const c = colors(), out = output(), k = KERNELS[state.kernel];
      const largest = Math.max(...out.map(Math.abs), 1e-9);
      const paint = (target, value) => {
        const ctx = target.getContext('2d');
        for (let i = 0; i < plane; i++) { ctx.fillStyle = value(i); ctx.fillRect(i % SIZE, Math.floor(i / SIZE), 1, 1); }
      };
      paint(inCanvas, (i) => mix(c.bg, c.ink, input[i]));
      paint(outCanvas, (i) => mix(c.bg, c.series[out[i] >= 0 ? 0 : 1], Math.abs(out[i]) / largest));
      const place = (f, x, y, n) => { f.style.left = `${100 * x / SIZE}%`; f.style.top = `${100 * y / SIZE}%`; f.style.width = f.style.height = `${100 * n / SIZE}%`; };
      place(inFrame, state.x - 1, state.y - 1, 3);
      place(outFrame, state.x, state.y, 1);
      const patch = Array.from({ length: 9 }, (_, n) => at(state.x + (n % 3) - 1, state.y + Math.floor(n / 3) - 1));
      const cells = [patch, k, patch.map((v, n) => v * k[n])];
      grids.forEach((grid, g) => grid.replaceChildren(...cells[g].map((v) => el('span', {
        style: `background:${g === 0 ? mix(c.bg, c.ink, 0.55 * v) : mix(c.bg, c.series[v >= 0 ? 0 : 1], Math.min(1, 0.5 * Math.abs(v)))}` }, v.toFixed(Number.isInteger(v) ? 0 : 2)))));
      sum.textContent = out[state.y * SIZE + state.x].toFixed(2);
    }

    const move = (event) => {
      const rect = inCanvas.getBoundingClientRect();
      state.x = Math.min(SIZE - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * SIZE)));
      state.y = Math.min(SIZE - 1, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * SIZE)));
      draw();
    };
    inCanvas.addEventListener('pointermove', move);
    inCanvas.addEventListener('pointerdown', move);
    inCanvas.style.cursor = 'crosshair';

    const panel = (title, content) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title), content);
    body.append(
      el('div', { class: 'stage cols-3' },
        panel(tr('demo.conv-block.input'), wrap(inCanvas, inFrame)),
        panel(tr('demo.conv-block.detail'), el('div', { class: 'conv-detail' },
          grids[0], el('span', {}, '×'), grids[1], el('span', {}, '='), grids[2],
          el('div', { class: 'control', style: 'grid-column:1/-1' }, `${tr('demo.conv-block.sum')}:`, sum))),
        panel(tr('demo.conv-block.output'), wrap(outCanvas, outFrame))),
      controls(select({ label: tr('demo.conv-block.kernel'), value: state.kernel,
        options: Object.keys(KERNELS).map((key) => [key, tr(`demo.conv-block.kernel.${key}`)]),
        onChange: (v) => { state.kernel = v; draw(); } })),
      el('div', { class: 'status' }, tr('demo.conv-block.hint')));
    draw();
    onTheme(draw, body);
  },
};
