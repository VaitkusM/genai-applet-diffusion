// Image topic: training pairs (x_0, c) for image-conditioned models. The
// condition is computed from the image itself. Only the sketch condition
// belongs to a model trained on this page; the others show how the pairs of
// other tasks are made.

import { drawImage, imageCanvas, loadSamples, SIZE } from '../core/image.js';
import { t as tr } from '../i18n.js';
import { controls, el, select } from '../ui.js';

const EXAMPLES = [13, 1, 22, 30, 7, 36], plane = SIZE * SIZE;
const at = (image, c, x, y) => image[c * plane + Math.min(SIZE - 1, Math.max(0, y)) * SIZE + Math.min(SIZE - 1, Math.max(0, x))];

// Each kind maps (image, sketch) to the condition, as a 3 x 32 x 32 image in [-1, 1] for display.
const KINDS = {
  sketch: (image, sketch) => Float32Array.from({ length: 3 * plane }, (_, i) => 2 * sketch[i % plane] - 1), // as the network receives it: 1 on the stroke
  lowres: (image) => { // average over 4 x 4 blocks, shown at the original size
    const out = new Float32Array(3 * plane);
    for (let c = 0; c < 3; c++) for (let by = 0; by < SIZE; by += 4) for (let bx = 0; bx < SIZE; bx += 4) {
      let sum = 0;
      for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) sum += image[c * plane + (by + y) * SIZE + bx + x];
      for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) out[c * plane + (by + y) * SIZE + bx + x] = sum / 16;
    }
    return out;
  },
  masked: (image) => Float32Array.from(image, (v, i) => { // a square region removed (shown grey)
    const x = (i % plane) % SIZE, y = Math.floor((i % plane) / SIZE);
    return x >= 8 && x < 24 && y >= 10 && y < 26 ? 0 : v;
  }),
  edges: (image) => { // gradient magnitude of the brightness
    const gray = (x, y) => (at(image, 0, x, y) + at(image, 1, x, y) + at(image, 2, x, y)) / 3;
    const out = new Float32Array(3 * plane);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      const gx = gray(x + 1, y) - gray(x - 1, y), gy = gray(x, y + 1) - gray(x, y - 1);
      const v = 2 * Math.min(1, 1.5 * Math.hypot(gx, gy)) - 1;
      for (let c = 0; c < 3; c++) out[c * plane + y * SIZE + x] = v;
    }
    return out;
  },
};

export default {
  options: { kind: { default: 'sketch', values: Object.keys(KINDS) } },

  async mount(body, options) {
    const samples = await loadSamples();
    const state = { kind: options.kind };
    const images = EXAMPLES.map(() => imageCanvas()), conditions = EXAMPLES.map(() => imageCanvas());
    const status = el('div', { class: 'status' });
    EXAMPLES.forEach((index, k) => drawImage(images[k], samples.images[index]));

    function draw() {
      EXAMPLES.forEach((index, k) => drawImage(conditions[k], KINDS[state.kind](samples.images[index], samples.sketches[index])));
      status.textContent = tr(`demo.condition-pairs.note.${state.kind}`);
    }

    const row = (title, canvases) => el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, title),
      el('div', { class: 'image-grid', style: `grid-template-columns:repeat(${EXAMPLES.length},minmax(0,1fr));max-width:34rem` }, ...canvases));
    body.append(
      row(tr('demo.condition-pairs.images'), images),
      el('div', { style: 'height:0.5rem' }),
      row(tr('demo.condition-pairs.conditions'), conditions),
      controls(select({ label: tr('demo.condition-pairs.kind'), value: state.kind,
        options: Object.keys(KINDS).map((k) => [k, tr(`demo.condition-pairs.kind.${k}`)]), onChange: (v) => { state.kind = v; draw(); } })),
      status);
    draw();
  },
};
