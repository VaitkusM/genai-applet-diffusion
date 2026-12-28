// The small pictures inside the blocks of the two diagrams (js/pipeline.js).
//
// Each block gets a picture of what it holds or does. Blocks that carry
// images show real ones: a dataset example, Gaussian noise, and combinations
// computed with the same formulas as everywhere else on the page. The other
// blocks have line pictograms. ART maps a block id to a function that returns
// the picture's element; to change or add a picture, edit that table.

import { drawImage, imageCanvas, loadSamples, PIXELS, SIZE } from './core/image.js';
import { addNoise, getSchedule } from './core/paths.js';
import { makeRng } from './core/rng.js';
import { mathSpan } from './math.js';
import { el } from './ui.js';

const SVG = 'http://www.w3.org/2000/svg';
const EXAMPLE = 13; // index of the dataset example used throughout

function svg(tag, attrs = {}, ...children) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  element.append(...children);
  return element;
}

/** A pictogram: an SVG in a (width x 36) coordinate system. Classes: line, soft, accent, fill (see site.css). */
function glyph(width, ...children) {
  return svg('svg', { viewBox: `0 0 ${width} 36`, class: 'glyph', style: `aspect-ratio:${width}/36`, 'aria-hidden': 'true' }, ...children);
}

function arrow(x1, y1, x2, y2, cls = 'line') {
  const length = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / length, uy = (y2 - y1) / length;
  const bx = x2 - 4 * ux, by = y2 - 4 * uy;
  return svg('g', { class: cls },
    svg('line', { x1, y1, x2: bx, y2: by }),
    svg('polygon', { points: `${x2},${y2} ${bx - 1.8 * uy},${by + 1.8 * ux} ${bx + 1.8 * uy},${by - 1.8 * ux}` }));
}

/** U-Net: feature maps that shrink and grow again (bar height = resolution), with skip connections. 38 wide. */
function unetGlyph(x = 0) {
  const heights = [26, 17, 9, 17, 26];
  return svg('g', { transform: `translate(${x} 0)` },
    svg('path', { class: 'soft', d: 'M7 9 H31 M15 17 H23' }), // skips between equal resolutions
    ...heights.map((h, i) => svg('rect', { class: 'fill', x: 1 + 8 * i, y: 33 - h, width: 5, height: h, rx: 1 })));
}

/** DiT: a grid of patch tokens followed by a stack of transformer blocks. 40 wide. */
function ditGlyph(x = 0) {
  const cells = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) cells.push(svg('rect', { class: 'fill', x: 1 + 6 * c, y: 9 + 6 * r, width: 4.6, height: 4.6, rx: 0.8 }));
  return svg('g', { transform: `translate(${x} 0)` }, ...cells,
    ...[23, 29, 35].map((dx) => svg('rect', { class: 'line', x: dx, y: 6, width: 3.6, height: 24, rx: 1.2 })));
}

/** The encoder half of a U-Net: feature maps that shrink. 44 wide. `cls` is the fill class of the bars. */
function encoderGlyph(cls) {
  return svg('g', {}, ...[26, 20, 14, 9].map((h, i) => svg('rect', { class: cls, x: 4 + 10 * i, y: 33 - h, width: 6, height: h, rx: 1 })));
}

/** Both architectures side by side. */
const networkGlyph = () => glyph(92, unetGlyph(0), ditGlyph(50));

const chip = (text, cls = '') => el('span', { class: `chip ${cls}` }, text);
const thumb = (pixels) => { const canvas = imageCanvas(); if (pixels) drawImage(canvas, pixels); return canvas; };
const row = (...children) => el('div', { class: 'art-row' }, ...children);
const sign = (text) => el('span', { class: 'art-sign' }, text);

/** 3 x 3 box blur per channel: a stand-in for the blurry early estimate of x_0. */
function blur(image, passes = 3) {
  let out = Float32Array.from(image);
  for (let pass = 0; pass < passes; pass++) {
    const next = new Float32Array(PIXELS);
    for (let c = 0; c < 3; c++) for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      let sum = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < SIZE && xx >= 0 && xx < SIZE) { sum += out[c * SIZE * SIZE + yy * SIZE + xx]; n++; }
      }
      next[c * SIZE * SIZE + y * SIZE + x] = sum / n;
    }
    out = next;
  }
  return out;
}

/** The pictures. `a` holds the shared assets, see loadAssets(). */
const ART = {
  // ---- training
  noise: (a) => row(thumb(a.eps)),
  data: (a) => row(...a.examples.map(thumb)),
  time: () => glyph(60,
    svg('line', { class: 'soft', x1: 4, y1: 30, x2: 56, y2: 30 }),
    svg('path', { class: 'line', d: 'M4 30 C18 30 20 8 30 8 C40 8 42 30 56 30' }),
    svg('line', { class: 'accent', x1: 37, y1: 30, x2: 37, y2: 14 }),
    svg('circle', { class: 'accent-fill', cx: 37, cy: 14, r: 2 })),
  forward: (a) => row(thumb(a.x0), thumb(a.xt(0.3)), thumb(a.xt(0.6)), thumb(a.eps)),
  dropout: () => row(chip('3'), chip('7'), chip('∅', 'dark'), chip('1'), chip('3')),
  network: networkGlyph,
  target: (a) => row(thumb(a.eps), thumb(a.x0), thumb(a.v)),
  loss: () => glyph(60,
    svg('path', { class: 'soft', d: 'M5 4 V31 H56' }),
    svg('path', { class: 'accent', d: 'M6 7 C12 22 18 25 26 26 S44 28 55 28' })),
  update: () => glyph(60,
    svg('path', { class: 'line', d: 'M6 8 C14 34 46 34 54 8' }),
    svg('circle', { class: 'accent-fill', cx: 15, cy: 20, r: 2.2 }),
    arrow(17, 22, 26, 28, 'accent')),
  // ---- sampling
  init: (a) => row(thumb(a.eps2)),
  label: (a) => row(chip(String(a.label), 'big')),
  text: (a) => row(...a.words.map((word) => chip(word))),
  image: (a) => row(a.sketch()),
  network2: () => el('div', { class: 'art-row wide' },
    el('span', { class: 'art-pair' }, networkGlyph(), mathSpan('$c$')),
    el('span', { class: 'art-pair' }, networkGlyph(), mathSpan('$\\varnothing$'))),
  // Unconditional and conditional prediction from the same point; the guided one extrapolates through their tips.
  guidance: () => glyph(60,
    svg('line', { class: 'soft dashed', x1: 40, y1: 33, x2: 44.5, y2: 1 }),
    arrow(8, 31, 40.5, 30, 'soft'),
    arrow(8, 31, 42.5, 16, 'accent'),
    arrow(8, 31, 44, 4, 'line bold'),
    svg('circle', { class: 'fill-ink', cx: 8, cy: 31, r: 1.8 })),
  convert: (a) => row(thumb(a.blurred), thumb(a.eps2)),
  step: (a) => row(thumb(a.xt(0.6)), sign('→'), thumb(a.xt(0.35))),
  output: (a) => row(thumb(a.x0)),
  inpaint: (a) => row(thumb(a.masked), sign('→'), thumb(a.x0)),
  // ---- schematics: ControlNet
  cn_cond: (a) => row(a.sketch()),
  cn_copy: () => glyph(44, encoderGlyph('accent-fill')),
  cn_zero: () => glyph(60, svg('rect', { class: 'accent', x: 20, y: 8, width: 20, height: 20, rx: 2 }), svg('text', { class: 'glyph-text', x: 30, y: 22.5, 'text-anchor': 'middle' }, '0')),
  cn_xt: (a) => row(thumb(a.xt(0.6))),
  cn_enc: () => glyph(44, encoderGlyph('fill')),
  cn_dec: () => glyph(44, svg('g', { transform: 'translate(44 0) scale(-1 1)' }, encoderGlyph('fill'))),
  cn_out: (a) => row(thumb(a.v)),
  // ---- schematics: an image as a prompt
  ip_ref: (a) => row(thumb(a.examples[1])),
  ip_enc: () => glyph(60, ditGlyph(10)),
  ip_proj: () => glyph(60, ...[0, 1, 2, 3].map((k) => svg('rect', { class: 'accent-fill', x: 14 + 8.5 * k, y: 14, width: 6.5, height: 6.5, rx: 1 }))),
  ip_text: (a) => row(...a.words.map((word) => chip(word))),
  ip_xt: (a) => row(thumb(a.xt(0.6))),
  ip_net: () => networkGlyph(),
  ip_out: (a) => row(thumb(a.v)),
};

let assets = null;
function loadAssets() {
  assets ??= loadSamples().then((samples) => {
    const linear = getSchedule('linear'), rng = makeRng(4);
    const x0 = samples.images[EXAMPLE], eps = rng.normals(PIXELS), eps2 = rng.normals(PIXELS);
    const masked = Float32Array.from(x0);
    for (let c = 0; c < 3; c++) masked.fill(0, c * SIZE * SIZE + (SIZE / 2) * SIZE, (c + 1) * SIZE * SIZE); // lower half unknown
    const sketch = () => { // a new canvas on every call: an element can only be in one place
      const canvas = imageCanvas(), ctx = canvas.getContext('2d');
      ctx.fillStyle = '#191919';
      samples.sketches[EXAMPLE].forEach((on, i) => { if (on) ctx.fillRect(i % SIZE, Math.floor(i / SIZE), 1, 1); });
      return canvas;
    };
    const words = samples.captions[EXAMPLE].split(' ').filter((w) => !['a', 'on', 'background', 'thin', 'thick'].includes(w)).slice(0, 2);
    return {
      x0, eps, eps2, masked, sketch, words,
      label: samples.labels[EXAMPLE],
      examples: [EXAMPLE, 28].map((i) => samples.images[i]),
      xt: (t) => addNoise(linear, x0, eps, t),
      v: Float32Array.from(x0, (value, i) => 0.5 * (eps[i] - value)), // eps - x0, scaled into the displayable range
      blurred: blur(x0),
    };
  });
  return assets;
}

/** An element with the picture of a block. Pictures that need the dataset appear once it has loaded. */
export function blockArt(id) {
  const holder = el('div', { class: 'block-art' });
  if (ART[id]) loadAssets().then((a) => holder.replaceChildren(ART[id](a))).catch((error) => console.error(error));
  return holder;
}

/**
 * Data URLs of two thumbnails for other diagrams (the network diagram):
 * { xt: a noisy image, output: the velocity target for it }.
 */
export async function thumbnailURLs() {
  const a = await loadAssets();
  const url = (pixels) => { const canvas = imageCanvas(); drawImage(canvas, pixels); return canvas.toDataURL(); };
  return { xt: url(a.xt(0.5)), output: url(a.v) };
}
