// Images as flat Float32Arrays in channel-first layout (3 x 32 x 32, values
// in [-1, 1]), the format the networks use; and drawing them on canvases.

import { el } from '../ui.js';

export const SIZE = 32;
export const PIXELS = 3 * SIZE * SIZE;

/** A canvas of SIZE x SIZE pixels, scaled up by CSS without smoothing. */
export function imageCanvas(displaySize = null) {
  return el('canvas', { class: 'pixels', width: SIZE, height: SIZE, style: displaySize ? `width:${displaySize}px;height:${displaySize}px` : null });
}

/** Draw one image; `offset` selects it inside a batch array. Values are clamped to [-1, 1]. */
export function drawImage(canvas, data, offset = 0) {
  const ctx = canvas.getContext('2d'), plane = SIZE * SIZE;
  const out = ctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out.data[4 * i + c] = Math.round(127.5 * (Math.min(1, Math.max(-1, data[offset + c * plane + i])) + 1));
    out.data[4 * i + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
}

/** Draw a batch of n images into n canvases. */
export function drawBatch(canvases, data) {
  canvases.forEach((canvas, i) => drawImage(canvas, data, i * PIXELS));
}

let samples = null;

/**
 * Dataset examples exported by tools/export_samples.py:
 * { count, labels, captions, images: [Float32Array(PIXELS)], sketches: [Float32Array(SIZE*SIZE)] }.
 */
export function loadSamples() {
  samples ??= (async () => {
    const url = (name) => new URL(`../../data/${name}`, import.meta.url);
    const [meta, imageBytes, sketchBytes] = await Promise.all([
      fetch(url('samples.json')).then((r) => r.json()),
      fetch(url('samples.bin')).then((r) => r.arrayBuffer()),
      fetch(url('sketches.bin')).then((r) => r.arrayBuffer()),
    ]);
    const bytes = new Uint8Array(imageBytes), sketch = new Uint8Array(sketchBytes);
    const images = Array.from({ length: meta.count }, (_, i) =>
      Float32Array.from(bytes.subarray(i * PIXELS, (i + 1) * PIXELS), (v) => v / 127.5 - 1));
    const sketches = Array.from({ length: meta.count }, (_, i) =>
      Float32Array.from(sketch.subarray(i * SIZE * SIZE, (i + 1) * SIZE * SIZE)));
    return { ...meta, images, sketches };
  })();
  return samples;
}
