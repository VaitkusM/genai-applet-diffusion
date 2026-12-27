// Pieces shared by the image demos: a grid of image canvases, and a
// Generate/Stop button that runs one job at a time and reports on it.

import { imageCanvas } from '../core/image.js';
import { getBackend, loadModel } from '../core/onnx.js';
import { t as tr } from '../i18n.js';
import { button, el } from '../ui.js';

/** A grid of n image canvases in `columns` columns. Returns { root, canvases }. */
export function imageGrid(n, columns, maxWidth = null) {
  const canvases = Array.from({ length: n }, () => imageCanvas());
  const root = el('div', { class: 'image-grid', style: `grid-template-columns:repeat(${columns},minmax(0,1fr));${maxWidth ? `max-width:${maxWidth}` : ''}` }, ...canvases);
  return { root, canvases };
}

/** Clear canvases to the panel colour (before a run). */
export function blank(canvases) {
  for (const canvas of canvases) {
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--panel');
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
}

/**
 * A job runner. `job(signal, report)` is an async function that does the
 * work; it should stop when signal.stopped becomes true and may call
 * report(text) to show progress. Returns { button, status, start, stop }.
 * Starting while a job runs stops the old job first.
 */
export function jobRunner(job, label = tr('ui.generate')) {
  const status = el('div', { class: 'status' });
  let current = null; // { signal, done }
  const control = button(label, () => (current ? stop() : start()), { primary: true });

  async function stop() {
    if (!current) return;
    current.signal.stopped = true;
    await current.done;
  }

  async function start() {
    await stop();
    const signal = { stopped: false };
    control.textContent = tr('ui.stop');
    const done = (async () => {
      const began = performance.now();
      try {
        status.textContent = tr('ui.loading');
        const summary = await job(signal, (text) => { if (!signal.stopped) status.textContent = text; });
        if (!signal.stopped) {
          const seconds = ((performance.now() - began) / 1000).toFixed(1);
          status.textContent = [summary, tr('ui.took', { seconds, backend: await getBackend() })].filter(Boolean).join('    ');
        }
      } catch (error) {
        console.error(error);
        status.textContent = `${tr('ui.error')}: ${error.message}`;
      }
    })();
    current = { signal, done };
    await done;
    if (current?.signal === signal) { current = null; control.textContent = label; }
  }

  return { button: control, status, start, stop };
}

/** Load a model, reporting that it is being downloaded. */
export async function loadWithStatus(name, report) {
  report(tr('ui.loading-model'));
  return loadModel(name);
}

/** Options for a select of the ten digit classes, optionally with "no label". */
export function digitOptions(withNone = false) {
  const digits = Array.from({ length: 10 }, (_, d) => [String(d), String(d)]);
  return withNone ? [['-1', tr('opt.label.none')], ...digits] : digits;
}
