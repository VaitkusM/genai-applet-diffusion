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

/** Clear canvases (before a run); the panel colour shows through from the stylesheet. */
export function blank(canvases) {
  for (const canvas of canvases) canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

/**
 * A job runner. `job(signal, report)` is an async function that does the
 * work; it should stop when signal.stopped becomes true and may call
 * report(text) to show progress. A job must read the settings it needs once,
 * at its start: the controls stay live while it runs.
 * Returns { button, status, start, stop, autostart }. Starting while a job
 * runs stops the old job first; only the most recent start() takes effect.
 */
export function jobRunner(job, label = tr('ui.generate')) {
  const status = el('div', { class: 'status' });
  let current = null; // { signal, done }
  let latest = 0;
  const control = button(label, () => (current ? stop() : start()), { primary: true });

  async function stop() {
    latest += 1; // also cancels a start() that is still waiting
    if (!current) return;
    current.signal.stopped = true;
    await current.done;
  }

  async function start() {
    await stop();
    const mine = ++latest;
    await null;
    if (mine !== latest) return; // superseded by a later start() or stop()
    const signal = { stopped: false };
    control.textContent = tr('ui.stop');
    const done = (async () => {
      const began = performance.now();
      try {
        status.textContent = tr('ui.loading');
        const summary = await job(signal, (text) => { if (!signal.stopped) status.textContent = text; });
        if (signal.stopped) {
          status.textContent = tr('ui.stopped');
        } else {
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

  /**
   * Run the job once, when `element` has been at least half visible for a
   * moment. Demos that are only scrolled past do not start (a run costs
   * seconds of CPU or GPU time).
   */
  function autostart(element) {
    let timer = null;
    const observer = new IntersectionObserver(([entry]) => {
      clearTimeout(timer);
      if (!entry.isIntersecting) return;
      timer = setTimeout(() => { observer.disconnect(); if (latest === 0) start(); }, 400);
    }, { threshold: 0.5 });
    observer.observe(element);
  }

  return { button: control, status, start, stop, autostart };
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
