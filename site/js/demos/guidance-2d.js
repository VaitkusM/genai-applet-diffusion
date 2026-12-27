// Chapter 4: classifier-free guidance on a 2D dataset. Samples of one class
// for a chosen guidance scale, and at a probe point the unconditional, the
// conditional and the guided direction.

import { addNoise, toVelocity } from '../core/paths.js';
import { makeRng } from '../core/rng.js';
import { DATASETS_2D, loadToyModel, trajectory } from '../core/toy2d.js';
import { t as tr } from '../i18n.js';
import { Plane } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { checkbox, controls, el, select, slider } from '../ui.js';

const N = 300; // samples
const N_DATA = 600;
const STEPS = 30;
const SLICE = 60; // samples are computed in slices of this size, so that the page stays responsive
const ARROW = 0.3; // length of an arrow in world units per unit of velocity
const GRAB = 28; // a touch within this many pixels of the probe drags it

const pause = () => new Promise((resolve) => setTimeout(resolve));

export default {
  options: {
    dataset: { default: 'ring', values: Object.keys(DATASETS_2D) },
    label: { default: 0, min: 0, max: 7, integer: true },
    guidance: { default: 3, min: 0, max: 8 },
    t: { default: 0.6, min: 0.05, max: 0.95 },
  },

  async mount(body, options) {
    const clampLabel = (label, dataset) => Math.min(DATASETS_2D[dataset].classes - 1, Math.max(0, Math.round(label)));
    const state = {
      dataset: options.dataset,
      label: clampLabel(options.label, options.dataset),
      guidance: Math.min(8, Math.max(0, options.guidance)),
      t: Math.min(0.95, Math.max(0.05, options.t)),
      probe: [1.5, 1.4],
      noisy: false,
    };
    let toy = null, data = null, dataNoise = null;
    let samples = null; // Float32Array, the samples computed so far
    let version = 0; // of the settings; a run that finds a newer version stops

    const plane = new Plane({ range: 3.2 });
    // A wide plane on a wide screen, so that the demo does not get too tall.
    const narrow = matchMedia('(max-width: 40rem)');
    const shape = () => { plane.root.style.aspectRatio = narrow.matches ? '1' : '1.7'; };
    narrow.addEventListener('change', shape);
    shape();
    const status = el('div', { class: 'status' });
    const key = el('div', { class: 'legend' });

    /** -velocity at the probe: without label, with the selected label, and guided. */
    function directions() {
      const x = Float32Array.from(state.probe), { t, guidance: w } = state;
      const predNull = toy.predict(x, t, null).slice(), predCond = toy.predict(x, t, [state.label]).slice();
      const predGuided = predNull.map((p, i) => p + w * (predCond[i] - p));
      return [predNull, predCond, predGuided].map((pred) => {
        const v = toVelocity(toy.schedule, toy.predType, pred, x, t);
        return [-v[0], -v[1]];
      });
    }

    function draw() {
      const c = colors(), color = c.series[state.label];
      plane.clear(); plane.axes();
      if (!toy) return;
      const { ctx } = plane, [px, py] = state.probe;

      // Data: every class faint, the selected class stronger.
      const shown = state.noisy ? addNoise(toy.schedule, data.x, dataNoise, state.t) : data.x;
      const pick = (selected) => {
        const xy = [];
        for (let i = 0; i < N_DATA; i++) if ((data.label[i] === state.label) === selected) xy.push(i);
        return { x: Float32Array.from(xy.flatMap((i) => [shown[2 * i], shown[2 * i + 1]])), label: xy.map((i) => data.label[i]) };
      };
      const rest = pick(false), own = pick(true);
      plane.points(rest.x, { labels: rest.label, color: c.series, radius: 1.6, alpha: 0.3 });
      plane.points(own.x, { color, radius: 1.6, alpha: 0.75 });

      // Samples: larger, with an outline.
      if (samples) {
        ctx.lineWidth = 0.6; ctx.strokeStyle = c.ink; ctx.fillStyle = color;
        for (let i = 0; i < samples.length / 2; i++) {
          ctx.beginPath(); ctx.arc(plane.px(samples[2 * i]), plane.py(samples[2 * i + 1]), 2.4, 0, 2 * Math.PI);
          ctx.fill(); ctx.stroke();
        }
      }

      // The three directions at the probe. The guided tip lies on the line through the other two tips.
      const [dNull, dCond, dGuided] = directions().map(([dx, dy]) => [ARROW * dx, ARROW * dy]);
      const ends = [dNull, dCond, dGuided].map(([dx, dy]) => [px + dx, py + dy]);
      const order = [[0, ends[0]], [1, ends[1]], [state.guidance, ends[2]]].sort((a, b) => a[0] - b[0]);
      plane.path([...order[0][1], ...order[2][1]], { color: c.ink2, width: 1, dash: [3, 3] });
      plane.arrow(px, py, ...dGuided, { color: c.ink, width: 3.5, head: 7 }); // thickest first: the others stay visible on top
      plane.arrow(px, py, ...dCond, { color, width: 2, head: 6 });
      plane.arrow(px, py, ...dNull, { color: c.ink2, width: 2, head: 6 });
      plane.marker(px, py, { color: c.ink, radius: 4 });

      status.textContent = `w = ${state.guidance.toFixed(1)}    t = ${state.t.toFixed(2)}`;
    }
    plane.draw = draw;

    function drawKey() {
      const color = `var(--c${state.label + 1})`;
      const entry = (style, text, dot = false) => el('span', {}, el('i', { class: dot ? 'dot' : null, style }), text);
      key.replaceChildren(
        entry(`background:${color};opacity:0.75`, tr('demo.guidance-2d.data'), true),
        entry(`background:${color};outline:1px solid var(--ink);width:0.7em;height:0.7em`, tr('demo.guidance-2d.samples', { n: N }), true),
        entry('background:var(--ink-2)', tr('demo.guidance-2d.null')),
        entry(`background:${color}`, tr('demo.guidance-2d.cond')),
        entry('background:var(--ink);height:0.3em', tr('demo.guidance-2d.guided')));
    }

    /** Sample again with the current class and guidance scale. */
    async function resample() {
      const mine = ++version;
      await pause(); // several changes in a row (dragging the slider): only the last one runs
      if (mine !== version || !toy) return; // superseded, or the first model is still loading
      const model = toy, { label, guidance } = state;
      const noise = makeRng(3).normals(2 * N);
      const next = new Float32Array(2 * N);
      for (let from = 0; from < N; from += SLICE) {
        const part = await trajectory(model, noise.subarray(2 * from, 2 * (from + SLICE)), { steps: STEPS, guidance, label });
        next.set(part.states[STEPS], 2 * from);
        samples = next.subarray(0, 2 * (from + SLICE));
        draw();
        await pause();
        if (mine !== version) return;
      }
    }
    const update = () => resample().catch((error) => { console.error(error); status.textContent = `${tr('ui.error')}: ${error.message}`; });

    const classOptions = () => Array.from({ length: DATASETS_2D[state.dataset].classes },
      (_, i) => [String(i), tr('opt.class.n', { n: i + 1 })]);
    const classes = select({ label: tr('opt.class'), value: String(state.label), options: classOptions(),
      onChange: (v) => { state.label = Number(v); drawKey(); draw(); update(); } });

    // Loading has its own counter: moving a slider while a dataset loads must not cancel the load.
    let loading = 0;
    async function load() {
      const mine = ++loading;
      const dataset = state.dataset;
      const model = await loadToyModel(dataset, 'linear', 'v');
      if (mine !== loading) return;
      const rng = makeRng(7);
      toy = model;
      data = DATASETS_2D[dataset].generate(N_DATA, rng);
      dataNoise = rng.normals(2 * N_DATA);
      samples = null;
      state.label = clampLabel(state.label, dataset);
      classes.input.replaceChildren(...classOptions().map(([v, text]) => el('option', { value: v }, text)));
      classes.value = String(state.label);
      drawKey();
      draw();
      await resample();
    }

    // The probe follows the mouse while a button is down; a touch has to start on the probe,
    // so that the page can still be scrolled over the canvas.
    const { canvas } = plane;
    const nearProbe = (event) => {
      const [x, y] = plane.pointer(event);
      return Math.hypot(x - plane.px(state.probe[0]), y - plane.py(state.probe[1])) <= GRAB;
    };
    const moveProbe = (event) => {
      state.probe = plane.world(event).map((v) => Math.min(plane.range, Math.max(-plane.range, v)));
      draw();
    };
    let dragging = false;
    canvas.style.cursor = 'crosshair';
    canvas.addEventListener('touchstart', (e) => { if (nearProbe(e.touches[0])) e.preventDefault(); }, { passive: false });
    canvas.addEventListener('pointerdown', (e) => {
      if (e.pointerType !== 'mouse' && !nearProbe(e)) return;
      dragging = true;
      try { canvas.setPointerCapture(e.pointerId); } catch { /* a synthetic event has no pointer to capture */ }
      moveProbe(e);
    });
    canvas.addEventListener('pointermove', (e) => { if (dragging) moveProbe(e); });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { dragging = false; });

    body.append(
      el('div', { class: 'panel' }, el('div', { class: 'panel-title' }, tr('demo.guidance-2d.plane')), plane.root),
      key,
      controls(
        slider({ label: tr('opt.guidance'), min: 0, max: 8, step: 0.1, value: state.guidance, format: (v) => v.toFixed(1),
          onInput: (v) => { state.guidance = v; draw(); update(); } }),
        classes,
        slider({ label: tr('demo.guidance-2d.time'), min: 0.05, max: 0.95, step: 0.01, value: state.t, format: (v) => v.toFixed(2),
          onInput: (v) => { state.t = v; draw(); } }),
        checkbox({ label: tr('demo.guidance-2d.noisy'), value: state.noisy,
          onChange: (v) => { state.noisy = v; draw(); } }),
        select({ label: tr('opt.dataset'), value: state.dataset,
          options: Object.keys(DATASETS_2D).map((k) => [k, tr(`opt.dataset.${k}`)]),
          onChange: (v) => { state.dataset = v; load().catch((error) => { console.error(error); status.textContent = `${tr('ui.error')}: ${error.message}`; }); } })),
      status);

    onTheme(draw, body);
    await load();
  },
};
