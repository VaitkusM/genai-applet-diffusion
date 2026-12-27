// The pretrained 2D models (site/models/toy2d, written by scripts/train_2d.py)
// and helpers that the 2D demos share.

import { DATASETS_2D } from './data2d.js';
import { MLP } from './mlp.js';
import { getSchedule } from './paths.js';
import { sample, sampleHeun, T_START } from './samplers.js';

const BASE = new URL('../../models/toy2d/', import.meta.url);
let manifest = null;
const cache = new Map();

/**
 * Load a pretrained 2D model. Returns
 * { predict(x, t, label), model (MLP), schedule, scheduleName, predType, dataset, numClasses }.
 * Available: every dataset with (linear, v) and (cosine, eps).
 */
export function loadToyModel(dataset, scheduleName = 'linear', predType = 'v') {
  const name = `${dataset}_${scheduleName}_${predType}`;
  if (!cache.has(name)) {
    cache.set(name, (async () => {
      manifest ??= fetch(new URL('manifest.json', BASE)).then((r) => r.json());
      const entry = (await manifest)[name];
      if (!entry) throw new Error(`no pretrained 2D model "${name}"`);
      const weights = new Float32Array(await (await fetch(new URL(entry.file, BASE))).arrayBuffer());
      const model = new MLP({ numClasses: entry.num_classes, hidden: entry.hidden, layers: entry.layers }).load(weights);
      return wrapToyModel(model, dataset, scheduleName, predType);
    })());
  }
  return cache.get(name);
}

/** The same structure for a model trained in the browser (train2d.Trainer2D). */
export function wrapToyModel(model, dataset, scheduleName, predType) {
  return {
    model, dataset, scheduleName, predType,
    schedule: getSchedule(scheduleName),
    numClasses: model.numClasses,
    predict: (x, t, label) => model.forward(x, t, label),
  };
}

/**
 * Sample from a 2D model and keep every intermediate state.
 * x: Float32Array(2n) of initial noise. label: null (unconditional), a class index for all points, or an array.
 * sampler: 'ddim' (uses eta) or 'heun'.
 * Returns { times: [t_0 = tStart, ..., 0], states: [Float32Array(2n), ...] } with states[k] at times[k].
 */
export async function trajectory(toy, x, { steps = 30, sampler = 'ddim', eta = 0, guidance = 1, label = null, rng = null } = {}) {
  const n = x.length / 2;
  const cond = label === null ? null : (typeof label === 'number' ? new Int32Array(n).fill(label) : label);
  const nullCond = new Int32Array(n).fill(toy.numClasses);
  const options = { steps, cond, nullCond, guidance, eta, rng };
  const run = sampler === 'heun' ? sampleHeun : sample;
  const times = [T_START[toy.predType]], states = [x];
  for await (const state of run(toy.predict, toy.schedule, toy.predType, x, options)) {
    times.push(state.s);
    states.push(state.x);
  }
  return { times, states };
}

export { DATASETS_2D };
