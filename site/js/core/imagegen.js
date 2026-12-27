// Sampling images with a model from core/onnx.js: the glue between the
// generic samplers and the image demos.

import { PIXELS, SIZE } from './image.js';
import { getSchedule } from './paths.js';
import { makeRng } from './rng.js';
import { inpaint, sample, sampleHeun, sdedit } from './samplers.js';

/** Seeded Gaussian noise for n images. */
export function noiseImages(n, seed) {
  return makeRng(seed).normals(n * PIXELS);
}

/** The null condition of a model for a batch of n (labels: the extra class; sketch: zeros). Text models: pass your own. */
export function nullCondition(model, n) {
  if (model.info.cond === 'label') return new Array(n).fill(model.info.null);
  if (model.info.cond === 'sketch') return new Float32Array(n * SIZE * SIZE);
  throw new Error('text models need an encoded empty (or negative) prompt as null condition');
}

/**
 * Run a sampler on an image model. Returns the final batch, or null if stopped.
 *
 * x          initial noise (n images), e.g. noiseImages(n, seed)
 * mode       'sample' (default) | 'heun' | 'sdedit' | 'inpaint'
 * image      sdedit / inpaint: the given images; strength: sdedit; mask: inpaint (1 = generate)
 * onStep     called after every step with the sampler state { i, t, s, x, x0 }
 * signal     { stopped: boolean }; set stopped = true to abort
 */
export async function generate(model, {
  x = null, steps = 20, eta = 0, guidance = 1, cond = null, nullCond = null, mode = 'sample',
  image = null, strength = 0.5, mask = null, seed = 0, onStep = () => {}, signal = {},
} = {}) {
  const schedule = getSchedule(model.info.schedule), predType = model.info.pred_type;
  const rng = makeRng(seed + 1000);
  const options = { steps, cond, nullCond, guidance, eta, rng };
  let run;
  if (mode === 'heun') run = sampleHeun(model.predict, schedule, predType, x, options);
  else if (mode === 'sdedit') run = sdedit(model.predict, schedule, predType, image, strength, options);
  else if (mode === 'inpaint') run = inpaint(model.predict, schedule, predType, image, mask, options);
  else run = sample(model.predict, schedule, predType, x, options);
  let last = x;
  for await (const state of run) {
    if (signal.stopped) return null;
    last = state.x;
    await onStep(state);
  }
  return signal.stopped ? null : last;
}

/** Number of network evaluations of a run, per image. */
export function evaluations(steps, guidance, hasCond, mode = 'sample') {
  const perStep = hasCond && guidance !== 1 ? 2 : 1;
  return (mode === 'heun' ? 2 * steps - 1 : steps) * perStep;
}
