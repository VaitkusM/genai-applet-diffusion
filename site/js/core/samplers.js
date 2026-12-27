// Sampling: integrate from noise (t = 1) to data (t = 0).
//
// Mirror of diffusion/samplers.py. A model is a function
//   model(x, t, cond) -> prediction   (may return a Promise)
// where x is a flat Float32Array holding the whole batch, t is a number and
// cond is whatever the model expects (labels, token ids, an image, or null).
//
// The samplers are async generators: they yield after every step, so a demo
// can draw intermediate states and stop early.

import { addNoise, toVelocity, toX0Eps } from './paths.js';

// Sampling starts at t = 1, except for eps-prediction, where x_0 cannot be
// recovered at alpha_1 = 0.
export const T_START = { v: 1.0, x0: 1.0, eps: 0.99 };

/** Network prediction with classifier-free guidance. */
export async function guided(model, x, t, cond = null, nullCond = null, guidance = 1.0) {
  if (cond === null || guidance === 1.0) return model(x, t, cond);
  const predCond = await model(x, t, cond);
  const predNull = await model(x, t, nullCond);
  const out = new Float32Array(predCond.length);
  for (let i = 0; i < out.length; i++) out[i] = predNull[i] + guidance * (predCond[i] - predNull[i]);
  return out;
}

/**
 * Move from time t to an earlier time s, given estimates of x_0 and eps at t.
 * eta = 0: the DDIM step x_s = alpha_s x_0 + sigma_s eps (an Euler step for
 * the linear schedule). eta = 1: the DDPM (ancestral) step.
 */
export function step(schedule, x0, eps, t, s, eta = 0.0, rng = null) {
  const alphaT = schedule.alpha(t), sigmaT = schedule.sigma(t);
  const alphaS = schedule.alpha(s), sigmaS = schedule.sigma(s);
  const ratio = (alphaT * sigmaS) / (alphaS * sigmaT);
  const tau = eta * sigmaS * Math.sqrt(Math.max(0, 1 - ratio * ratio));
  const keep = Math.sqrt(Math.max(0, sigmaS * sigmaS - tau * tau));
  const out = new Float32Array(x0.length);
  for (let i = 0; i < out.length; i++) {
    out[i] = alphaS * x0[i] + keep * eps[i] + (tau > 0 ? tau * rng.normal() : 0);
  }
  return out;
}

function timeGrid(tStart, steps) {
  return Array.from({ length: steps + 1 }, (_, i) => tStart * (1 - i / steps));
}

/**
 * Generate samples from x ~ N(0, I). Yields { i, t, s, x, x0 } after each
 * step: x is the state at time s, x0 the estimate of the clean sample made at
 * time t.
 */
export async function* sample(model, schedule, predType, x, {
  steps = 50, cond = null, nullCond = null, guidance = 1.0, eta = 0.0, tStart = null, rng = null,
} = {}) {
  const times = timeGrid(tStart ?? T_START[predType], steps);
  for (let i = 0; i < steps; i++) {
    const t = times[i], s = times[i + 1];
    const pred = await guided(model, x, t, cond, nullCond, guidance);
    const [x0, eps] = toX0Eps(schedule, predType, pred, x, t);
    x = step(schedule, x0, eps, t, s, eta, rng);
    yield { i, t, s, x, x0 };
  }
}

/** Heun's second-order method on dx/dt = v(x, t). Yields like `sample`. */
export async function* sampleHeun(model, schedule, predType, x, {
  steps = 25, cond = null, nullCond = null, guidance = 1.0, tStart = null,
} = {}) {
  const times = timeGrid(tStart ?? T_START[predType], steps);
  for (let i = 0; i < steps; i++) {
    const t = times[i], s = times[i + 1], dt = s - t;
    const pred = await guided(model, x, t, cond, nullCond, guidance);
    const [x0, eps] = toX0Eps(schedule, predType, pred, x, t);
    if (s > 0) { // Euler step, then average the slopes at both ends
      const v = toVelocity(schedule, predType, pred, x, t);
      const xEuler = new Float32Array(x.length);
      for (let j = 0; j < x.length; j++) xEuler[j] = x[j] + dt * v[j];
      const predS = await guided(model, xEuler, s, cond, nullCond, guidance);
      const v2 = toVelocity(schedule, predType, predS, xEuler, s);
      const next = new Float32Array(x.length);
      for (let j = 0; j < x.length; j++) next[j] = x[j] + dt * 0.5 * (v[j] + v2[j]);
      x = next;
    } else { // the velocity may be singular at t = 0: finish with the step of `sample`
      x = step(schedule, x0, eps, t, s);
    }
    yield { i, t, s, x, x0 };
  }
}

/**
 * SDEdit: noise a given image to t = strength, then sample from there. Requires 0 < strength <= 1.
 * `steps` counts the steps of the full trajectory; only the part below
 * `strength` is run. Yields like `sample`.
 */
export async function* sdedit(model, schedule, predType, image, strength, { steps = 50, rng, ...options } = {}) {
  const tStart = Math.min(strength, T_START[predType]);
  const x = addNoise(schedule, image, rng.normals(image.length), tStart);
  yield { i: -1, t: tStart, s: tStart, x, x0: image };
  steps = Math.max(1, Math.round(steps * strength));
  yield* sample(model, schedule, predType, x, { ...options, steps, tStart, rng });
}

/**
 * Inpainting without retraining: generate where mask = 1, keep `image` where
 * mask = 0. After every step the known region is overwritten with the given
 * image, noised to the current level. Yields like `sample`.
 */
export async function* inpaint(model, schedule, predType, image, mask, {
  steps = 50, cond = null, nullCond = null, guidance = 1.0, eta = 1.0, rng,
} = {}) {
  const times = timeGrid(T_START[predType], steps);
  let x = rng.normals(image.length);
  for (let i = 0; i < steps; i++) {
    const t = times[i], s = times[i + 1];
    const pred = await guided(model, x, t, cond, nullCond, guidance);
    const [x0, eps] = toX0Eps(schedule, predType, pred, x, t);
    x = step(schedule, x0, eps, t, s, eta, rng);
    const known = addNoise(schedule, image, rng.normals(image.length), s);
    for (let j = 0; j < x.length; j++) x[j] = mask[j] * x[j] + (1 - mask[j]) * known[j];
    yield { i, t, s, x, x0 };
  }
}
