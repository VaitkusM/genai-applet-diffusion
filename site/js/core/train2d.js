// Training of the 2D model in the browser. Mirror of diffusion/train.py:
// one step = noise a batch to random times, regress the chosen target.

import { DATASETS_2D } from './data2d.js';
import { Adam, MLP, mseLoss } from './mlp.js';
import { getSchedule } from './paths.js';
import { makeRng } from './rng.js';

/** Draw one training time in [0, 1]. */
export function sampleTime(kind, rng) {
  if (kind === 'uniform') return rng.uniform();
  if (kind === 'logit_normal') return 1 / (1 + Math.exp(-rng.normal()));
  throw new Error(`unknown time sampling: ${kind}`);
}

export class Trainer2D {
  constructor({
    dataset = 'moons', schedule = 'linear', predType = 'v', timeSampling = 'uniform',
    conditional = true, pDrop = 0.1, lr = 2e-3, batch = 256, hidden = 128, layers = 3, seed = 0,
  } = {}) {
    Object.assign(this, { dataset, predType, timeSampling, conditional, pDrop, batch });
    this.rng = makeRng(seed + 1);
    this.schedule = getSchedule(schedule);
    this.numClasses = conditional ? DATASETS_2D[dataset].classes : 0;
    this.model = new MLP({ numClasses: this.numClasses, hidden, layers }, this.rng);
    this.optimizer = new Adam(this.model, lr);
    this.steps = 0;
  }

  /** One optimisation step; returns the loss. */
  step() {
    const { rng, schedule, predType, batch: n } = this;
    const { x: x0, label } = DATASETS_2D[this.dataset].generate(n, rng);
    const t = new Float32Array(n), xt = new Float32Array(2 * n), target = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      t[i] = sampleTime(this.timeSampling, rng);
      const a = schedule.alpha(t[i]), s = schedule.sigma(t[i]);
      for (let k = 0; k < 2; k++) {
        const j = 2 * i + k, eps = rng.normal();
        xt[j] = a * x0[j] + s * eps;
        target[j] = predType === 'eps' ? eps
          : predType === 'x0' ? x0[j]
          : schedule.dAlpha(t[i]) * x0[j] + schedule.dSigma(t[i]) * eps;
      }
      // Condition dropout: replace the label by the null label with probability pDrop.
      if (!this.conditional || rng.uniform() < this.pDrop) label[i] = this.numClasses;
    }
    const pred = this.model.forward(xt, t, label);
    const { loss, grad } = mseLoss(pred, target);
    this.optimizer.step(this.model.backward(grad));
    this.steps++;
    return loss;
  }

  /** The model as a function for the samplers: (x, t, label) -> prediction. */
  get predict() {
    return (x, t, label) => this.model.forward(x, t, label);
  }
}
