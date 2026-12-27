// A small MLP for 2D data with hand-written backpropagation and Adam.
//
// Same architecture and input layout as diffusion/models/mlp.py:
//   input = [x (2), sinusoidal features of t (32), one-hot label (classes + 1)]
//   hidden layers with SiLU, linear output (2).
// Weights use PyTorch's layout: W[o * nIn + i], row-major (out, in).

export const TIME_FEATURES = 32;

const FREQUENCIES = Float64Array.from({ length: TIME_FEATURES / 2 },
  (_, i) => 1000 * Math.exp(-Math.log(10000) * i / (TIME_FEATURES / 2)));

/** Sinusoidal features of t, written into out[offset ...]. Mirror of embed.timestep_embedding. */
export function timestepEmbedding(t, dim, out, offset) {
  const half = dim / 2;
  for (let i = 0; i < half; i++) {
    const arg = t * (dim === TIME_FEATURES ? FREQUENCIES[i] : 1000 * Math.exp(-Math.log(10000) * i / half));
    out[offset + i] = Math.cos(arg);
    out[offset + half + i] = Math.sin(arg);
  }
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export class MLP {
  /** `rng` initialises the weights like torch.nn.Linear; omit it to get zeros (before loading weights). */
  constructor({ numClasses = 0, hidden = 64, layers = 3 } = {}, rng = null) {
    this.numClasses = numClasses;
    this.nIn = 2 + TIME_FEATURES + numClasses + 1;
    const dims = [this.nIn, ...Array(layers).fill(hidden), 2];
    this.layers = [];
    for (let l = 0; l + 1 < dims.length; l++) {
      const nIn = dims[l], nOut = dims[l + 1], bound = 1 / Math.sqrt(nIn);
      const init = (n) => Float32Array.from({ length: n }, () => (rng ? (2 * rng.uniform() - 1) * bound : 0));
      this.layers.push({ nIn, nOut, W: init(nOut * nIn), b: init(nOut) });
    }
  }

  get numParameters() {
    return this.layers.reduce((n, l) => n + l.W.length + l.b.length, 0);
  }

  /**
   * Build the network input for a batch.
   * x: Float32Array(2n); t: number or array of n times; label: number, array of n labels, or null (= no label).
   */
  input(x, t, label = null) {
    const n = x.length / 2, d = this.nIn;
    const inp = new Float32Array(n * d);
    const shared = typeof t === 'number'; // one time for the whole batch: embed it once
    if (shared) timestepEmbedding(t, TIME_FEATURES, inp, 2);
    for (let i = 0; i < n; i++) {
      inp[i * d] = x[2 * i];
      inp[i * d + 1] = x[2 * i + 1];
      if (shared) inp.copyWithin(i * d + 2, 2, 2 + TIME_FEATURES);
      else timestepEmbedding(t[i], TIME_FEATURES, inp, i * d + 2);
      const c = label === null ? this.numClasses : (typeof label === 'number' ? label : label[i]);
      inp[i * d + 2 + TIME_FEATURES + c] = 1;
    }
    return inp;
  }

  /** Forward pass: (n, 2) prediction as Float32Array(2n). Keeps activations for `backward`. */
  forward(x, t, label = null) {
    const n = x.length / 2;
    let h = this.input(x, t, label);
    this.cache = [];
    this.layers.forEach((layer, l) => {
      const { nIn, nOut, W, b } = layer;
      const last = l === this.layers.length - 1;
      const pre = new Float32Array(n * nOut), out = last ? pre : new Float32Array(n * nOut);
      for (let i = 0; i < n; i++) {
        const hi = i * nIn;
        for (let o = 0; o < nOut; o++) {
          let z = b[o];
          const wo = o * nIn;
          for (let k = 0; k < nIn; k++) z += W[wo + k] * h[hi + k];
          pre[i * nOut + o] = z;
          if (!last) out[i * nOut + o] = z * sigmoid(z); // SiLU
        }
      }
      this.cache.push({ inp: h, pre });
      h = out;
    });
    return h;
  }

  /**
   * Backward pass from dLoss/dOutput (Float32Array(2n)), after `forward` on the same batch.
   * Returns gradients in the same structure as `layers`.
   */
  backward(dOut) {
    const grads = this.layers.map((l) => ({ W: new Float32Array(l.W.length), b: new Float32Array(l.b.length) }));
    let delta = dOut; // gradient with respect to the pre-activation of the current layer
    for (let l = this.layers.length - 1; l >= 0; l--) {
      const { nIn, nOut, W } = this.layers[l];
      const { inp } = this.cache[l];
      const n = delta.length / nOut;
      const g = grads[l];
      const dInp = l > 0 ? new Float32Array(n * nIn) : null;
      for (let i = 0; i < n; i++) {
        const hi = i * nIn;
        for (let o = 0; o < nOut; o++) {
          const d = delta[i * nOut + o];
          if (d === 0) continue;
          g.b[o] += d;
          const wo = o * nIn;
          for (let k = 0; k < nIn; k++) {
            g.W[wo + k] += d * inp[hi + k];
            if (dInp) dInp[hi + k] += d * W[wo + k];
          }
        }
      }
      if (l > 0) { // through the SiLU of the previous layer: d/dz [z s(z)] = s(z) (1 + z (1 - s(z)))
        const pre = this.cache[l - 1].pre;
        for (let j = 0; j < dInp.length; j++) {
          const s = sigmoid(pre[j]);
          dInp[j] *= s * (1 + pre[j] * (1 - s));
        }
        delta = dInp;
      }
    }
    return grads;
  }

  /** Load weights exported by scripts/train_2d.py: per layer W (out, in) then b, as one Float32Array. */
  load(flat) {
    let p = 0;
    for (const layer of this.layers) {
      layer.W.set(flat.subarray(p, p + layer.W.length)); p += layer.W.length;
      layer.b.set(flat.subarray(p, p + layer.b.length)); p += layer.b.length;
    }
    if (p !== flat.length) throw new Error(`weight file has ${flat.length} values, model needs ${p}`);
    return this;
  }
}

/** Adam, as torch.optim.Adam with default betas. */
export class Adam {
  constructor(model, lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    Object.assign(this, { model, lr, beta1, beta2, eps, steps: 0 });
    const zeros = () => model.layers.map((l) => ({ W: new Float32Array(l.W.length), b: new Float32Array(l.b.length) }));
    this.m = zeros();
    this.v = zeros();
  }

  step(grads) {
    this.steps++;
    const { beta1, beta2, eps } = this;
    const c1 = 1 - beta1 ** this.steps, c2 = 1 - beta2 ** this.steps;
    this.model.layers.forEach((layer, l) => {
      for (const key of ['W', 'b']) {
        const p = layer[key], g = grads[l][key], m = this.m[l][key], v = this.v[l][key];
        for (let i = 0; i < p.length; i++) {
          m[i] = beta1 * m[i] + (1 - beta1) * g[i];
          v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
          p[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
        }
      }
    });
  }
}

/** Mean squared error over all elements, and its gradient with respect to pred. */
export function mseLoss(pred, target) {
  let loss = 0;
  const grad = new Float32Array(pred.length);
  for (let i = 0; i < pred.length; i++) {
    const d = pred[i] - target[i];
    loss += d * d;
    grad[i] = 2 * d / pred.length;
  }
  return { loss: loss / pred.length, grad };
}
