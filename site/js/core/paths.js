// Gaussian probability paths  x_t = alpha_t x_0 + sigma_t eps.
// t in [0, 1]; t = 0 is data, t = 1 is noise.
//
// Mirror of diffusion/paths.py. Here t is a number (one time for the whole
// batch) and x_0, eps, x_t are flat Float32Arrays of equal length.

const H = 0.5 * Math.PI;
const B0 = 0.1, B1 = 20.0; // DDPM noise rates beta(0), beta(1)
const betaIntegral = (t) => B0 * t + 0.5 * (B1 - B0) * t * t; // of beta from 0 to t
const betaAlpha = (t) => Math.exp(-0.5 * betaIntegral(t));

export const SCHEDULES = {
  // Rectified flow / flow matching: a straight line from data to noise.
  linear: {
    alpha: (t) => 1 - t,
    sigma: (t) => t,
    dAlpha: () => -1,
    dSigma: () => 1,
  },
  // Variance preserving: a quarter circle.
  cosine: {
    alpha: (t) => Math.cos(H * t),
    sigma: (t) => Math.sin(H * t),
    dAlpha: (t) => -H * Math.sin(H * t),
    dSigma: (t) => H * Math.cos(H * t),
  },
  // The DDPM schedule in continuous time.
  linear_beta: {
    alpha: betaAlpha,
    sigma: (t) => Math.sqrt(-Math.expm1(-betaIntegral(t))), // sqrt(1 - alpha^2), accurate for small t
    dAlpha: (t) => -0.5 * (B0 + t * (B1 - B0)) * betaAlpha(t),
    dSigma(t) { // diverges as t -> 0
      return -betaAlpha(t) * this.dAlpha(t) / this.sigma(t);
    },
  },
};

export function getSchedule(name) {
  const schedule = SCHEDULES[name];
  if (!schedule) throw new Error(`unknown schedule: ${name}`);
  return schedule;
}

/** x_t = alpha_t x_0 + sigma_t eps. */
export function addNoise(schedule, x0, eps, t) {
  const a = schedule.alpha(t), s = schedule.sigma(t);
  const out = new Float32Array(x0.length);
  for (let i = 0; i < out.length; i++) out[i] = a * x0[i] + s * eps[i];
  return out;
}

/** Regression target for a network that predicts `predType`. */
export function target(schedule, predType, x0, eps, t) {
  if (predType === 'eps') return eps;
  if (predType === 'x0') return x0;
  if (predType === 'v') {
    const da = schedule.dAlpha(t), ds = schedule.dSigma(t);
    const out = new Float32Array(x0.length);
    for (let i = 0; i < out.length; i++) out[i] = da * x0[i] + ds * eps[i];
    return out;
  }
  throw new Error(`unknown prediction type: ${predType}`);
}

/** Convert a prediction of any type into estimates of both x_0 and eps. */
export function toX0Eps(schedule, predType, pred, xt, t) {
  const a = schedule.alpha(t), s = schedule.sigma(t);
  const n = xt.length;
  const x0 = new Float32Array(n), eps = new Float32Array(n);
  if (predType === 'eps') {
    for (let i = 0; i < n; i++) { eps[i] = pred[i]; x0[i] = (xt[i] - s * pred[i]) / a; }
  } else if (predType === 'x0') {
    for (let i = 0; i < n; i++) { x0[i] = pred[i]; eps[i] = (xt[i] - a * pred[i]) / s; }
  } else if (predType === 'v') {
    const da = schedule.dAlpha(t), ds = schedule.dSigma(t);
    const det = a * ds - da * s; // = 1 for linear, pi/2 for cosine
    for (let i = 0; i < n; i++) {
      x0[i] = (ds * xt[i] - s * pred[i]) / det;
      eps[i] = (a * pred[i] - da * xt[i]) / det;
    }
  } else {
    throw new Error(`unknown prediction type: ${predType}`);
  }
  return [x0, eps];
}

/** Convert a prediction of any type into the velocity d x_t / dt. */
export function toVelocity(schedule, predType, pred, xt, t) {
  if (predType === 'v') return pred;
  const [x0, eps] = toX0Eps(schedule, predType, pred, xt, t);
  return target(schedule, 'v', x0, eps, t);
}

/** log(alpha_t^2 / sigma_t^2). */
export function logSnr(schedule, t) {
  return 2 * (Math.log(schedule.alpha(t)) - Math.log(schedule.sigma(t)));
}
