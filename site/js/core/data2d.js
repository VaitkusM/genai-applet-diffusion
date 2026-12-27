// 2D datasets. Mirror of the generators in diffusion/data.py.
// Each returns { x: Float32Array(2n), label: Int32Array(n) }.

function make(n, rng, point) {
  const x = new Float32Array(2 * n), label = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const [px, py, c] = point();
    x[2 * i] = px; x[2 * i + 1] = py; label[i] = c;
  }
  return { x, label };
}

/** Two interleaved half circles; the class is the half circle. */
export function moons(n, rng) {
  return make(n, rng, () => {
    const c = rng.int(2), a = Math.PI * rng.uniform();
    const px = c === 0 ? Math.cos(a) : 1 - Math.cos(a);
    const py = c === 0 ? Math.sin(a) : 0.5 - Math.sin(a);
    return [1.4 * (px - 0.5) + 0.08 * rng.normal(), 1.4 * (py - 0.25) + 0.08 * rng.normal(), c];
  });
}

/** Gaussian blobs on a circle; the class is the blob. */
export function ring(n, rng, modes = 8) {
  return make(n, rng, () => {
    const c = rng.int(modes), a = 2 * Math.PI * c / modes;
    return [1.6 * Math.cos(a) + 0.12 * rng.normal(), 1.6 * Math.sin(a) + 0.12 * rng.normal(), c];
  });
}

/** Two spiral arms; the class is the arm. */
export function spirals(n, rng) {
  return make(n, rng, () => {
    const c = rng.int(2), r = 0.25 + 1.6 * Math.sqrt(rng.uniform()), a = 2.6 * r + Math.PI * c;
    return [r * Math.cos(a) + 0.05 * rng.normal(), r * Math.sin(a) + 0.05 * rng.normal(), c];
  });
}

// name -> generator and number of classes
export const DATASETS_2D = {
  moons: { generate: moons, classes: 2 },
  ring: { generate: ring, classes: 8 },
  spirals: { generate: spirals, classes: 2 },
};
