// Seeded random numbers, so that demos are reproducible and two runs can
// share the same noise.

/** A generator of uniform numbers in [0, 1) (mulberry32). */
export function makeRng(seed = 0) {
  let a = (seed >>> 0) || 0x9e3779b9;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  /** A standard normal number (Box-Muller). */
  const normal = () => {
    if (spare !== null) { const z = spare; spare = null; return z; }
    const r = Math.sqrt(-2 * Math.log(1 - uniform())), phi = 2 * Math.PI * uniform();
    spare = r * Math.sin(phi);
    return r * Math.cos(phi);
  };
  return {
    uniform,
    normal,
    /** Integer in [0, n). */
    int: (n) => Math.floor(uniform() * n),
    /** Float32Array of n standard normal numbers. */
    normals: (n) => { const out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = normal(); return out; },
  };
}
