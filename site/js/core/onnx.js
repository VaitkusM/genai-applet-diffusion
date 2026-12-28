// Running the image models (site/models/*.onnx, written by
// tools/export_models.py) with ONNX Runtime Web.
//
// A loaded model offers
//   predict(x, t, cond) -> Float32Array   the network output for a batch
//   encode(tokenRows)   -> Float32Array   text models only: token ids -> context vectors
// in the calling convention of core/samplers.js: x is a flat Float32Array of
// B images, t a number, and cond depends on the model:
//   label   array of B class indices (manifest `null` = no label)
//   text    Float32Array of B encoded prompts, from encode()
//   sketch  Float32Array of B single-channel 32x32 images
//
// WebGPU is used when the browser has it, WebAssembly otherwise.
// `?backend=wasm` in the page URL forces WebAssembly.

import * as ort from '../../vendor/ort/ort.webgpu.min.mjs';
import { cached, fetchOk } from './fetch.js';
import { PIXELS, SIZE } from './image.js';

const BASE = new URL('../../models/', import.meta.url);
ort.env.wasm.wasmPaths = new URL('../../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which static hosts do not provide
ort.env.logLevel = 'error';

/** The manifest written by tools/export_models.py: { meta, models }. */
export const loadManifest = cached(async () => (await fetchOk(new URL('manifest.json', BASE))).json());

let backendPromise = null;

/** 'webgpu' or 'wasm'. A software (fallback) WebGPU adapter is slower than WebAssembly and is not used. */
export function getBackend() {
  backendPromise ??= (async () => {
    let backend = 'wasm';
    if (new URLSearchParams(location.search).get('backend') !== 'wasm') {
      try {
        const adapter = navigator.gpu && await navigator.gpu.requestAdapter();
        if (adapter && !(adapter.isFallbackAdapter ?? adapter.info?.isFallbackAdapter)) backend = 'webgpu';
      } catch { /* no WebGPU */ }
    }
    return backend;
  })();
  return backendPromise;
}

// One inference at a time: sessions are not re-entrant, and several demos share them.
// After every inference the queue yields to the event loop: WebAssembly inference
// runs synchronously, and without the pause the page could not repaint or react
// until a whole sampling run had finished.
let queue = Promise.resolve();
function exclusive(task) {
  const result = queue.then(task);
  queue = result.catch(() => {}).then(() => new Promise((resolve) => setTimeout(resolve)));
  return result;
}

async function createSession(file, backend) {
  const bytes = new Uint8Array(await (await fetchOk(new URL(file, BASE))).arrayBuffer());
  try {
    // logSeverityLevel 3 = errors only: hides the notice that a few small operators run on the CPU under WebGPU.
    return await ort.InferenceSession.create(bytes, { executionProviders: [backend], graphOptimizationLevel: 'all', logSeverityLevel: 3 });
  } catch (error) {
    if (backend === 'wasm') throw error;
    console.info(`WebGPU session failed (${error.message}); using WebAssembly`);
    backendPromise = Promise.resolve('wasm');
    return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], logSeverityLevel: 3 });
  }
}

/**
 * Load only the text encoder of a text-conditioned model. Cached. Returns
 * { meta, encode(tokenRows), details(tokenRows) }; tokenRows is an array of
 * B arrays of max_tokens token ids.
 *   encode   -> Float32Array of the B contexts (max_tokens x dim each)
 *   details  -> { context, embedded: { data, dims }, attention: { data, dims } }:
 *               also the vectors entering the first block (B, L, dim) and the
 *               self-attention weights of every block (B, depth, heads, L, L)
 */
export const loadTextEncoder = cached(async (name) => {
  const manifest = await loadManifest();
  const info = manifest.models[name];
  if (!info?.files.encoder) throw new Error(`no text encoder for "${name}" in the manifest`);
  const session = await exclusive(async () => createSession(info.files.encoder, await getBackend()));
  const details = async (tokenRows) => {
    const flat = BigInt64Array.from(tokenRows.flat(), (v) => BigInt(v));
    const out = await exclusive(() => session.run({ tokens: new ort.Tensor('int64', flat, [tokenRows.length, manifest.meta.max_tokens]) }));
    const pick = (tensor) => ({ data: tensor.data, dims: tensor.dims });
    return { context: out.context.data, embedded: pick(out.embedded), attention: pick(out.attention) };
  };
  return { meta: manifest.meta, details, encode: async (tokenRows) => (await details(tokenRows)).context };
});

/**
 * Load a model by its name in the manifest (e.g. 'unet_label'). Cached.
 * Returns { name, info, meta, predict, encode?, attention }.
 */
export const loadModel = cached(async (name) => {
      const manifest = await loadManifest();
      const info = manifest.models[name];
      if (!info) throw new Error(`no model "${name}" in the manifest`);
      const backend = await getBackend();
      const network = await exclusive(() => createSession(info.files.network, backend));
      const encoder = info.files.encoder ? await loadTextEncoder(name) : null;
      const condName = { label: 'label', text: 'context', sketch: 'image' }[info.cond];

      const model = {
        name, info, meta: manifest.meta,
        /** After predict() on a text model: { data, positions, tokens } — attention of image positions to text tokens. */
        attention: null,

        async predict(x, t, cond) {
          const batch = x.length / PIXELS;
          const feeds = {
            x: new ort.Tensor('float32', x, [batch, 3, SIZE, SIZE]),
            t: new ort.Tensor('float32', new Float32Array(batch).fill(t), [batch]),
          };
          if (info.cond === 'label') {
            const labels = cond ?? new Array(batch).fill(info.null);
            feeds[condName] = new ort.Tensor('int64', BigInt64Array.from(labels, (v) => BigInt(v)), [batch]);
          } else if (info.cond === 'text') {
            feeds[condName] = new ort.Tensor('float32', cond, [batch, manifest.meta.max_tokens, cond.length / batch / manifest.meta.max_tokens]);
          } else {
            feeds[condName] = new ort.Tensor('float32', cond, [batch, 1, SIZE, SIZE]);
          }
          const out = await exclusive(() => network.run(feeds));
          if (out.attention) {
            const [, positions, tokens] = out.attention.dims;
            model.attention = { data: out.attention.data, positions, tokens };
          }
          return out.out.data;
        },
      };
      if (encoder) model.encode = encoder.encode; // tokenRows: array of B arrays of max_tokens token ids -> the B contexts
      return model;
});
