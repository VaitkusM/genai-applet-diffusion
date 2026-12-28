// Shared by the two demos that run the trained text encoder.

import { loadTextEncoder } from '../core/onnx.js';
import { tokenize } from '../core/tokenizer.js';

export const ENCODER = 'unet_text'; // the encoder trained with the text-conditioned U-Net

/** Tokenize prompts and run the encoder. Returns { rows: [{ ids, labels }], details } (see onnx.loadTextEncoder). */
export async function encodePrompts(prompts) {
  const encoder = await loadTextEncoder(ENCODER);
  const rows = prompts.map((prompt) => {
    const { ids } = tokenize(prompt, encoder.meta);
    return { ids, labels: ids.map((id) => (id === 0 ? '·' : encoder.meta.vocab[id])) }; // '·' marks padding
  });
  return { rows, details: await encoder.details(rows.map((row) => row.ids)) };
}

/** Never run two encodings of one demo at once, and only show the result of the latest request. */
export function latestOnly(task) {
  let version = 0;
  return async (...args) => {
    const mine = ++version;
    const result = await task(...args);
    return mine === version ? result : null;
  };
}
