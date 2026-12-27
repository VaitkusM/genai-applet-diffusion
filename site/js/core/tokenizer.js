// Mirror of diffusion/models/text_encoder.py::tokenize. The vocabulary comes
// from the model manifest, so that it cannot drift from the trained models.

/**
 * Tokenize one caption. Returns { ids, words, unknown }:
 * ids      max_tokens token ids, padded with 0 (<pad>)
 * words    the recognised words, in order (after truncation)
 * unknown  the words that are not in the vocabulary and were skipped (punctuation is dropped silently)
 */
export function tokenize(caption, meta) {
  const index = new Map(meta.vocab.map((word, i) => [word, i]));
  meta.digits.forEach((word, i) => index.set(String(i), index.get(word)));
  const ids = [], words = [], unknown = [];
  for (const word of caption.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    if (!index.has(word)) unknown.push(word);
    else if (ids.length < meta.max_tokens) { ids.push(index.get(word)); words.push(meta.vocab[index.get(word)]); }
  }
  while (ids.length < meta.max_tokens) ids.push(0);
  return { ids, words, unknown };
}
