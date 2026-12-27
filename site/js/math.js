// Mathematics on the page: KaTeX with the macros used in the text.

import katex from '../vendor/katex/katex.mjs';
import renderMathInElement from '../vendor/katex/contrib/auto-render.mjs';

// TeX macros available everywhere (chapter text, diagram labels).
export const MACROS = {
  '\\eps': '\\varepsilon',
  '\\E': '\\mathbb{E}',
  '\\R': '\\mathbb{R}',
  '\\N': '\\mathcal{N}',
  '\\d': '\\mathrm{d}',
};

/** Typeset every $...$ and $$...$$ inside an element. */
export function renderMath(root) {
  renderMathInElement(root, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }],
    macros: MACROS,
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'gd-demo', 'gd-code'],
    errorCallback: (message, error) => console.error(message, error),
  });
}

/** A <span> with a short text in which $...$ parts are typeset (for labels). */
export function mathSpan(text, className = '') {
  const span = document.createElement('span');
  if (className) span.className = className;
  text.split('$').forEach((part, i) => {
    if (i % 2 === 0) span.append(part);
    else span.insertAdjacentHTML('beforeend', katex.renderToString(part, { macros: MACROS, throwOnError: false }));
  });
  return span;
}
