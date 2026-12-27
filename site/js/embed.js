// Entry point of embed.html: one demo, nothing else.
//
//   embed.html?demo=<name>&lang=en|hu&theme=light|dark&<option>=<value>...
//
// Every other query parameter is passed to the demo as an option. Once the
// demo has started, the page reports its height to the embedding page with
//   postMessage({ type: 'gd-height', demo, height }),
// so that the host can size the iframe (see README).

import { DEMOS } from './demo.js';
import { detectLanguage, setLanguage, t } from './i18n.js';
import { initTheme } from './theme.js';

const RESERVED = ['demo', 'lang', 'theme', 'present', 'backend', 'name'];

initTheme();
setLanguage(detectLanguage());
const params = new URLSearchParams(location.search);
const name = params.get('demo');

if (!(name in DEMOS)) {
  document.body.textContent = `embed.html?demo=<name>, with <name> one of: ${Object.keys(DEMOS).join(', ')}`;
} else {
  document.title = t(`demo.${name}.title`);
  const demo = document.createElement('gd-demo');
  demo.setAttribute('name', name);
  for (const [key, value] of params) {
    if (!RESERVED.includes(key) && /^[a-z][a-z0-9-]*$/.test(key)) demo.setAttribute(key, value);
  }
  demo.addEventListener('gd-mounted', () => {
    if (parent === window) return; // not embedded
    const report = () => parent.postMessage(
      { type: 'gd-height', demo: name, height: Math.ceil(document.body.getBoundingClientRect().height) }, '*');
    new ResizeObserver(report).observe(document.body);
  });
  document.body.append(demo);
}
