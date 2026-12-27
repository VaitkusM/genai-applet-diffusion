// Entry point of embed.html: one demo, nothing else.
//
//   embed.html?demo=<name>&lang=en|hu&theme=light|dark&<option>=<value>...
//
// Every other query parameter is passed to the demo as an option. The page
// reports its height to the embedding page with
//   postMessage({ type: 'gd-height', demo, height }),
// so that the host can size the iframe (see README).

import './demo.js';
import { detectLanguage, setLanguage, t } from './i18n.js';
import { initTheme } from './theme.js';
import { el } from './ui.js';

const RESERVED = ['demo', 'lang', 'theme', 'present'];

initTheme();
setLanguage(detectLanguage());
const params = new URLSearchParams(location.search);
const name = params.get('demo');
const attrs = { name };
for (const [key, value] of params) if (!RESERVED.includes(key)) attrs[key] = value;
document.title = t(`demo.${name}.title`);
document.body.append(el('gd-demo', attrs));

new ResizeObserver(() => {
  parent.postMessage({ type: 'gd-height', demo: name, height: document.documentElement.scrollHeight }, '*');
}).observe(document.body);
