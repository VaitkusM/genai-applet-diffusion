// Entry point of gallery.html: every demo with its options and the HTML
// needed to embed it in another page.

import { DEMOS } from './demo.js';
import { detectLanguage, LANGUAGES, setLanguage, t, withLanguage } from './i18n.js';
import { initTheme, toggleTheme } from './theme.js';
import { el } from './ui.js';

const RESIZE_SNIPPET = `<script>
  // Give every embedded demo the height it asks for.
  addEventListener('message', (event) => {
    if (event.data?.type !== 'gd-height') return;
    for (const frame of document.querySelectorAll('iframe'))
      if (frame.contentWindow === event.source) frame.style.height = event.data.height + 'px';
  });
</script>`;

function iframeSnippet(name, lang) {
  const src = new URL(`embed.html?demo=${name}&lang=${lang}`, location.href).href;
  return `<iframe src="${src}" title="${t(`demo.${name}.title`)}" loading="lazy" style="width:100%;height:600px;border:0"></iframe>`;
}

function describeOptions(options = {}) {
  const entries = Object.entries(options);
  if (!entries.length) return t('gallery.no-options');
  return entries.map(([key, { default: value, values }]) =>
    `${key} = ${JSON.stringify(value)}${values ? ` (${values.join(' | ')})` : ''}`).join(';  ');
}

async function main() {
  initTheme();
  const lang = detectLanguage();
  setLanguage(lang);
  document.title = `${t('site.gallery')} · ${t('site.title')}`;
  const other = Object.keys(LANGUAGES).filter((l) => l !== lang);
  document.querySelector('.site-header').replaceChildren(
    el('a', { class: 'site-title', href: `index.html${withLanguage(lang)}` }, t('site.title')),
    el('nav', {},
      ...other.map((l) => el('a', { href: `gallery.html${withLanguage(l)}`, lang: l, onclick: () => setLanguage(l) }, LANGUAGES[l])),
      el('button', { type: 'button', onclick: toggleTheme }, t('site.theme'))));

  const content = document.getElementById('content');
  const textarea = (text, rows) => el('textarea', { readonly: true, rows, spellcheck: 'false', 'aria-label': t('gallery.code'), onfocus: (e) => e.target.select() }, text);
  content.append(
    el('h1', {}, t('site.gallery')),
    el('p', { class: 'lead' }, t('gallery.intro')),
    el('p', {}, t('gallery.resize')),
    textarea(RESIZE_SNIPPET, 9));

  const links = [];
  for (const name of Object.keys(DEMOS)) {
    const { default: module } = await DEMOS[name]();
    links.push(el('a', { href: `#${name}` }, t(`demo.${name}.title`)));
    content.append(el('section', { class: 'gallery-item', id: name },
      el('h3', {}, t(`demo.${name}.title`), ' ', el('code', {}, name)),
      el('p', { class: 'options' }, `${t('gallery.options')}: ${describeOptions(module.options)}`),
      el('gd-demo', { name }),
      textarea(iframeSnippet(name, lang), 3)));
  }
  document.getElementById('toc').replaceChildren(el('ol', {}, ...links.map((a) => el('li', {}, a))));
  document.documentElement.dataset.ready = 'true';
}

main().catch((error) => { console.error(error); document.getElementById('content').textContent = String(error); });
