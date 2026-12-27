// Entry point of the course page (index.html): loads the chapter text in the
// selected language, typesets the mathematics and builds the table of contents.

import './demo.js';
import { detectLanguage, LANGUAGES, setLanguage, t } from './i18n.js';
import { initTheme, toggleTheme } from './theme.js';
import { el } from './ui.js';

// Chapter files in content/<lang>/<id>.html, in reading order.
export const CHAPTERS = ['intro', 'paths', 'training', 'sampling', 'guidance', 'architectures', 'text', 'image', 'outlook'];

// TeX macros available in every chapter.
export const MACROS = {
  '\\eps': '\\varepsilon',
  '\\E': '\\mathbb{E}',
  '\\R': '\\mathbb{R}',
  '\\N': '\\mathcal{N}',
  '\\d': '\\mathrm{d}',
};

export async function renderMath(root) {
  const { default: renderMathInElement } = await import('../vendor/katex/contrib/auto-render.mjs');
  renderMathInElement(root, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }],
    macros: MACROS,
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'gd-demo', 'gd-code'],
    errorCallback: (message, error) => console.error(message, error),
  });
}

function buildHeader(lang) {
  document.title = t('site.title');
  const header = document.querySelector('.site-header');
  const other = Object.keys(LANGUAGES).filter((l) => l !== lang);
  const url = (l) => { const u = new URL(location.href); u.searchParams.set('lang', l); return u.href; };
  header.replaceChildren(
    el('a', { class: 'site-title', href: '#top' }, t('site.title')),
    el('nav', {},
      el('a', { href: `gallery.html?lang=${lang}` }, t('site.gallery')),
      el('a', { href: 'https://github.com/VaitkusM/genai-applet-diffusion' }, t('site.source')),
      ...other.map((l) => el('a', { href: url(l), lang: l, onclick: () => setLanguage(l) }, LANGUAGES[l])),
      el('button', { type: 'button', onclick: toggleTheme, title: t('site.theme') }, t('site.theme'))));
}

function buildToc(content) {
  const toc = document.getElementById('toc');
  const links = [];
  content.querySelectorAll('section[id] > h2').forEach((h2, i) => {
    if (i > 0) h2.prepend(el('span', { class: 'num' }, String(i)));
    links.push(el('a', { href: `#${h2.parentElement.id}` }, h2.textContent.replace(/^\d+/, (n) => `${n}  `)));
  });
  toc.replaceChildren(el('ol', {}, ...links.map((a) => el('li', {}, a))));
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${entry.target.id}`));
    }
  }, { rootMargin: '-10% 0px -80% 0px' });
  content.querySelectorAll('section[id]').forEach((s) => observer.observe(s));
}

async function main() {
  initTheme();
  const lang = detectLanguage();
  setLanguage(lang);
  buildHeader(lang);
  const content = document.getElementById('content');
  const pages = await Promise.all(CHAPTERS.map(async (id) => {
    const response = await fetch(`content/${lang}/${id}.html`);
    if (!response.ok) throw new Error(`cannot load chapter ${id} (${response.status})`);
    return [id, await response.text()];
  }));
  // Chapter files are part of this site (trusted), so they are inserted as HTML.
  content.replaceChildren(...pages.map(([id, html]) => { const s = el('section', { id }); s.innerHTML = html; return s; }));
  buildToc(content);
  await renderMath(content);
  document.documentElement.dataset.ready = 'true';
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

main().catch((error) => {
  console.error(error);
  document.getElementById('content').textContent = String(error);
});
