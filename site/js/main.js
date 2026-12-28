// Entry point of the course page (index.html).
//
// The page is two block diagrams (js/pipeline.js) and one panel. Selecting a
// block shows its topic in the panel: explanation, illustration and code,
// from content/<lang>/<topic>.html. The address bar holds the topic
// (index.html#forward), so every panel can be linked to.
//
//   ?view=all   all topics below each other on one page (for reading and printing)

import './demo.js';
import { fetchOk } from './core/fetch.js';
import { detectLanguage, LANGUAGES, setLanguage, t, withLanguage } from './i18n.js';
import { renderMath } from './math.js';
import { renderPipeline } from './pipeline.js';
import { initTheme, toggleTheme } from './theme.js';
import { el } from './ui.js';

// Topic files in content/<lang>/<id>.html, in reading order. 'lead' (the page title) is not a topic.
export const TOPICS = ['overview', 'data', 'forward', 'time', 'dropout', 'network', 'target', 'loss',
  'init', 'label', 'text', 'image-cond', 'guidance', 'convert', 'step', 'inpaint', 'outlook'];
// Where each group of topics starts in the navigation bar.
const GROUPS = { data: 'pipeline.training', init: 'pipeline.sampling', outlook: null };

/** Fetch a content file and turn it into a typeset element. Content files are part of this site (trusted HTML). */
async function loadContent(lang, id, tag = 'section') {
  const html = await (await fetchOk(`content/${lang}/${id}.html`)).text();
  const element = el(tag, { class: 'topic', 'data-topic': id });
  element.innerHTML = html;
  renderMath(element);
  return element;
}

function buildHeader(lang) {
  document.title = t('site.title');
  const other = Object.keys(LANGUAGES).filter((l) => l !== lang);
  document.querySelector('.site-header').replaceChildren(
    el('a', { class: 'site-title', href: '#overview' }, t('site.title')),
    el('nav', {},
      el('a', { href: `gallery.html${withLanguage(lang)}` }, t('site.gallery')),
      el('a', { href: 'https://github.com/VaitkusM/genai-applet-diffusion' }, t('site.source')),
      ...other.map((l) => el('a', { href: `${location.pathname}${withLanguage(l)}${location.hash}`, lang: l, onclick: () => setLanguage(l) }, LANGUAGES[l])),
      el('button', { type: 'button', onclick: toggleTheme }, t('site.theme'))));
}

async function main() {
  initTheme();
  const lang = detectLanguage();
  setLanguage(lang);
  buildHeader(lang);
  const showAll = new URLSearchParams(location.search).get('view') === 'all';
  const content = document.getElementById('content');
  const topicFromHash = () => (TOPICS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'overview');

  // Diagrams
  const pipelines = ['training', 'sampling'].map((name) => renderPipeline(name, (topic) => select(topic, true)));
  const figures = ['training', 'sampling'].map((name, i) => el('figure', { class: 'pipeline' },
    el('figcaption', {}, t(`pipeline.${name}`)), el('div', { class: 'pipeline-scroll' }, pipelines[i].root)));

  // Navigation bar: every topic, in reading order
  const chips = new Map(TOPICS.map((id) => [id, el('a', { href: `#${id}` }, t(`topic.${id}`))]));
  const bar = el('nav', { id: 'topics', 'aria-label': t('site.topics') });
  for (const id of TOPICS) {
    if (id === 'init') bar.append(el('span', { class: 'break' })); // wide screens: the second row is the sampling diagram
    if (id in GROUPS) bar.append(el('span', { class: 'group' }, GROUPS[id] ? t(GROUPS[id]) : ''));
    bar.append(chips.get(id));
  }
  const allLink = (() => { const p = new URLSearchParams(location.search); if (showAll) p.delete('view'); else p.set('view', 'all');
    return el('a', { class: 'view-link', href: `${location.pathname}?${p}` }, t(showAll ? 'site.view-blocks' : 'site.view-all')); })();

  const panel = el('div', { id: 'panel' });
  content.replaceChildren(await loadContent(lang, 'lead', 'div'),
    el('div', { id: 'pipelines' }, ...figures, el('p', { class: 'pipeline-hint' }, t('pipeline.hint'), ' ', allLink)),
    bar, panel);

  // Panels: loaded on first use and then kept (hidden), so that demos keep their state.
  const loaded = new Map();
  const topicElement = (id) => {
    if (!loaded.has(id)) {
      loaded.set(id, loadContent(lang, id).then((section) => {
        const index = TOPICS.indexOf(id), link = (other, key) => (other
          ? el('a', { href: `#${other}` }, `${t(key)}: ${t(`topic.${other}`)}`) : el('span'));
        section.id = `topic-${id}`;
        if (!showAll) section.append(el('nav', { class: 'pager' }, link(TOPICS[index - 1], 'site.previous'), link(TOPICS[index + 1], 'site.next')));
        return section;
      }));
    }
    return loaded.get(id);
  };

  function mark(id) {
    pipelines.forEach((p) => p.setSelected(id));
    chips.forEach((chip, key) => chip.classList.toggle('active', key === id));
    const chip = chips.get(id); // bring the chip into view inside the bar, without scrolling the page
    bar.scrollLeft = chip.offsetLeft - (bar.clientWidth - chip.offsetWidth) / 2;
  }

  let current = null;
  async function select(id, scroll) {
    if (location.hash !== `#${id}`) history.pushState(null, '', `#${id}`);
    current = id;
    mark(id);
    const section = await topicElement(id);
    if (current !== id) return; // another topic was selected while this one loaded
    if (showAll) {
      if (scroll) section.scrollIntoView(); // scroll-margin-top keeps the heading clear of the bar
      return;
    }
    if (!section.isConnected) panel.append(section);
    for (const child of panel.children) child.hidden = child !== section;
    // Start of the panel right below the bar, wherever the reader was in the previous panel.
    if (scroll) window.scrollTo({ top: panel.getBoundingClientRect().top + window.scrollY - bar.offsetHeight });
  }

  for (const chip of chips.values()) {
    chip.addEventListener('click', (event) => { event.preventDefault(); select(chip.getAttribute('href').slice(1), true); });
  }
  // Links inside the text (href="#topic") and the browser's back/forward buttons.
  window.addEventListener('hashchange', () => select(topicFromHash(), true));
  window.addEventListener('popstate', () => select(topicFromHash(), false));

  if (showAll) panel.append(...await Promise.all(TOPICS.map(topicElement)));
  await select(topicFromHash(), location.hash.length > 1);
  if (showAll) { // the highlighted block follows the section being read
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) if (entry.isIntersecting) mark(entry.target.dataset.topic);
    }, { rootMargin: '-15% 0px -75% 0px' });
    for (const section of panel.children) observer.observe(section);
  }
  document.documentElement.dataset.ready = 'true';
}

main().catch((error) => {
  console.error(error);
  document.getElementById('content').textContent = String(error);
});
