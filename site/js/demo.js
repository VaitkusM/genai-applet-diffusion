// The <gd-demo> and <gd-code> custom elements.
//
//   <gd-demo name="noising" schedule="cosine"></gd-demo>
//   (optional: heading="<string key>" replaces the demo's default title)
//   <gd-code snippet="add_noise"></gd-code>
//
// A demo is a module in js/demos/ that default-exports
//   { options: { key: { default, values?, min?, max?, integer? } }, mount(body, options) }
// `options` documents the attributes the demo understands. Attribute values
// are converted to the type of the default and checked: `values` lists the
// allowed strings; numbers are clamped to [min, max] and rounded if `integer`.
// mount() builds the demo inside `body`. To add a demo, add its module and one
// line to DEMOS below.

import { cached, fetchOk } from './core/fetch.js';
import { language, t } from './i18n.js';
import { el } from './ui.js';

export const DEMOS = {
  'dataset': () => import('./demos/dataset.js'),
  'noising': () => import('./demos/noising.js'),
  'time-sampling': () => import('./demos/time-sampling.js'),
  'dropout': () => import('./demos/dropout.js'),
  'snr': () => import('./demos/snr.js'),
  'posterior': () => import('./demos/posterior.js'),
  'training-2d': () => import('./demos/training-2d.js'),
  'sampling-2d': () => import('./demos/sampling-2d.js'),
  'guidance-2d': () => import('./demos/guidance-2d.js'),
  'sampling-image': () => import('./demos/sampling-image.js'),
  'guidance-image': () => import('./demos/guidance-image.js'),
  'mlp-block': () => import('./demos/mlp-block.js'),
  'conv-block': () => import('./demos/conv-block.js'),
  'attention-block': () => import('./demos/attention-block.js'),
  'norm-block': () => import('./demos/norm-block.js'),
  'time-embedding': () => import('./demos/time-embedding.js'),
  'architecture': () => import('./demos/architecture.js'),
  'arch-compare': () => import('./demos/arch-compare.js'),
  'tokenizer': () => import('./demos/tokenizer.js'),
  'text-attention': () => import('./demos/text-attention.js'),
  'text-context': () => import('./demos/text-context.js'),
  'text-to-image': () => import('./demos/text-to-image.js'),
  'condition-pairs': () => import('./demos/condition-pairs.js'),
  'concat-input': () => import('./demos/concat-input.js'),
  'sketch': () => import('./demos/sketch.js'),
  'diagram': () => import('./demos/diagram.js'),
  'sdedit': () => import('./demos/sdedit.js'),
  'inpaint': () => import('./demos/inpaint.js'),
};

/** Read a demo's options from the element's attributes, with the module's defaults. Invalid values fall back or are clamped. */
export function readOptions(element, spec = {}) {
  const options = {};
  for (const [key, { default: fallback, values, min = -Infinity, max = Infinity, integer = false }] of Object.entries(spec)) {
    const raw = element.getAttribute(key);
    let value = fallback;
    if (raw !== null) {
      if (typeof fallback === 'number') {
        value = Number(raw);
        if (raw.trim() === '' || !Number.isFinite(value)) value = fallback;
        value = Math.min(max, Math.max(min, integer ? Math.round(value) : value));
        if (values && !values.includes(value)) value = fallback;
      } else if (typeof fallback === 'boolean') {
        value = raw !== 'false' && raw !== '0';
      } else {
        value = values && !values.includes(raw) ? fallback : raw;
      }
      if (String(value) !== raw && typeof fallback !== 'boolean') console.info(`gd-demo: ${key}="${raw}" read as ${value}`);
    }
    options[key] = value;
  }
  return options;
}

class GdDemo extends HTMLElement {
  connectedCallback() {
    if (this.observer || this.mounted) return;
    // Mount only when the demo comes near the viewport: models and canvases cost memory.
    this.observer = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { this.observer.disconnect(); this.mount(); }
    }, { rootMargin: '300px' });
    this.observer.observe(this);
  }

  async mount() {
    if (this.mounted) return;
    this.mounted = true;
    const name = this.getAttribute('name');
    const body = el('div', { class: 'demo-body' });
    const embedded = document.body.classList.contains('embed');
    const link = embedded ? null : el('a', {
      class: 'demo-link', target: '_blank', rel: 'noopener',
      href: new URL(`../embed.html?demo=${name}&lang=${language()}${this.optionQuery()}`, import.meta.url).href,
    }, t('ui.open'));
    this.replaceChildren(el('figure', { class: 'demo' },
      el('figcaption', {}, el('span', { class: 'demo-title' }, t(this.getAttribute('heading') ?? `demo.${name}.title`)), link), body));
    try {
      if (!DEMOS[name]) throw new Error(`unknown demo "${name}"`);
      const module = (await DEMOS[name]()).default;
      await module.mount(body, readOptions(this, module.options));
      this.dispatchEvent(new CustomEvent('gd-mounted', { bubbles: true }));
    } catch (error) {
      console.error(error);
      body.replaceChildren(el('div', { class: 'demo-error' }, `${t('ui.failed')}: ${error.message}`));
    }
  }

  optionQuery() {
    return [...this.attributes].filter((a) => !['name', 'class', 'style', 'heading'].includes(a.name))
      .map((a) => `&${encodeURIComponent(a.name)}=${encodeURIComponent(a.value)}`).join('');
  }
}

const loadSnippets = cached(async () => (await fetchOk(new URL('../data/snippets.json', import.meta.url))).json());
const REPOSITORY = 'https://github.com/VaitkusM/genai-applet-diffusion';

class GdCode extends HTMLElement {
  async connectedCallback() {
    if (this.rendered) return;
    this.rendered = true;
    try { await this.render(); } catch (error) { console.error(error); this.textContent = `${t('ui.failed')}: ${error.message}`; }
  }

  async render() {
    const [all, { default: hljs }, { default: python }] = await Promise.all([
      loadSnippets(), import('../vendor/highlight/core.min.js'), import('../vendor/highlight/python.min.js'),
    ]);
    if (!hljs.getLanguage('python')) hljs.registerLanguage('python', python);
    const name = this.getAttribute('snippet');
    const snippet = all[name];
    if (!snippet) { console.error(`gd-code: unknown snippet "${name}"`); return; }
    const code = el('code', { class: 'language-python' });
    code.innerHTML = hljs.highlight(snippet.code, { language: 'python' }).value;
    const listing = el('div', { class: 'code' },
      el('div', { class: 'code-head' },
        el('a', { href: `${REPOSITORY}/blob/main/${snippet.file}#L${snippet.line}`, target: '_blank', rel: 'noopener' }, snippet.file)),
      el('pre', {}, code));
    // collapsed: a long listing that is shown on request
    this.replaceChildren(this.hasAttribute('collapsed')
      ? el('details', { class: 'code-details' }, el('summary', {}, t('ui.show-listing', { name: `${snippet.file}` })), listing)
      : listing);
  }
}

customElements.define('gd-demo', GdDemo);
customElements.define('gd-code', GdCode);
