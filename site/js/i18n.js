// Language handling. Chapter text lives in content/<lang>/; strings used by
// demos and page chrome live in js/strings/<lang>.js and are looked up with t().

import en from './strings/en.js';
import hu from './strings/hu.js';

const STRINGS = { en, hu };
export const LANGUAGES = { en: 'English', hu: 'Magyar' };

/** Language of this page: ?lang=, else the stored choice, else the browser language, else English. */
export function detectLanguage() {
  const param = new URLSearchParams(location.search).get('lang');
  if (param in LANGUAGES) return param;
  let stored = null;
  try { stored = localStorage.getItem('gd-lang'); } catch { /* storage may be blocked in an iframe */ }
  if (stored in LANGUAGES) return stored;
  return navigator.language?.toLowerCase().startsWith('hu') ? 'hu' : 'en';
}

export function setLanguage(lang) {
  document.documentElement.lang = lang;
  try { localStorage.setItem('gd-lang', lang); } catch { /* ignore */ }
}

export function language() {
  return document.documentElement.lang in LANGUAGES ? document.documentElement.lang : 'en';
}

/** Translate a key; {name} placeholders are filled from `vars`. Falls back to English, then to the key. */
export function t(key, vars = {}) {
  const text = STRINGS[language()][key] ?? STRINGS.en[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (_, name) => vars[name] ?? `{${name}}`);
}

/** The current query string with lang set to `lang` (other parameters, such as theme and present, are kept). */
export function withLanguage(lang) {
  const params = new URLSearchParams(location.search);
  params.set('lang', lang);
  return `?${params}`;
}
