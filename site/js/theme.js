// Light/dark theme and the colours that canvases draw with.

/** Apply ?theme=, else the stored choice, else the system setting. */
export function initTheme() {
  const param = new URLSearchParams(location.search).get('theme');
  let stored = null;
  try { stored = localStorage.getItem('gd-theme'); } catch { /* ignore */ }
  const system = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  setTheme(['light', 'dark'].includes(param) ? param : stored ?? system, false);
  if (new URLSearchParams(location.search).get('present')) document.documentElement.classList.add('present');
}

export function setTheme(theme, store = true) {
  document.documentElement.dataset.theme = theme;
  if (store) { try { localStorage.setItem('gd-theme', theme); } catch { /* ignore */ } }
  cache = null;
  window.dispatchEvent(new Event('gd-theme'));
}

export function toggleTheme() {
  setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
}

let cache = null;

/** Current colours, read from the CSS custom properties in css/site.css. */
export function colors() {
  if (cache) return cache;
  const style = getComputedStyle(document.documentElement);
  const get = (name) => style.getPropertyValue(name).trim();
  cache = {
    bg: get('--bg'), panel: get('--panel'), ink: get('--ink'), ink2: get('--ink-2'), ink3: get('--ink-3'),
    rule: get('--rule'), accent: get('--accent'),
    series: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => get(`--c${i}`)),
  };
  return cache;
}

/** Call `draw` whenever the theme changes (not immediately). Returns a function that stops this. */
export function onTheme(draw) {
  window.addEventListener('gd-theme', draw);
  return () => window.removeEventListener('gd-theme', draw);
}
