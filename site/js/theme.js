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
  // Keep a theme given in the URL in step with the choice, so that it survives the language links.
  const url = new URL(location.href);
  if (store && url.searchParams.has('theme')) { url.searchParams.set('theme', theme); history.replaceState(null, '', url); }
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

/**
 * Call `draw` whenever the theme changes (not immediately). If `anchor` (an
 * element of the demo) is given, the listener is dropped once that element is
 * no longer in the document, so a removed demo does not keep its canvases alive.
 */
export function onTheme(draw, anchor = null) {
  const listener = () => {
    if (anchor && !anchor.isConnected) window.removeEventListener('gd-theme', listener);
    else draw();
  };
  window.addEventListener('gd-theme', listener);
  return () => window.removeEventListener('gd-theme', listener);
}

/** Font for text drawn on canvases: follows the root font size, so that ?present=1 enlarges it too. */
export function canvasFont(px = 11) {
  const root = parseFloat(getComputedStyle(document.documentElement).fontSize) || 17;
  return `${Math.round(px * root / 17 * 10) / 10}px system-ui, sans-serif`;
}
