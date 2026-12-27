// Small DOM helpers and the form controls shared by all demos.

/** Create an element: el('div', { class: 'x', onclick: f }, child, 'text', ...). */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'class') node.className = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

/**
 * A labelled range input. Returns { root, value (get/set), input }.
 * `format` turns the number into the displayed text; `onInput(value)` fires on every change.
 */
export function slider({ label, min, max, step = 1, value, format = (v) => String(v), onInput = () => {} }) {
  const input = el('input', { type: 'range', min, max, step, value, 'aria-label': label });
  const shown = el('span', { class: 'value' }, format(Number(value)));
  input.addEventListener('input', () => { shown.textContent = format(Number(input.value)); onInput(Number(input.value)); });
  const root = el('label', { class: 'control' }, label, input, shown);
  return {
    root, input,
    get value() { return Number(input.value); },
    set value(v) { input.value = v; shown.textContent = format(Number(input.value)); },
  };
}

/** A labelled select. `options` is a list of [value, text] pairs. Returns { root, value (get/set), input }. */
export function select({ label, options, value, onChange = () => {} }) {
  const input = el('select', { 'aria-label': label }, ...options.map(([v, text]) => el('option', { value: v }, text)));
  input.value = value;
  input.addEventListener('change', () => onChange(input.value));
  const root = el('label', { class: 'control' }, label, input);
  return { root, input, get value() { return input.value; }, set value(v) { input.value = v; } };
}

/** A labelled checkbox. Returns { root, value (get/set), input }. */
export function checkbox({ label, value = false, onChange = () => {} }) {
  const input = el('input', { type: 'checkbox' });
  input.checked = value;
  input.addEventListener('change', () => onChange(input.checked));
  const root = el('label', { class: 'control' }, input, label);
  return { root, input, get value() { return input.checked; }, set value(v) { input.checked = v; } };
}

export function button(label, onClick, { primary = false } = {}) {
  return el('button', { type: 'button', class: primary ? 'primary' : null, onclick: onClick }, label);
}

/** A row of controls. Accepts control objects ({ root }) or elements. */
export function controls(...items) {
  return el('div', { class: 'controls' }, ...items.filter(Boolean).map((item) => item.root ?? item));
}

/** A legend: entries are [colour, text] or [colour, text, 'dot']. */
export function legend(entries) {
  return el('div', { class: 'legend' }, ...entries.map(([color, text, kind]) =>
    el('span', {}, el('i', { class: kind === 'dot' ? 'dot' : null, style: `background:${color}` }), text)));
}

/** Run `frame()` once per animation frame while it returns true. Returns a stop function. */
export function animate(frame) {
  let running = true;
  const tick = () => { if (running && frame() !== false) requestAnimationFrame(tick); else running = false; };
  requestAnimationFrame(tick);
  return () => { running = false; };
}
