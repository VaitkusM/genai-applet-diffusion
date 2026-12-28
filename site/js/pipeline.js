// The two block diagrams of the course page: one training step and the
// sampling loop. Each block belongs to a topic (a file in content/<lang>/);
// selecting a block opens that topic.
//
// A diagram is data: blocks with positions in a 1000-unit-wide coordinate
// system, and wires as lists of points. To change a diagram, edit PIPELINES;
// renderPipeline() draws whatever is described there. A wire ends in an
// arrowhead unless it has head: false. Block titles and
// formulas are strings `block.<id>` and `block.<id>.sub` in js/strings/; `$...$`
// in them, and all wire labels, are TeX.

import { t } from './i18n.js';
import { mathSpan } from './math.js';
import { el } from './ui.js';

const SVG = 'http://www.w3.org/2000/svg';

// kind: 'block' (a computation), 'terminal' (an input or output), 'optional' (dashed).
// A block without `topic` cannot be selected.
export const PIPELINES = {
  training: {
    height: 234,
    blocks: [
      { id: 'noise', topic: 'forward', kind: 'terminal', x: 20, y: 8, w: 120, h: 40 },
      { id: 'time', topic: 'time', x: 250, y: 8, w: 130, h: 40 },
      { id: 'data', topic: 'data', kind: 'terminal', x: 20, y: 80, w: 120, h: 48 },
      { id: 'forward', topic: 'forward', x: 200, y: 80, w: 150, h: 48 },
      { id: 'network', topic: 'network', x: 470, y: 80, w: 170, h: 48 },
      { id: 'loss', topic: 'loss', x: 715, y: 80, w: 140, h: 48 },
      { id: 'update', topic: 'loss', x: 885, y: 80, w: 100, h: 48 },
      { id: 'dropout', topic: 'dropout', x: 320, y: 168, w: 160, h: 44 },
      { id: 'target', topic: 'target', x: 715, y: 168, w: 140, h: 44 },
    ],
    wires: [
      { points: [[140, 104], [200, 104]], label: 'x_0', at: [170, 94] },
      { points: [[140, 28], [225, 28], [225, 80]], label: '\\eps', at: [182, 18] },
      { points: [[300, 48], [300, 80]], label: 't', at: [310, 64] },
      { points: [[380, 28], [520, 28], [520, 80]], label: 't', at: [450, 18] },
      { points: [[350, 104], [470, 104]], label: 'x_t', at: [410, 94] },
      // The condition passes under the wire to the target: drawn with a gap at the crossing.
      { points: [[80, 128], [80, 190], [268, 190]], head: false, label: 'c', at: [175, 180] },
      { points: [[282, 190], [320, 190]] },
      { points: [[480, 190], [555, 190], [555, 128]], label: 'c\\ /\\ \\varnothing', at: [517, 180] },
      { points: [[640, 104], [715, 104]] },
      { points: [[275, 128], [275, 226], [785, 226], [785, 212]], label: 'x_0,\\ \\eps,\\ t', at: [590, 216] },
      { points: [[785, 168], [785, 128]] },
      { points: [[855, 104], [885, 104]] },
      { points: [[935, 80], [935, 58], [600, 58], [600, 80]], dashed: true, label: '\\theta', at: [768, 49] },
    ],
  },
  sampling: {
    height: 234,
    blocks: [
      { id: 'label', topic: 'label', x: 205, y: 8, w: 115, h: 40 },
      { id: 'text', topic: 'text', x: 325, y: 8, w: 120, h: 40 },
      { id: 'image', topic: 'image-cond', x: 450, y: 8, w: 115, h: 40 },
      { id: 'init', topic: 'init', x: 15, y: 96, w: 125, h: 48 },
      { id: 'network2', topic: 'network', x: 230, y: 96, w: 320, h: 48 },
      { id: 'guidance', topic: 'guidance', x: 580, y: 96, w: 140, h: 48 },
      { id: 'convert', topic: 'convert', x: 745, y: 96, w: 95, h: 48 },
      { id: 'step', topic: 'step', x: 868, y: 96, w: 122, h: 48 },
      { id: 'output', kind: 'terminal', x: 868, y: 8, w: 122, h: 40 },
      { id: 'inpaint', topic: 'inpaint', kind: 'optional', x: 420, y: 182, w: 190, h: 42 },
    ],
    wires: [
      { points: [[140, 120], [230, 120]], label: 'x_t', at: [208, 110] },
      { points: [[262, 48], [262, 96]] },
      { points: [[385, 48], [385, 96]], label: 'c', at: [395, 72] },
      { points: [[507, 48], [507, 96]] },
      { points: [[550, 120], [580, 120]] },
      { points: [[720, 120], [745, 120]] },
      { points: [[840, 120], [868, 120]] },
      { points: [[929, 96], [929, 48]], label: 't = 0', at: [956, 72] },
      { points: [[929, 144], [929, 203], [610, 203]], label: 'x_s', at: [770, 193] },
      { points: [[420, 203], [185, 203], [185, 120]], label: 's \\to t', at: [300, 193], junction: true },
    ],
  },
};

function svg(tag, attrs = {}, ...children) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  element.append(...children);
  return element;
}

function wire({ points, dashed = false, junction = false, head = true }) {
  const [[x1, y1], [x2, y2]] = points.slice(-2); // last segment: direction of the arrowhead
  const length = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / length, uy = (y2 - y1) / length;
  const back = [x2 - 8 * ux, y2 - 8 * uy];
  const tip = [[x2, y2], [back[0] - 3.5 * uy, back[1] + 3.5 * ux], [back[0] + 3.5 * uy, back[1] - 3.5 * ux]];
  const line = head ? [...points.slice(0, -1), [x2 - 6 * ux, y2 - 6 * uy]] : points;
  return svg('g', { class: `wire${dashed ? ' dashed' : ''}` },
    svg('polyline', { points: line.map((p) => p.join(',')).join(' ') }),
    head ? svg('polygon', { points: tip.map((p) => p.join(',')).join(' ') }) : '',
    junction ? svg('circle', { cx: x2, cy: y2, r: 2.5 }) : '');
}

/**
 * Draw one pipeline. `onSelect(topic)` is called when a block is activated.
 * Returns { root, setSelected(topic) }; setSelected marks every block of that topic.
 *
 * Wires are an SVG; blocks and labels are HTML elements placed over it in
 * percent of the drawing, so that formulas are typeset like in the text and
 * blocks are ordinary buttons. Text sizes are in container-query units and
 * scale with the drawing.
 */
export function renderPipeline(name, onSelect) {
  const { height, blocks, wires } = PIPELINES[name];
  const place = (x, y, w, h) => `left:${x / 10}%;top:${100 * y / height}%;width:${w / 10}%;height:${100 * h / height}%`;
  const root = el('div', { class: 'pipeline-drawing', style: `aspect-ratio:1000/${height}`, role: 'group', 'aria-label': t(`pipeline.${name}`) },
    svg('svg', { viewBox: `0 0 1000 ${height}`, 'aria-hidden': 'true' }, ...wires.map(wire)));
  for (const { label, at } of wires) {
    if (label) root.append(el('span', { class: 'wire-label', style: `left:${at[0] / 10}%;top:${100 * at[1] / height}%` }, mathSpan(`$${label}$`)));
  }
  const buttons = blocks.map(({ id, topic, kind = 'block', x, y, w, h }) => {
    const content = [mathSpan(t(`block.${id}`), 'block-title'), mathSpan(t(`block.${id}.sub`), 'block-sub')];
    const attrs = { class: `block ${kind}`, style: place(x, y, w, h), 'data-topic': topic ?? '' };
    return topic
      ? el('button', { ...attrs, type: 'button', 'aria-pressed': 'false', onclick: () => onSelect(topic) }, ...content)
      : el('div', attrs, ...content);
  });
  root.append(...buttons);
  return {
    root,
    setSelected(topic) {
      for (const button of buttons) {
        if (button.tagName === 'BUTTON') button.setAttribute('aria-pressed', String(button.dataset.topic === topic));
      }
    },
  };
}
