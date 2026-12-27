// The two block diagrams of the course page: one training step and the
// sampling loop. Each block belongs to a topic (a file in content/<lang>/);
// selecting a block opens that topic.
//
// A diagram is data: blocks with positions in a 1000-unit-wide coordinate
// system, and wires as lists of points. To change a diagram, edit PIPELINES;
// renderPipeline() draws whatever is described there. Block titles and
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
    height: 258,
    blocks: [
      { id: 'noise', topic: 'forward', kind: 'terminal', x: 20, y: 12, w: 120, h: 40 },
      { id: 'time', topic: 'time', x: 250, y: 12, w: 130, h: 40 },
      { id: 'data', topic: 'data', kind: 'terminal', x: 20, y: 92, w: 120, h: 48 },
      { id: 'forward', topic: 'forward', x: 200, y: 92, w: 150, h: 48 },
      { id: 'network', topic: 'network', x: 470, y: 92, w: 170, h: 48 },
      { id: 'loss', topic: 'loss', x: 715, y: 92, w: 140, h: 48 },
      { id: 'update', topic: 'loss', x: 885, y: 92, w: 100, h: 48 },
      { id: 'dropout', topic: 'dropout', x: 330, y: 190, w: 140, h: 44 },
      { id: 'target', topic: 'target', x: 715, y: 190, w: 140, h: 44 },
    ],
    wires: [
      { points: [[140, 116], [200, 116]], label: 'x_0', at: [170, 106] },
      { points: [[140, 32], [225, 32], [225, 92]], label: '\\eps', at: [182, 22] },
      { points: [[300, 52], [300, 92]], label: 't', at: [310, 72] },
      { points: [[380, 32], [520, 32], [520, 92]], label: 't', at: [450, 22] },
      { points: [[350, 116], [470, 116]], label: 'x_t', at: [410, 106] },
      { points: [[80, 140], [80, 212], [330, 212]], label: 'c', at: [200, 202] },
      { points: [[470, 212], [555, 212], [555, 140]], label: 'c \\text{ or } \\varnothing', at: [512, 202] },
      { points: [[640, 116], [715, 116]] },
      { points: [[275, 140], [275, 246], [785, 246], [785, 234]], label: 'x_0,\\ \\eps,\\ t', at: [590, 236] },
      { points: [[785, 190], [785, 140]] },
      { points: [[855, 116], [885, 116]] },
      { points: [[935, 92], [935, 64], [600, 64], [600, 92]], dashed: true, label: '\\theta', at: [768, 54] },
    ],
  },
  sampling: {
    height: 262,
    blocks: [
      { id: 'label', topic: 'label', x: 226, y: 12, w: 106, h: 40 },
      { id: 'text', topic: 'text', x: 337, y: 12, w: 112, h: 40 },
      { id: 'image', topic: 'image-cond', x: 454, y: 12, w: 100, h: 40 },
      { id: 'init', topic: 'init', x: 15, y: 112, w: 125, h: 48 },
      { id: 'network2', topic: 'network', x: 230, y: 112, w: 320, h: 48 },
      { id: 'guidance', topic: 'guidance', x: 580, y: 112, w: 140, h: 48 },
      { id: 'convert', topic: 'convert', x: 745, y: 112, w: 95, h: 48 },
      { id: 'step', topic: 'step', x: 868, y: 112, w: 122, h: 48 },
      { id: 'output', kind: 'terminal', x: 868, y: 12, w: 122, h: 40 },
      { id: 'inpaint', topic: 'inpaint', kind: 'optional', x: 420, y: 204, w: 190, h: 42 },
    ],
    wires: [
      { points: [[140, 136], [230, 136]], label: 'x_t', at: [208, 126] },
      { points: [[279, 52], [279, 112]] },
      { points: [[393, 52], [393, 112]], label: 'c', at: [403, 84] },
      { points: [[504, 52], [504, 112]] },
      { points: [[550, 136], [580, 136]] },
      { points: [[720, 136], [745, 136]] },
      { points: [[840, 136], [868, 136]] },
      { points: [[929, 112], [929, 52]], label: 't = 0', at: [954, 84] },
      { points: [[929, 160], [929, 225], [610, 225]], label: 'x_s', at: [770, 215] },
      { points: [[420, 225], [185, 225], [185, 136]], label: 's \\to t', at: [300, 215], junction: true },
    ],
  },
};

function svg(tag, attrs = {}, ...children) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  element.append(...children);
  return element;
}

function wire({ points, dashed = false, junction = false }) {
  const [[x1, y1], [x2, y2]] = points.slice(-2); // last segment: direction of the arrowhead
  const length = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / length, uy = (y2 - y1) / length;
  const back = [x2 - 8 * ux, y2 - 8 * uy];
  const head = [[x2, y2], [back[0] - 3.5 * uy, back[1] + 3.5 * ux], [back[0] + 3.5 * uy, back[1] - 3.5 * ux]];
  const line = [...points.slice(0, -1), [x2 - 6 * ux, y2 - 6 * uy]];
  return svg('g', { class: `wire${dashed ? ' dashed' : ''}` },
    svg('polyline', { points: line.map((p) => p.join(',')).join(' ') }),
    svg('polygon', { points: head.map((p) => p.join(',')).join(' ') }),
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
