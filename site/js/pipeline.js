// The two block diagrams of the course page: one training step and the
// sampling loop. Each block belongs to a topic (a file in content/<lang>/);
// selecting a block opens that topic. Every block shows a small picture of
// what it holds or does (js/pipeline-art.js).
//
// A diagram is data: blocks with positions in a 1000-unit-wide coordinate
// system, and wires as lists of points. To change a diagram, edit PIPELINES;
// renderPipeline() draws whatever is described there. A wire ends in an
// arrowhead unless it has head: false. Block titles and
// formulas are strings `block.<id>` and `block.<id>.sub` in js/strings/; `$...$`
// in them, and all wire labels, are TeX.

import { t } from './i18n.js';
import { mathSpan } from './math.js';
import { blockArt } from './pipeline-art.js';
import { el } from './ui.js';

const SVG = 'http://www.w3.org/2000/svg';

// kind: 'block' (a computation), 'terminal' (an input or output), 'optional' (dashed).
// A block without `topic` cannot be selected.
export const PIPELINES = {
  training: {
    height: 412,
    blocks: [
      { id: 'noise', topic: 'forward', kind: 'terminal', x: 20, y: 10, w: 130, h: 94 },
      { id: 'time', topic: 'time', x: 250, y: 10, w: 150, h: 94 },
      { id: 'data', topic: 'data', kind: 'terminal', x: 20, y: 150, w: 130, h: 104 },
      { id: 'forward', topic: 'forward', x: 215, y: 150, w: 200, h: 104 },
      { id: 'network', topic: 'network', x: 500, y: 150, w: 190, h: 104 },
      { id: 'loss', topic: 'loss', x: 745, y: 150, w: 120, h: 104 },
      { id: 'update', topic: 'loss', x: 890, y: 150, w: 100, h: 104 },
      { id: 'dropout', topic: 'dropout', x: 330, y: 300, w: 170, h: 94 },
      { id: 'target', topic: 'target', x: 715, y: 300, w: 180, h: 94 },
    ],
    wires: [
      { points: [[150, 202], [215, 202]], label: 'x_0', at: [182, 192] },
      { points: [[150, 57], [240, 57], [240, 150]], label: '\\eps', at: [195, 47] },
      { points: [[300, 104], [300, 150]], label: 't', at: [310, 127] },
      { points: [[400, 57], [560, 57], [560, 150]], label: 't', at: [480, 47] },
      { points: [[415, 202], [500, 202]], label: 'x_t', at: [457, 192] },
      // The condition passes under the wire to the target: drawn with a gap at the crossing.
      { points: [[85, 254], [85, 347], [258, 347]], head: false, label: 'c', at: [170, 337] },
      { points: [[272, 347], [330, 347]] },
      { points: [[500, 347], [595, 347], [595, 254]], label: 'c\\ /\\ \\varnothing', at: [547, 337] },
      { points: [[690, 202], [745, 202]] },
      { points: [[265, 254], [265, 404], [805, 404], [805, 394]], label: 'x_0,\\ \\eps,\\ t', at: [610, 394] },
      { points: [[805, 300], [805, 254]] },
      { points: [[865, 202], [890, 202]] },
      { points: [[940, 150], [940, 124], [640, 124], [640, 150]], dashed: true, label: '\\theta', at: [790, 114] },
    ],
  },
  sampling: {
    height: 400,
    blocks: [
      { id: 'label', topic: 'label', x: 205, y: 10, w: 120, h: 90 },
      { id: 'text', topic: 'text', x: 335, y: 10, w: 130, h: 90 },
      { id: 'image', topic: 'image-cond', x: 475, y: 10, w: 110, h: 90 },
      { id: 'init', topic: 'init', x: 10, y: 150, w: 130, h: 104 },
      { id: 'network2', topic: 'network', x: 215, y: 150, w: 370, h: 104 },
      { id: 'guidance', topic: 'guidance', x: 605, y: 150, w: 125, h: 104 },
      { id: 'convert', topic: 'convert', x: 748, y: 150, w: 100, h: 104 },
      { id: 'step', topic: 'step', x: 866, y: 150, w: 128, h: 104 },
      { id: 'output', kind: 'terminal', x: 866, y: 6, w: 128, h: 94 },
      { id: 'inpaint', topic: 'inpaint', kind: 'optional', x: 400, y: 300, w: 200, h: 90 },
    ],
    wires: [
      { points: [[140, 202], [215, 202]], label: 'x_t', at: [197, 192] },
      { points: [[265, 100], [265, 150]] },
      { points: [[400, 100], [400, 150]], label: 'c', at: [410, 125] },
      { points: [[530, 100], [530, 150]] },
      { points: [[585, 202], [605, 202]] },
      { points: [[730, 202], [748, 202]] },
      { points: [[848, 202], [866, 202]] },
      { points: [[930, 150], [930, 100]], label: 't = 0', at: [958, 125] },
      { points: [[930, 254], [930, 345], [600, 345]], label: 'x_s', at: [765, 335] },
      { points: [[400, 345], [178, 345], [178, 202]], label: 's \\to t', at: [290, 335], junction: true },
    ],
  },
  // Schematics of two mechanisms that this page explains but does not train (image-cond topic).
  // 'frozen' blocks keep their trained weights; 'trainable' blocks are the added parts.
  controlnet: {
    height: 300,
    blocks: [
      { id: 'cn_cond', kind: 'terminal', x: 20, y: 14, w: 130, h: 96 },
      { id: 'cn_copy', kind: 'trainable', x: 215, y: 14, w: 230, h: 96 },
      { id: 'cn_zero', kind: 'trainable', x: 500, y: 14, w: 190, h: 96 },
      { id: 'cn_xt', kind: 'terminal', x: 20, y: 186, w: 130, h: 100 },
      { id: 'cn_enc', kind: 'frozen', x: 215, y: 186, w: 230, h: 100 },
      { id: 'cn_dec', kind: 'frozen', x: 570, y: 186, w: 230, h: 100 },
      { id: 'cn_out', kind: 'terminal', x: 860, y: 186, w: 125, h: 100 },
    ],
    wires: [
      { points: [[150, 62], [215, 62]], label: 'c', at: [182, 52] },
      { points: [[445, 62], [500, 62]] },
      { points: [[595, 110], [595, 148], [685, 148], [685, 186]], label: '+', at: [640, 138] },
      { points: [[150, 236], [215, 236]], label: 'x_t', at: [182, 226] },
      { points: [[85, 186], [85, 148], [330, 148], [330, 110]], label: 'x_t', at: [200, 138] },
      { points: [[445, 236], [570, 236]] },
      { points: [[800, 236], [860, 236]] },
    ],
  },
  imageprompt: {
    height: 300,
    blocks: [
      { id: 'ip_ref', kind: 'terminal', x: 20, y: 14, w: 130, h: 96 },
      { id: 'ip_enc', kind: 'frozen', x: 200, y: 14, w: 200, h: 96 },
      { id: 'ip_proj', kind: 'trainable', x: 450, y: 14, w: 170, h: 96 },
      { id: 'ip_text', kind: 'terminal', x: 670, y: 14, w: 150, h: 96 },
      { id: 'ip_xt', kind: 'terminal', x: 20, y: 186, w: 130, h: 100 },
      { id: 'ip_net', kind: 'frozen', x: 300, y: 186, w: 490, h: 100 },
      { id: 'ip_out', kind: 'terminal', x: 860, y: 186, w: 125, h: 100 },
    ],
    wires: [
      { points: [[150, 62], [200, 62]] },
      { points: [[400, 62], [450, 62]] },
      { points: [[535, 110], [535, 186]] },
      { points: [[745, 110], [745, 186]] },
      { points: [[150, 236], [300, 236]], label: 'x_t', at: [225, 226] },
      { points: [[790, 236], [860, 236]] },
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
    const content = [blockArt(id), mathSpan(t(`block.${id}`), 'block-title'), mathSpan(t(`block.${id}.sub`), 'block-sub')];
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
