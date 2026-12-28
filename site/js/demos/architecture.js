// Chapter on architectures: block diagrams of the U-Net and the DiT with the
// shape of every tensor, for class-label and for text conditioning. Selecting
// a block shows what it does and its code.

import { language, t as tr } from '../i18n.js';
import { thumbnailURLs } from '../pipeline-art.js';
import { button, controls, el, select } from '../ui.js';

// Shapes (without the batch axis B) and parameter counts of the models in
// diffusion/configs.py with their default hyperparameters. These numbers are
// not computed here: they were printed by forward hooks on every module of
// build_model(name) for name in unet_label, dit_label, unet_text, dit_text
// (input x (B, 3, 32, 32), t (B,), label (B,) or tokens (B, 8)) and by
// sum(p.numel() for p in model.parameters()). Repeat that check and update
// this table when a hyperparameter changes; the diagram reads everything from it.
const VERIFIED = {
  image: [3, 32, 32],
  time: { features: 128, emb: 128 },          // timestep_embedding -> TimeEmbedding.mlp
  label: { classes: 10, entries: 11, dim: 128 }, // LabelEmbedding.table: (classes + 1, dim)
  text: { tokens: 8, dim: 128, depth: 2 },    // TextEncoder: (B, 8) -> (B, 8, 128)
  unet: {
    conv_in: [32, 32, 32],
    down: [ // encoder levels; `pool` is the input of the level after avg_pool2d
      { res: [32, 32, 32] },
      { pool: [32, 16, 16], res: [64, 16, 16], attn: [64, 16, 16] },
      { pool: [64, 8, 8], res: [128, 8, 8], attn: [128, 8, 8] },
    ],
    mid: [128, 8, 8], // ResBlock, AttnBlock, ResBlock
    up: [ // decoder levels in forward order; `cat` is [x, skip], `upsample` the output after interpolate
      { cat: [256, 8, 8], res: [128, 8, 8], attn: [128, 8, 8], upsample: [128, 16, 16] },
      { cat: [192, 16, 16], res: [64, 16, 16], attn: [64, 16, 16], upsample: [64, 32, 32] },
      { cat: [96, 32, 32], res: [32, 32, 32] },
    ],
    norm_out: [32, 32, 32],
    conv_out: [3, 32, 32],
    groups: 8,
  },
  dit: {
    patch: 4,
    patches: [64, 48],  // patchify
    tokens: [64, 128],  // patch_emb + pos_emb; every block without text; after dropping the text tokens
    joint: [72, 128],   // [image tokens, text tokens]; every block with text
    text_proj: [8, 128],
    out: [64, 48],      // proj_out
    depth: 6, heads: 4, hidden: 512,
  },
  parameters: {
    unet_label: { total: 2025219 },
    dit_label: { total: 1869104 },
    unet_text: { total: 2673667, network: 2272643, encoder: 401024 },
    dit_text: { total: 2285232, network: 1884208, encoder: 401024 },
  },
};

// Code listings (names in data/snippets.json) shown for each kind of block.
const SNIPPETS = {
  conv_in: ['unet'], resblock: ['resblock'], attnblock: ['attnblock', 'attention'], pool: ['unet'], concat: ['unet'],
  upsample: ['unet'], norm_out: ['unet'], conv_out: ['unet'],
  sinusoidal: ['timestep_embedding'], time_mlp: ['time_embedding'], label_emb: ['label_embedding'],
  text_encoder: ['text_encoder'],
  patchify: ['patchify'], unpatchify: ['patchify'], patch_emb: ['dit'], text_proj: ['dit'], joint: ['dit'],
  ditblock: ['ditblock'], self_attn: ['ditblock', 'attention'], mlp: ['ditblock'], slice: ['dit'], final: ['dit'],
};

let BOX = 30;        // height of a box; set by build(): larger in the wide layout, which has pictures
let PITCH = 42;      // distance between rows; set by build()
const HEAD = 6;      // length of an arrow head
const WIDE = 790;    // from this available width on, the wide layouts (with pictures; the U-Net as a U) are used
const ICON = 44;     // width reserved for the picture in a box (wide layout only)
const ICON_SCALE = 1.7; // pictures are drawn in a 22 x 22 box and enlarged by this factor

const shape = (dims) => (dims.length ? `(B, ${dims.join(', ')})` : '(B,)');
const title = (key, vars) => tr(`demo.architecture.node.${key}`, vars);

const SVG = 'http://www.w3.org/2000/svg';
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) if (value !== null && value !== undefined) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

// ------------------------------------------------------------------ pictures
// In the wide layout every box carries a small picture (22 x 22 units, drawn
// at the left of the box). Feature maps are drawn to scale: the side of the
// square shows the resolution, the number of stacked layers the channels.
// Token sequences are rows of squares; text tokens use the accent colour.

const line = (d, cls = 'i-line') => svg('path', { class: cls, d });

/** A (C, H, W) feature map: side by resolution, layers by channels (32 -> 1, 64 -> 2, 128 -> 3, ...). */
function featureMap([channels, height]) {
  const side = height >= 32 ? 15 : height >= 16 ? 11.5 : 8;
  const layers = channels <= 3 ? 1 : Math.max(1, Math.round(Math.log2(channels / 16)));
  const rects = [];
  for (let k = layers - 1; k >= 0; k--) {
    const shift = (k - (layers - 1) / 2) * 2.2;
    rects.push(svg('rect', { class: 'i-fill', x: 11 - side / 2 + shift, y: 11 - side / 2 - shift, width: side, height: side, rx: 1 }));
  }
  const front = (layers - 1) / 2 * 2.2; // the front layer is shifted to the lower left
  return { rects, cx: 11 - front, cy: 11 + front };
}

/** The mark of an operation, centred on the front layer of a feature map. */
const MARKS = {
  resblock: (x, y) => line(`M${x - 3} ${y}H${x + 3}M${x} ${y - 3}V${y + 3}`, 'i-accent'), // +: residual connection
  attnblock: (x, y) => svg('g', {}, line(`M${x - 3} ${y + 2.5}L${x} ${y - 3}L${x + 3} ${y + 2.5}Z`, 'i-accent'),
    ...[[-3, 2.5], [0, -3], [3, 2.5]].map(([dx, dy]) => svg('circle', { class: 'i-accent-fill', cx: x + dx, cy: y + dy, r: 1.2 }))),
  conv_in: (x, y) => svg('g', {}, ...[-2.4, 0, 2.4].flatMap((dx) => [-2.4, 0, 2.4].map((dy) =>
    svg('rect', { class: 'i-accent-fill', x: x + dx - 0.8, y: y + dy - 0.8, width: 1.6, height: 1.6 })))), // 3 x 3 kernel
  pool: (x, y) => line(`M${x} ${y - 3.2}V${y + 3.2}M${x - 2.4} ${y + 0.8}L${x} ${y + 3.2}L${x + 2.4} ${y + 0.8}`, 'i-accent'),
  upsample: (x, y) => line(`M${x} ${y + 3.2}V${y - 3.2}M${x - 2.4} ${y - 0.8}L${x} ${y - 3.2}L${x + 2.4} ${y - 0.8}`, 'i-accent'),
  concat: (x, y) => line(`M${x - 1.5} ${y - 3}V${y + 3}M${x + 1.5} ${y - 3}V${y + 3}`, 'i-accent'),
  norm_out: (x, y) => line(`M${x - 3.2} ${y + 2}C${x - 1} ${y + 2.6} ${x} ${y + 1} ${x + 3.2} ${y - 3}`, 'i-accent'), // SiLU
};
MARKS.conv_out = MARKS.conv_in;

/** A row of token squares; `text` of them (at the end) are text tokens; `ghost` draws those as outlines only. */
function tokens(image, text = 0, ghost = false, y = 9) {
  const n = image + text, size = Math.min(3.6, 20 / n - 0.8), pitch = size + 0.8, x0 = 11 - (n * pitch - 0.8) / 2;
  return Array.from({ length: n }, (_, i) => svg('rect', {
    class: i < image ? 'i-token' : ghost ? 'i-ghost' : 'i-token text', x: x0 + i * pitch, y, width: size, height: size, rx: 0.6 }));
}

const nodesIcon = () => [ // a small fully connected network
  ...[[4, 5], [4, 11], [4, 17]].flatMap(([x, y]) => [[18, 8], [18, 14]].map(([u, v]) => line(`M${x} ${y}L${u} ${v}`, 'i-soft'))),
  ...[[4, 5], [4, 11], [4, 17], [18, 8], [18, 14]].map(([cx, cy]) => svg('circle', { class: 'i-dot', cx, cy, r: 1.7 }))];

/** Picture for a box of the given kind with output shape `out` (without the batch axis). */
function icon(kind, out) {
  if (MARKS[kind]) { const map = featureMap(out); return [...map.rects, MARKS[kind](map.cx, map.cy)]; }
  switch (kind) {
    case 'sinusoidal': return [line('M2 11C4.5 2 7 2 9.5 11S14.5 20 17 11S19.5 6 20 6'), line('M2 16C3.5 12 5 12 6.5 16S9.5 20 11 16S14 12 15.5 16S18.5 20 20 16', 'i-soft')];
    case 'time_mlp': case 'mlp': return kind === 'mlp' ? [...tokens(5, 0, false, 15), ...nodesIcon().map((n) => (n.setAttribute('transform', 'translate(0 -5) scale(1 0.62)'), n))] : nodesIcon();
    case 'label_emb': return [...[4, 9, 14].map((y, i) => svg('rect', { class: i === 1 ? 'i-token text' : 'i-fill', x: 3, y, width: 16, height: 4, rx: 0.8 }))];
    case 'text_encoder': return [...tokens(0, 4, false, 13), line('M5 12C7 5 12 5 14 12M9.5 12C11 7 15.5 7 17 12', 'i-accent')];
    case 'patchify': return Array.from({ length: 16 }, (_, i) => svg('rect', { class: 'i-token', x: 2.5 + 4.4 * (i % 4), y: 2.5 + 4.4 * Math.floor(i / 4), width: 3.6, height: 3.6, rx: 0.5 }));
    case 'unpatchify': return [svg('rect', { class: 'i-fill', x: 3, y: 3, width: 16, height: 16, rx: 1 }), line('M7 3V19M11 3V19M15 3V19M3 7H19M3 11H19M3 15H19', 'i-soft')];
    case 'patch_emb': return tokens(5);
    case 'text_proj': return tokens(0, 3);
    case 'joint': return tokens(4, 2);
    case 'self_attn': return [...tokens(4, 0, false, 13), line('M5.5 12C7 5 11 5 12.5 12M9 12C10.5 7 15 7 16.5 12', 'i-accent')];
    case 'slice': return tokens(4, 2, true);
    case 'final': return [...tokens(5, 0, false, 4), line('M11 9.5V13M9 11.2L11 13.2L13 11.2', 'i-accent'), ...Array.from({ length: 5 }, (_, i) => svg('rect', { class: 'i-fill', x: 2.2 + 3.6 * i, y: 14.5, width: 3, height: 5 }))];
    case 't': return [line('M3 11H19', 'i-soft'), svg('circle', { class: 'i-accent-fill', cx: 13, cy: 11, r: 2.4 })];
    case 'label': return [svg('rect', { class: 'i-fill', x: 5, y: 4, width: 12, height: 14, rx: 2 }), svg('text', { class: 'i-text', x: 11, y: 15, 'text-anchor': 'middle' }, '3')];
    case 'tokens': return [...[5, 12].map((y) => svg('rect', { class: 'i-fill', x: 2, y, width: 18, height: 5, rx: 1.5 })), line('M5 7.5H13M5 14.5H16', 'i-soft')];
    case 'xt': case 'output': return [svg('rect', { class: 'i-fill', x: 3, y: 3, width: 16, height: 16, rx: 1 }),
      svg('image', { class: `arch-thumb ${kind}`, x: 3, y: 3, width: 16, height: 16, preserveAspectRatio: 'none' })];
    default: return [];
  }
}

/** The drawing: wires below, boxes above. Coordinates are CSS pixels at the default font size. */
class Diagram {
  /** With `icons`, every box carries a picture at its left (see icon()); boxes must then be ICON wider. */
  constructor(icons = false) {
    this.icons = icons;
    this.wires = svg('g');
    this.nodes = svg('g');
    this.blocks = new Map(); // id -> block that can be selected
    this.width = this.height = 0;
  }

  cover(x, y) {
    this.width = Math.max(this.width, x); this.height = Math.max(this.height, y);
  }

  place(node, x, y, w, h) {
    this.cover(x + w / 2, y + h / 2);
    return Object.assign(node, { x, y, left: x - w / 2, right: x + w / 2, top: y - h / 2, bottom: y + h / 2 });
  }

  /** Title and shape of a box of width w centred at (x, y), with the picture for `kind` if pictures are on. */
  texts(x, y, w, kind, name, out) {
    const pictured = this.icons && icon(kind, out).length > 0, cx = pictured ? x + ICON / 2 - 1 : x;
    return [
      pictured ? svg('g', { class: 'arch-icon', transform: `translate(${x - w / 2 + 6} ${y - 11 * ICON_SCALE}) scale(${ICON_SCALE})` }, ...icon(kind, out)) : '',
      svg('text', { class: 'arch-title', x: cx, y: y - 2.5, 'text-anchor': 'middle' }, name),
      svg('text', { class: 'arch-shape', x: cx, y: y + 10.5, 'text-anchor': 'middle' }, shape(out))];
  }

  /** A selectable block. `inputs` and `out` are shapes without the batch axis. */
  block(id, kind, x, y, w, name, out, inputs = null) {
    const element = svg('g', { class: 'arch-box', tabindex: 0, role: 'button', 'aria-pressed': 'false',
      'aria-label': `${name} ${shape(out)}`, 'data-id': id },
    svg('rect', { x: x - w / 2, y: y - BOX / 2, width: w, height: BOX, rx: 4 }), ...this.texts(x, y, w, kind, name, out));
    this.nodes.append(element);
    const node = this.place({ id, kind, name, out, inputs, element }, x, y, w, BOX);
    this.blocks.set(id, node);
    return node;
  }

  /**
   * A feature map drawn as a bar: height shows the resolution, width the number of channels.
   * Selectable like a block; `label` is the short name written below it.
   */
  bar(id, kind, x, y, out, name, label) {
    const [channels, size] = out;
    const w = Math.max(5, 4 + channels / 12), h = { 32: 92, 16: 54, 8: 30 }[size];
    const element = svg('g', { class: `arch-box arch-bar ${kind}`, tabindex: 0, role: 'button', 'aria-pressed': 'false',
      'aria-label': `${name} ${shape(out)}`, 'data-id': id },
    svg('rect', { class: 'arch-hit', x: x - 14, y: y - h / 2 - 2, width: 28, height: h + 34 }), // a larger target than the thin bar
    svg('rect', { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 1.5 }),
    svg('text', { class: 'arch-shape', x, y: y + h / 2 + 19, 'text-anchor': 'middle' }, label),
    svg('text', { class: 'arch-note', x, y: y + h / 2 + 29, 'text-anchor': 'middle' }, String(channels)));
    this.nodes.append(element);
    const node = this.place({ id, kind, name, out, inputs: null, element }, x, y, w, h);
    this.cover(x + 16, y + h / 2 + 34);
    this.blocks.set(id, node);
    return node;
  }

  /** An input or output of the network: not selectable. `kind` selects its picture. */
  terminal(x, y, w, name, out, kind = null) {
    this.nodes.append(svg('g', { class: 'arch-terminal' },
      svg('rect', { x: x - w / 2, y: y - BOX / 2, width: w, height: BOX, rx: BOX / 2 }), ...this.texts(x, y, w, kind, name, out)));
    return this.place({ out }, x, y, w, BOX);
  }

  /**
   * An axis-aligned polyline through `points`, by default with an arrow head at its end.
   * cond: true for the conditioning vector, 'context' for the text tokens (dashed, coloured);
   * kind: 'skip' for a skip connection, 'residual' for the bypass inside a block.
   */
  wire(points, { cond = false, head = true, kind = '' } = {}) {
    const cls = `${cond ? ' cond' : ''}${cond === 'context' ? ' context' : ''}${kind ? ` ${kind}` : ''}`;
    const [x1, y1] = points[points.length - 1], [x0, y0] = points[points.length - 2];
    const ux = Math.sign(x1 - x0), uy = Math.sign(y1 - y0);
    const path = points.map((p) => [...p]);
    if (head) path[path.length - 1] = [x1 - ux * (HEAD - 1), y1 - uy * (HEAD - 1)];
    this.wires.append(svg('path', { class: `arch-wire${cls}`, d: `M${path.map((p) => p.join(' ')).join('L')}` }));
    if (head) {
      const bx = x1 - ux * HEAD, by = y1 - uy * HEAD, half = kind === 'residual' ? 2.2 : 3;
      this.wires.append(svg('path', { class: `arch-head${cls}`,
        d: `M${x1} ${y1}L${bx - uy * half} ${by + ux * half}L${bx + uy * half} ${by - ux * half}Z` }));
    }
    for (const [x, y] of points) this.cover(x + 4, y + 4);
  }

  /** From the bottom of `a` to the top of `b` (or upwards if b is above a), at the x of `a` unless given. */
  link(a, b, { x = a.x, cond = false } = {}) {
    if (b.y > a.y) this.wire([[x, a.bottom], [x, b.top]], { cond });
    else this.wire([[x, a.top], [x, b.bottom]], { cond });
    if (b.inputs === null) b.inputs = [a.out];
  }

  /** A junction of two wires. `cond` as in wire(); `kind` likewise. */
  dot(x, y, cond = false, kind = '') {
    this.wires.append(svg('circle', { class: `arch-head${cond ? ' cond' : ''}${cond === 'context' ? ' context' : ''}${kind ? ` ${kind}` : ''}`, cx: x, cy: y, r: 2.2 }));
  }

  note(x, y, text, anchor = 'start', kind = 'arch-note') {
    this.nodes.append(svg('text', { class: kind, x, y, 'text-anchor': anchor }, text));
    this.cover(x + (anchor === 'start' ? 6 * text.length : 0), y);
  }

  /** The "add" node. */
  plus(x, y) {
    this.nodes.append(svg('g', { class: 'arch-plus' }, svg('circle', { cx: x, cy: y, r: 8 }),
      svg('path', { d: `M${x - 4} ${y}H${x + 4}M${x} ${y - 4}V${y + 4}` })));
    return this.place({}, x, y, 16, 16);
  }
}

/** t -> sinusoidal features -> MLP, as a column starting at row y(0). Returns the MLP block. */
function timeColumn(d, x, y, w) {
  const { features, emb } = VERIFIED.time;
  const t = d.terminal(x, y(0), w, 't', [], 't');
  const sinusoidal = d.block('sinusoidal', 'sinusoidal', x, y(1), w, title('sinusoidal'), [features]);
  const mlp = d.block('time_mlp', 'time_mlp', x, y(2), w, 'MLP', [emb]);
  d.link(t, sinusoidal, { cond: true });
  d.link(sinusoidal, mlp, { cond: true });
  return mlp;
}

const embNote = () => `emb ${shape([VERIFIED.time.emb])}`;

/**
 * Conditioning vector, drawn above the network (narrow layout): time on the
 * left, label on the right. `to` is the x up to which the wire that
 * distributes emb extends. Returns the y of that wire.
 */
function conditioningAbove(d, g, hasLabel, to) {
  const y = (k) => g.top + k * PITCH + BOX / 2;
  const mlp = timeColumn(d, g.xL, y, g.bw);
  const channel = mlp.bottom + 14;
  let x = g.xL;
  if (hasLabel) {
    x = g.xR;
    const label = d.terminal(x, y(0), g.bw, title('label'), [], 'label');
    const table = d.block('label_emb', 'label_emb', x, y(1), g.bw, title('label_emb'), [VERIFIED.label.dim]);
    const plus = d.plus(x, y(2));
    d.link(label, table, { cond: true });
    d.link(table, plus, { cond: true });
    d.wire([[mlp.right, mlp.y], [plus.left, plus.y]], { cond: true });
    d.wire([[x, plus.bottom], [x, channel]], { cond: true, head: false });
    d.note(x + 13, plus.y + 4, embNote());
  } else {
    d.wire([[x, mlp.bottom], [x, channel]], { cond: true, head: false });
    d.note(x + 8, mlp.bottom + 10, embNote());
  }
  d.wire([[g.busL, channel], [Math.max(x, to), channel]], { cond: true, head: false });
  if (x < to) d.dot(x, channel, true);
  return channel;
}

/**
 * Conditioning vector, drawn to the left of the network (wide layout), on the
 * rows y(0..5) of the network. The wire with emb ends at (busX, y(3)).
 */
function conditioningBeside(d, g, hasLabel) {
  const { x, bw: w, y, busX } = g;
  const mlp = timeColumn(d, x, y, w);
  if (hasLabel) {
    const plus = d.plus(x, y(3));
    const table = d.block('label_emb', 'label_emb', x, y(4), w, title('label_emb'), [VERIFIED.label.dim]);
    const label = d.terminal(x, y(5), w, title('label'), [], 'label');
    d.link(mlp, plus, { cond: true });
    d.link(label, table, { cond: true });
    d.link(table, plus, { cond: true });
    d.wire([[plus.right, plus.y], [busX, plus.y]], { cond: true, head: false });
  } else {
    d.wire([[x, mlp.bottom], [x, y(3)], [busX, y(3)]], { cond: true, head: false });
  }
  d.note(x + 13, y(3) - 5, embNote());
}

/** tokens -> text encoder at (x, y0) and (x, y1). Returns the encoder block. */
function textColumn(d, x, y0, y1, w) {
  const { tokens, dim } = VERIFIED.text;
  const input = d.terminal(x, y0, w, title('tokens'), [tokens], 'tokens');
  const encoder = d.block('text_encoder', 'text_encoder', x, y1, w, title('text_encoder'), [tokens, dim]);
  d.link(input, encoder, { cond: 'context' });
  return encoder;
}

/**
 * The U-Net: encoder down the left column, bottleneck along the bottom,
 * decoder up the right column. g: { xL, xc, xR, bw, y, busL, busR, busTop };
 * `encoder` is the text encoder block or null.
 */
function unet(d, g, encoder) {
  const U = VERIFIED.unet, { xL, xc, xR, bw, y } = g;
  const levels = U.down.length;
  const res = (id, x, row, out, w = bw) => d.block(id, 'resblock', x, y(row), w, 'ResBlock', out);
  const attn = (id, x, row, out, w = bw) => d.block(id, 'attnblock', x, y(row), w, 'AttnBlock', out);

  // Rows 0-2: input and output, the first and the last layers.
  const left = [d.terminal(xL, y(0), bw, 'xₜ', VERIFIED.image, 'xt'),
    d.block('conv_in', 'conv_in', xL, y(1), bw, 'conv_in', U.conv_in)];
  const right = [d.terminal(xR, y(0), bw, title('output'), U.conv_out, 'output'), // listed from the top down
    d.block('conv_out', 'conv_out', xR, y(1), bw, 'conv_out', U.conv_out),
    d.block('norm_out', 'norm_out', xR, y(2), bw, 'GroupNorm, SiLU', U.norm_out)];
  const skips = [], embLeft = [], embRight = [], context = [];
  let row = 3;
  U.down.forEach((down, i) => {
    const up = U.up[levels - 1 - i]; // the decoder level with the same resolution
    if (i > 0) {
      left.push(d.block(`down${i}.pool`, 'pool', xL, y(row), bw, title('pool'), down.pool));
      right.push(d.block(`up${i}.upsample`, 'upsample', xR, y(row), bw, title('upsample'), up.upsample));
      row += 1;
    }
    const a = res(`down${i}.res`, xL, row, down.res), b = res(`up${i}.res`, xR, row + (up.attn ? 1 : 0), up.res);
    left.push(a); embLeft.push(a); embRight.push(b);
    if (down.attn) { left.push(attn(`down${i}.attn`, xL, row + 1, down.attn)); context.push(left[left.length - 1]); }
    if (up.attn) { right.push(attn(`up${i}.attn`, xR, row, up.attn)); context.push(right[right.length - 1]); }
    right.push(b);
    row += Math.max(down.attn ? 2 : 1, up.attn ? 2 : 1);
    const cat = d.block(`up${i}.concat`, 'concat', xR, y(row), bw, title('concat'), up.cat);
    right.push(cat);
    skips.push({ from: left[left.length - 1], cat, row });
    row += 1;
  });

  // Bottleneck.
  const gap = 12, mw = Math.min(d.icons ? 150 : 110, (g.busR - g.busL - 26 - 2 * gap) / 3), step = Math.max(mw + gap, xc - xL);
  const mid = [res('mid.res1', xc - step, row, U.mid, mw), attn('mid.attn', xc, row, U.mid, mw),
    res('mid.res2', xc + step, row, U.mid, mw)];

  // The image path.
  for (let k = 1; k < left.length; k++) d.link(left[k - 1], left[k]);
  d.link(left[left.length - 1], mid[0]);
  d.wire([[mid[0].right, mid[0].y], [mid[1].left, mid[1].y]]); mid[1].inputs = [mid[0].out];
  d.wire([[mid[1].right, mid[1].y], [mid[2].left, mid[2].y]]); mid[2].inputs = [mid[1].out];
  d.link(mid[2], right[right.length - 1], { x: xR });
  for (let k = right.length - 1; k > 0; k--) d.link(right[k], right[k - 1]);
  for (const { from, cat, row: r } of skips) {
    d.dot(xL, y(r), false, 'skip');
    d.wire([[xL, y(r)], [cat.left, y(r)]], { kind: 'skip' });
    d.note(xL + 7, y(r) - 5, title('skip'));
    cat.inputs = [cat.inputs[0], from.out];
  }

  // emb: down both sides, into every ResBlock.
  const bus = (x, blocks, last, edge) => {
    for (const block of blocks) { d.dot(x, block.y, true); d.wire([[x, block.y], [block[edge], block.y]], { cond: true }); }
    d.wire([[x, g.busTop], [x, last.y], [last[edge], last.y]], { cond: true });
  };
  bus(g.busL, embLeft, mid[0], 'left');
  bus(g.busR, embRight, mid[2], 'right');

  // Text tokens: down the middle, into every AttnBlock.
  if (encoder) {
    for (const block of context) {
      d.dot(xc, block.y, 'context');
      d.wire([[xc, block.y], [block.x < xc ? block.right : block.left, block.y]], { cond: 'context' });
    }
    d.wire([[xc, encoder.bottom], [xc, mid[1].top]], { cond: 'context' });
  }
}

/**
 * The U-Net drawn as a U (wide layout): every feature map is a bar, encoder
 * levels step down to the right, the bottleneck is at the bottom, decoder
 * levels step up to the right. Drawn explicitly: the skip connections, the
 * residual connection around every ResBlock and AttnBlock, and the two
 * conditioning inputs as rails with an arrow into every block they reach.
 */
function unetU(d, hasLabel, text) {
  const U = VERIFIED.unet, T = VERIFIED.text;
  const X = (column) => 58 + 29 * column, rows = [222, 352, 452, 538]; // centre lines of the three resolutions and of the bottleneck
  const RAIL = { emb: 104, context: 118 }, CORNER = 14.5; // rails; where the wire leaving a level turns
  const names = { res: 'ResBlock', attn: 'AttnBlock' };
  const embTargets = [], contextTargets = [];
  const bar = (id, kind, column, row, out, name, label) => {
    const node = d.bar(id, kind, X(column), rows[row], out, name, label);
    if (kind === 'resblock') embTargets.push(node);
    if (kind === 'attnblock' && text) contextTargets.push(node);
    if (kind === 'resblock' || kind === 'attnblock') { // the residual connection: around the block, from its input to its output
      const l = node.left - 5, r = node.right + 5, below = node.bottom + 6;
      d.wire([[l, node.y], [l, below], [r, below], [r, node.y]], { kind: 'residual' });
    }
    return node;
  };
  const flow = (a, b) => { d.wire([[a.right, a.y], [b.left, b.y]]); b.inputs = [a.out]; };
  /** From the right side of `a` over to CORNER and down or up into the left side of `b`. */
  const elbow = (a, b) => { const x = a.x + CORNER; d.wire([[a.right, a.y], [x, a.y], [x, b.y], [b.left, b.y]]); b.inputs = [a.out]; };

  // ---- conditioning: the chain that computes it, as a row above the network
  const y = 30, time = d.terminal(48, y, 76, 't', [], 't');
  const sinusoidal = d.block('sinusoidal', 'sinusoidal', 188, y, 172, title('sinusoidal'), [VERIFIED.time.features]);
  const mlp = d.block('time_mlp', 'time_mlp', 348, y, 116, 'MLP', [VERIFIED.time.emb]);
  d.wire([[time.right, y], [sinusoidal.left, y]], { cond: true }); sinusoidal.inputs = [[]];
  d.wire([[sinusoidal.right, y], [mlp.left, y]], { cond: true }); mlp.inputs = [sinusoidal.out];
  let embX = mlp.x, embTop = mlp.bottom, encoder = null;
  if (hasLabel) {
    const plus = d.plus(432, y), table = d.block('label_emb', 'label_emb', 546, y, 178, title('label_emb'), [VERIFIED.label.dim]);
    const label = d.terminal(700, y, 96, title('label'), [], 'label');
    d.wire([[mlp.right, y], [plus.left, y]], { cond: true });
    d.wire([[label.left, y], [table.right, y]], { cond: true }); table.inputs = [[]];
    d.wire([[table.left, y], [plus.right, y]], { cond: true });
    embX = plus.x; embTop = plus.bottom;
  }
  if (text) {
    const tokens = d.terminal(500, y, 112, title('tokens'), [T.tokens], 'tokens');
    encoder = d.block('text_encoder', 'text_encoder', 670, y, 172, title('text_encoder'), [T.tokens, T.dim]);
    d.wire([[tokens.right, y], [encoder.left, y]], { cond: 'context' }); encoder.inputs = [tokens.out];
  }

  // ---- the network: columns in forward order
  let column = 0;
  const input = d.bar('input', 'input', X(column++), rows[0], VERIFIED.image, 'xₜ', 'xₜ');
  d.blocks.delete('input'); input.element.classList.remove('arch-box'); input.element.removeAttribute('tabindex'); input.element.removeAttribute('role');
  let last = bar('conv_in', 'conv_in', column++, 0, U.conv_in, 'conv_in', 'conv');
  flow(input, last);
  const skips = [];
  U.down.forEach((level, i) => {
    if (i > 0) {
      const pool = bar(`down${i}.pool`, 'pool', column++, i, level.pool, title('pool'), 'pool');
      elbow(last, pool); last = pool;
    }
    for (const part of ['res', 'attn']) {
      if (!level[part]) continue;
      const node = bar(`down${i}.${part}`, `${part}block`, column++, i, level[part], names[part], part === 'res' ? 'Res' : 'Attn');
      flow(last, node); last = node;
    }
    skips.push(last);
  });
  const mid = [['mid.res1', 'resblock', 'ResBlock', 'Res'], ['mid.attn', 'attnblock', 'AttnBlock', 'Attn'], ['mid.res2', 'resblock', 'ResBlock', 'Res']]
    .map(([id, kind, name, label]) => bar(id, kind, column++, 3, U.mid, name, label));
  elbow(last, mid[0]); flow(mid[0], mid[1]); flow(mid[1], mid[2]);
  last = mid[2];
  U.up.forEach((level, k) => {
    const i = U.down.length - 1 - k, skip = skips[i]; // the encoder level with the same resolution
    const cat = bar(`up${i}.concat`, 'concat', column++, i, level.cat, title('concat'), 'cat');
    if (k === 0) elbow(last, cat); else flow(last, cat);
    cat.inputs = [last.out, skip.out];
    // The skip connection: branches off the output of the encoder level and enters the concatenation from above.
    const x = skip.x + CORNER, over = skip.top - 14;
    d.dot(x, skip.y, false, 'skip');
    d.wire([[x, skip.y], [x, over], [cat.x, over], [cat.x, cat.top]], { kind: 'skip' });
    d.note((x + cat.x) / 2, over - 5, title('skip'), 'middle');
    last = cat;
    for (const part of ['res', 'attn']) {
      if (!level[part]) continue;
      const node = bar(`up${i}.${part}`, `${part}block`, column++, i, level[part], names[part], part === 'res' ? 'Res' : 'Attn');
      flow(last, node); last = node;
    }
    if (level.upsample) {
      const up = bar(`up${i}.upsample`, 'upsample', column++, i - 1, level.upsample, title('upsample'), 'up');
      elbow(last, up); last = up;
    }
  });
  const norm = bar('norm_out', 'norm_out', column++, 0, U.norm_out, 'GroupNorm, SiLU', 'norm');
  flow(last, norm);
  const conv = bar('conv_out', 'conv_out', column++, 0, U.conv_out, 'conv_out', 'conv');
  flow(norm, conv);

  // ---- conditioning: a rail for each input, with an arrow down into every block it reaches
  const rail = (targets, fromX, fromY, level, cond, note) => {
    const xs = targets.map((node) => node.x);
    d.wire([[fromX, fromY], [fromX, level]], { cond, head: false });
    d.wire([[Math.min(fromX, ...xs), level], [Math.max(fromX, ...xs), level]], { cond, head: false });
    for (const node of targets) { d.dot(node.x, level, cond); d.wire([[node.x, level], [node.x, node.top]], { cond }); }
    d.note(fromX + 6, (fromY + level) / 2 + 3.5, note);
  };
  rail(embTargets, embX, embTop, RAIL.emb, true, embNote());
  if (encoder) rail(contextTargets, encoder.x, encoder.bottom, RAIL.context, 'context', shape(encoder.out));

  U.down.forEach((level, i) => d.note(6, rows[i] + 3.5, `${level.res[1]}×${level.res[2]}`));
  d.note(6, rows[3] + 3.5, `${U.mid[1]}×${U.mid[2]}`);
  d.note(6, rows[3] + 62, tr('demo.architecture.legend.bars'));
  d.cover(X(column) + 6, rows[3] + 68);
}

/**
 * The DiT as a column at g.xm. With text conditioning the image tokens come
 * down the column at g.xa and the text tokens down the column at g.xb before
 * the two sequences are joined. g: { xm, xa, xb, bw, top, busX, busTop }.
 */
function dit(d, g, text) {
  const D = VERIFIED.dit, { xm, bw } = g;
  let y = g.top + BOX / 2;
  const chain = [];
  const add = (node) => { chain.push(node); y += PITCH; return node; };
  const xi = text ? g.xa : xm;

  add(d.terminal(xi, y, bw, 'xₜ', VERIFIED.image, 'xt'));
  add(d.block('patchify', 'patchify', xi, y, bw, 'patchify', D.patches));
  const tokens = add(d.block('patch_emb', 'patch_emb', xi, y, bw, title('patch_emb'), D.tokens));
  const sequence = text ? D.joint : D.tokens;
  let joint = null;
  if (text) {
    const encoder = textColumn(d, g.xb, chain[0].y, chain[1].y, bw);
    const projection = d.block('text_proj', 'text_proj', g.xb, tokens.y, bw, title('text_proj'), D.text_proj);
    d.link(encoder, projection, { cond: 'context' });
    joint = d.block('joint', 'joint', xm, y, g.xb - g.xa + bw, title('concat'), D.joint, [D.tokens, D.text_proj]);
    d.wire([[g.xb, projection.bottom], [g.xb, joint.top]], { cond: 'context' });
  }
  for (let k = 1; k < chain.length; k++) d.link(chain[k - 1], chain[k]);
  if (joint) { d.wire([[xi, tokens.bottom], [xi, joint.top]]); add(joint); }

  // The blocks: a frame around the two halves of one block.
  const frameTop = y - BOX / 2 - 4;
  y += 16;
  const attention = add(d.block('self_attn', 'self_attn', xm, y, bw, title('self_attn'), sequence));
  const mlp = add(d.block('mlp', 'mlp', xm, y, bw, 'MLP', sequence));
  for (const half of [attention, mlp]) { // the residual connection around each half
    const x = xm + bw / 2 + 8;
    d.wire([[xm, half.top - 5], [x, half.top - 5], [x, half.bottom + 5], [xm, half.bottom + 5]], { kind: 'residual' });
  }
  y += 6;
  const name = 'DiTBlock';
  const frame = svg('g', { class: 'arch-box arch-frame', tabindex: 0, role: 'button', 'aria-pressed': 'false', 'aria-label': name, 'data-id': 'ditblock' },
    svg('rect', { x: xm - bw / 2 - 8, y: frameTop, width: bw + 24, height: mlp.bottom + 8 - frameTop, rx: 4 }),
    svg('text', { class: 'arch-title', x: xm - bw / 2, y: frameTop + 14 }, name));
  d.nodes.insertBefore(frame, attention.element);
  d.note(xm + bw / 2 + 22, (frameTop + mlp.bottom + 8) / 2 + 4, `× ${D.depth}`, 'start', 'arch-title');
  d.blocks.set('ditblock', { id: 'ditblock', kind: 'ditblock', name, out: sequence, inputs: [sequence], element: frame });

  if (text) add(d.block('slice', 'slice', xm, y, bw, title('slice'), D.tokens));
  const final = add(d.block('final', 'final', xm, y, bw, title('final'), D.out));
  add(d.block('unpatchify', 'unpatchify', xm, y, bw, 'unpatchify', VERIFIED.image));
  add(d.terminal(xm, y, bw, title('output'), VERIFIED.image, 'output'));
  for (let k = chain.indexOf(attention); k < chain.length; k++) d.link(chain[k - 1], chain[k], { x: xm });

  // emb: into both halves of every block and into the final layer.
  for (const block of [attention, mlp]) { d.dot(g.busX, block.y, true); d.wire([[g.busX, block.y], [block.left, block.y]], { cond: true }); }
  d.wire([[g.busX, g.busTop], [g.busX, final.y], [final.left, final.y]], { cond: true });
}

/** Build the drawing for one variant. Returns the Diagram; its groups go into an <svg>. */
function build(arch, cond, wide) {
  const d = new Diagram(wide), text = cond === 'text', hasLabel = cond === 'label'; // pictures in the wide layout only
  BOX = wide ? 44 : 30;
  PITCH = wide ? 58 : 42;
  if (wide) {
    const top = arch === 'unet' ? 18 : 6, y = (row) => top + row * PITCH + BOX / 2;
    const busX = 204, start = busX + 13;
    if (arch === 'unet') {
      unetU(d, hasLabel, text);
    } else if (text) {
      conditioningBeside(d, { x: 96, bw: 184, y, busX }, hasLabel);
      dit(d, { xa: start + 90, xm: start + 185, xb: start + 280, bw: 176, top, busX, busTop: y(3) }, true);
    } else {
      conditioningBeside(d, { x: 96, bw: 184, y, busX }, hasLabel);
      dit(d, { xm: start + 24 + 97, bw: 194, top, busX, busTop: y(3) }, false);
    }
  } else {
    const g = { xL: 84, xc: 164, xR: 244, bw: 132, busL: 5, busR: 323, top: 4 };
    const channel = conditioningAbove(d, g, hasLabel, arch === 'unet' ? g.busR : g.busL);
    let top = channel + 14;
    if (arch === 'unet') {
      let encoder = null;
      if (text) { encoder = textColumn(d, g.xc, top + BOX / 2, top + PITCH + BOX / 2, g.bw); top += 2 * PITCH; }
      unet(d, { ...g, busTop: channel, y: (row) => top + row * PITCH + BOX / 2 }, encoder);
    } else {
      dit(d, { xa: g.xL, xm: g.xc, xb: g.xR, bw: text ? g.bw : 150, top, busX: g.busL, busTop: channel }, text);
    }
  }
  d.width += 4; d.height += 4;
  return d;
}

export default {
  options: {
    arch: { default: 'unet', values: ['unet', 'dit'] },
    cond: { default: 'label', values: ['label', 'text'] },
  },

  mount(body, options) {
    const state = { ...options, selected: null, wide: null };
    const holder = el('div', { class: 'arch-scroll' });
    const parameters = el('div', { class: 'status' });
    const detail = el('div', { class: 'arch-detail', 'aria-live': 'polite' });
    let diagram = null;

    const number = (n) => n.toLocaleString(language());
    // Numbers used in the descriptions, so that the strings do not repeat the table above.
    const V = VERIFIED, side = V.image[1] / V.dit.patch;
    const vars = {
      width: V.unet.conv_in[0], groups: V.unet.groups, features: V.time.features, half: V.time.features / 2,
      entries: V.label.entries, emb: V.label.dim, tokens: V.text.tokens, layers: V.text.depth, textDim: V.text.dim,
      side, patches: V.dit.patches[0], patch: V.dit.patch, patchDim: V.dit.patches[1], dim: V.dit.tokens[1],
      joint: V.dit.joint[0], depth: V.dit.depth, heads: V.dit.heads, hidden: V.dit.hidden,
    };

    function describe() {
      const text = state.cond === 'text';
      let heading, shapes = null, kind;
      if (state.selected === 'whole') {
        kind = `whole_${state.arch}`;
        heading = tr(`demo.architecture.arch.${state.arch}`);
        shapes = `${shape(V.image)} → ${shape(V.image)}`;
      } else {
        const block = diagram.blocks.get(state.selected);
        if (!block) { detail.replaceChildren(el('p', { class: 'arch-hint' }, tr('demo.architecture.hint'))); return; }
        kind = block.kind;
        heading = block.name;
        shapes = `${(block.inputs ?? []).map(shape).join(' + ')} → ${shape(block.out)}`;
      }
      const info = (key) => tr(`demo.architecture.info.${key}`, vars);
      const extra = text && ['attnblock', 'self_attn', 'whole_unet', 'whole_dit'].includes(kind) ? ` ${info(`${kind}.text`)}` : '';
      const snippets = state.selected === 'whole' ? [state.arch, ...(text ? ['text_conditioned'] : [])] : SNIPPETS[kind];
      detail.replaceChildren(
        el('div', { class: 'arch-heading' }, el('strong', {}, heading), el('span', {}, shapes)),
        el('p', {}, info(kind) + extra),
        ...snippets.map((name) => el('gd-code', { snippet: name })));
    }

    function choose(id) {
      state.selected = state.selected === id ? null : id;
      for (const [key, block] of diagram.blocks) block.element.setAttribute('aria-pressed', String(key === state.selected));
      whole.setAttribute('aria-pressed', String(state.selected === 'whole'));
      describe();
    }

    function render() {
      // The drawing is in CSS pixels at the default root font size and grows with it (presentation mode).
      const zoom = parseFloat(getComputedStyle(document.documentElement).fontSize) / 17;
      const wide = holder.clientWidth >= WIDE * zoom;
      state.wide = wide;
      diagram = build(state.arch, state.cond, wide);
      if (!diagram.blocks.has(state.selected) && state.selected !== 'whole') state.selected = null;
      for (const [id, block] of diagram.blocks) {
        block.element.setAttribute('aria-pressed', String(id === state.selected));
        block.element.addEventListener('click', () => choose(id));
        block.element.addEventListener('keydown', (event) => {
          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); choose(id); }
        });
      }
      holder.replaceChildren(svg('svg', { class: 'arch-svg', role: 'group', 'aria-label': tr('demo.architecture.aria'),
        viewBox: `0 0 ${diagram.width} ${diagram.height}`, width: diagram.width * zoom, height: diagram.height * zoom },
      diagram.wires, diagram.nodes));
      thumbnailURLs().then((urls) => { // the pictures of the noisy input and of the output
        for (const image of holder.querySelectorAll('image.arch-thumb')) image.setAttribute('href', image.classList.contains('xt') ? urls.xt : urls.output);
      }).catch((error) => console.error(error));
      const p = V.parameters[`${state.arch}_${state.cond}`];
      parameters.textContent = tr(`demo.architecture.params.${state.cond}`,
        { total: number(p.total), network: number(p.network ?? 0), encoder: number(p.encoder ?? 0) });
      whole.setAttribute('aria-pressed', String(state.selected === 'whole'));
      legendEntries();
      describe();
    }

    const whole = button(tr('demo.architecture.whole'), () => choose('whole'));
    whole.classList.add('arch-whole');
    const change = (key) => (value) => { state[key] = value; state.selected = null; render(); };
    const sample = (cls) => svg('svg', { class: 'arch-svg arch-sample', width: 26, height: 8, viewBox: '0 0 26 8', 'aria-hidden': 'true' },
      svg('path', { class: `arch-wire ${cls}`, d: 'M0 4H26' }));
    const legendRow = el('div', { class: 'legend' });
    /** The kinds of line that occur in the current drawing. */
    function legendEntries() {
      const text = state.cond === 'text', unet = state.arch === 'unet';
      legendRow.replaceChildren(...[
        ['', 'main', true], ['cond', text ? 'cond-time' : 'cond', true], ['cond context', 'context', text],
        ['skip', 'skip', unet], ['residual', 'residual', state.arch === 'dit' || state.wide],
      ].filter(([, , shown]) => shown).map(([cls, key]) => el('span', {}, sample(cls), tr(`demo.architecture.legend.${key}`))));
    }

    body.append(
      controls(
        select({ label: tr('demo.architecture.arch'), value: state.arch,
          options: ['unet', 'dit'].map((k) => [k, tr(`demo.architecture.arch.${k}`)]), onChange: change('arch') }),
        select({ label: tr('demo.architecture.cond'), value: state.cond,
          options: ['label', 'text'].map((k) => [k, tr(`demo.architecture.cond.${k}`)]), onChange: change('cond') }),
        whole),
      holder,
      legendRow,
      parameters,
      detail);

    render();
    new ResizeObserver(() => {
      const zoom = parseFloat(getComputedStyle(document.documentElement).fontSize) / 17;
      if ((holder.clientWidth >= WIDE * zoom) !== state.wide) render();
    }).observe(holder);
  },
};
