// Canvas drawing helpers: a resolution-aware canvas (Surface), a 2D plane
// with equal axis scales (Plane) and a function plot with axes (Chart).
// Colours come from theme.colors(); nothing here knows about a specific demo.

import { colors } from './theme.js';
import { el } from './ui.js';

/** A canvas that fills a box of fixed aspect ratio and redraws itself when resized. */
export class Surface {
  constructor({ aspect = 1, framed = false } = {}) {
    this.canvas = el('canvas');
    this.root = el('div', { class: `canvas-box${framed ? ' framed' : ''}`, style: `aspect-ratio:${aspect}` }, this.canvas);
    this.ctx = this.canvas.getContext('2d');
    this.w = this.h = 0;
    this.draw = () => {}; // assigned by the demo
    new ResizeObserver(() => this.resize()).observe(this.root);
  }

  resize() {
    const rect = this.root.getBoundingClientRect();
    if (rect.width < 2) return;
    const dpr = window.devicePixelRatio || 1;
    this.w = rect.width; this.h = rect.height;
    this.canvas.width = Math.round(this.w * dpr); this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  clear() {
    this.ctx.clearRect(0, 0, this.w, this.h);
  }

  /** Position of a pointer event in CSS pixels relative to the canvas. */
  pointer(event) {
    const rect = this.canvas.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }
}

/** The plane [-range, range]^2 (on the shorter side), y pointing up. */
export class Plane extends Surface {
  constructor({ range = 3, ...options } = {}) {
    super({ framed: true, ...options });
    this.range = range;
  }

  get scale() { return Math.min(this.w, this.h) / (2 * this.range); }
  px(x) { return this.w / 2 + x * this.scale; }
  py(y) { return this.h / 2 - y * this.scale; }

  /** World coordinates of a pointer event. */
  world(event) {
    const [px, py] = this.pointer(event);
    return [(px - this.w / 2) / this.scale, (this.h / 2 - py) / this.scale];
  }

  /** Faint axes through the origin. */
  axes() {
    const { ctx } = this;
    ctx.strokeStyle = colors().rule; ctx.lineWidth = 1; ctx.globalAlpha = 1;
    ctx.beginPath();
    ctx.moveTo(0, this.py(0)); ctx.lineTo(this.w, this.py(0));
    ctx.moveTo(this.px(0), 0); ctx.lineTo(this.px(0), this.h);
    ctx.stroke();
  }

  /**
   * Points from a flat array [x0, y0, x1, y1, ...].
   * `color` is one colour, or with `labels` a list of colours indexed by label.
   */
  points(xy, { color = colors().ink2, labels = null, radius = 1.7, alpha = 0.8 } = {}) {
    const { ctx } = this;
    ctx.globalAlpha = alpha;
    const n = xy.length / 2;
    if (!labels) ctx.fillStyle = color;
    for (let i = 0; i < n; i++) {
      if (labels) ctx.fillStyle = color[labels[i]] ?? colors().ink2;
      ctx.beginPath();
      ctx.arc(this.px(xy[2 * i]), this.py(xy[2 * i + 1]), radius, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  /** A polyline through a flat array of points. */
  path(xy, { color = colors().ink2, width = 1, alpha = 1, dash = [] } = {}) {
    const { ctx } = this;
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < xy.length / 2; i++) {
      const x = this.px(xy[2 * i]), y = this.py(xy[2 * i + 1]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
  }

  /** An arrow from (x, y) to (x + dx, y + dy), in world units. */
  arrow(x, y, dx, dy, { color = colors().ink, width = 1.2, alpha = 1, head = 5 } = {}) {
    const { ctx } = this;
    const x0 = this.px(x), y0 = this.py(y), x1 = this.px(x + dx), y1 = this.py(y + dy);
    const length = Math.hypot(x1 - x0, y1 - y0);
    if (length < 0.5) return;
    const ux = (x1 - x0) / length, uy = (y1 - y0) / length, h = Math.min(head, 0.5 * length);
    ctx.globalAlpha = alpha; ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - ux * h, y1 - uy * h); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - ux * h * 1.6 - uy * h * 0.7, y1 - uy * h * 1.6 + ux * h * 0.7);
    ctx.lineTo(x1 - ux * h * 1.6 + uy * h * 0.7, y1 - uy * h * 1.6 - ux * h * 0.7);
    ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1;
  }

  /** A ring marker with a background-coloured halo, for a highlighted point. */
  marker(x, y, { color = colors().ink, radius = 4 } = {}) {
    const { ctx } = this;
    ctx.beginPath(); ctx.arc(this.px(x), this.py(y), radius + 2, 0, 2 * Math.PI);
    ctx.fillStyle = colors().bg; ctx.fill();
    ctx.beginPath(); ctx.arc(this.px(x), this.py(y), radius, 0, 2 * Math.PI);
    ctx.fillStyle = color; ctx.fill();
  }

  /** Text anchored at a world position. */
  text(x, y, string, { color = colors().ink2, align = 'left', dx = 0, dy = 0 } = {}) {
    const { ctx } = this;
    ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = 'middle';
    ctx.fillText(string, this.px(x) + dx, this.py(y) + dy);
  }
}

/** A plot of functions y(x) with labelled axes. */
export class Chart extends Surface {
  /**
   * xTicks / yTicks: list of tick values. yLog: plot log10(y); yRange is then given in y, not log y.
   */
  constructor({ xRange = [0, 1], yRange = [0, 1], xLabel = '', yLabel = '', xTicks = null, yTicks = null,
    yLog = false, format = (v) => String(v), aspect = 1.6 } = {}) {
    super({ aspect });
    Object.assign(this, { xRange, yRange, xLabel, yLabel, xTicks, yTicks, yLog, format });
    this.margin = { left: 40, right: 12, top: 10, bottom: 30 };
  }

  ty(y) { return this.yLog ? Math.log10(Math.max(y, 1e-12)) : y; }
  px(x) {
    const { left, right } = this.margin;
    return left + (x - this.xRange[0]) / (this.xRange[1] - this.xRange[0]) * (this.w - left - right);
  }
  py(y) {
    const { top, bottom } = this.margin, lo = this.ty(this.yRange[0]), hi = this.ty(this.yRange[1]);
    return this.h - bottom - (this.ty(y) - lo) / (hi - lo) * (this.h - top - bottom);
  }

  /** x value under a pointer event, clamped to the x range. */
  xAt(event) {
    const { left, right } = this.margin, [px] = this.pointer(event);
    const u = Math.min(1, Math.max(0, (px - left) / (this.w - left - right)));
    return this.xRange[0] + u * (this.xRange[1] - this.xRange[0]);
  }

  axes() {
    const { ctx } = this, c = colors();
    const xTicks = this.xTicks ?? this.xRange, yTicks = this.yTicks ?? this.yRange;
    ctx.font = '11px system-ui, sans-serif'; ctx.lineWidth = 1; ctx.globalAlpha = 1;
    ctx.strokeStyle = c.rule; ctx.fillStyle = c.ink2;
    ctx.beginPath();
    for (const y of yTicks) { ctx.moveTo(this.px(this.xRange[0]), this.py(y)); ctx.lineTo(this.px(this.xRange[1]), this.py(y)); }
    ctx.stroke();
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const y of yTicks) ctx.fillText(this.format(y), this.margin.left - 6, this.py(y));
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (const x of xTicks) ctx.fillText(String(x), this.px(x), this.h - this.margin.bottom + 5);
    ctx.fillText(this.xLabel, this.px(0.5 * (this.xRange[0] + this.xRange[1])), this.h - 13);
    if (this.yLabel) {
      ctx.save(); ctx.translate(10, this.py(this.yLog ? Math.sqrt(this.yRange[0] * this.yRange[1]) : 0.5 * (this.yRange[0] + this.yRange[1])));
      ctx.rotate(-Math.PI / 2); ctx.textBaseline = 'middle'; ctx.fillText(this.yLabel, 0, 0); ctx.restore();
    }
  }

  /** A curve through (xs[i], ys[i]); points outside the y range are clipped. */
  line(xs, ys, { color = colors().ink, width = 2, dash = [], alpha = 1 } = {}) {
    const { ctx } = this, { left, right, top, bottom } = this.margin;
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top - 2, this.w - left - right, this.h - top - bottom + 4); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineJoin = 'round'; ctx.globalAlpha = alpha;
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(ys[i])) { pen = false; continue; }
      const x = this.px(xs[i]), y = this.py(ys[i]);
      if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      pen = true;
    }
    ctx.stroke();
    ctx.restore();
  }

  /** A vertical cursor line at x. */
  cursor(x, { color = colors().ink3 } = {}) {
    const { ctx } = this;
    ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(this.px(x), this.margin.top); ctx.lineTo(this.px(x), this.h - this.margin.bottom); ctx.stroke();
    ctx.setLineDash([]);
  }

  /** A dot on a curve, with a halo in the background colour. */
  dot(x, y, color) {
    const { ctx } = this;
    if (!Number.isFinite(y)) return;
    ctx.beginPath(); ctx.arc(this.px(x), this.py(y), 5.5, 0, 2 * Math.PI); ctx.fillStyle = colors().bg; ctx.fill();
    ctx.beginPath(); ctx.arc(this.px(x), this.py(y), 3.5, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
  }

  /** A text label at data coordinates. */
  label(x, y, string, { color = colors().ink2, align = 'left', dx = 0, dy = 0 } = {}) {
    const { ctx } = this;
    ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = 'middle';
    ctx.fillText(string, this.px(x) + dx, this.py(y) + dy);
  }
}

/** n evenly spaced numbers from a to b inclusive. */
export function linspace(a, b, n) {
  return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
}
