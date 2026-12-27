// Chapter on architectures: what embed.timestep_embedding produces. A heat
// map of the features over t in [0, 1] and, sharing its rows, the feature
// vector at one time t.

import { timestepEmbedding } from '../core/mlp.js';
import { t as tr } from '../i18n.js';
import { Surface } from '../plot.js';
import { colors, onTheme } from '../theme.js';
import { controls, el, select, slider } from '../ui.js';

const DIMS = [32, 64, 128];
const MAX_COLUMNS = 800;
const FONT = '11px system-ui, sans-serif';

/** '#rrggbb' -> [r, g, b]. */
function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Diverging scale on [-1, 1]: series colour 2 at -1, the background at 0,
 * series colour 1 at +1. Returns a function value -> [r, g, b].
 */
function divergingScale(c) {
  const zero = rgb(c.bg), positive = rgb(c.series[0]), negative = rgb(c.series[1]);
  return (value) => {
    const end = value >= 0 ? positive : negative, a = Math.min(1, Math.abs(value));
    return [0, 1, 2].map((k) => Math.round(zero[k] + a * (end[k] - zero[k])));
  };
}

/** Angular frequency of feature i in t, as in timestep_embedding: 1000 * 10000^(-i / half). */
const frequency = (i, half) => 1000 * Math.exp(-Math.log(10000) * i / half);

export default {
  options: {
    dim: { default: 64, values: DIMS },
    t: { default: 0.5 },
  },

  mount(body, options) {
    const state = { dim: options.dim, t: Math.min(1, Math.max(0, options.t)) };
    const surface = new Surface({ aspect: 1.6 });
    surface.root.style.aspectRatio = ''; // set in the stylesheet: it depends on the width
    surface.root.classList.add('te-canvas');
    surface.canvas.setAttribute('role', 'img');
    surface.canvas.setAttribute('aria-label', tr('demo.time-embedding.aria'));
    surface.canvas.style.cursor = 'ew-resize';
    surface.canvas.style.touchAction = 'pan-y';
    const note = el('div', { class: 'status' });

    const map = document.createElement('canvas'); // the heat map at one pixel per cell
    let mapKey = '';
    let area = null; // geometry of the last draw, for pointer events

    function layout() {
      const { w, h } = surface;
      const left = 40, top = 22, bottom = 32, right = 10, gutter = 30;
      const barsWidth = Math.round(Math.min(150, Math.max(72, 0.22 * w)));
      const mapWidth = w - left - gutter - barsWidth - right;
      return { left, top, mapWidth, height: h - top - bottom, barsLeft: left + mapWidth + gutter, barsWidth, gutter };
    }

    /** Fill `map`: column j is the average of the features over the j-th of `columns` intervals of [0, 1]. */
    function renderMap(columns) {
      const c = colors(), { dim } = state, half = dim / 2;
      const key = `${columns}|${dim}|${c.bg}|${c.series[0]}|${c.series[1]}`;
      if (key === mapKey) return;
      mapKey = key;
      map.width = columns; map.height = dim;
      const context = map.getContext('2d'), image = context.createImageData(columns, dim);
      const scale = divergingScale(c), features = new Float64Array(dim);
      // The mean of cos(w t) over an interval of width d centred at t is cos(w t) sin(w d / 2) / (w d / 2);
      // the same factor holds for the sine.
      const damping = Float64Array.from({ length: half }, (_, i) => {
        const x = frequency(i, half) / (2 * columns);
        return Math.sin(x) / x;
      });
      for (let j = 0; j < columns; j++) {
        timestepEmbedding((j + 0.5) / columns, dim, features, 0);
        for (let i = 0; i < dim; i++) {
          const [r, g, b] = scale(features[i] * damping[i % half]), p = 4 * (i * columns + j);
          image.data[p] = r; image.data[p + 1] = g; image.data[p + 2] = b; image.data[p + 3] = 255;
        }
      }
      context.putImageData(image, 0, 0);
    }

    function draw() {
      const { ctx, w, h } = surface;
      if (w < 2) return;
      const c = colors(), { dim, t } = state, half = dim / 2;
      const g = area = layout();
      const rowHeight = g.height / dim, rowY = (i) => g.top + (i + 0.5) * rowHeight;
      const bottom = g.top + g.height;
      surface.clear();
      ctx.font = FONT; ctx.lineWidth = 1; ctx.globalAlpha = 1;

      // Heat map.
      renderMap(Math.max(50, Math.min(MAX_COLUMNS, Math.round(g.mapWidth * (window.devicePixelRatio || 1)))));
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(map, g.left, g.top, g.mapWidth, g.height);
      ctx.strokeStyle = c.rule;
      ctx.strokeRect(g.left - 0.5, g.top - 0.5, g.mapWidth + 1, g.height + 1);

      // Axes of the heat map.
      ctx.fillStyle = c.ink2; ctx.textBaseline = 'middle'; ctx.textAlign = 'right';
      for (const i of [0, half, dim - 1]) ctx.fillText(String(i), g.left - 6, rowY(i));
      ctx.save(); ctx.translate(9, g.top + g.height / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center'; ctx.fillText(tr('demo.time-embedding.index'), 0, 0); ctx.restore();
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (const tick of [0, 0.25, 0.5, 0.75, 1]) ctx.fillText(String(tick), g.left + tick * g.mapWidth, bottom + 5);
      ctx.fillText('t', g.left + 0.5 * g.mapWidth, bottom + 18);

      // The two halves, marked between the panels.
      const gutterX = g.left + g.mapWidth + g.gutter / 2;
      ctx.textBaseline = 'middle';
      ctx.fillText('cos', gutterX, g.top + 0.25 * g.height);
      ctx.fillText('sin', gutterX, g.top + 0.75 * g.height);
      ctx.strokeStyle = c.ink3;
      ctx.beginPath();
      ctx.moveTo(g.left + g.mapWidth + 4, g.top + g.height / 2); ctx.lineTo(g.barsLeft - 4, g.top + g.height / 2);
      ctx.stroke();

      // Colour scale.
      const scale = divergingScale(c), scaleWidth = Math.min(90, g.mapWidth - 40), scaleX = g.left + 16;
      for (let k = 0; k < scaleWidth; k++) {
        ctx.fillStyle = `rgb(${scale(2 * k / (scaleWidth - 1) - 1).join(',')})`;
        ctx.fillRect(scaleX + k, 5, 1, 8);
      }
      ctx.strokeStyle = c.rule; ctx.strokeRect(scaleX - 0.5, 4.5, scaleWidth + 1, 9);
      ctx.fillStyle = c.ink2; ctx.textBaseline = 'middle';
      ctx.textAlign = 'right'; ctx.fillText('−1', scaleX - 4, 9);
      ctx.textAlign = 'left'; ctx.fillText('+1', scaleX + scaleWidth + 4, 9);

      // Cursor at t.
      const cursorX = g.left + t * g.mapWidth;
      ctx.strokeStyle = c.bg; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(cursorX, g.top); ctx.lineTo(cursorX, bottom); ctx.stroke();
      ctx.strokeStyle = ctx.fillStyle = c.ink; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(cursorX, g.top - 3); ctx.lineTo(cursorX, bottom + 3); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cursorX, g.top - 2); ctx.lineTo(cursorX - 4, g.top - 8); ctx.lineTo(cursorX + 4, g.top - 8);
      ctx.closePath(); ctx.fill();

      // The feature vector at t: one horizontal bar per row of the heat map.
      const features = new Float64Array(dim);
      timestepEmbedding(t, dim, features, 0);
      const zeroX = g.barsLeft + g.barsWidth / 2, unit = g.barsWidth / 2;
      ctx.strokeStyle = c.rule;
      ctx.beginPath();
      for (const v of [-1, 1]) { ctx.moveTo(zeroX + v * unit, g.top); ctx.lineTo(zeroX + v * unit, bottom); }
      ctx.stroke();
      const thickness = Math.max(1, rowHeight - (rowHeight > 3 ? 1 : 0));
      for (let i = 0; i < dim; i++) {
        ctx.fillStyle = features[i] >= 0 ? c.series[0] : c.series[1];
        const length = features[i] * unit;
        ctx.fillRect(Math.min(zeroX, zeroX + length), rowY(i) - thickness / 2, Math.abs(length), thickness);
      }
      ctx.strokeStyle = c.ink3;
      ctx.beginPath(); ctx.moveTo(zeroX, g.top); ctx.lineTo(zeroX, bottom); ctx.stroke();
      ctx.fillStyle = c.ink2; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (const v of [-1, 0, 1]) ctx.fillText(v < 0 ? '−1' : String(v), zeroX + v * unit, bottom + 5);
      ctx.fillStyle = c.ink; ctx.textBaseline = 'middle';
      ctx.fillText(`t = ${t.toFixed(3)}`, zeroX, 9);
    }
    surface.draw = draw;

    function describe() {
      note.textContent = tr('demo.time-embedding.note',
        { half: state.dim / 2, periods: Math.round(1000 / (2 * Math.PI)) });
    }

    const time = slider({ label: 't', min: 0, max: 1, step: 0.001, value: state.t, format: (v) => v.toFixed(3),
      onInput: (v) => { state.t = v; draw(); } });
    const setTime = (event) => {
      if (!area) return;
      const [x] = surface.pointer(event);
      state.t = Math.min(1, Math.max(0, (x - area.left) / area.mapWidth));
      time.value = state.t;
      state.t = time.value; // the slider rounds to its step
      draw();
    };
    surface.canvas.addEventListener('pointerdown', (e) => { surface.canvas.setPointerCapture(e.pointerId); setTime(e); });
    surface.canvas.addEventListener('pointermove', (e) => { if (e.buttons) setTime(e); });

    body.append(
      surface.root,
      controls(
        time,
        select({ label: tr('demo.time-embedding.dim'), value: String(state.dim), options: DIMS.map((d) => [String(d), String(d)]),
          onChange: (v) => { state.dim = Number(v); describe(); draw(); } })),
      note);
    describe();
    onTheme(draw);
  },
};
