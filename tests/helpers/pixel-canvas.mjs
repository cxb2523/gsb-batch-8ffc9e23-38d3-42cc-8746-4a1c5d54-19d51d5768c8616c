/**
 * Dependency-free, pixel-exact-enough HTMLCanvasElement / CanvasRenderingContext2D
 * implementation for running the real TypeScript canvas engine under `node --test`.
 *
 * It implements the subset of the 2D canvas API used by the engine and tools:
 *   - fillRect / clearRect / getImageData / putImageData / createImageData
 *   - drawImage with 3/5/9 arguments (source + dest rects, nearest sampling)
 *   - save/restore of the drawing state (alpha, composite op, styles, dashes)
 *   - the W3C Porter-Duff source-over / destination-out operators and the
 *     blend modes exposed by the layer panel
 *   - no-op path/stroke helpers (marching ants and shape outlines are UI-only
 *     and never part of exported pixels)
 *
 * Both the engine composites and the independent reference compositor in
 * edit-scenario.mjs use the same math, so structural parity bugs (wrong pass
 * context, stale floating state, wrong owner layer, shifted coordinates)
 * reproduce as exact pixel diffs.
 */

export function clamp255(v) {
  return Math.max(0, Math.min(255, Math.round(v)));
}

export function parseColor(input, fallback = { r: 0, g: 0, b: 0, a: 255 }) {
  if (input == null) return { ...fallback };
  if (typeof input === 'object') {
    return {
      r: clamp255(Number(input.r) || 0),
      g: clamp255(Number(input.g) || 0),
      b: clamp255(Number(input.b) || 0),
      a: input.a === undefined ? 255 : clamp255(Number(input.a)),
    };
  }
  let s = String(input).trim().toLowerCase();
  if (s === 'transparent') return { r: 0, g: 0, b: 0, a: 0 };
  if (s === 'black' || s === '#000' || s === '#000000') return { r: 0, g: 0, b: 0, a: 255 };
  if (s === 'white' || s === '#fff' || s === '#ffffff') return { r: 255, g: 255, b: 255, a: 255 };

  let m = s.match(/^#([0-9a-f]{3,8})$/);
  if (m) {
    const hex = m[1];
    if (hex.length === 3) {
      return {
        r: parseInt(hex[0] + hex[0], 16),
        g: parseInt(hex[1] + hex[1], 16),
        b: parseInt(hex[2] + hex[2], 16),
        a: 255,
      };
    }
    if (hex.length === 4) {
      return {
        r: parseInt(hex[0] + hex[0], 16),
        g: parseInt(hex[1] + hex[1], 16),
        b: parseInt(hex[2] + hex[2], 16),
        a: Math.round((parseInt(hex[3] + hex[3], 16) / 255) * 255),
      };
    }
    return {
      r: parseInt(hex.slice(0, 2), 16),
      g: parseInt(hex.slice(2, 4), 16),
      b: parseInt(hex.slice(4, 6), 16),
      a: hex.length === 8 ? parseInt(hex.slice(6, 8), 16) : 255,
    };
  }

  m = s.match(/^rgba?\(\s*([^)]+)\)$/);
  if (m) {
    const parts = m[1].split(/[,\s/]+/).filter(Boolean);
    const chan = (v) => {
      if (v.endsWith('%')) return Math.round((parseFloat(v) / 100) * 255);
      return Math.round(parseFloat(v));
    };
    return {
      r: clamp255(chan(parts[0])),
      g: clamp255(chan(parts[1])),
      b: clamp255(chan(parts[2])),
      a: parts[3] !== undefined ? clamp255(Math.round(parseFloat(parts[3]) * 255)) : 255,
    };
  }

  return { ...fallback };
}

function blendChannel(cb, cs, mode) {
  const b = cb / 255;
  const s = cs / 255;
  let r;
  switch (mode) {
    case 'multiply':
      r = b * s;
      break;
    case 'screen':
      r = 1 - (1 - b) * (1 - s);
      break;
    case 'overlay':
      r = b < 0.5 ? 2 * b * s : 1 - 2 * (1 - b) * (1 - s);
      break;
    case 'darken':
      r = Math.min(b, s);
      break;
    case 'lighten':
      r = Math.max(b, s);
      break;
    case 'color-dodge':
      r = s >= 1 ? 1 : Math.min(1, b / (1 - s));
      break;
    case 'color-burn':
      r = s <= 0 ? 0 : Math.max(0, 1 - (1 - b) / s);
      break;
    case 'hard-light':
      r = s < 0.5 ? 2 * b * s : 1 - 2 * (1 - b) * (1 - s);
      break;
    case 'soft-light':
      r = s < 0.5 ? b - (1 - 2 * s) * b * (1 - b) : b + (2 * s - 1) * (Math.sqrt(b) - b);
      break;
    case 'difference':
      r = Math.abs(b - s);
      break;
    case 'exclusion':
      r = b + s - 2 * b * s;
      break;
    case 'lighter':
      r = Math.min(1, b + s);
      break;
    default:
      r = s;
  }
  return clamp255(r * 255);
}

/**
 * Composite one source pixel over one backdrop pixel in place.
 * `px` is the destination Uint8ClampedArray, `di` the destination byte index;
 * source is (sr,sg,sb,sa) straight RGBA. `alphaScale` is context.globalAlpha.
 * Mirrors the W3C compositing formula used by browsers for the supported ops.
 */
export function blendPixelInto(px, di, sr, sg, sb, sa, op = 'source-over', alphaScale = 1) {
  const as = Math.max(0, Math.min(1, (sa / 255) * alphaScale));
  const dr = px[di];
  const dg = px[di + 1];
  const db = px[di + 2];
  const da = px[di + 3] / 255;

  if (op === 'destination-out') {
    const outA = da * (1 - as);
    px[di + 3] = clamp255(outA * 255);
    return;
  }

  let br = sr;
  let bg = sg;
  let bb = sb;
  if (op !== 'source-over' && op !== 'normal' && op !== undefined && op !== null) {
    br = blendChannel(dr, sr, op);
    bg = blendChannel(dg, sg, op);
    bb = blendChannel(db, sb, op);
  }

  const outA = as + da * (1 - as);
  if (outA <= 0) {
    px[di] = 0;
    px[di + 1] = 0;
    px[di + 2] = 0;
    px[di + 3] = 0;
    return;
  }

  // General W3C blending/compositing result in straight alpha.
  const pr = (as * (1 - da) * sr + as * da * br + (1 - as) * da * dr) / outA;
  const pg = (as * (1 - da) * sg + as * da * bg + (1 - as) * da * dg) / outA;
  const pb = (as * (1 - da) * sb + as * da * bb + (1 - as) * da * db) / outA;
  px[di] = clamp255(pr);
  px[di + 1] = clamp255(pg);
  px[di + 2] = clamp255(pb);
  px[di + 3] = clamp255(outA * 255);
}

function sourcePixelsOf(src) {
  if (!src) return null;
  if (src._pixels instanceof Uint8ClampedArray) return src._pixels;
  if (typeof src.getImageData === 'function') {
    try {
      return src.getImageData(0, 0, src.width, src.height).data;
    } catch {
      return null;
    }
  }
  return null;
}

export class PixelCanvasRenderingContext2D {
  constructor(canvas) {
    this._canvas = canvas;
    this._stack = [];
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.globalAlpha = 1;
    this.globalCompositeOperation = 'source-over';
    this.lineWidth = 1;
    this.lineCap = 'butt';
    this.lineJoin = 'miter';
    this.lineDashOffset = 0;
    this.imageSmoothingEnabled = true;
    this.imageSmoothingQuality = 'low';
    this._dash = [];
    this._path = [];
  }

  get canvas() {
    return this._canvas;
  }

  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      lineDashOffset: this.lineDashOffset,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
      dash: this._dash.slice(),
    });
  }

  restore() {
    const prev = this._stack.pop();
    if (!prev) return;
    this.fillStyle = prev.fillStyle;
    this.strokeStyle = prev.strokeStyle;
    this.globalAlpha = prev.globalAlpha;
    this.globalCompositeOperation = prev.globalCompositeOperation;
    this.lineWidth = prev.lineWidth;
    this.lineCap = prev.lineCap;
    this.lineJoin = prev.lineJoin;
    this.lineDashOffset = prev.lineDashOffset;
    this.imageSmoothingEnabled = prev.imageSmoothingEnabled;
    this._dash = prev.dash;
  }

  setLineDash(segments) {
    this._dash = Array.isArray(segments) ? segments.slice() : [];
  }

  getLineDash() {
    return this._dash.slice();
  }

  clearRect(x, y, w, h) {
    const px = this._canvas._pixels;
    const cw = this._canvas._w;
    const ch = this._canvas._h;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let yy = y0; yy < y1; yy++) {
      let i = (yy * cw + x0) * 4;
      for (let xx = x0; xx < x1; xx++, i += 4) {
        px[i] = 0;
        px[i + 1] = 0;
        px[i + 2] = 0;
        px[i + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const color = parseColor(this.fillStyle);
    const px = this._canvas._pixels;
    const cw = this._canvas._w;
    const ch = this._canvas._h;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let yy = y0; yy < y1; yy++) {
      let i = (yy * cw + x0) * 4;
      for (let xx = x0; xx < x1; xx++, i += 4) {
        blendPixelInto(
          px,
          i,
          color.r,
          color.g,
          color.b,
          color.a,
          this.globalCompositeOperation,
          this.globalAlpha
        );
      }
    }
  }

  drawImage(src, ...args) {
    if (!src) return;
    const sw0 = src.width;
    const sh0 = src.height;
    let sx = 0;
    let sy = 0;
    let sw = sw0;
    let sh = sh0;
    let dx = 0;
    let dy = 0;
    let dw = sw0;
    let dh = sh0;

    if (args.length === 2) {
      dx = args[0];
      dy = args[1];
    } else if (args.length === 4) {
      dx = args[0];
      dy = args[1];
      dw = args[2];
      dh = args[3];
    } else if (args.length === 8) {
      sx = args[0];
      sy = args[1];
      sw = args[2];
      sh = args[3];
      dx = args[4];
      dy = args[5];
      dw = args[6];
      dh = args[7];
    } else {
      return;
    }
    if (dw === 0 || dh === 0 || sw === 0 || sh === 0) return;

    const srcPx = sourcePixelsOf(src);
    if (!srcPx) return;
    const dstPx = this._canvas._pixels;
    const cw = this._canvas._w;
    const ch = this._canvas._h;

    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.ceil(dx + dw));
    const y1 = Math.min(ch, Math.ceil(dy + dh));

    const op = this.globalCompositeOperation;
    const alpha = this.globalAlpha;

    for (let yy = y0; yy < y1; yy++) {
      const v = dh === 0 ? 0 : (yy - dy) / dh;
      let syPix = Math.floor(sy + v * sh);
      syPix = Math.max(0, Math.min(sh0 - 1, syPix));
      for (let xx = x0; xx < x1; xx++) {
        const u = dw === 0 ? 0 : (xx - dx) / dw;
        let sxPix = Math.floor(sx + u * sw);
        sxPix = Math.max(0, Math.min(sw0 - 1, sxPix));
        const si = (syPix * sw0 + sxPix) * 4;
        const di = (yy * cw + xx) * 4;
        blendPixelInto(
          dstPx,
          di,
          srcPx[si],
          srcPx[si + 1],
          srcPx[si + 2],
          srcPx[si + 3],
          op,
          alpha
        );
      }
    }
  }

  getImageData(x = 0, y = 0, w = this._canvas._w, h = this._canvas._h) {
    const cw = this._canvas._w;
    const ch = this._canvas._h;
    const rx = Math.max(0, Math.floor(x));
    const ry = Math.max(0, Math.floor(y));
    const rw = Math.max(0, Math.floor(w));
    const rh = Math.max(0, Math.floor(h));
    const data = new Uint8ClampedArray(rw * rh * 4);
    const src = this._canvas._pixels;
    for (let yy = 0; yy < rh; yy++) {
      const sy = ry + yy;
      if (sy < 0 || sy >= ch) continue;
      for (let xx = 0; xx < rw; xx++) {
        const sx = rx + xx;
        if (sx < 0 || sx >= cw) continue;
        const si = (sy * cw + sx) * 4;
        const di = (yy * rw + xx) * 4;
        data[di] = src[si];
        data[di + 1] = src[si + 1];
        data[di + 2] = src[si + 2];
        data[di + 3] = src[si + 3];
      }
    }
    return { width: rw, height: rh, data, colorSpace: 'srgb' };
  }

  createImageData(w, h) {
    if (typeof w === 'object' && w !== null) {
      return { width: w.width, height: w.height, data: new Uint8ClampedArray(w.data) };
    }
    return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
  }

  putImageData(imageData, dx = 0, dy = 0) {
    const data = imageData.data;
    const iw = imageData.width;
    const ih = imageData.height;
    const px = this._canvas._pixels;
    const cw = this._canvas._w;
    const ch = this._canvas._h;
    for (let yy = 0; yy < ih; yy++) {
      const ty = dy + yy;
      if (ty < 0 || ty >= ch) continue;
      for (let xx = 0; xx < iw; xx++) {
        const tx = dx + xx;
        if (tx < 0 || tx >= cw) continue;
        const si = (yy * iw + xx) * 4;
        const di = (ty * cw + tx) * 4;
        px[di] = data[si];
        px[di + 1] = data[si + 1];
        px[di + 2] = data[si + 2];
        px[di + 3] = data[si + 3];
      }
    }
  }

  // ---- Path / stroke subset (marquee + shape previews; pixels are not asserted) ----
  beginPath() {
    this._path = [];
  }
  closePath() {}
  moveTo(x, y) {
    this._path.push({ type: 'move', x, y });
  }
  lineTo(x, y) {
    this._path.push({ type: 'line', x, y });
  }
  arc(x, y, radius) {
    this._path.push({ type: 'arc', x, y, radius });
  }
  rect(x, y, w, h) {
    this._path.push({ type: 'rect', x, y, w, h });
  }
  strokeRect() {}
  fillRectStub() {}
  fill() {}
  stroke() {}
  clip() {}
  translate() {}
  scale() {}
  rotate() {}
  transform() {}
  setTransform() {}
  resetTransform() {}
  measureText(text) {
    return { width: String(text).length * 6 };
  }
  fillText() {}
  strokeText() {}
  drawFocusIfNeeded() {}
  getContextAttributes() {
    return { willReadFrequently: false };
  }
}

export class PixelCanvas {
  constructor(width = 300, height = 150) {
    this._w = Math.max(1, Math.round(Number(width) || 1));
    this._h = Math.max(1, Math.round(Number(height) || 1));
    this._pixels = new Uint8ClampedArray(this._w * this._h * 4);
    this.style = {};
    this.className = '';
    this._ctx = null;
    this._listeners = new Map();
  }

  get width() {
    return this._w;
  }
  set width(value) {
    const w = Math.max(1, Math.round(Number(value) || 1));
    if (w === this._w) return;
    this._w = w;
    this._realloc();
  }

  get height() {
    return this._h;
  }
  set height(value) {
    const h = Math.max(1, Math.round(Number(value) || 1));
    if (h === this._h) return;
    this._h = h;
    this._realloc();
  }

  _realloc() {
    const next = new Uint8ClampedArray(this._w * this._h * 4);
    if (this._pixels && this._pixels.length === next.length) {
      next.set(this._pixels);
    }
    this._pixels = next;
    if (this._ctx) this._ctx._canvas = this;
  }

  getContext() {
    if (!this._ctx) this._ctx = new PixelCanvasRenderingContext2D(this);
    return this._ctx;
  }

  addEventListener() {}
  removeEventListener() {}
  dispatchEvent() {
    return true;
  }
  getBoundingClientRect() {
    return {
      left: 0,
      top: 0,
      right: this._w,
      bottom: this._h,
      width: this._w,
      height: this._h,
      x: 0,
      y: 0,
    };
  }
  toDataURL() {
    return 'data:image/png;base64,' + Buffer.from(this._pixels).toString('base64');
  }
  toBlob(cb, _type = 'image/png') {
    cb(new Blob([Buffer.from(this._pixels)], { type: 'image/png' }));
  }

  /** Test helper: direct pixel access. */
  getPixels() {
    return this._pixels;
  }
}

export function readRgba(canvas) {
  if (canvas && canvas._pixels instanceof Uint8ClampedArray) {
    return { width: canvas.width, height: canvas.height, data: new Uint8ClampedArray(canvas._pixels) };
  }
  const ctx = canvas?.getContext?.('2d');
  if (!ctx) throw new Error('canvas without 2d context');
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

export function rgbaHash(imageData) {
  const bytes = imageData.data;
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export function countPixelDiffs(a, b) {
  const ad = a.data;
  const bd = b.data;
  if (a.width !== b.width || a.height !== b.height || ad.length !== bd.length) {
    return { mismatch: true, count: Number.MAX_SAFE_INTEGER, first: null };
  }
  let count = 0;
  let first = null;
  for (let i = 0; i < ad.length; i += 4) {
    if (ad[i] !== bd[i] || ad[i + 1] !== bd[i + 1] || ad[i + 2] !== bd[i + 2] || ad[i + 3] !== bd[i + 3]) {
      count++;
      if (!first) {
        first = {
          x: (i / 4) % a.width,
          y: Math.floor(i / 4 / a.width),
          a: [ad[i], ad[i + 1], ad[i + 2], ad[i + 3]],
          b: [bd[i], bd[i + 1], bd[i + 2], bd[i + 3]],
        };
      }
    }
  }
  return { mismatch: false, count, first };
}

/**
 * Independent reference fold: composite layers bottom→top with the same
 * visibility/opacity/blend semantics, then an optional identity floating top
 * pass. Implemented directly over RGBA bytes (not via the shim context) so the
 * engine's pass ordering/state use can be checked against a second code path.
 */
export function referenceComposite(layers, { floating = null, width = null, height = null } = {}) {
  const W = width ?? layers[0]?.canvas?.width ?? floating?.canvas?.width ?? 1;
  const H = height ?? layers[0]?.canvas?.height ?? floating?.canvas?.height ?? 1;
  const out = new Uint8ClampedArray(W * H * 4);

  const paint = (canvas, alpha, op, dx = 0, dy = 0) => {
    const src = canvas._pixels ?? canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    const sw = canvas.width;
    const sh = canvas.height;
    for (let y = 0; y < sh; y++) {
      const ty = dy + y;
      if (ty < 0 || ty >= H) continue;
      for (let x = 0; x < sw; x++) {
        const tx = dx + x;
        if (tx < 0 || tx >= W) continue;
        const si = (y * sw + x) * 4;
        const di = (ty * W + tx) * 4;
        blendPixelInto(out, di, src[si], src[si + 1], src[si + 2], src[si + 3], op, alpha);
      }
    }
  };

  for (const layer of layers) {
    if (layer.visible === false) continue;
    paint(layer.canvas, Math.min(1, Math.max(0, layer.opacity ?? 1)), layer.blendMode ?? 'source-over');
  }
  if (floating) {
    paint(floating.canvas, 1, 'source-over', Math.round(floating.x), Math.round(floating.y));
  }
  return { width: W, height: H, data: out };
}

function makeElement(tag) {
  const upper = String(tag).toUpperCase();
  if (upper === 'CANVAS') return new PixelCanvas();
  const children = [];
  const el = {
    tagName: upper,
    nodeName: upper,
    id: '',
    className: '',
    textContent: '',
    innerHTML: '',
    hidden: false,
    style: {
      cssText: '',
      display: '',
      position: '',
      cursor: '',
      transform: '',
      transformOrigin: '',
      opacity: '',
      width: '',
      height: '',
    },
    children,
    dataset: {},
    classList: {
      _set: new Set(),
      add(...c) {
        c.forEach((x) => this._set.add(x));
      },
      remove(...c) {
        c.forEach((x) => this._set.delete(x));
      },
      toggle(c) {
        if (this._set.has(c)) this._set.delete(c);
        else this._set.add(c);
      },
      contains(c) {
        return this._set.has(c);
      },
    },
    setAttribute() {},
    getAttribute() {
      return null;
    },
    removeAttribute() {},
    appendChild(child) {
      children.push(child);
      return child;
    },
    removeChild(child) {
      const i = children.indexOf(child);
      if (i >= 0) children.splice(i, 1);
      return child;
    },
    replaceChild() {},
    remove() {},
    addEventListener() {},
    removeEventListener() {},
    querySelector() {
      return null;
    },
    querySelectorAll() {
      return [];
    },
    focus() {},
    click() {},
    getBoundingClientRect() {
      return { left: 0, top: 0, right: 900, bottom: 700, width: 900, height: 700, x: 0, y: 0 };
    },
    append() {},
  };
  return el;
}

/**
 * Install a minimal browser-like global environment backed by PixelCanvas so
 * the real CanvasEngine can be constructed in Node. Returns a harness handle
 * with makeContainer(), window dispatch and restore().
 */
export function installPixelDom() {
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    HTMLElement: globalThis.HTMLElement,
    HTMLInputElement: globalThis.HTMLInputElement,
    HTMLTextAreaElement: globalThis.HTMLTextAreaElement,
    HTMLSelectElement: globalThis.HTMLSelectElement,
    HTMLDialogElement: globalThis.HTMLDialogElement,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ResizeObserver: globalThis.ResizeObserver,
    navigator: globalThis.navigator,
  };

  const windowListeners = new Map();
  let rafId = 0;
  const fakeWindow = {
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, new Set());
      windowListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      windowListeners.get(type)?.delete(fn);
    },
    dispatch(type, event) {
      for (const fn of windowListeners.get(type) ?? []) fn(event);
    },
    listenerCount(type) {
      return windowListeners.get(type)?.size ?? 0;
    },
    getComputedStyle: () => ({ display: 'block' }),
    innerWidth: 1280,
    innerHeight: 800,
  };

  const document = {
    body: makeElement('body'),
    documentElement: makeElement('html'),
    readyState: 'complete',
    createElement: makeElement,
    createElementNS: (_ns, tag) => makeElement(tag),
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener() {},
  };

  globalThis.window = fakeWindow;
  globalThis.document = document;
  globalThis.HTMLElement = class HTMLElement {};
  globalThis.HTMLInputElement = class HTMLInputElement {};
  globalThis.HTMLTextAreaElement = class HTMLTextAreaElement {};
  globalThis.HTMLSelectElement = class HTMLSelectElement {};
  globalThis.HTMLDialogElement = class HTMLDialogElement {};
  // Deterministic rAF: never pumps callbacks (marching ants are UI-only and the
  // engine's constructor fit callback is not needed in headless pixel tests).
  globalThis.requestAnimationFrame = () => ++rafId;
  globalThis.cancelAnimationFrame = () => {};
  delete globalThis.ResizeObserver;
  // Node 24 ships a global navigator without clipboard in this context; keep
  // it but ensure the engine's best-effort clipboard sync no-ops.
  if (globalThis.navigator && !globalThis.navigator.clipboard) {
    try {
      Object.defineProperty(globalThis.navigator, 'clipboard', {
        value: undefined,
        configurable: true,
      });
    } catch {
      // ignore
    }
  }

  return {
    window: fakeWindow,
    document,
    makeContainer(width = 900, height = 700) {
      const container = makeElement('div');
      container.getBoundingClientRect = () => ({
        left: 0,
        top: 0,
        right: width,
        bottom: height,
        width,
        height,
        x: 0,
        y: 0,
      });
      return container;
    },
    restore() {
      for (const [key, value] of Object.entries(saved)) {
        if (value === undefined) delete globalThis[key];
        else globalThis[key] = value;
      }
      windowListeners.clear();
    },
  };
}

/**
 * Load the real CanvasEngine + SelectionTool + History + Layer through the
 * repo's TS transpiler loader. The loader caches transpiled data URLs, so all
 * callers share the same module records.
 */
export async function loadEngineModules() {
  const path = await import('node:path');
  const { fileURLToPath } = await import('node:url');
  const { transpileTsToDataUrl } = await import('./ts-loader.mjs');
  const here = path.dirname(fileURLToPath(import.meta.url));
  const root = path.resolve(here, '../..');
  const engineUrl = transpileTsToDataUrl(path.resolve(root, 'src/engine/CanvasEngine.ts'));
  const selectUrl = transpileTsToDataUrl(path.resolve(root, 'src/engine/tools/SelectionTool.ts'));
  const historyUrl = transpileTsToDataUrl(path.resolve(root, 'src/engine/History.ts'));
  const layerUrl = transpileTsToDataUrl(path.resolve(root, 'src/engine/Layer.ts'));
  const engineMod = await import(engineUrl);
  const selectMod = await import(selectUrl);
  const historyMod = await import(historyUrl);
  const layerMod = await import(layerUrl);
  return {
    CanvasEngine: engineMod.CanvasEngine,
    SelectionTool: selectMod.SelectionTool,
    HistoryManager: historyMod.HistoryManager,
    Layer: layerMod.Layer,
  };
}

/** Sum unique backing-store bytes of every snapshot canvas reachable in history. */
export function historyByteStats(engine) {
  const seen = new Set();
  let referenced = 0;
  let uniqueBytes = 0;
  let snapshotCanvases = 0;
  for (const state of engine.history.history) {
    for (const snap of state.layers) {
      snapshotCanvases++;
      const bytes = snap.canvas.width * snap.canvas.height * 4;
      referenced += bytes;
      const backing = snap.canvas._pixels;
      if (backing instanceof Uint8ClampedArray) {
        if (!seen.has(backing)) {
          seen.add(backing);
          uniqueBytes += backing.byteLength;
        }
      } else if (!seen.has(snap.canvas)) {
        seen.add(snap.canvas);
        uniqueBytes += bytes;
      }
    }
  }
  return {
    states: engine.history.history.length,
    currentIndex: engine.history.currentIndex,
    snapshotCanvases,
    referencedBytes: referenced,
    uniqueBytes,
  };
}

/** Median of `repeats` canonical composite calls after several warm-ups. */
export function measureCompositeMs(engine, repeats = 21) {
  // Warm up JIT / canvas allocation paths so the sampled median reflects the
  // steady-state composite cost rather than first-call compilation.
  for (let i = 0; i < 3; i++) engine.getCompositeCanvas();
  const samples = [];
  for (let i = 0; i < repeats; i++) {
    const t0 = performance.now();
    engine.getCompositeCanvas();
    samples.push(performance.now() - t0);
  }
  samples.sort((a, b) => a - b);
  return {
    medianMs: samples[Math.floor(samples.length / 2)],
    minMs: samples[0],
    maxMs: samples[samples.length - 1],
    samples,
  };
}
