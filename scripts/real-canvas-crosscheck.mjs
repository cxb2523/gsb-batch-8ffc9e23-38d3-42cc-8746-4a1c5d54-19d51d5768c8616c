#!/usr/bin/env node
/**
 * Optional backend cross-check: run the real engine + deterministic floating
 * move against the NATIVE @napi-rs/canvas (Skia) 2D backend instead of the
 * dependency-free pixel shim. This validates that the parity invariants hold
 * under a production-grade rasterizer.
 *
 * @napi-rs/canvas is NOT a declared dependency of the project and is installed
 * with `npm install --no-save @napi-rs/canvas` only for this probe; if it is
 * unavailable the script prints SKIP and exits 0.
 *
 * Usage: node scripts/real-canvas-crosscheck.mjs
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadEngineModules } from '../tests/helpers/pixel-canvas.mjs';
import { selectionRectFor, MOVE_PATH } from '../tests/helpers/edit-scenario.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

let napi;
try {
  napi = await import('@napi-rs/canvas');
} catch {
  console.log('[real-canvas] SKIP: @napi-rs/canvas not installed (npm install --no-save @napi-rs/canvas)');
  process.exit(0);
}

const W = 96;
const H = 96;

function makeNapiCanvas(width = 300, height = 150) {
  const canvas = napi.createCanvas(width, height);
  // The engine touches a few DOM-ish properties that the native canvas lacks.
  canvas.style = {};
  canvas.className = '';
  canvas.addEventListener = () => {};
  canvas.removeEventListener = () => {};
  canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: canvas.width, height: canvas.height });
  return canvas;
}

function makeContainer() {
  const children = [];
  return {
    tagName: 'DIV',
    innerHTML: '',
    style: { cursor: '', transform: '' },
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    children,
    appendChild(c) {
      children.push(c);
      return c;
    },
    addEventListener() {},
    removeEventListener() {},
    getBoundingClientRect: () => ({ left: 0, top: 0, right: 400, bottom: 400, width: 400, height: 400, x: 0, y: 0 }),
  };
}

const genericEl = () => ({
  tagName: 'DIV',
  style: {},
  classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
  appendChild() {},
  addEventListener() {},
  removeEventListener() {},
  querySelector: () => null,
  getBoundingClientRect: () => ({ width: 100, height: 100 }),
});

globalThis.document = {
  body: genericEl(),
  documentElement: genericEl(),
  createElement: (tag) => (String(tag).toUpperCase() === 'CANVAS' ? makeNapiCanvas() : genericEl()),
  createElementNS: (_ns, tag) => (String(tag).toUpperCase() === 'CANVAS' ? makeNapiCanvas() : genericEl()),
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener() {},
};
globalThis.window = {
  addEventListener() {},
  removeEventListener() {},
  dispatchEvent() {},
  getComputedStyle: () => ({ display: 'block' }),
};
globalThis.HTMLElement = class {};
globalThis.HTMLInputElement = class {};
globalThis.HTMLTextAreaElement = class {};
globalThis.HTMLSelectElement = class {};
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
delete globalThis.ResizeObserver;

const mods = await loadEngineModules();
const container = makeContainer();
const engine = new mods.CanvasEngine(container, W, H);
engine.zoom = 1;
engine.panX = 0;
engine.panY = 0;

// Fixture: white BG + styled Mid + red Top (same shape as edit-scenario).
engine.layers[0].fill('#FFFFFF');
const mid = engine.addLayer('Mid');
mid.ctx.fillStyle = '#22C55E';
mid.ctx.fillRect(10, 10, 58, 28);
mid.opacity = 0.75;
mid.blendMode = 'multiply';
const top = engine.addLayer('Top');
top.ctx.fillStyle = '#EF4444';
top.ctx.fillRect(20, 20, 38, 38);
top.opacity = 1;
top.blendMode = 'source-over';
engine.activeLayerIndex = 2;
engine.history.clear();
engine.commitHistory();
engine.setTool('select');

// Deterministic floating move (short canonical path -> final origin r+6,r+4).
const select = engine.getTool('select');
const rect = selectionRectFor(W);
const down = { x: rect.x + 2, y: rect.y + 2 };
select.selectRegion(engine, { ...rect });
select.onPointerDown(engine, { ...down });
for (const step of MOVE_PATH) select.onPointerMove(engine, { x: down.x + step.dx, y: down.y + step.dy });
select.onPointerUp(engine);

// Give the owner a rich style while the floating is live (the tricky parity case).
top.opacity = 0.55;
top.blendMode = 'multiply';
top.markDirty();
engine.render();

// Build the clean on-screen artwork: display stack + floating-only overlay
// (strip the marching-ants strokes, which are UI and absent from export).
engine.overlayCtx.clearRect(0, 0, W, H);
const floater = select.getFloatingOverlay();
engine.overlayCtx.save();
engine.overlayCtx.globalAlpha = 1;
engine.overlayCtx.globalCompositeOperation = 'source-over';
engine.overlayCtx.drawImage(floater.canvas, floater.x, floater.y);
engine.overlayCtx.restore();

const screen = napi.createCanvas(W, H);
const sctx = screen.getContext('2d');
sctx.drawImage(engine.displayCanvas, 0, 0);
sctx.drawImage(engine.overlayCanvas, 0, 0);
const screenData = sctx.getImageData(0, 0, W, H).data;

const exportCanvas = engine.getCompositeCanvas();
const exportData = exportCanvas.getContext('2d').getImageData(0, 0, W, H).data;

let diffs = 0;
let first = null;
for (let i = 0; i < screenData.length; i += 4) {
  if (screenData[i] !== exportData[i] || screenData[i + 1] !== exportData[i + 1] ||
      screenData[i + 2] !== exportData[i + 2] || screenData[i + 3] !== exportData[i + 3]) {
    diffs++;
    if (!first) first = [i / 4 % W, Math.floor(i / 4 / W), Array.from(screenData.slice(i, i + 4)), Array.from(exportData.slice(i, i + 4))];
  }
}
const px = (data, x, y) => {
  const i = (y * W + x) * 4;
  return [data[i], data[i + 1], data[i + 2], data[i + 3]];
};
const destX = Math.round(floater.x) + 4;
const destY = Math.round(floater.y) + 4;
console.log(`[real-canvas] backend=@napi-rs/canvas Skia ${napi.version ?? ''}`);
console.log(`[real-canvas] floating final origin=(${floater.x},${floater.y}) diffPixels=${diffs} first=${JSON.stringify(first)}`);
console.log(`[real-canvas] dest center (${destX},${destY}) screen=${JSON.stringify(px(screenData, destX, destY))} export=${JSON.stringify(px(exportData, destX, destY))}`);

// Merge parity on a second simple stack (all opaque/normal pair).
const engine2 = new mods.CanvasEngine(makeContainer(), 48, 48);
engine2.layers[0].fill('#FFFFFF');
const lower = engine2.addLayer('Lower');
lower.ctx.fillStyle = '#1D4ED8';
lower.ctx.fillRect(6, 6, 20, 16);
const upper = engine2.addLayer('Upper');
upper.ctx.fillStyle = '#EF4444';
upper.ctx.fillRect(10, 10, 16, 16);
engine2.activeLayerIndex = 2;
engine2.history.clear();
engine2.commitHistory();
engine2.setTool('select');
const sel2 = engine2.getTool('select');
sel2.selectRegion(engine2, { x: 12, y: 12, width: 8, height: 8 });
sel2.onPointerDown(engine2, { x: 14, y: 14 });
for (const step of [{ dx: 1, dy: 0 }, { dx: 3, dy: 1 }, { dx: 5, dy: 3 }]) {
  sel2.onPointerMove(engine2, { x: 14 + step.dx, y: 14 + step.dy });
}
sel2.onPointerUp(engine2);
const before = engine2.getCompositeCanvas().getContext('2d').getImageData(0, 0, 48, 48).data;
engine2.mergeDown();
const after = engine2.getCompositeCanvas().getContext('2d').getImageData(0, 0, 48, 48).data;
let mergeDiffs = 0;
for (let i = 0; i < before.length; i += 4) {
  if (before[i] !== after[i] || before[i + 1] !== after[i + 1] || before[i + 2] !== after[i + 2] || before[i + 3] !== after[i + 3]) mergeDiffs++;
}
console.log(`[real-canvas] mergeDown live-floating parity diffPixels=${mergeDiffs}`);

engine.dispose?.();
engine2.dispose?.();

if (diffs === 0 && mergeDiffs === 0) {
  console.log('[real-canvas] PASS: native Skia backend confirms screen/export/merge pixel parity');
  process.exit(0);
} else {
  console.error('[real-canvas] FAIL: parity mismatches under native backend');
  process.exit(1);
}
