// Multi-round consistency probe for the three CRT usage paths.
// Bundled by probe/run.mjs and executed inside system Chrome via Playwright.
import { CRTRenderer } from '../packages/crt-shader/renderer.js';
import { createRuntime } from '../packages/crt-shader/runtime.js';
import { createWebGLPipeline } from '../packages/crt-shader/webgl.js';
import { CRTPipeline } from '../packages/crt-shader/three-pipeline.js';
import { resolveSettings } from '../packages/crt-shader/input.js';
import * as THREE from 'three';

let ROUNDS = Number(new URLSearchParams(location.search).get('rounds') || 20);
window.__setProbeRounds = r => { if (Number.isFinite(Number(r))) ROUNDS = Number(r); };

// ---- Deterministic 64x48 artwork (mirrors examples/src/pattern.js) ----
function createPattern() {
  const canvas = document.createElement('canvas');
  canvas.width = 64; canvas.height = 48;
  const c = canvas.getContext('2d');
  c.fillStyle = '#000'; c.fillRect(0, 0, 64, 48);
  const colors = ['#ee6c62', '#f4c66a', '#96cb80', '#70bfca', '#809cf0', '#c98bc8'];
  colors.forEach((color, i) => { c.fillStyle = color; c.fillRect(2 + i * 10, 2, 9, 7); });
  for (let y = 12; y < 28; y++) for (let x = 2; x < 30; x++) {
    const lit = x < 16 ? ((x >> 2) + (y >> 2)) % 2 : (x + y) % 2;
    c.fillStyle = lit ? '#dfdfd5' : '#243347';
    c.fillRect(x, y, 1, 1);
  }
  c.fillStyle = '#70bfca';
  for (let y = 0; y < 15; y++) { const half = 7 - Math.abs(7 - y); c.fillRect(44 - half, 12 + y, half * 2 + 1, 1); }
  c.fillStyle = '#ee6c62';
  for (let step = 0; step < 6; step++) c.fillRect(3 + step * 4, 41 - step * 2, 4, 4 + step * 2);
  colors.forEach((color, i) => {
    c.fillStyle = color; c.fillRect(34 + i * 5, 34, 1, 1);
    c.fillRect(34 + i * 5, 40, 3, 3);
  });
  return canvas;
}
const SRC = createPattern();

// ---- GL handle accounting (exact live counts for live contexts) ----
function installHandleMeter() {
  const proto = WebGL2RenderingContext.prototype;
  const buckets = ['texture', 'framebuffer', 'program', 'shader', 'buffer', 'vertexArray', 'sampler', 'renderbuffer'];
  const createMap = {
    texture: 'createTexture', framebuffer: 'createFramebuffer', program: 'createProgram',
    shader: 'createShader', buffer: 'createBuffer', vertexArray: 'createVertexArray',
    sampler: 'createSampler', renderbuffer: 'createRenderbuffer',
  };
  const deleteMap = {
    texture: 'deleteTexture', framebuffer: 'deleteFramebuffer', program: 'deleteProgram',
    shader: 'deleteShader', buffer: 'deleteBuffer', vertexArray: 'deleteVertexArray',
    sampler: 'deleteSampler', renderbuffer: 'deleteRenderbuffer',
  };
  const global = Object.fromEntries(buckets.map(b => [b, { create: 0, delete: 0, live: 0 }]));
  const perCtx = new WeakMap();
  const contexts = [];
  const stateOf = gl => {
    let st = perCtx.get(gl);
    if (!st) { st = { lost: false, live: Object.fromEntries(buckets.map(b => [b, 0])) }; perCtx.set(gl, st); }
    return st;
  };
  for (const b of buckets) {
    const oc = proto[createMap[b]];
    proto[createMap[b]] = function (...args) {
      const r = oc.apply(this, args);
      const st = stateOf(this);
      global[b].create++; global[b].live++; st.live[b]++;
      return r;
    };
    const od = proto[deleteMap[b]];
    proto[deleteMap[b]] = function (...args) {
      const st = stateOf(this);
      if (!st.lost && st.live[b] > 0) { global[b].live--; st.live[b]--; }
      global[b].delete++;
      return od.apply(this, args);
    };
  }
  const origGetContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...args) {
    const gl = origGetContext.call(this, type, ...args);
    if (gl && /^webgl/.test(type)) {
      const rec = { canvas: this, gl, lost: false };
      contexts.push(rec);
      this.addEventListener('webglcontextlost', () => {
        const st = stateOf(gl);
        if (!st.lost) {
          st.lost = true; rec.lost = true;
          for (const b of buckets) { global[b].live -= st.live[b]; st.live[b] = 0; }
        }
      });
      this.addEventListener('webglcontextrestored', () => {
        const st = stateOf(gl);
        st.lost = false; rec.lost = false;
        for (const b of buckets) st.live[b] = 0;
      });
    }
    return gl;
  };
  return {
    global, contexts,
    liveTotal: () => buckets.reduce((sum, b) => sum + global[b].live, 0),
    liveByBucket: () => Object.fromEntries(buckets.map(b => [b, global[b].live])),
    liveContexts: () => contexts.filter(r => !r.lost && !r.gl.isContextLost()).length,
    contextsCreated: () => contexts.length,
  };
}
const Meter = installHandleMeter();

// ---- pixel helpers ----
const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
function read2D(canvas) {
  return new Uint8Array(canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data);
}
function glReadTopDown(gl, fb, w, h) {
  const prev = gl.getParameter(gl.FRAMEBUFFER_BINDING);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  const raw = new Uint8Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
  gl.bindFramebuffer(gl.FRAMEBUFFER, prev);
  const top = new Uint8Array(raw.length), stride = w * 4;
  for (let y = 0; y < h; y++) top.set(raw.subarray(y * stride, (y + 1) * stride), (h - 1 - y) * stride);
  return top;
}
function threeReadTopDown(renderer, rt) {
  const raw = new Uint8Array(rt.width * rt.height * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, rt.width, rt.height, raw);
  const top = new Uint8Array(raw.length), stride = rt.width * 4;
  for (let y = 0; y < rt.height; y++) top.set(raw.subarray(y * stride, (y + 1) * stride), (rt.height - 1 - y) * stride);
  return top;
}
function diff(a, b) {
  let max = 0, changed = 0, first = -1;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    if (a[i] !== b[i]) { changed++; if (first < 0) first = i; if (Math.abs(a[i] - b[i]) > max) max = Math.abs(a[i] - b[i]); }
  }
  return { max, changed, first };
}
function nonBlank(data, w, h) {
  let lit = 0, distinct = new Set();
  for (let i = 0; i < data.length; i += 4) { const v = data[i]; if (v > 24 || data[i + 1] > 24 || data[i + 2] > 24) lit++; distinct.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]); }
  return { litRatio: lit / (w * h), colors: distinct.size };
}

// ---- matrix definition: 3 parameter combos x 2 crops x 2 output sizes = 12 ----
const PARAMS = [
  { id: 'P1', ov: { exposure: 1.18, beam: 0.31 } },
  { id: 'P2', ov: { spread: 0.72, bleed: 0.55, gamma: 1.35, mask: 0.22, cameraBlur: 0.04 } },
  { id: 'P3', ov: { exposure: 0.92, focus: 0.12, glow: 0.14, redGain: 1.08, blueGain: 0.94, maskPitch: 0.12 } },
];
const CROPS = [
  { id: 'K1', view: { origin: [6, 4], size: [44, 32] } },
  { id: 'K2', view: { origin: [14, 8], size: [24, 20] } },
];
const SIZES = [
  { id: 'S0', w: 160, h: 120 },
  { id: 'S1', w: 96, h: 72 },
];
// Interleaved order so consecutive cells change params/crop/size (maximizes stale-state risk).
const ORDER = [
  ['P1', 'K1', 'S0'], ['P2', 'K2', 'S1'], ['P3', 'K1', 'S1'], ['P1', 'K2', 'S0'],
  ['P2', 'K1', 'S0'], ['P3', 'K2', 'S0'], ['P1', 'K1', 'S1'], ['P2', 'K2', 'S0'],
  ['P3', 'K1', 'S0'], ['P1', 'K2', 'S1'], ['P2', 'K1', 'S1'], ['P3', 'K2', 'S1'],
];
const PMAP = Object.fromEntries(PARAMS.map(p => [p.id, p]));
const KMAP = Object.fromEntries(CROPS.map(k => [k.id, k]));
const SMAP = Object.fromEntries(SIZES.map(s => [s.id, s]));
const CELLS = ORDER.map(([p, k, s], i) => {
  const P = PMAP[p], K = KMAP[k], S = SMAP[s];
  return { id: `${p}-${k}-${s}`, index: i, p, k, s, w: S.w, h: S.h, view: K.view, ov: P.ov, state: resolveSettings('reference', P.ov) };
});
// Three-path cells replace the crop dimension with input-resolution switching.
const THREE_RES = [32, 48, 'auto', 24, 32, 48, 24, 'auto', 48, 32, 'auto', 24];
const THREE_CELLS = ORDER.map(([p, , s], i) => {
  const S = SMAP[s];
  return { id: `T-${p}-${s}-R${THREE_RES[i]}`, p, s, w: S.w, h: S.h, res: THREE_RES[i], ov: PMAP[p].ov };
});

const checks = [];
function check(id, name, ok, detail) { checks.push({ id, name, ok: !!ok, detail: detail === undefined ? null : detail }); if (!ok) console.error('PROBE CHECK FAILED', id, name, detail); }
const mismatchLog = [];
function recordMismatch(pathName, round, cellId, d, extra) {
  mismatchLog.push({ path: pathName, round, cell: cellId, max: d.max, changed: d.changed, first: d.first, ...(extra || {}) });
}

function snapshotStats(stats) {
  return {
    renders: stats.renders, drawCalls: stats.drawCalls, cacheHits: stats.cacheHits,
    sourceUploads: stats.sourceUploads, targetAllocations: stats.targetAllocations,
    targetBytes: stats.targetBytes ?? null, sourceBytes: stats.sourceBytes ?? null, cacheBytes: stats.cacheBytes ?? null,
    targets: stats.targets ?? null, stageDraws: stats.stageDraws ? [...stats.stageDraws] : null,
  };
}

// ============ Path 1: image / CRTRenderer (the CRTImage + runtime engine) ============
async function probeImage(report) {
  const seq = new CRTRenderer();
  const out = document.createElement('canvas');
  const cold = new CRTRenderer({ cacheBytes: 0 });
  const coldOut = document.createElement('canvas');
  const coldFrames = {};
  // Cold, fully-recomputed reference per unique cell (previous cleared every time).
  for (const cell of CELLS) {
    cold.previous = null;
    cold.render(SRC, coldOut, cell.state, { width: cell.w, height: cell.h, view: cell.view, sourceVersion: 1 });
    coldFrames[cell.id] = read2D(coldOut);
  }
  const series = [];
  for (let round = 1; round <= ROUNDS; round++) {
    for (const cell of CELLS) {
      seq.render(SRC, out, cell.state, { width: cell.w, height: cell.h, view: cell.view, sourceVersion: 1 });
      const actual = read2D(out);
      const d = diff(actual, coldFrames[cell.id]);
      if (d.max !== 0) recordMismatch('image', round, cell.id, d);
    }
    series.push({ round, ...snapshotStats(seq.stats), handles: Meter.liveByBucket(), liveContexts: Meter.liveContexts() });
  }
  report.image = { stats: seq.stats, series, mismatches: mismatchLog.filter(m => m.path === 'image').length };

  // A6: identical hot cell repeated -> output cache hit, zero new uploads/allocs/draws.
  const cell0 = CELLS[0];
  const b = seq.stats;
  seq.render(SRC, out, cell0.state, { width: cell0.w, height: cell0.h, view: cell0.view, sourceVersion: 1 });
  seq.render(SRC, out, cell0.state, { width: cell0.w, height: cell0.h, view: cell0.view, sourceVersion: 1 });
  const a = seq.stats;
  check('A6-image-hot-repeat', 'image hot repeat only hits output cache',
    a.cacheHits - b.cacheHits === 2 && a.sourceUploads === b.sourceUploads && a.targetAllocations === b.targetAllocations && a.drawCalls === b.drawCalls,
    { hits: a.cacheHits - b.cacheHits, uploads: a.sourceUploads - b.sourceUploads, allocs: a.targetAllocations - b.targetAllocations, draws: a.drawCalls - b.drawCalls });

  // Stage-level reuse with the output cache disabled: consecutive identical cell skips all stages.
  const noCache = new CRTRenderer({ cacheBytes: 0 });
  const ncOut = document.createElement('canvas');
  noCache.render(SRC, ncOut, cell0.state, { width: cell0.w, height: cell0.h, view: cell0.view, sourceVersion: 7 });
  const n1 = noCache.stats;
  noCache.render(SRC, ncOut, cell0.state, { width: cell0.w, height: cell0.h, view: cell0.view, sourceVersion: 7 });
  const n2 = noCache.stats;
  const ncPixels = read2D(ncOut);
  const ncDiff = diff(ncPixels, coldFrames[cell0.id]);
  check('A6-image-stage-reuse', 'cacheBytes:0 repeat reuses stages without upload/alloc/draw and stays pixel-correct',
    n2.drawCalls === n1.drawCalls && n2.sourceUploads === n1.sourceUploads && n2.targetAllocations === n1.targetAllocations && ncDiff.max === 0,
    { drawDelta: n2.drawCalls - n1.drawCalls, uploadDelta: n2.sourceUploads - n1.sourceUploads, allocDelta: n2.targetAllocations - n1.targetAllocations, pixelMax: ncDiff.max });

  // A2: unversioned mutable canvas always re-uploads and refreshes; mutation is visible.
  const unv = new CRTRenderer({ cacheBytes: 0 });
  const unvOut = document.createElement('canvas');
  const mut = createPattern();
  const ub0 = unv.stats.sourceUploads, ud0 = unv.stats.drawCalls;
  unv.render(mut, unvOut, CELLS[0].state, { width: 160, height: 120, view: CELLS[0].view, sourceVersion: undefined });
  const ub1 = unv.stats.sourceUploads, ud1 = unv.stats.drawCalls;
  unv.render(mut, unvOut, CELLS[0].state, { width: 160, height: 120, view: CELLS[0].view, sourceVersion: undefined });
  const ub2 = unv.stats.sourceUploads, ud2 = unv.stats.drawCalls;
  check('A2-image-unversioned-refresh', 'unversioned input uploads and draws every time',
    ub1 - ub0 === 1 && ub2 - ub1 === 1 && ud1 - ud0 === 3 && ud2 - ud1 === 3,
    { uploadDeltas: [ub1 - ub0, ub2 - ub1], drawDeltas: [ud1 - ud0, ud2 - ud1] });
  const beforePaint = read2D(unvOut);
  const mctx = mut.getContext('2d');
  mctx.fillStyle = '#ff00ff'; mctx.fillRect(0, 0, 64, 48);
  mctx.fillStyle = '#00ffff'; mctx.fillRect(10, 10, 20, 20);
  unv.render(mut, unvOut, CELLS[0].state, { width: 160, height: 120, view: CELLS[0].view, sourceVersion: undefined });
  const afterPaint = read2D(unvOut);
  const paintDiff = diff(beforePaint, afterPaint);
  check('A2-image-mutation-visible', 'repainted unversioned canvas produces a new frame', paintDiff.changed > 1000, { changed: paintDiff.changed, max: paintDiff.max });

  // Churn with output cache disabled across the whole matrix: stage planner must never serve stale frames.
  let churnMismatches = 0; const churnDetails = [];
  for (let round = 0; round < 3; round++) {
    for (const cell of CELLS) {
      noCache.render(SRC, ncOut, cell.state, { width: cell.w, height: cell.h, view: cell.view, sourceVersion: 1 });
      const d = diff(read2D(ncOut), coldFrames[cell.id]);
      if (d.max !== 0) { churnMismatches++; if (churnDetails.length < 5) churnDetails.push({ round, cell: cell.id, ...d }); }
    }
  }
  check('A1-image-churn-nocache', '240 cache-disabled sequential renders match cold frames', churnMismatches === 0, { churnMismatches, churnDetails });

  // Resource growth across the 20-round series: live GL handles and live bytes stable after warmup.
  const tail = series.slice(-Math.min(8, series.length));
  const hTex = tail.map(s => s.handles.texture), hFb = tail.map(s => s.handles.framebuffer);
  const hProg = tail.map(s => s.handles.program), hVao = tail.map(s => s.handles.vertexArray);
  const spread = arr => Math.max(...arr) - Math.min(...arr);
  check('A5-image-handle-stable', 'image path live GL handles do not grow over 20 rounds',
    spread(hTex) <= 2 && spread(hFb) <= 2 && spread(hProg) === 0 && spread(hVao) === 0,
    { textureRange: [Math.min(...hTex), Math.max(...hTex)], fbRange: [Math.min(...hFb), Math.max(...hFb)], program: hProg[0], vao: hVao[0] });
  const allocRoundDeltas = [];
  for (let i = 1; i < series.length; i++) allocRoundDeltas.push(series[i].targetAllocations - series[i - 1].targetAllocations);
  report.image.allocRoundDeltas = allocRoundDeltas;
  report.image.finalStats = series.at(-1);

  seq.dispose(); cold.dispose(); noCache.dispose(); unv.dispose();
}

// ============ Path 2: borrowed external WebGL texture / createWebGLPipeline ============
async function probeWebGL(report) {
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error('WebGL2 unavailable for texture path');
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, SRC);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.generateMipmap(gl.TEXTURE_2D);

  const seq = createWebGLPipeline(gl);
  const cold = createWebGLPipeline(gl);
  const coldFrames = {};
  for (const cell of CELLS) {
    cold.invalidate();
    const f = cold.render({ texture: tex, sourceWidth: 64, sourceHeight: 48, width: cell.w, height: cell.h, view: cell.view, sourceVersion: 1, preset: 'reference', settings: cell.ov });
    coldFrames[cell.id] = glReadTopDown(gl, f.framebuffer, f.width, f.height);
  }
  const series = [];
  for (let round = 1; round <= ROUNDS; round++) {
    for (const cell of CELLS) {
      const f = seq.render({ texture: tex, sourceWidth: 64, sourceHeight: 48, width: cell.w, height: cell.h, view: cell.view, sourceVersion: 1, preset: 'reference', settings: cell.ov });
      const actual = glReadTopDown(gl, f.framebuffer, f.width, f.height);
      const d = diff(actual, coldFrames[cell.id]);
      if (d.max !== 0) recordMismatch('webgl', round, cell.id, d);
    }
    series.push({ round, ...snapshotStats(seq.stats), handles: Meter.liveByBucket() });
  }
  report.webgl = { stats: seq.stats, series, mismatches: mismatchLog.filter(m => m.path === 'webgl').length };

  // A6 repeat identical cell -> plan fully reusable -> cacheHits, no draws/allocs.
  const cell0 = CELLS[0];
  const args0 = { texture: tex, sourceWidth: 64, sourceHeight: 48, width: cell0.w, height: cell0.h, view: cell0.view, sourceVersion: 1, preset: 'reference', settings: cell0.ov };
  seq.render(args0); // settle to the cell
  const b = seq.stats;
  for (let i = 0; i < 4; i++) seq.render(args0);
  const a = seq.stats;
  check('A6-webgl-repeat-hit', 'borrowed-texture identical repeat returns cached output with no draws/allocs',
    a.cacheHits - b.cacheHits === 4 && a.drawCalls === b.drawCalls && a.targetAllocations === b.targetAllocations,
    { hits: a.cacheHits - b.cacheHits, drawDelta: a.drawCalls - b.drawCalls, allocDelta: a.targetAllocations - b.targetAllocations });

  // Version bump reruns all stages; unversioned always refreshes (6 draws for two calls).
  const dv = seq.stats.drawCalls;
  seq.render({ ...args0, sourceVersion: 2 });
  check('A1-webgl-version-bump', 'texture sourceVersion change reruns all three stages', seq.stats.drawCalls - dv === 3, { delta: seq.stats.drawCalls - dv });
  const du = seq.stats.drawCalls;
  seq.render({ ...args0, sourceVersion: undefined });
  seq.render({ ...args0, sourceVersion: undefined });
  check('A2-webgl-unversioned', 'unversioned texture renders always run all stages', seq.stats.drawCalls - du === 6, { delta: seq.stats.drawCalls - du });

  // Live handle stability across rounds (resize reallocates targets but old handles are deleted).
  const tail = series.slice(-Math.min(8, series.length));
  const hTex = tail.map(s => s.handles.texture), hFb = tail.map(s => s.handles.framebuffer);
  check('A5-webgl-handle-stable', 'borrowed-texture path live handles stable across 20 rounds',
    Math.max(...hTex) - Math.min(...hTex) <= 3 && Math.max(...hFb) - Math.min(...hFb) <= 3,
    { textureRange: [Math.min(...hTex), Math.max(...hTex)], fbRange: [Math.min(...hFb), Math.max(...hFb)] });
  report.webgl.finalStats = series.at(-1);

  // A4: context loss -> stale pipeline rejects; restore -> caller re-uploads; fresh pipeline reproduces frame.
  const preLoss = seq.render(args0);
  const preLossFrame = glReadTopDown(gl, preLoss.framebuffer, preLoss.width, preLoss.height);
  const ext = gl.getExtension('WEBGL_lose_context');
  const lostP = new Promise(res => canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); res(); }, { once: true }));
  ext.loseContext();
  await lostP; await frame();
  let staleRejected = false, staleMsg = '';
  try { seq.render(args0); } catch (e) { staleRejected = /recreate|lost/i.test(e.message); staleMsg = e.message; }
  check('A4-webgl-stale-rejects', 'pre-loss borrowed pipeline stays invalid after context loss', staleRejected, { staleMsg });
  seq.dispose(); cold.dispose();
  const restoredP = new Promise(res => canvas.addEventListener('webglcontextrestored', res, { once: true }));
  ext.restoreContext();
  await restoredP; await frame();
  const tex2 = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex2);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, SRC);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  const rec = createWebGLPipeline(gl);
  const recFrame = rec.render({ ...args0, texture: tex2 });
  const recPixels = glReadTopDown(gl, recFrame.framebuffer, recFrame.width, recFrame.height);
  const rd = diff(recPixels, preLossFrame);
  check('A4-webgl-restore-parity', 'restored context + fresh pipeline reproduces pre-loss frame exactly', rd.max === 0, rd);
  report.webgl.recovery = { staleRejected, restoreDiff: rd, liveContextsAfter: Meter.liveContexts() };
  rec.dispose(); gl.deleteTexture(tex2);
}

// ============ Path 3: Three.js scene / CRTPipeline with resolution switching ============
function makeSceneTarget(renderer) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);
  const camera = new THREE.OrthographicCamera(-4 / 3, 4 / 3, 1, -1, 0.1, 10);
  camera.position.z = 2;
  const texture = new THREE.CanvasTexture(SRC);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = texture.magFilter = THREE.NearestFilter;
  texture.generateMipmaps = false;
  const geometry = new THREE.PlaneGeometry(8 / 3, 2);
  const material = new THREE.MeshBasicMaterial({ map: texture });
  scene.add(new THREE.Mesh(geometry, material));
  const rt = new THREE.WebGLRenderTarget(64, 48, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false, generateMipmaps: false });
  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 1);
  renderer.clear();
  renderer.render(scene, camera);
  renderer.setRenderTarget(null);
  return { rt, scene, camera, geometry, material, texture };
}

function assertThreeSizes(pipe, cell) {
  const issues = [];
  const inputSize = pipe.inputSize;
  const prepKeys = [...pipe.targets.keys()].filter(k => k.startsWith('prepare-'))
    .map(k => Number(k.slice(8))).sort((a, b) => a - b);
  const lastLevel = prepKeys.at(-1);
  if (lastLevel === undefined) issues.push('no prepare target');
  else {
    const last = pipe.targets.get(`prepare-${lastLevel}`);
    if (last.width !== inputSize.width || last.height !== inputSize.height)
      issues.push(`prepare last ${last.width}x${last.height} != inputSize ${inputSize.width}x${inputSize.height}`);
    if (pipe.prepared && pipe.prepared !== last.texture) issues.push('pipe.prepared is not the last prepare texture');
  }
  const hor = pipe.targets.get('horizontal');
  const ver = pipe.targets.get('vertical');
  if (!hor || hor.width !== cell.w || hor.height !== inputSize.height) issues.push(`horizontal ${hor?.width}x${hor?.height} != ${cell.w}x${inputSize.height}`);
  if (!ver || ver.width !== cell.w || ver.height !== cell.h) issues.push(`vertical ${ver?.width}x${ver?.height} != ${cell.w}x${cell.h}`);
  const st = pipe.stats;
  if (st.outputSize.width !== cell.w || st.outputSize.height !== cell.h) issues.push(`stats.outputSize ${st.outputSize.width}x${st.outputSize.height} != ${cell.w}x${cell.h}`);
  return issues;
}

async function probeThree(report) {
  const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(384, 288, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  document.body.appendChild(renderer.domElement);
  const content = makeSceneTarget(renderer);
  const seq = new CRTPipeline({ sourceVersion: 1 });
  const cold = new CRTPipeline({ sourceVersion: 1 });
  const outA = new THREE.WebGLRenderTarget(160, 120, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false, generateMipmaps: false });
  const outB = new THREE.WebGLRenderTarget(96, 72, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false, generateMipmaps: false });
  const outFor = cell => cell.w === 160 ? outA : outB;

  const coldFrames = {};
  const sizeIssuesCold = [];
  for (const cell of THREE_CELLS) {
    cold.setOptions({ sourceVersion: 1, preset: 'reference', inputResolution: cell.res, ...cell.ov });
    cold.previous = null; cold.prepared = null;
    cold.render(renderer, content.rt, outFor(cell), { linearInput: false, linearOutput: false });
    const issues = assertThreeSizes(cold, cell);
    if (issues.length) sizeIssuesCold.push({ cell: cell.id, issues });
    coldFrames[cell.id] = threeReadTopDown(renderer, outFor(cell));
  }
  check('A3-three-size-consistency-cold', 'cold three runs keep prepare/rebuild sizes matched', sizeIssuesCold.length === 0, sizeIssuesCold.slice(0, 5));

  const series = [];
  const sizeIssuesSeq = [];
  const blankChecks = [];
  for (let round = 1; round <= ROUNDS; round++) {
    for (const cell of THREE_CELLS) {
      seq.setOptions({ sourceVersion: 1, preset: 'reference', inputResolution: cell.res, ...cell.ov });
      seq.render(renderer, content.rt, outFor(cell), { linearInput: false, linearOutput: false });
      const issues = assertThreeSizes(seq, cell);
      if (issues.length) sizeIssuesSeq.push({ round, cell: cell.id, issues });
      const actual = threeReadTopDown(renderer, outFor(cell));
      const d = diff(actual, coldFrames[cell.id]);
      if (d.max !== 0) recordMismatch('three', round, cell.id, d);
      const nb = nonBlank(actual, cell.w, cell.h);
      if (nb.litRatio < 0.05 || nb.colors < 8) blankChecks.push({ round, cell: cell.id, ...nb });
    }
    series.push({ round, ...snapshotStats(seq.stats), handles: Meter.liveByBucket() });
  }
  report.three = { stats: seq.stats, series, mismatches: mismatchLog.filter(m => m.path === 'three').length, sizeIssues: sizeIssuesSeq.length, blankChecks: blankChecks.length };
  check('A3-three-size-consistency-seq', '20-round three switching keeps prepare/rebuild sizes identical', sizeIssuesSeq.length === 0, sizeIssuesSeq.slice(0, 5));
  check('A3-three-nonblank', 'every switched three frame is complete and tonal (no black/partial frame)', blankChecks.length === 0, blankChecks.slice(0, 5));

  // A6 repeat identical three cell. Two contracts:
  //  - linearOutput:false -> stage 2 always repaints the caller-owned (possibly cleared) output;
  //    preparation and stages 0/1 are reused, no target object allocation.
  //  - linearOutput:true  -> stage 2 renders into the CRT-owned persistent encoded-output target,
  //    so a second identical call skips all three CRT stages (only the decode copy still runs).
  const tc = THREE_CELLS[0];
  const opt = { sourceVersion: 1, preset: 'reference', inputResolution: tc.res, ...tc.ov };
  seq.setOptions(opt);
  seq.render(renderer, content.rt, outFor(tc), {});
  const b = seq.stats;
  seq.setOptions(opt);
  seq.render(renderer, content.rt, outFor(tc), {});
  const a = seq.stats;
  check('A6-three-repeat-borrowed-output', 'three repeat with borrowed output reuses prep+stages0/1 and repaints optics',
    a.stageDraws[0] === b.stageDraws[0] && a.stageDraws[1] === b.stageDraws[1] && a.stageDraws[2] - b.stageDraws[2] === 1 &&
    a.targetAllocations === b.targetAllocations && a.targets === b.targets,
    { stageDelta: a.stageDraws.map((v, i) => v - b.stageDraws[i]), allocDelta: a.targetAllocations - b.targetAllocations, targets: a.targets });
  const linOut = new THREE.WebGLRenderTarget(tc.w, tc.h, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  seq.setOptions(opt);
  seq.render(renderer, content.rt, linOut, { linearOutput: true });
  const lb = seq.stats;
  seq.setOptions(opt);
  seq.render(renderer, content.rt, linOut, { linearOutput: true });
  const la = seq.stats;
  check('A6-three-repeat-persistent-output', 'three repeat with CRT-owned output skips all CRT stages and allocates nothing',
    la.stageDraws.every((v, i) => v === lb.stageDraws[i]) && la.targetAllocations === lb.targetAllocations,
    { stageDelta: la.stageDraws.map((v, i) => v - lb.stageDraws[i]), allocDelta: la.targetAllocations - lb.targetAllocations });
  linOut.dispose();

  // Resolution switch must recompute preparation and stay pixel-correct after returning to a prior resolution.
  const rA = THREE_CELLS[0]; // res 32
  const rB = THREE_CELLS[1]; // res 48
  seq.setOptions({ sourceVersion: 'res-switch', preset: 'reference', inputResolution: rA.res });
  seq.render(renderer, content.rt, outA, {}); const fA = threeReadTopDown(renderer, outA);
  seq.setOptions({ sourceVersion: 'res-switch', preset: 'reference', inputResolution: rB.res });
  seq.render(renderer, content.rt, outA, {}); const fB = threeReadTopDown(renderer, outA);
  seq.setOptions({ sourceVersion: 'res-switch', preset: 'reference', inputResolution: rA.res });
  seq.render(renderer, content.rt, outA, {}); const fA2 = threeReadTopDown(renderer, outA);
  check('A3-three-resolution-return', 'returning to a prior resolution reproduces its frame; switching changes prepared input',
    diff(fA, fA2).max === 0 && diff(fA, fB).changed > 100,
    { returnMax: diff(fA, fA2).max, switchChanged: diff(fA, fB).changed });

  const tail = series.slice(-Math.min(8, series.length));
  const hTex = tail.map(s => s.handles.texture), hFb = tail.map(s => s.handles.framebuffer), hProg = tail.map(s => s.handles.program);
  check('A5-three-handle-stable', 'three path live GL handles stable across 20 resolution/size rounds',
    Math.max(...hTex) - Math.min(...hTex) <= 4 && Math.max(...hFb) - Math.min(...hFb) <= 4 && Math.max(...hProg) - Math.min(...hProg) === 0,
    { textureRange: [Math.min(...hTex), Math.max(...hTex)], fbRange: [Math.min(...hFb), Math.max(...hFb)], program: hProg[0] });
  report.three.finalStats = series.at(-1);

  // A4: dedicated Three renderer + pipeline, exact upstream recovery contract.
  const lossRenderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
  lossRenderer.setPixelRatio(1);
  const lossPipe = new CRTPipeline({ sourceVersion: 1, inputResolution: 32 });
  const lInput = new THREE.WebGLRenderTarget(64, 48, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  const lOutput = new THREE.WebGLRenderTarget(160, 120, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  lossRenderer.setRenderTarget(lInput); lossRenderer.setClearColor(0x3894e0, 1); lossRenderer.clear();
  lossRenderer.render(new THREE.Scene(), new THREE.OrthographicCamera()); // no-op-ish; clear already fills
  lossPipe.render(lossRenderer, lInput, lOutput);
  const expectedLoss = threeReadTopDown(lossRenderer, lOutput);
  const gl3 = lossRenderer.getContext();
  const lossCanvas = lossRenderer.domElement;
  const lossExt = gl3.getExtension('WEBGL_lose_context');
  const lostP = new Promise(res => lossCanvas.addEventListener('webglcontextlost', e => { e.preventDefault(); res(); }, { once: true }));
  const restoredP = new Promise(res => lossCanvas.addEventListener('webglcontextrestored', res, { once: true }));
  lossExt.loseContext();
  try { lossPipe.render(lossRenderer, lInput, lOutput); } catch { /* loss may interrupt */ }
  await lostP; await frame();
  try { lossPipe.render(lossRenderer, lInput, lOutput); } catch { /* early-return contract */ }
  const released = lossPipe.previous === null && lossPipe.stats.targets === 0;
  check('A4-three-loss-releases', 'three pipeline drops reuse state and owned targets on context loss', released,
    { previous: lossPipe.previous, targets: lossPipe.stats.targets });
  lInput.dispose(); lOutput.dispose();
  await frame();
  lossExt.restoreContext();
  await restoredP; await frame();
  // Host recreates its own targets after restoration.
  const lInput2 = new THREE.WebGLRenderTarget(64, 48, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  const lOutput2 = new THREE.WebGLRenderTarget(160, 120, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  lossRenderer.setRenderTarget(lInput2); lossRenderer.setClearColor(0x3894e0, 1); lossRenderer.clear();
  const beforeDraws = lossPipe.stats.stageDraws.slice();
  lossPipe.render(lossRenderer, lInput2, lOutput2);
  const afterDraws = lossPipe.stats.stageDraws;
  const drewAll = afterDraws.every((v, i) => v - beforeDraws[i] === 1);
  const recovered = threeReadTopDown(lossRenderer, lOutput2);
  const ld = diff(recovered, expectedLoss);
  check('A4-three-restore-parity', 'three pipeline fully reconstructs after restore and matches pre-loss frame', drewAll && ld.max === 0, { drewAll, stageDeltas: afterDraws.map((v, i) => v - beforeDraws[i]), diff: ld });
  report.three.recovery = { released, drewAll, restoreDiff: ld };
  lossPipe.dispose(); lInput2.dispose(); lOutput2.dispose(); lossRenderer.dispose();

  seq.dispose(); cold.dispose(); outA.dispose(); outB.dispose(); content.rt.dispose();
  content.geometry.dispose(); content.material.dispose(); content.texture.dispose(); renderer.dispose();
}

// ============ A4 image path via the product runtime (shared renderer auto-recreate) ============
async function probeRuntimeRecovery(report) {
  const rt = createRuntime({});
  const out = document.createElement('canvas');
  const request = { source: SRC, output: out, width: 160, height: 120, sourceVersion: 1 };
  await rt.render(request);
  const p0 = read2D(out);
  const cycles = [];
  for (let c = 0; c < 3; c++) {
    const rec = Meter.contexts.at(-1);
    // The runtime's renderer canvas is the newest webgl context created after runtime init.
    const gl = rec.gl, canvas = rec.canvas;
    const lostP = new Promise(res => canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); res(); }, { once: true }));
    gl.getExtension('WEBGL_lose_context').loseContext();
    await lostP; await frame();
    const contextsAfterLoss = rt.stats.contexts;
    await rt.render({ ...request, settings: { exposure: 1.1 } });
    await rt.render(request);
    const p = read2D(out);
    const d = diff(p, p0);
    cycles.push({ cycle: c + 1, contextsAfterLoss, parityMax: d.max, handles: Meter.liveByBucket(), liveContexts: Meter.liveContexts() });
    check(`A4-runtime-cycle-${c + 1}`, `runtime loss/recovery cycle ${c + 1} reproduces the base frame`, d.max === 0 && contextsAfterLoss === 0, { parityMax: d.max, contextsAfterLoss });
  }
  check('A4-runtime-context-count', 'runtime reports exactly one live context after recovery cycles', rt.stats.contexts === 1, { contexts: rt.stats.contexts });
  report.runtimeRecovery = { cycles, finalStats: rt.stats };
  rt.dispose();
}

window.__probeReady = true;
window.runProbe = async (overrideRounds) => {
  if (Number.isFinite(Number(overrideRounds))) ROUNDS = Number(overrideRounds);
  const report = { startedAt: new Date().toISOString(), rounds: ROUNDS, checks, mismatchLog, meter: Meter.liveByBucket(), liveContextsStart: Meter.liveContexts() };
  try {
    await probeImage(report);
    await probeWebGL(report);
    await probeThree(report);
    await probeRuntimeRecovery(report);
  } catch (error) {
    report.fatal = { message: error?.message, stack: String(error?.stack || error).slice(0, 4000) };
  }
  report.checks = checks;
  report.mismatchSummary = {
    image: mismatchLog.filter(m => m.path === 'image').length,
    webgl: mismatchLog.filter(m => m.path === 'webgl').length,
    three: mismatchLog.filter(m => m.path === 'three').length,
  };
  report.meterEnd = Meter.liveByBucket();
  report.liveContextsEnd = Meter.liveContexts();
  report.contextsCreated = Meter.contextsCreated();
  report.allPassed = !report.fatal && checks.every(c => c.ok) && Object.values(report.mismatchSummary).every(n => n === 0);
  return report;
};
