/**
 * Deterministic multi-layer edit workload for the Paint Studio engine.
 *
 * Every round builds the SAME fixture and runs the SAME operation sequence
 * with no randomness in pixels (Layer ids are random but never affect pixel
 * output), returning:
 *   - final canonical pixel hash + raw RGBA (cross-round identity)
 *   - parity violations between the on-screen two-canvas composition and the
 *     canonical export composite at every checkpoint
 *   - composite timing samples
 *   - history snapshot canvas byte accounting
 *
 * Used by tests/composite-parity.test.mjs, tests/stress-repeat.test.mjs and
 * scripts/stress-repeat.mjs.
 */

import {
  PixelCanvas,
  readRgba,
  rgbaHash,
  countPixelDiffs,
  installPixelDom,
  loadEngineModules,
  historyByteStats,
  measureCompositeMs,
} from './pixel-canvas.mjs';

export const DEFAULT_DOC = 48;

// Selection lifted from the red Top layer and its deterministic move path.
export function selectionRectFor(S) {
  const r = Math.max(6, Math.round(S * 0.22));
  return { x: r, y: r, width: 8, height: 8 };
}
export const MOVE_PATH = [
  { dx: 1, dy: 0 },
  { dx: 2, dy: 1 },
  { dx: 3, dy: 1 },
  { dx: 4, dy: 2 },
  { dx: 4, dy: 3 },
  { dx: 5, dy: 3 },
  { dx: 6, dy: 4 },
];

let sharedEnv = null;
let sharedMods = null;

export async function getHarness() {
  if (!sharedEnv) sharedEnv = installPixelDom();
  if (!sharedMods) sharedMods = await loadEngineModules();
  return { env: sharedEnv, ...sharedMods };
}

/**
 * Canonical 3-layer fixture:
 *   L0 Background : opaque white
 *   L1 Mid       : green rect, opacity .75, multiply
 *   L2 Top       : red rect (selection source), normal / opaque
 * Ends with the SelectionTool active and a clean single-entry history tip.
 */
export function buildFixture(harness, { size = DEFAULT_DOC, richStyles = true } = {}) {
  const { env, CanvasEngine } = harness;
  const S = size;
  const container = env.makeContainer(400, 400);
  const engine = new CanvasEngine(container, S, S);
  engine.zoom = 1;
  engine.panX = 0;
  engine.panY = 0;

  const bg = engine.layers[0];
  bg.name = 'Background';
  bg.ctx.fillStyle = '#FFFFFF';
  bg.ctx.fillRect(0, 0, S, S);

  const mid = engine.addLayer('Mid');
  mid.ctx.fillStyle = '#22C55E';
  mid.ctx.fillRect(Math.round(S * 0.1), Math.round(S * 0.1), Math.round(S * 0.6), Math.round(S * 0.3));
  if (richStyles) {
    mid.opacity = 0.75;
    mid.blendMode = 'multiply';
  }

  const top = engine.addLayer('Top');
  top.ctx.fillStyle = '#EF4444';
  top.ctx.fillRect(Math.round(S * 0.2), Math.round(S * 0.2), Math.round(S * 0.4), Math.round(S * 0.4));
  top.opacity = 1;
  top.blendMode = 'source-over';

  engine.activeLayerIndex = 2;
  engine.history.clear();
  engine.commitHistory();
  engine.render();

  engine.setTool('select');
  return engine;
}

/**
 * Reproduce the exact on-screen artwork: display canvas (layer stack) stacked
 * with the overlay canvas (floating selection + UI ants; the pixel shim makes
 * ant strokes no-ops). Returns a fresh RGBA ImageData.
 */
export function readScreenPixels(engine) {
  engine.render();
  const stacked = new PixelCanvas(engine.width, engine.height);
  const ctx = stacked.getContext('2d');
  ctx.drawImage(engine.displayCanvas, 0, 0);
  ctx.drawImage(engine.overlayCanvas, 0, 0);
  return readRgba(stacked);
}

export function readExportPixels(engine) {
  return readRgba(engine.getCompositeCanvas());
}

export function screenExportDiff(engine) {
  const screen = readScreenPixels(engine);
  const exp = readExportPixels(engine);
  const d = countPixelDiffs(screen, exp);
  return { ...d, screenHash: rgbaHash(screen), exportHash: rgbaHash(exp) };
}

export function canonicalHash(engine) {
  return rgbaHash(readExportPixels(engine));
}

/** Drive the real SelectionTool state machine through marquee, lift and move. */
export function performFloatingMove(engine, { rect, movePath = MOVE_PATH, down } = {}) {
  const select = engine.getTool('select');
  engine.setTool('select');
  const r = rect ?? selectionRectFor(engine.width);
  const d = down ?? { x: r.x + 2, y: r.y + 2 };
  select.selectRegion(engine, { ...r });
  select.onPointerDown(engine, { ...d });
  for (const step of movePath) {
    select.onPointerMove(engine, { x: d.x + step.dx, y: d.y + step.dy });
  }
  select.onPointerUp(engine);
  return select;
}

/**
 * Drive one long, continuous drag (pointer stays down) through `steps` real
 * pointer-move events along a deterministic trajectory with decaying
 * oscillation. The trajectory always ends at the canonical endpoint
 * (down + (6,4)), so the final pixels are identical to performFloatingMove's
 * short path while the hot move/overlay path is exercised hundreds of times.
 */
export function driveLongMove(engine, { steps = 200, rect, down } = {}) {
  const select = engine.getTool('select');
  engine.setTool('select');
  const r = rect ?? selectionRectFor(engine.width);
  const d = down ?? { x: r.x + 2, y: r.y + 2 };
  select.selectRegion(engine, { ...r });
  select.onPointerDown(engine, { ...d });
  const n = Math.max(MOVE_PATH.length, Math.floor(steps));
  for (let i = 1; i <= n; i++) {
    const t = i / n;
    // Base displacement matches the canonical short path endpoint (6,4).
    const bx = 6 * t;
    const by = 4 * t;
    // Deterministic decaying wobble (zero at t=1 so the endpoint is exact).
    const decay = 1 - t;
    const wx = Math.round(Math.sin(i * 1.7) * 3 * decay);
    const wy = Math.round(Math.cos(i * 1.3) * 2 * decay);
    select.onPointerMove(engine, { x: d.x + bx + wx, y: d.y + by + wy });
  }
  select.onPointerUp(engine);
  return select;
}

function heapSample() {
  if (typeof globalThis.gc === 'function') {
    try {
      globalThis.gc();
    } catch {
      // gc may be unavailable (no --expose-gc)
    }
  }
  const m = process.memoryUsage();
  return {
    heapUsed: m.heapUsed,
    heapTotal: m.heapTotal,
    rss: m.rss,
    external: m.external,
    arrayBuffers: m.arrayBuffers,
  };
}

/**
 * One complete deterministic edit round on a FRESH engine.
 * Returns metrics + parity violations (never throws).
 */
export async function runEditRound(roundIndex, opts = {}) {
  const { moveSteps = MOVE_PATH.length, size = DEFAULT_DOC, timingRepeats = 21, extraWobble = 0 } = opts;
  const harness = await getHarness();
  const engine = buildFixture(harness, { size });
  const violations = [];
  const note = (stage, diff) => {
    if (diff && diff.count > 0) {
      violations.push({ round: roundIndex, stage, count: diff.count, first: diff.first });
    }
  };

  const heapBefore = heapSample();

  // 1) Floating move (the hot interaction): one continuous deterministic drag
  //    with `moveSteps` real pointer-move events, ending at the canonical
  //    position so every round converges to the same pixels.
  const select = driveLongMove(engine, { steps: moveSteps });

  note('floating-default', screenExportDiff(engine));

  // 2) Visibility / opacity / blend cycle while the floating is live.
  const mid = engine.layers[1];
  const top = engine.layers[2];
  mid.visible = false;
  mid.markDirty();
  engine.render();
  engine.commitHistory();
  note('mid-hidden', screenExportDiff(engine));

  mid.visible = true;
  mid.opacity = 0.4;
  mid.blendMode = 'screen';
  mid.markDirty();
  engine.render();
  engine.commitHistory();
  note('mid-screen-40', screenExportDiff(engine));

  // The floating owner (Top) is itself semi-transparent + blended: the
  // canonical preview and export must still agree pixel-for-pixel because the
  // floating pass is the top identity pass.
  top.opacity = 0.55;
  top.blendMode = 'multiply';
  top.markDirty();
  engine.render();
  engine.commitHistory();
  note('top-multiply-55-floating', screenExportDiff(engine));

  // Restore the fixed final style configuration.
  mid.opacity = 0.75;
  mid.blendMode = 'multiply';
  top.opacity = 1;
  top.blendMode = 'source-over';
  mid.markDirty();
  top.markDirty();
  engine.render();
  engine.commitHistory();

  // 3) Layer add / delete cycle (balanced; active returns to Top).
  const added = engine.addLayer('CycleLayer');
  added.ctx.fillStyle = '#0EA5E9';
  added.ctx.fillRect(0, 0, 6, 6);
  added.markDirty();
  engine.commitHistory();
  engine.deleteLayer(engine.activeLayerIndex);
  note('after-add-delete', screenExportDiff(engine));

  // 4) Commit the floating move into its owner layer (tool-switch semantics).
  select.commitFloating(engine);
  note('after-commit', screenExportDiff(engine));

  // 5) Exercise undo/redo across every committed state and return to tip.
  let undos = 0;
  while (engine.history.canUndo() && undos < 500) {
    engine.undo();
    undos++;
  }
  let redos = 0;
  while (engine.history.canRedo() && redos < 500) {
    engine.redo();
    redos++;
  }

  // 6) Final canonical pixels + timing + memory accounting.
  const finalPixels = readExportPixels(engine);
  const hash = rgbaHash(finalPixels);
  const timing = measureCompositeMs(engine, timingRepeats);
  const hist = historyByteStats(engine);
  const heapAfter = heapSample();

  engine.dispose();

  return {
    round: roundIndex,
    hash,
    width: engine.width,
    height: engine.height,
    layerCount: engine.layers.length,
    undos,
    redos,
    violations,
    timing,
    history: hist,
    heap: { before: heapBefore, after: heapAfter, delta: heapAfter.heapUsed - heapBefore.heapUsed },
    finalData: finalPixels.data,
  };
}

/**
 * Long-session marathon on ONE engine: many move/commit + layer churn +
 * undo/redo cycles. Samples composite timing and history bytes periodically
 * so monotonic slowdown / snapshot-memory growth can be detected.
 */
export async function runMarathon(cycles = 120, sampleEvery = 10, { size = DEFAULT_DOC, timingRepeats = 11 } = {}) {
  const harness = await getHarness();
  const engine = buildFixture(harness, { size });
  const samples = [];
  const violations = [];

  for (let c = 0; c < cycles; c++) {
    const select = engine.getTool('select');
    const ox = 6 + (c % 5);
    const oy = 6 + (c % 4);
    select.selectRegion(engine, { x: ox, y: oy, width: 6, height: 6 });
    select.onPointerDown(engine, { x: ox + 2, y: oy + 2 });
    for (let i = 1; i <= 6; i++) {
      select.onPointerMove(engine, { x: ox + 2 + i, y: oy + 2 + (i % 3) });
    }
    select.onPointerUp(engine);
    if (c % sampleEvery === 0) {
      const d = screenExportDiff(engine);
      if (d.count > 0) violations.push({ cycle: c, stage: 'marathon-floating', count: d.count, first: d.first });
    }
    select.commitFloating(engine);

    const added = engine.addLayer(`C${c}`);
    added.ctx.fillStyle = c % 2 ? '#F59E0B' : '#8B5CF6';
    added.ctx.fillRect(0, 0, 5, 5);
    engine.deleteLayer(engine.activeLayerIndex);

    const mid = engine.layers[1];
    mid.opacity = c % 2 ? 0.5 : 0.8;
    mid.blendMode = c % 2 ? 'screen' : 'multiply';
    mid.markDirty();
    engine.render();
    engine.commitHistory();

    for (let u = 0; u < 3 && engine.history.canUndo(); u++) engine.undo();
    for (let r = 0; r < 3 && engine.history.canRedo(); r++) engine.redo();

    if (c % sampleEvery === sampleEvery - 1 || c === cycles - 1) {
      const t = measureCompositeMs(engine, timingRepeats);
      samples.push({
        cycle: c,
        medianMs: t.medianMs,
        minMs: t.minMs,
        maxMs: t.maxMs,
        history: historyByteStats(engine),
        heapUsed: process.memoryUsage().heapUsed,
      });
    }
  }

  const finalHash = rgbaHash(readExportPixels(engine));
  const hist = historyByteStats(engine);
  engine.dispose();
  return { cycles, samples, violations, finalHash, history: hist };
}

export function linearTrendSlope(values) {
  const n = values.length;
  if (n < 2) return 0;
  const xs = values.map((_, i) => i);
  const meanX = (n - 1) / 2;
  const meanY = values.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - meanX) * (values[i] - meanY);
    den += (xs[i] - meanX) ** 2;
  }
  return den === 0 ? 0 : num / den;
}
