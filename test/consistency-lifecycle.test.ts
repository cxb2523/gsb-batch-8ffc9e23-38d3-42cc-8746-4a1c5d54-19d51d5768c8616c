/**
 * Regression probes for the overlay consistency contract (task A1-A6):
 *  A1 label rewrite re-measures the box / cut polygon; multiline and repeated
 *     zoom rounds leave the geometry identical (no accumulated drift).
 *  A2 hidden drawings build no scene and take no pointer hit; re-show restores
 *     geometry and z-order and is clickable again.
 *  A3 after many zoom/pan rounds the trusted pointer chain selects exactly the
 *     drawing whose scene is painted at the clicked point.
 *  A4/A6 the canvas image loader repaints on async load while alive and its
 *     callbacks / cache are released on destroy; a rebuilt chart behaves first.
 *  A5 caches stay bounded across rounds (the timing budget is probed in a real
 *     browser by probe/scripts/probe.mjs; here we lock the structural cost).
 *
 * The suite runs in the default node environment with deterministic canvas
 * measure / 2d context / Image mocks (no jsdom dependency).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Time } from "lightweight-charts";
import {
  DrawingManager,
  createCanvasImageLoader,
  defaultStyleFor,
  drawScene,
  sceneOf,
  cacheImage,
  type CanvasImageLoader,
  type Coords,
  type Drawing,
  type SceneItem,
} from "../src";
import { FakeTarget, ptr } from "./pointer-harness";

/* ── deterministic canvas measurement ───────────────────────────────────── */
function makeMeasureContext() {
  const widthFor = (text: string, fs: number, bold: boolean) => {
    // Approximate Arial/YaHei advances: CJK ~= fs, latin ~= 0.55fs, spaces .25fs.
    let w = 0;
    for (const ch of text) {
      if (ch === " ") w += fs * 0.25;
      else if (ch.charCodeAt(0) > 0x2e7f) w += fs * (bold ? 1.05 : 1);
      else w += fs * (bold ? 0.62 : 0.55);
    }
    return w;
  };
  const ctx = {
    font: "",
    measureText: (text: string) => ({ width: widthFor(text, Number((/(\d+(?:\.\d+)?)px/.exec(ctx.font)?.[1] ?? 14)), /bold/.test(ctx.font)) }),
  } as unknown as CanvasRenderingContext2D;
  return { ctx, widthFor };
}

const measure = makeMeasureContext();

class Path2DMock {
  ops: string[] = [];
  rect(...a: number[]) { this.ops.push(`rect(${a.join(",")})`); }
  moveTo(x: number, y: number) { this.ops.push(`moveTo(${x},${y})`); }
  lineTo(x: number, y: number) { this.ops.push(`lineTo(${x},${y})`); }
  closePath() { this.ops.push("closePath"); }
  arc(...a: number[]) { this.ops.push(`arc(${a.join(",")})`); }
  ellipse(...a: number[]) { this.ops.push(`ellipse(${a.join(",")})`); }
  addPath() { /* no-op */ }
}

function installDomMocks() {
  const documentMock = {
    body: {},
    createElement: (tag: string) => {
      if (tag === "canvas") {
        return { width: 800, height: 500, getContext: () => measure.ctx };
      }
      return { getContext: () => null };
    },
    addEventListener() {},
    removeEventListener() {},
  };
  vi.stubGlobal("document", documentMock);
  vi.stubGlobal("getComputedStyle", () => ({ fontFamily: "sans-serif" }));
  vi.stubGlobal("Path2D", Path2DMock);
  return documentMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

/* ── coordinates (linear, mutable zoom) ──────────────────────────────────── */
const W = 800;
const H = 500;
const T0 = Date.UTC(2026, 0, 5) / 1000;
const DAY = 86400;
const SP = 10; // px per bar at scale 1
function makeCoords(view: { sx: number; ox: number; sy: number; oy: number } = { sx: 1, ox: 0, sy: 1, oy: 0 }): Coords {
  return {
    priceToY: (p) => H / 2 + (200 - p) * 5 * view.sy + view.oy,
    yToPrice: (y) => 200 + (H / 2 + view.oy - y) / (5 * view.sy),
    isLog: () => false,
    timeToX: (t) => (((t as number) - T0) / DAY) * SP * view.sx + view.ox,
    xToTime: (x) => (T0 + Math.round(((x - view.ox) / view.sx / SP)) * DAY) as Time,
    barAt: () => null,
    timeToBarIndex: (t) => Math.round(((t as number) - T0) / DAY),
    barIndexToTime: (i) => (T0 + i * DAY) as Time,
    bars: () => [],
    visibleTimeRange: () => ({ from: T0, to: T0 + 59 * DAY }),
    indicatorValuesAt: () => [],
    pipSize: () => 0.01,
    addPriceLine: () => { throw new Error("not used"); },
    removePriceLine() {},
    zoomToScreenRect() {},
    formatTime: (t) => new Date((t as number) * 1000).toISOString().slice(0, 10),
    timeAxis: () => ({ height: 28, width: W, fontSize: 12, fontFamily: "sans-serif" }),
    timeInfo: () => ({ timeZone: "UTC", intraday: false }),
  };
}

function trendDrawing(text: string, extra: Partial<Drawing["style"]> = {}): Drawing {
  return {
    id: "tl",
    kind: "trend-line",
    points: [
      { time: T0 + 5 * DAY, price: 220 },
      { time: T0 + 40 * DAY, price: 180 },
    ],
    style: { ...defaultStyleFor("trend-line"), text, vertLabelsAlign: "middle", textColor: "#d62728", color: "#1f5fbf", width: 2, ...extra },
  } as Drawing;
}

function project(d: Drawing, c: Coords) {
  return d.points.map((p) => ({ x: c.timeToX(p.time)!, y: c.priceToY(p.price)! }));
}

function flat(items: SceneItem[]): SceneItem[] {
  return items.flatMap((it) => (it.t === "group" ? flat(it.items) : [it]));
}

function cutPolyOf(d: Drawing, c: Coords) {
  const scene = sceneOf(d, project(d, c), { w: W, h: H, coords: c, selected: false });
  const clip = scene.find((it): it is Extract<SceneItem, { t: "clip" }> => it.t === "clip" && !!it.polys?.[0]);
  return { scene, poly: clip?.polys[0] ?? null, texts: flat(scene).filter((it): it is Extract<SceneItem, { t: "text" }> => it.t === "text") };
}

function edges(poly: { x: number; y: number }[]) {
  const d = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(b.x - a.x, b.y - a.y);
  return { w: d(poly[0], poly[1]), h: d(poly[1], poly[2]) };
}

function pointInPoly(p: { x: number; y: number }, poly: { x: number; y: number }[]) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
    if (yi > p.y !== yj > p.y && p.x < ((xj - xi) * (p.y - yi)) / (yj - yi || 1e-9) + xi) inside = !inside;
  }
  return inside;
}

/* ── A1: label re-measure / multiline / no drift ────────────────────────── */
describe("A1 label boxes and cut-outs follow the current text", () => {
  beforeEach(installDomMocks);

  it("short label: cut box matches measured widest line + padding", () => {
    const c = makeCoords();
    const { poly } = cutPolyOf(trendDrawing("短标签"), c);
    expect(poly).not.toBeNull();
    const e = edges(poly!);
    const fs = 14, pad = fs / 3, lineH = Math.ceil(fs);
    const textW = measure.widthFor("短标签", fs, false);
    expect(e.w).toBeCloseTo(textW + 2 * pad, 1);
    expect(e.h).toBeCloseTo(lineH + 2 * pad, 1);
  });

  it("rewriting to a long sentence re-measures (box grows; no stale size)", () => {
    const c = makeCoords();
    const short = cutPolyOf(trendDrawing("短标签"), c);
    const longText = "这是一段非常长的趋势线标签文字用来验证文字框会随新内容重新测量而不是沿用旧尺寸";
    const long = cutPolyOf(trendDrawing(longText), c);
    expect(long.poly).not.toBeNull();
    const es = edges(short.poly!);
    const el = edges(long.poly!);
    expect(el.w).toBeGreaterThan(es.w + 200);
    expect(el.w).toBeCloseTo(measure.widthFor(longText, 14, false) + 2 * (14 / 3), 1);
  });

  it("multiline: height follows line count and every line centre is inside the cut", () => {
    const c = makeCoords();
    const ml = "第一行文字内容\n第二行更长一些的标签文字\n第三行结束";
    const { poly, texts } = cutPolyOf(trendDrawing(ml), c);
    expect(poly).not.toBeNull(); // 3 (odd) lines cross the middle
    const e = edges(poly!);
    expect(e.h).toBeCloseTo(3 * 14 + 2 * (14 / 3), 1);
    expect(texts.map((t) => t.text)).toEqual(ml.split("\n"));
    // The text group is rotated with the line; map each hanging-baseline line
    // centre through the same rotate() the painter applies.
    const group = cutPolyOf(trendDrawing(ml), c).scene.find((it) => it.t === "group" && it.transform);
    const m = /rotate\(\s*([-\d.]+)(?:[\s,]+([-\d.]+)[\s,]+([-\d.]+))?\s*\)/.exec((group as { transform: string }).transform);
    const deg = Number(m?.[1] ?? 0), cx = Number(m?.[2] ?? 0), cy = Number(m?.[3] ?? 0);
    const a = (deg * Math.PI) / 180, cos = Math.cos(a), sin = Math.sin(a);
    for (const t of texts) {
      const local = { x: t.x, y: t.y + 7 }; // hanging baseline -> em centre
      const pane = { x: cx + (local.x - cx) * cos - (local.y - cy) * sin, y: cy + (local.x - cx) * sin + (local.y - cy) * cos };
      expect(pointInPoly(pane, poly!)).toBe(true);
    }
  });

  it("rewriting back restores the exact polygon (no accumulated size)", () => {
    const c = makeCoords();
    const first = cutPolyOf(trendDrawing("短标签"), c).poly!.map((p) => [p.x, p.y]);
    cutPolyOf(trendDrawing("很长的临时标签内容ABCDEFG"), c);
    const back = cutPolyOf(trendDrawing("短标签"), c).poly!.map((p) => [p.x, p.y]);
    expect(back).toEqual(first);
  });

  it("six zoom/pan rounds then reset return byte-identical cut geometry", () => {
    const base = makeCoords();
    const reference = cutPolyOf(trendDrawing("第三轮\n多行\n标签"), base).poly!.map((p) => [+p.x.toFixed(6), +p.y.toFixed(6)]);
    for (let i = 0; i < 6; i++) {
      const zoomed = makeCoords({ sx: 0.6 + i * 0.22, ox: (i - 3) * 12, sy: 0.8 + (i % 3) * 0.15, oy: i * 6 });
      // Building at the zoomed view must not mutate the drawing or the base coords.
      const z = cutPolyOf(trendDrawing("第三轮\n多行\n标签"), zoomed);
      expect(z.poly).not.toBeNull();
      const reset = cutPolyOf(trendDrawing("第三轮\n多行\n标签"), base).poly!.map((p) => [+p.x.toFixed(6), +p.y.toFixed(6)]);
      expect(reset).toEqual(reference);
    }
  });

  it("rectangle label uses drawing.text and its middle-line cut tracks the 3-line box", () => {
    const c = makeCoords();
    const rect = {
      id: "rect", kind: "rectangle",
      points: [{ time: T0 + 10 * DAY, price: 120 }, { time: T0 + 45 * DAY, price: 60 }],
      text: "矩形第一行\n矩形第二行内容\n矩形第三行",
      style: { ...defaultStyleFor("rectangle"), vertLabelsAlign: "middle", horzLabelsAlign: "center", rectMiddleLine: { visible: true, color: "#000", width: 1, style: "solid" } },
    } as unknown as Drawing;
    const scene = sceneOf(rect, project(rect, c), { w: W, h: H, coords: c, selected: false });
    const clip = scene.find((it): it is Extract<SceneItem, { t: "clip" }> => it.t === "clip" && !!it.polys?.[0]);
    expect(clip).toBeTruthy();
    const e = edges(clip!.polys[0]);
    expect(e.h).toBeGreaterThan(40); // 3 lines
    const texts = flat(scene).filter((it) => it.t === "text");
    expect(texts.map((t) => t.text)).toEqual(["矩形第一行", "矩形第二行内容", "矩形第三行"]);
  });

  it("drawScene paints every line and applies the cut clip path", () => {
    const ctx = recordingCtx();
    const c = makeCoords();
    const { scene } = cutPolyOf(trendDrawing("第一行\n第二行更长\n第三行"), c);
    expect(() => drawScene(ctx as never, scene, { fontFamily: "sans-serif", anchors: { fillAt: () => "#ffffff", selected: false } })).not.toThrow();
    const textCalls = ctx.calls.filter((c) => c.fn === "fillText");
    expect(textCalls.length).toBe(3);
    expect(ctx.calls.some((c) => c.fn === "clip")).toBe(true);
    expect(ctx.calls.some((c) => c.fn === "fill" || c.fn === "stroke")).toBe(true);
  });
});

/* ── manager harness with a canvas-capable document ──────────────────────── */
type Harness = ReturnType<typeof makeHarness>;
function makeHarness(opts: ConstructorParameters<typeof DrawingManager>[2] = {}) {
  const win = new FakeTarget();
  const doc = new FakeTarget();
  doc.parent = win;
  (doc as unknown as { createElement: (t: string) => unknown }).createElement = (tag: string) =>
    tag === "canvas" ? { width: W, height: H, getContext: () => measure.ctx } : { getContext: () => null };
  (doc as unknown as { body: unknown }).body = {};
  vi.stubGlobal("window", win);
  vi.stubGlobal("document", doc);
  vi.stubGlobal("getComputedStyle", () => ({ fontFamily: "sans-serif" }));
  vi.stubGlobal("Path2D", Path2DMock);

  const el = new FakeTarget() as FakeTarget & { getBoundingClientRect(): DOMRect };
  el.getBoundingClientRect = () => ({ left: 0, top: 0, right: W, bottom: H, width: W, height: H, x: 0, y: 0, toJSON: () => ({}) }) as DOMRect;
  const attached: { current: any } = { current: null };
  const chart = {
    chartElement: () => el,
    options: () => ({ handleScroll: {}, handleScale: {}, layout: { fontFamily: "sans-serif", fontSize: 12, background: { color: "#fff" } }, localization: {}, timeScale: {} }),
    applyOptions: vi.fn(),
    paneSize: () => ({ width: W, height: H }),
    priceScale: () => ({ width: () => 0 }),
    timeScale: () => ({
      timeToCoordinate: (t: number) => t,
      coordinateToTime: (x: number) => x,
      coordinateToLogical: (x: number) => x,
      logicalToCoordinate: (l: number) => l,
      height: () => 30,
      width: () => W,
    }),
  };
  const series = {
    attachPrimitive: (p: unknown) => { attached.current = p as never; },
    detachPrimitive: vi.fn(),
    data: () => [],
    getPane: () => ({ paneIndex: () => 0, getHTMLElement: () => el }),
    priceToCoordinate: (p: number) => H - p,
    coordinateToPrice: (y: number) => H - y,
    priceScale: () => ({ options: () => ({ mode: 0 }) }),
    options: () => ({}),
  };
  const dm = new DrawingManager(chart as never, series as never, { bars: () => [], ...opts });
  return { win, doc, el, chart, series, dm, attached };
}

function click(h: Harness, x: number, y: number, pointerType: "mouse" | "touch" = "mouse") {
  h.el.dispatchEvent(ptr("pointerdown", pointerType, x, y));
  h.doc.dispatchEvent(ptr("pointerup", pointerType, x, y));
}

function sceneIndexOf(dm: DrawingManager, id: string) {
  const visible = dm.drawings().filter((d) => !d.hidden && dm.drawingsVisible());
  return visible.findIndex((d) => d.id === id);
}

/* ── A2: hidden never hit; re-show restores order + geometry ────────────── */
describe("A2 hidden drawings are inert and restored exactly", () => {
  it("hidden rectangle: no scene, press at its old edge selects nothing; re-show restores", () => {
    const h = makeHarness();
    const tlId = h.dm.add({ kind: "trend-line", points: [{ time: 100 as never, price: 300 }, { time: 300 as never, price: 200 }] });
    const rectId = h.dm.add({ kind: "rectangle", points: [{ time: 400 as never, price: 100 }, { time: 600 as never, price: 300 }] });
    h.dm.select([tlId]);
    const orderBefore = h.dm.drawings().map((d) => d.id);
    const rectSceneBefore = JSON.stringify(h.dm.scenes(W, H)[sceneIndexOf(h.dm, rectId)].scene);

    h.dm.setHidden(rectId, true);
    expect(sceneIndexOf(h.dm, rectId)).toBe(-1); // hidden drawings are skipped by scenes()
    // The rectangle's top edge midpoint was (500, 200); while hidden the press
    // hits nothing (the trend segment ends at (300,300)), so the selection clears.
    click(h, 500, 200);
    expect(h.dm.selection()).toEqual([]);
    h.el.dispatchEvent(ptr("pointermove", "mouse", 500, 200, { buttons: 0 }));
    expect(h.dm.hoveredId()).not.toBe(rectId);

    h.dm.setHidden(rectId, false);
    expect(h.dm.drawings().map((d) => d.id)).toEqual(orderBefore); // z-order untouched
    const rectSceneAfter = JSON.stringify(h.dm.scenes(W, H)[sceneIndexOf(h.dm, rectId)].scene);
    expect(rectSceneAfter).toBe(rectSceneBefore); // position + geometry restored

    click(h, 500, 200); // top edge midpoint of the restored rectangle
    expect(h.dm.selection()).toContain(rectId);
    h.dm.destroy();
    expect(h.el.liveTotal()).toBe(0);
    expect(h.win.liveTotal()).toBe(0);
    expect(h.doc.liveTotal()).toBe(0);
  });

  it("hide-all / show-all gates hits and keeps the list order", () => {
    const h = makeHarness();
    const ids = [
      h.dm.add({ kind: "trend-line", points: [{ time: 100 as never, price: 300 }, { time: 300 as never, price: 200 }] }),
      h.dm.add({ kind: "circle", points: [{ time: 100 as never, price: 100 }, { time: 160 as never, price: 100 }] }),
    ];
    const order = h.dm.drawings().map((d) => d.id);
    h.dm.setDrawingsVisible(false);
    click(h, 200, 250); // on the trend segment (100,200)-(300,300)
    click(h, 160, 400); // on the circle radius anchor (center (100,400), r 60)
    expect(h.dm.selection()).toEqual([]);
    expect(h.dm.drawingsVisible()).toBe(false);
    h.dm.setDrawingsVisible(true);
    expect(h.dm.drawings().map((d) => d.id)).toEqual(order);
    click(h, 200, 250);
    expect(h.dm.selection()).toContain(ids[0]);
    h.dm.destroy();
  });
});

/* ── A3: many zoom rounds: painted position == hit position, no drift ────── */
describe("A3 hit alignment survives consecutive zoom/pan rounds", () => {
  it("recomputes the clicked point from the live scene every round and stays exact on reset", () => {
    const h = makeHarness();
    // The harness mapping is identity (x=time, y=250? priceToY = 250 + (200-p)*5):
    // p=300 -> y = 250 - 500 = -250? Use prices that map inside the pane.
    // priceToY(p) = H/2 + (200-p)*5 = 250 + (200-p)*5. p=190 -> 300; p=210 -> 200.
    const id = h.dm.add({ kind: "trend-line", points: [{ time: 120 as never, price: 190 }, { time: 360 as never, price: 210 }] });
    const initial = h.dm.scenes(W, H)[sceneIndexOf(h.dm, id)].scene;
    const line0 = initial.filter((it): it is Extract<SceneItem, { t: "line" }> => it.t === "line" && "a" in it)[0];
    const refA = { ...line0.a }, refB = { ...line0.b };

    for (let round = 0; round < 8; round++) {
      // Simulate the chart's time scale zoom/pan by swapping the mapping the
      // coords bridge reads: the manager's coords close over the chart mock,
      // so mutate the timeScale functions through a mutable view.
      const sx = [1, 1.25, 0.8, 1.6, 0.9, 1.1, 1.4, 1][round];
      const ox = [0, 20, -30, 40, 10, -20, 25, 0][round];
      h.chart.timeScale = () => ({
        timeToCoordinate: (t: number) => t * sx + ox,
        coordinateToTime: (x: number) => Math.round((x - ox) / sx),
        coordinateToLogical: (x: number) => (x - ox) / sx,
        logicalToCoordinate: (l: number) => l * sx + ox,
        height: () => 30,
        width: () => W,
      });
      const scene = h.dm.scenes(W, H)[sceneIndexOf(h.dm, id)].scene;
      const line = scene.filter((it): it is Extract<SceneItem, { t: "line" }> => it.t === "line" && "a" in it)[0];
      const mx = (line.a.x + line.b.x) / 2;
      const my = (line.a.y + line.b.y) / 2;
      // The click uses the manager's own panePoint mapping (client == pane here).
      click(h, mx, my);
      expect(h.dm.selection(), `round ${round} hit at scene midpoint`).toContain(id);
      h.dm.select([]);
    }
    // Reset the scale: geometry must return to the initial projection exactly.
    h.chart.timeScale = () => ({ timeToCoordinate: (t: number) => t, coordinateToTime: (x: number) => x, coordinateToLogical: (x: number) => x, logicalToCoordinate: (l: number) => l, height: () => 30, width: () => W });
    const reset = h.dm.scenes(W, H)[sceneIndexOf(h.dm, id)].scene;
    const lineR = reset.filter((it): it is Extract<SceneItem, { t: "line" }> => it.t === "line" && "a" in it)[0];
    expect(lineR.a).toEqual(refA);
    expect(lineR.b).toEqual(refB);
    h.dm.destroy();
  });
});

/* ── A4/A6: image loader lifecycle ───────────────────────────────────────── */
class FakeImage {
  static instances: FakeImage[] = [];
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  complete = false;
  naturalWidth = 0;
  naturalHeight = 0;
  private _src = "";
  constructor() { FakeImage.instances.push(this); }
  set src(v: string) { this._src = v; }
  get src() { return this._src; }
  load(width = 10, height = 10) {
    this.complete = true;
    this.naturalWidth = width;
    this.naturalHeight = height;
    this.onload?.();
  }
  fail() { this.onerror?.(); }
}

function recordingCtx() {
  const calls: { fn: string; args: unknown[] }[] = [];
  const target: Record<string, unknown> = { calls };
  const ctx = new Proxy(target, {
    get(t, prop) {
      const name = String(prop);
      if (name in t) return t[name];
      if (name === "canvas") return { width: W, height: H };
      if (name === "measureText") return (s: string) => ({ width: s.length * 7 });
      if (name === "createRadialGradient") return () => ({ addColorStop() {} });
      if (name === "getTransform") return () => ({ a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 });
      return (...args: unknown[]) => { calls.push({ fn: name, args }); };
    },
    set(t, prop, value) { t[String(prop)] = value; return true; },
  }) as unknown as CanvasRenderingContext2D & { calls: typeof calls };
  return ctx;
}

describe("A4/A6 canvas image loader lifecycle", () => {
  afterEach(() => { FakeImage.instances = []; });

  it("loader: loads once, notifies while alive, and dispose detaches callbacks + clears cache", () => {
    vi.stubGlobal("Image", FakeImage);
    const onLoad = vi.fn();
    const loader: CanvasImageLoader = createCanvasImageLoader(onLoad);
    expect(loader.get("a.png")).toBeNull();
    expect(FakeImage.instances).toHaveLength(1);
    const im = FakeImage.instances[0];
    im.load();
    expect(onLoad).toHaveBeenCalledTimes(1);
    expect(loader.get("a.png")).toBe(im); // cached, no second Image
    expect(FakeImage.instances).toHaveLength(1);
    loader.dispose();
    expect(im.onload).toBeNull();
    expect(im.onerror).toBeNull();
    expect(loader.get("a.png")).toBeNull(); // disposed loader never creates again
    // A late load event after dispose has no callback to reach the owner.
    expect(() => im.load()).not.toThrow();
    expect(onLoad).toHaveBeenCalledTimes(1);
  });

  it("drawScene with an owned loader paints after load and never uses the shared cache", () => {
    vi.stubGlobal("Image", FakeImage);
    const loader = createCanvasImageLoader();
    const ctx = recordingCtx();
    const scene: SceneItem[] = [{ t: "image", href: "owned-img.png", x: 10, y: 20, w: 40, h: 30, stretch: true }];
    const opts = { fontFamily: "sans-serif", anchors: { fillAt: () => "#fff" }, imageLoader: loader };
    drawScene(ctx, scene, opts as never);
    expect(ctx.calls.some((c) => c.fn === "drawImage")).toBe(false); // not ready
    FakeImage.instances[0].load(120, 90);
    drawScene(ctx, scene, opts as never);
    expect(ctx.calls.some((c) => c.fn === "drawImage")).toBe(true);
    loader.dispose();
  });

  it("standalone drawScene keeps the onAsyncLoad fallback contract", () => {
    vi.stubGlobal("Image", FakeImage);
    const onAsyncLoad = vi.fn();
    const ctx = recordingCtx();
    const scene: SceneItem[] = [{ t: "image", href: "shared-fallback-img.png", x: 0, y: 0, w: 10, h: 10 }];
    drawScene(ctx, scene, { fontFamily: "sans-serif", anchors: { fillAt: () => "#fff" }, onAsyncLoad } as never);
    FakeImage.instances[0].load();
    expect(onAsyncLoad).toHaveBeenCalledTimes(1);
  });

  it("manager + primitive: async image repaints while alive; destroy disposes the loader and listeners", () => {
    vi.stubGlobal("Image", FakeImage);
    const h = makeHarness();
    const requestUpdate = vi.fn();
    h.attached.current?.attached({ requestUpdate } as never);
    cacheImage("life-img", { url: "life-src", width: 120, height: 90 });
    const imgId = h.dm.add({
      kind: "image",
      points: [{ time: 100 as never, price: 200 }],
      image: { name: "life-img", cssWidth: 80, cssHeight: 60 },
      style: { ...defaultStyleFor("image") },
    } as never);
    const ctx = recordingCtx();
    const target = { useMediaCoordinateSpace: (cb: (t: { context: CanvasRenderingContext2D; mediaSize: { width: number; height: number } }) => void) => cb({ context: ctx, mediaSize: { width: W, height: H } }) };
    const draw = () => h.attached.current!.paneViews()[0].renderer().draw(target as never);
    draw();
    const imgInstance = FakeImage.instances.find((i) => i.src === "life-src")!;
    expect(imgInstance).toBeTruthy();
    expect(ctx.calls.some((c) => c.fn === "drawImage")).toBe(false);
    // Async decode completes -> the owned loader requests a repaint (A4).
    imgInstance.load();
    expect(requestUpdate).toHaveBeenCalled();
    draw();
    expect(ctx.calls.some((c) => c.fn === "drawImage")).toBe(true);

    // Destroy: the per-chart loader detaches the pending callback and the
    // manager removes every DOM listener (A6).
    h.dm.destroy();
    expect(imgInstance.onload).toBeNull();
    expect(h.el.liveTotal()).toBe(0);
    expect(h.win.liveTotal()).toBe(0);
    expect(h.doc.liveTotal()).toBe(0);
    const callsAfterDestroy = requestUpdate.mock.calls.length;
    expect(() => imgInstance.load()).not.toThrow(); // late load has no owner callback
    expect(requestUpdate.mock.calls.length).toBe(callsAfterDestroy);
    expect(h.series.detachPrimitive).toHaveBeenCalled();

    // Rebuild with the same content: a fresh loader / Image chain behaves first.
    FakeImage.instances = [];
    const h2 = makeHarness();
    const req2 = vi.fn();
    h2.attached.current?.attached({ requestUpdate: req2 } as never);
    const id2 = h2.dm.add({
      kind: "image",
      points: [{ time: 100 as never, price: 200 }],
      image: { name: "life-img", cssWidth: 80, cssHeight: 60 },
      style: { ...defaultStyleFor("image") },
    } as never);
    const ctx2 = recordingCtx();
    const target2 = { useMediaCoordinateSpace: (cb: (t: { context: CanvasRenderingContext2D; mediaSize: { width: number; height: number } }) => void) => cb({ context: ctx2, mediaSize: { width: W, height: H } }) };
    h2.attached.current!.paneViews()[0].renderer().draw(target2 as never);
    const img2 = FakeImage.instances.find((i) => i.src === "life-src")!;
    expect(img2).toBeTruthy();
    img2.load();
    expect(req2).toHaveBeenCalled();
    h2.attached.current!.paneViews()[0].renderer().draw(target2 as never);
    expect(ctx2.calls.some((c) => c.fn === "drawImage")).toBe(true);
    expect(h2.dm.selection()).not.toContain(id2); // add does not auto-select
    h2.dm.destroy();
    expect(h2.el.liveTotal()).toBe(0);
    // The rebuilt manager holds an independent list; the old id is unknown.
    expect(h2.dm.get(imgId)).toBeUndefined();
  });

  it("loader cache stays bounded by distinct src across many rounds", () => {
    const loader = createCanvasImageLoader();
    vi.stubGlobal("Image", FakeImage);
    for (let round = 0; round < 20; round++) {
      for (let k = 0; k < 5; k++) loader.get(`img-${k}.png`); // same 5 srcs every round
    }
    expect(FakeImage.instances).toHaveLength(5);
    loader.dispose();
  });
});
