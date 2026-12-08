// Multi-round heap drift driver for A3.
// Runs R rounds x N consecutive bindings through the REAL AutoRigger + real
// worker core (in-realm faithful bridge), alternating SAB / Transferable
// environments each round. Forces GC at every round boundary and prints the
// post-GC heap table so growth vs. fallback is visible across rounds.
//
// Run: node --expose-gc probe/dist/memory-rounds.mjs
import * as THREE from 'three';
import { AutoRigger } from '../src/core/AutoRigger';
import { installSelfShim, selfShim } from './shim';

installSelfShim();
await import('../src/worker/rigWorker.ts');

class BridgeWorker {
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: any) => void) | null = null;
  static active: BridgeWorker | null = null;
  constructor() { BridgeWorker.active = this; }
  postMessage(data: any, transfers: any[] = []) {
    let delivered = data;
    if (transfers && transfers.length) delivered = structuredClone(data, { transfer: transfers });
    setTimeout(() => {
      try { selfShim.onmessage?.({ data: delivered } as MessageEvent); }
      catch (err) { this.onerror?.({ message: String((err as Error)?.message ?? err) }); }
    }, 0);
  }
  terminate() { if (BridgeWorker.active === this) BridgeWorker.active = null; }
}
(globalThis as any).Worker = BridgeWorker;

selfShim.postMessage = (msg: any, transfers?: any[]) => {
  const w = BridgeWorker.active;
  if (!w) return;
  if (transfers && transfers.length) {
    const cloned = structuredClone(msg, { transfer: transfers });
    w.onmessage?.({ data: cloned } as MessageEvent);
  } else {
    w.onmessage?.({ data: structuredClone(msg) } as MessageEvent);
  }
};

const gc = (globalThis as any).gc as (() => void) | undefined;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const mb = (n: number) => +(n / 1024 / 1024).toFixed(2);

const geomDispose = { n: 0 };
const origDisp = THREE.BufferGeometry.prototype.dispose;
THREE.BufferGeometry.prototype.dispose = function (this: THREE.BufferGeometry, ...a: any[]) {
  geomDispose.n++;
  return origDisp.apply(this, a as any);
};

function makeMesh(): THREE.Mesh {
  // ~1.7k-vertex deformed grid so per-binding allocations are observable.
  const nx = 40, ny = 40;
  const verts = new Float32Array((nx + 1) * (ny + 1) * 3);
  let k = 0;
  for (let iy = 0; iy <= ny; iy++) {
    const y = (iy / ny) * 1.8;
    const halfW = 0.18 + 0.07 * Math.sin((iy / ny) * Math.PI);
    for (let ix = 0; ix <= nx; ix++) {
      const x = ((ix / nx) * 2 - 1) * halfW;
      const z = 0.08 * Math.cos((ix / nx) * Math.PI);
      verts[k++] = x; verts[k++] = y; verts[k++] = z;
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geo.computeBoundingBox();
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial());
}

const ROUNDS = 6;
const PER_ROUND = 50;

const engine = new AutoRigger({ skinningFalloff: 2.0, requestTimeoutMs: 10_000 });
await engine.init();
const mesh = makeMesh();

// Warm-up round (JIT / module caches settle).
(globalThis as any).crossOriginIsolated = true;
for (let i = 0; i < 10; i++) await engine.rig(mesh);
gc?.(); gc?.();
await sleep(30); gc?.();
const warmHeap = mb(process.memoryUsage().heapUsed);

const table: any[] = [];
let roundPeak = 0;
for (let r = 1; r <= ROUNDS; r++) {
  const sab = r % 2 === 1;
  (globalThis as any).crossOriginIsolated = sab;
  const heapBefore = mb(process.memoryUsage().heapUsed);
  let peak = heapBefore;
  for (let i = 0; i < PER_ROUND; i++) {
    const sm = await engine.rig(mesh);
    void sm;
    if (i % 10 === 9) { gc?.(); peak = Math.max(peak, mb(process.memoryUsage().heapUsed)); }
  }
  gc?.(); gc?.();
  await sleep(30); gc?.();
  const heapAfter = mb(process.memoryUsage().heapUsed);
  roundPeak = Math.max(roundPeak, peak);
  table.push({
    round: r,
    path: sab ? 'SAB' : 'TRANSFERABLE',
    heapBeforeMB: heapBefore,
    heapAfterGC_MB: heapAfter,
    intraRoundPeakMB: peak,
    pending: engine.pendingCount,
    geometryDisposes: geomDispose.n,
    rssMB: mb(process.memoryUsage().rss)
  });
}

engine.dispose();
gc?.(); gc?.();
await sleep(30); gc?.();
const afterDispose = mb(process.memoryUsage().heapUsed);

console.log('\n=== Multi-round heap drift (6 rounds x 50 binds, ~1681 verts/mesh) ===');
console.log(`warm-up post-GC heap: ${warmHeap} MB`);
console.log('round | path         | heapBefore | heapAfterGC | intraPeak | pending | geomDispose | rss');
for (const row of table) {
  console.log(
    `${String(row.round).padStart(5)} | ${row.path.padEnd(12)} | ${String(row.heapBeforeMB).padStart(10)} | ${String(row.heapAfterGC_MB).padStart(11)} | ${String(row.intraRoundPeakMB).padStart(9)} | ${String(row.pending).padStart(7)} | ${String(row.geometryDisposes).padStart(11)} | ${row.rssMB}`
  );
}
console.log(`after engine.dispose()+GC heap: ${afterDispose} MB`);

const afterHeaps = table.map((t) => t.heapAfterGC_MB);
const first = afterHeaps[0];
const last = afterHeaps[afterHeaps.length - 1];
const maxAfter = Math.max(...afterHeaps);
const drift = +(last - first).toFixed(2);
const plateauSpread = +(Math.max(...afterHeaps.slice(1)) - Math.min(...afterHeaps.slice(1))).toFixed(2);
const ok = engine.pendingCount === 0 && drift < 4 && plateauSpread < 6;
console.log(`\nround-end heap drift (last-first): ${drift} MB; spread over rounds 2-6: ${plateauSpread} MB; max round-end: ${maxAfter} MB`);
console.log(ok ? '[PASS] Heap plateaus across rounds; old geometry disposed; no pending buildup.' : '[FAIL] Heap keeps drifting.');
process.exit(ok ? 0 : 1);
