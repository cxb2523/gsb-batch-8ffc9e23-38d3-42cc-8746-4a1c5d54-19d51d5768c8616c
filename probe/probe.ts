/**
 * Multi-round local probe for auto-rig-web acceptance invariants A1-A5.
 *
 * It drives the REAL src/core/AutoRigger.ts and the REAL src/worker/rigWorker.ts
 * (bundled by probe/build.mjs) through a faithful in-process worker bridge that
 * emulates the browser message wire: structured-clone + transfer detachment for
 * ArrayBuffers, shared identity for SharedArrayBuffer.
 *
 * Run: node --expose-gc probe/dist/probe.mjs [--strict]
 * Env: REPORT_FILE=probe/report.json
 */
import * as THREE from 'three';
import { writeFileSync } from 'node:fs';
import { AutoRigger } from '../src/core/AutoRigger';
import { JointType } from '../src/types';
import { computeSkinWeights, buildProceduralSkeleton } from '../src/core/rigPipeline';
import { selfShim, installSelfShim } from './shim';

installSelfShim();
// Load the REAL worker module (its top-level `self.onmessage = ...` registers).
await import('../src/worker/rigWorker.ts');

// ---------------------------------------------------------------------------
// Bridge
// ---------------------------------------------------------------------------
interface ReplyMsg {
  type: string;
  payload?: any;
  msgId?: number;
}

type Fault =
  | { kind: 'errorReply'; armed: boolean }
  | { kind: 'crash'; armed: boolean }
  | { kind: 'silentHang'; armed: boolean }
  | null;

class BridgeWorker {
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: any) => void) | null = null;
  static active: BridgeWorker | null = null;
  fault: Fault = null;
  terminated = 0;

  constructor(_url: any, _opts?: any) {
    BridgeWorker.active = this;
  }

  postMessage(data: any, transfers: Transferable[] = []) {
    const fault = this.fault;
    if (fault && fault.armed) {
      fault.armed = false;
      if (fault.kind === 'errorReply') {
        const msg = { type: 'ERROR', payload: 'INJECTED_BINDING_FAILURE', msgId: data.msgId };
        setTimeout(() => this.onmessage?.({ data: msg } as MessageEvent), 5);
        return;
      }
      if (fault.kind === 'crash') {
        setTimeout(() => this.onerror?.({ message: 'INJECTED_WORKER_CRASH', type: 'error' }), 5);
        return;
      }
      // silentHang: never reply
      return;
    }

    let delivered = data;
    if (transfers && transfers.length > 0) {
      delivered = structuredClone(data, { transfer: transfers as any });
    }
    // Deliver asynchronously like a real worker event loop.
    setTimeout(() => {
      try {
        selfShim.onmessage?.({ data: delivered } as MessageEvent);
      } catch (err) {
        // Exceptions escaping the worker handler surface as worker error events.
        setTimeout(() => this.onerror?.({ message: String((err as Error)?.message ?? err), type: 'error' }), 0);
      }
    }, 0);
  }

  terminate() {
    this.terminated++;
    if (BridgeWorker.active === this) BridgeWorker.active = null;
  }

  receiveReply(msg: ReplyMsg) {
    this.onmessage?.({ data: structuredClone(msg) } as MessageEvent);
  }
}

(globalThis as any).Worker = BridgeWorker;

// The worker's self.postMessage routes replies back to the active BridgeWorker.
selfShim.postMessage = (msg: ReplyMsg, _transfers?: any[]) => {
  const w = BridgeWorker.active;
  if (!w) return;
  // Worker->host wire: clone plain payloads; transfer buffers are consumed by
  // the host view immediately after this handler returns in the real code.
  if (msg.type === 'RIG_DONE' && msg.payload?.rig) {
    (globalThis as any).__lastRig = msg.payload.rig;
  }
  if (_transfers && _transfers.length) {
    // Emulate transfer: give the host a cloned message; detach worker buffers.
    const cloned = structuredClone(msg, { transfer: _transfers as any });
    w.receiveReply(cloned.data ?? cloned);
  } else {
    w.receiveReply(msg);
  }
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

async function watchdog<T>(p: Promise<T>, ms: number, label: string): Promise<{ outcome: 'fulfilled' | 'rejected' | 'timeout'; value?: T; error?: string }> {
  let timer: any;
  const timeout = new Promise<'timeout'>((resolve) => { timer = setTimeout(() => resolve('timeout'), ms); });
  try {
    const v = await Promise.race([p.then((value) => ({ tag: 'ok' as const, value })), timeout.then(() => ({ tag: 'timeout' as const }))]);
    clearTimeout(timer);
    if (v.tag === 'timeout') return { outcome: 'timeout' };
    return { outcome: 'fulfilled', value: v.value };
  } catch (e: any) {
    clearTimeout(timer);
    return { outcome: 'rejected', error: e?.message ?? String(e) };
  }
}

function makeCylinderMesh(): THREE.Mesh {
  const geo = new THREE.CylinderGeometry(0.2, 0.2, 1.8, 24, 24);
  geo.translate(0, 0.9, 0);
  geo.computeBoundingBox();
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial());
}

function makeGridMesh(): THREE.Mesh {
  // A custom static character-ish grid: 9x17x? surface-ish point cloud as a
  // non-indexed-ish grid of quads built from a plane deformed into a torso.
  const verts: number[] = [];
  const nx = 12, ny = 24;
  for (let iy = 0; iy <= ny; iy++) {
    const y = (iy / ny) * 1.8;
    const halfW = 0.16 + 0.06 * Math.sin((iy / ny) * Math.PI); // torso bulge
    for (let ix = 0; ix <= nx; ix++) {
      const x = ((ix / nx) * 2 - 1) * halfW;
      const z = 0.08 * Math.cos((ix / nx) * Math.PI);
      verts.push(x, y, z);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(verts), 3));
  geo.computeBoundingBox();
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial());
}

function snapshotArrays(sm: THREE.SkinnedMesh) {
  const idxAttr = sm.geometry.getAttribute('skinIndex') as THREE.BufferAttribute;
  const wAttr = sm.geometry.getAttribute('skinWeight') as THREE.BufferAttribute;
  return {
    indices: Array.from(idxAttr.array as ArrayLike<number>),
    weights: Array.from(wAttr.array as ArrayLike<number>),
    vertexCount: idxAttr.count
  };
}

function checkWeightsInvariants(snap: { indices: number[]; weights: number[]; vertexCount: number }, boneCount: number) {
  const problems: string[] = [];
  for (let v = 0; v < snap.vertexCount; v++) {
    const ws = snap.weights.slice(v * 4, v * 4 + 4);
    const is = snap.indices.slice(v * 4, v * 4 + 4);
    const sum = ws.reduce((a, b) => a + b, 0);
    if (Math.abs(sum - 1) > 1e-5) problems.push(`v${v} weight sum=${sum} (${ws.join(',')})`);
    let nonzero = 0;
    for (let k = 0; k < 4; k++) {
      if (!Number.isFinite(ws[k])) problems.push(`v${v} w${k} non-finite`);
      if (ws[k] > 1e-9) {
        nonzero++;
        if (is[k] < 0 || is[k] >= boneCount) problems.push(`v${v} index ${is[k]} out of range [0,${boneCount})`);
      }
      if (ws[k] < -1e-9) problems.push(`v${v} negative weight ${ws[k]}`);
    }
    if (nonzero > 4) problems.push(`v${v} has ${nonzero} influences`);
  }
  return problems.slice(0, 12);
}

function compareSnapshots(a: ReturnType<typeof snapshotArrays>, b: ReturnType<typeof snapshotArrays>) {
  let maxW = 0;
  let idxMismatch = 0;
  const n = Math.min(a.weights.length, b.weights.length);
  for (let i = 0; i < n; i++) maxW = Math.max(maxW, Math.abs(a.weights[i] - b.weights[i]));
  for (let i = 0; i < a.indices.length; i++) if (a.indices[i] !== b.indices[i]) idxMismatch++;
  return { maxWeightDiff: maxW, indexMismatches: idxMismatch, lengthEqual: a.weights.length === b.weights.length };
}

function checkSkeleton(sm: THREE.SkinnedMesh, rig: any) {
  const problems: string[] = [];
  const bones = sm.skeleton.bones;
  if (bones.length !== Object.keys(rig.joints).length) problems.push(`bone count ${bones.length} != joints ${Object.keys(rig.joints).length}`);
  const byName = new Map<string, THREE.Bone>();
  for (const b of bones) byName.set(b.name, b);
  sm.updateMatrixWorld(true);
  const wp = new THREE.Vector3();
  for (const [name, joint] of Object.entries<any>(rig.joints)) {
    const bone = byName.get(name);
    if (!bone) { problems.push(`missing bone ${name}`); continue; }
    bone.getWorldPosition(wp);
    const d = Math.hypot(wp.x - joint.position.x, wp.y - joint.position.y, wp.z - joint.position.z);
    if (d > 1e-4) problems.push(`bone ${name} world pos drift ${d.toExponential(3)} (got ${wp.x.toFixed(4)},${wp.y.toFixed(4)},${wp.z.toFixed(4)} expected ${joint.position.x.toFixed(4)},${joint.position.y.toFixed(4)},${joint.position.z.toFixed(4)})`);
  }
  for (const [parent, children] of Object.entries<string[]>(rig.hierarchy)) {
    const pb = byName.get(parent);
    if (!pb) { problems.push(`missing parent bone ${parent}`); continue; }
    const childNames = pb.children.map(c => c.name).sort();
    const expected = [...children].sort();
    if (JSON.stringify(childNames) !== JSON.stringify(expected)) {
      problems.push(`hierarchy ${parent}: children ${childNames.join('|')} != expected ${expected.join('|')}`);
    }
    for (const c of children) {
      const cb = byName.get(c);
      if (cb && cb.parent?.name !== parent) problems.push(`bone ${c} parent is ${cb.parent?.name} != ${parent}`);
    }
  }
  // Rest-pose skinning must reproduce the original positions.
  sm.skeleton.update();
  const pos = sm.geometry.getAttribute('position') as THREE.BufferAttribute;
  const sIdx = sm.geometry.getAttribute('skinIndex') as THREE.BufferAttribute;
  const sW = sm.geometry.getAttribute('skinWeight') as THREE.BufferAttribute;
  const bm = sm.skeleton.boneMatrices;
  let maxRestErr = 0;
  const v = new THREE.Vector4();
  const out = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos as any, i); v.w = 1;
    out.set(0, 0, 0);
    for (let k = 0; k < 4; k++) {
      const bi = sIdx.getComponent(i, k);
      const w = sW.getComponent(i, k);
      if (w === 0) continue;
      const m = new THREE.Matrix4().fromArray(bm, bi * 16);
      const tv = v.clone().applyMatrix4(m);
      out.addScaledVector(new THREE.Vector3(tv.x, tv.y, tv.z), w);
    }
    const orig = new THREE.Vector3().fromBufferAttribute(pos as any, i);
    maxRestErr = Math.max(maxRestErr, out.distanceTo(orig));
  }
  if (maxRestErr > 1e-3) problems.push(`rest-pose skinning max vertex error ${maxRestErr.toExponential(3)}`);
  return { problems, maxRestErr };
}

function bboxOf(mesh: THREE.Mesh) {
  mesh.geometry.computeBoundingBox();
  const b = mesh.geometry.boundingBox!;
  return { min: [b.min.x, b.min.y, b.min.z], max: [b.max.x, b.max.y, b.max.z] };
}

function bboxDiff(a: ReturnType<typeof bboxOf>, b: ReturnType<typeof bboxOf>) {
  let d = 0;
  for (let i = 0; i < 3; i++) { d = Math.max(d, Math.abs(a.min[i] - b.min[i]), Math.abs(a.max[i] - b.max[i])); }
  return d;
}

const gc = (globalThis as any).gc as (() => void) | undefined;
function heapMB() { return +(process.memoryUsage().heapUsed / 1024 / 1024).toFixed(2); }
function rssMB() { return +(process.memoryUsage().rss / 1024 / 1024).toFixed(2); }

// Count geometry dispose calls to prove old binding resources are released.
const disposeCounters = { geometryDispose: 0, skeletonDispose: 0 };
const origGeometryDispose = THREE.BufferGeometry.prototype.dispose;
THREE.BufferGeometry.prototype.dispose = function patchedDispose(this: THREE.BufferGeometry, ...args: any[]) {
  disposeCounters.geometryDispose++;
  return origGeometryDispose.apply(this, args as any);
};
const origSkeletonDispose = THREE.Skeleton.prototype.dispose;
THREE.Skeleton.prototype.dispose = function patchedSkeletonDispose(this: THREE.Skeleton, ...args: any[]) {
  disposeCounters.skeletonDispose++;
  return origSkeletonDispose.apply(this, args as any);
};

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
const report: any = { startedAt: new Date(0).toISOString(), checks: [], rounds: {} };
function record(id: string, pass: boolean, detail: any) {
  report.checks.push({ id, pass, detail });
  console.log(`[${pass ? 'PASS' : 'FAIL'}] ${id} :: ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`);
}

async function main() {
  const isolated = (v: boolean) => { (globalThis as any).crossOriginIsolated = v; };

  // ---- A1 at the core level: identical bytes for SAB vs ArrayBuffer views --
  {
    const mesh = makeCylinderMesh();
    const pos = mesh.geometry.getAttribute('position').array as Float32Array;
    const rig = buildProceduralSkeleton(pos);
    const V = pos.length / 3;
    const sabIdx = new SharedArrayBuffer(V * 4 * 2);
    const sabW = new SharedArrayBuffer(V * 4 * 4);
    const abIdx = new ArrayBuffer(V * 4 * 2);
    const abW = new ArrayBuffer(V * 4 * 4);
    computeSkinWeights(pos, rig, 2.0, new Uint16Array(sabIdx), new Float32Array(sabW));
    computeSkinWeights(pos, rig, 2.0, new Uint16Array(abIdx), new Float32Array(abW));
    const aI = new Uint16Array(sabIdx), bI = new Uint16Array(abIdx);
    const aW = new Float32Array(sabW), bW = new Float32Array(abW);
    let idxDiff = 0, wDiff = 0;
    for (let i = 0; i < aI.length; i++) if (aI[i] !== bI[i]) idxDiff++;
    for (let i = 0; i < aW.length; i++) wDiff = Math.max(wDiff, Math.abs(aW[i] - bW[i]));
    record('A1-core-buffer-types', idxDiff === 0 && wDiff === 0, { indexMismatches: idxDiff, maxWeightDiff: wDiff });
  }

  const engine = new AutoRigger({ skinningFalloff: 2.0, requestTimeoutMs: 2000 });
  const initRes = await watchdog(engine.init(), 10000, 'init');
  console.log('init:', JSON.stringify(initRes));
  if (initRes.outcome !== 'fulfilled') {
    record('INIT', false, initRes);
    finish(1);
    return;
  }
  record('INIT', true, 'AutoRigger initialized via real worker bridge (procedural fallback)');

  const cylinder = makeCylinderMesh();
  const grid = makeGridMesh();
  const cylBox = bboxOf(cylinder);
  const gridBox = bboxOf(grid);

  // ---- A1/A2/A5 + skeleton: both paths, repeated rounds -------------------
  const modes: Array<{ name: string; isolated: boolean }> = [
    { name: 'SAB', isolated: true },
    { name: 'TRANSFERABLE', isolated: false }
  ];
  const captured: Record<string, { snap: ReturnType<typeof snapshotArrays>; sm: THREE.SkinnedMesh; rig: any; skel: any; bbox: any }[]> = {};

  for (const meshDef of [{ name: 'cylinder', mesh: cylinder, box: cylBox }, { name: 'grid', mesh: grid, box: gridBox }]) {
    captured[meshDef.name] = {} as any;
    for (const mode of modes) {
      isolated(mode.isolated);
      const runs = [];
      for (let r = 0; r < 3; r++) {
        const res = await watchdog(engine.rig(meshDef.mesh), 15000, `rig ${meshDef.name}/${mode.name}#${r}`);
        if (res.outcome !== 'fulfilled') {
          record(`A1-${meshDef.name}-${mode.name}-r${r}`, false, res);
          continue;
        }
        const sm = res.value as THREE.SkinnedMesh;
        const snap = snapshotArrays(sm);
        const rig = (globalThis as any).__lastRig;
        const invProblems = checkWeightsInvariants(snap, sm.skeleton.bones.length);
        const skel = checkSkeleton(sm, rig);
        const outBox = bboxOf(sm);
        const bd = bboxDiff(meshDef.box, outBox);
        runs.push({ snap, sm, rig, skel, bbox: outBox, invariantProblems: invProblems, bboxDiff: bd });
        if (r === 0) {
          record(`A2-${meshDef.name}-${mode.name}`, invProblems.length === 0, invProblems.length ? invProblems : `all ${snap.vertexCount} vertices normalized, <=4 influences, indices valid`);
          record(`A5-${meshDef.name}-${mode.name}`, bd <= 1e-4, { bboxDiff: bd, input: meshDef.box, output: outBox });
          record(`SKEL-${meshDef.name}-${mode.name}`, skel.problems.length === 0, skel.problems.length ? skel.problems : `${sm.skeleton.bones.length} bones, hierarchy/positions correct, rest maxErr=${skel.maxRestErr.toExponential(2)}`);
        }
      }
      captured[meshDef.name][mode.name] = runs;
    }
    const sab = captured[meshDef.name].SAB?.[0];
    const xfer = captured[meshDef.name].TRANSFERABLE?.[0];
    if (sab && xfer) {
      const cmp = compareSnapshots(sab.snap, xfer.snap);
      record(`A1-${meshDef.name}`, cmp.maxWeightDiff <= 1e-5 && cmp.indexMismatches === 0 && cmp.lengthEqual, cmp);
      // Cross-round stability within each path.
      const sabR2 = compareSnapshots(captured[meshDef.name].SAB[0].snap, captured[meshDef.name].SAB[2].snap);
      const xR2 = compareSnapshots(captured[meshDef.name].TRANSFERABLE[0].snap, captured[meshDef.name].TRANSFERABLE[2].snap);
      record(`A6-determinism-${meshDef.name}`, sabR2.maxWeightDiff === 0 && sabR2.indexMismatches === 0 && xR2.maxWeightDiff === 0 && xR2.indexMismatches === 0, { sabR2, xR2 });
    }
  }

  // ---- A3: 50 consecutive bindings, heap sampling -------------------------
  isolated(true); // alternate environment for the stress loop
  gc?.();
  const heapStart = heapMB();
  const samples: number[] = [];
  const pendingSamples: number[] = [];
  let lastSm: THREE.SkinnedMesh | null = null;
  const N = 50;
  for (let i = 0; i < N; i++) {
    const res = await watchdog(engine.rig(cylinder), 15000, `stress#${i}`);
    if (res.outcome !== 'fulfilled') {
      record('A3-stress', false, { round: i, outcome: res.outcome, error: res.error });
      break;
    }
    lastSm = res.value as THREE.SkinnedMesh;
    if (i % 5 === 4) { gc?.(); }
    samples.push(heapMB());
    pendingSamples.push((engine as any).pendingRequests?.size ?? -1);
  }
  gc?.(); gc?.();
  await sleep(50); gc?.();
  const heapEnd = heapMB();
  const peak = Math.max(...samples, heapStart, heapEnd);
  const lastTen = samples.slice(-10);
  const lastAvg = lastTen.reduce((a, b) => a + b, 0) / lastTen.length;
  const monotonicUp = samples.every((v, i) => i === 0 || v >= samples[i - 1] - 0.05);
  const fellBack = heapEnd < peak - 0.25 || lastAvg < peak - 0.25;
  const pendingClean = pendingSamples.every(n => n === 0);
  report.rounds.memory50 = { heapStart, heapEnd, peak, samples, pendingSamples, monotonicUp, fellBack, pendingClean, rss: rssMB() };
  record('A3-memory-50', pendingClean && (fellBack || !monotonicUp), {
    heapStart, heapEnd, peak, lastAvg: +lastAvg.toFixed(2), monotonicUp, fellBack, pendingClean,
    note: 'drop-reference loop with periodic GC; final heap should return toward baseline rather than climb'
  });

  // ---- A4: fault injection + recovery -------------------------------------
  const worker = (engine as any).worker as BridgeWorker;

  // (a) worker-reported ERROR for one RIG -> caller rejection, engine survives.
  worker.fault = { kind: 'errorReply', armed: true };
  isolated(false);
  const errRes = await watchdog(engine.rig(cylinder), 5000, 'fault-errorReply');
  record('A4-errorReply-rejects', errRes.outcome === 'rejected' && /INJECTED_BINDING_FAILURE/.test(errRes.error ?? ''), errRes);
  const rec1 = await watchdog(engine.rig(cylinder), 10000, 'recovery-after-error');
  record('A4-recovery-after-error', rec1.outcome === 'fulfilled', rec1.outcome === 'fulfilled' ? snapshotArrays(rec1.value as THREE.SkinnedMesh).vertexCount + ' vertices bound' : rec1);

  // (b) worker onerror crash (fatal) -> pending rejects; engine recreates worker.
  worker.fault = { kind: 'crash', armed: true };
  const crashRes = await watchdog(engine.rig(cylinder), 4000, 'fault-crash');
  record('A4-crash-rejects', crashRes.outcome === 'rejected', crashRes);
  const rec2 = await watchdog(engine.rig(cylinder), 15000, 'recovery-after-crash');
  record('A4-recovery-after-crash', rec2.outcome === 'fulfilled', rec2.outcome === 'fulfilled' ? 'new worker bound ' + snapshotArrays(rec2.value as THREE.SkinnedMesh).vertexCount + ' vertices' : rec2);

  // (c) silent hang -> request must be rejected by an internal safety timeout.
  const worker2 = (engine as any).worker as BridgeWorker;
  worker2.fault = { kind: 'silentHang', armed: true };
  const hangRes = await watchdog(engine.rig(cylinder), 8000, 'fault-silentHang');
  record('A4-silentHang-rejects', hangRes.outcome === 'rejected', hangRes);
  const rec3 = await watchdog(engine.rig(cylinder), 15000, 'recovery-after-hang');
  record('A4-recovery-after-hang', rec3.outcome === 'fulfilled', rec3.outcome === 'fulfilled' ? 'bound after hang' : rec3);

  // Final cross-path equality after all faults.
  isolated(true);
  const finalSab = await watchdog(engine.rig(cylinder), 10000, 'final-sab');
  isolated(false);
  const finalXfer = await watchdog(engine.rig(cylinder), 10000, 'final-xfer');
  if (finalSab.outcome === 'fulfilled' && finalXfer.outcome === 'fulfilled') {
    const cmp = compareSnapshots(snapshotArrays(finalSab.value as THREE.SkinnedMesh), snapshotArrays(finalXfer.value as THREE.SkinnedMesh));
    record('A1-final-after-faults', cmp.maxWeightDiff <= 1e-5 && cmp.indexMismatches === 0, cmp);
  }

  // ---- Dispose / teardown --------------------------------------------------
  const lastWorker = (engine as any).worker as BridgeWorker | null;
  engine.dispose();
  gc?.(); gc?.();
  await sleep(50); gc?.();
  report.rounds.afterDispose = {
    heapMB: heapMB(),
    rssMB: rssMB(),
    pending: (engine as any).pendingRequests?.size ?? null,
    worker: !!(engine as any).worker,
    disposed: engine.isDisposed,
    lastWorkerTerminated: lastWorker?.terminated ?? 0,
    disposeCounters
  };
  record(
    'LIFECYCLE-dispose',
    engine.isDisposed === true &&
      (engine as any).worker === null &&
      ((engine as any).pendingRequests?.size ?? 0) === 0 &&
      (lastWorker?.terminated ?? 0) >= 1 &&
      disposeCounters.geometryDispose > 0,
    report.rounds.afterDispose
  );

  // A disposed engine must refuse new bindings instead of silently hanging.
  const afterDispose = await watchdog(engine.rig(cylinder), 3000, 'rig-after-dispose');
  record('LIFECYCLE-rig-after-dispose-rejects', afterDispose.outcome === 'rejected' && /disposed/.test(afterDispose.error ?? ''), afterDispose);

  finish(report.checks.every(c => c.pass) ? 0 : (process.argv.includes('--strict') ? 1 : 0));
}

function finish(code: number) {
  report.finishedAt = new Date().toISOString();
  report.allPass = report.checks.every((c: any) => c.pass);
  const outFile = process.env.REPORT_FILE;
  if (outFile) {
    writeFileSync(outFile, JSON.stringify(report, null, 2));
    console.log(`\nReport written to ${outFile}`);
  }
  console.log(`\n=== PROBE SUMMARY: ${report.checks.filter((c: any) => c.pass).length}/${report.checks.length} checks passed; allPass=${report.allPass} ===`);
  process.exit(code);
}

main().catch((err) => {
  console.error('PROBE FATAL:', err);
  report.fatal = String(err?.stack ?? err);
  finish(process.argv.includes('--strict') ? 1 : 0);
});
