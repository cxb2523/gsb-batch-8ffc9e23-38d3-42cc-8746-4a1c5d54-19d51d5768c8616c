import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as THREE from 'three';
import { AutoRigger } from '../src/core/AutoRigger';
import { JointType } from '../src/types';
import { buildProceduralSkeleton, computeSkinWeights, JOINT_ORDER } from '../src/core/rigPipeline';

type FaultKind = null | 'error' | 'crash' | 'hang';

/**
 * A controllable Worker double that runs the REAL shared rig pipeline core
 * (the same functions the production worker calls) and emulates the two
 * transport buffer contracts. Faults are one-shot and injected through the
 * static controller so tests can drive ERROR / crash / silent-hang paths.
 */
class MockRigWorker {
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: any) => void) | null = null;
  terminated = false;
  static controller: { fault: FaultKind; instances: MockRigWorker[] } = {
    fault: null,
    instances: []
  };

  constructor(public url?: any, public opts?: any) {
    MockRigWorker.controller.instances.push(this);
  }

  postMessage(data: any, _transfers?: any[]): void {
    if (data.type === 'INIT') {
      queueMicrotask(() => this.onmessage?.({ data: { type: 'INIT_DONE', msgId: data.msgId } } as MessageEvent));
      return;
    }

    if (data.type === 'RIG') {
      const fault = MockRigWorker.controller.fault;
      MockRigWorker.controller.fault = null;

      if (fault === 'error') {
        queueMicrotask(() =>
          this.onmessage?.({ data: { type: 'ERROR', msgId: data.msgId, payload: 'MOCK_INJECTED_FAILURE' } } as MessageEvent)
        );
        return;
      }
      if (fault === 'crash') {
        queueMicrotask(() => this.onerror?.({ message: 'MOCK_WORKER_CRASH', type: 'error' }));
        return;
      }
      if (fault === 'hang') {
        // Never reply — the engine's request timeout must reject this.
        return;
      }

      queueMicrotask(() => {
        const p = data.payload;
        const positions = new Float32Array(p.posBuffer);
        const indices = new Uint16Array(p.indicesBuffer);
        const weights = new Float32Array(p.weightsBuffer);
        const rig = buildProceduralSkeleton(positions);
        computeSkinWeights(positions, rig, p.falloff ?? 2.0, indices, weights);

        if (p.mode === 'TRANSFERABLE') {
          this.onmessage?.({
            data: {
              type: 'RIG_DONE',
              msgId: data.msgId,
              payload: { rig, indicesBuffer: p.indicesBuffer, weightsBuffer: p.weightsBuffer }
            }
          } as MessageEvent);
        } else {
          this.onmessage?.({
            data: { type: 'RIG_DONE', msgId: data.msgId, payload: { rig } }
          } as MessageEvent);
        }
      });
    }
  }

  terminate(): void {
    this.terminated = true;
  }
}

function makeMesh(vertices = 240): THREE.Mesh {
  // Deterministic humanoid-ish point grid with exactly `vertices` positions.
  const positions = new Float32Array(vertices * 3);
  for (let i = 0; i < vertices; i++) {
    const t = i / vertices;
    const y = t * 1.8;
    const ring = i % 8;
    const a = (ring / 8) * Math.PI * 2;
    const r = 0.18 + 0.05 * Math.sin(t * Math.PI);
    positions[i * 3 + 0] = Math.cos(a) * r;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = Math.sin(a) * r;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.computeBoundingBox();
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial());
}

describe('AutoRigger dual-path consistency (A1/A2/A5)', () => {
  let originalWorker: any;
  let originalIsolated: any;

  beforeEach(() => {
    originalWorker = (globalThis as any).Worker;
    originalIsolated = (globalThis as any).crossOriginIsolated;
    (globalThis as any).Worker = MockRigWorker;
    MockRigWorker.controller = { fault: null, instances: [] };
  });

  afterEach(() => {
    (globalThis as any).Worker = originalWorker;
    if (originalIsolated === undefined) delete (globalThis as any).crossOriginIsolated;
    else (globalThis as any).crossOriginIsolated = originalIsolated;
    vi.restoreAllMocks();
  });

  it('returns bit-identical weights/indices and matching bounds across SAB and Transferable', async () => {
    const engine = new AutoRigger({ requestTimeoutMs: 5000 });
    const mesh = makeMesh(320);
    const inputBox = mesh.geometry.boundingBox!.clone();

    (globalThis as any).crossOriginIsolated = true;
    const smSab = await engine.rig(mesh);
    const sabWeights = Array.from(smSab.geometry.getAttribute('skinWeight').array as Float32Array);
    const sabIndices = Array.from(smSab.geometry.getAttribute('skinIndex').array as Uint16Array);
    expect(smSab.skeleton.bones).toHaveLength(JOINT_ORDER.length);
    expect(smSab.skeleton.bones.find((b) => b.name === JointType.Hips)).toBeTruthy();

    (globalThis as any).crossOriginIsolated = false;
    const smX = await engine.rig(mesh);
    const xWeights = Array.from(smX.geometry.getAttribute('skinWeight').array as Float32Array);
    const xIndices = Array.from(smX.geometry.getAttribute('skinIndex').array as Uint16Array);

    expect(xIndices).toEqual(sabIndices);
    expect(xWeights).toHaveLength(sabWeights.length);
    for (let i = 0; i < xWeights.length; i++) {
      expect(xWeights[i]).toBe(sabWeights[i]);
    }

    // A2: normalization and <=4 influences on the produced result.
    const V = 320;
    for (let v = 0; v < V; v++) {
      const sum = xWeights[v * 4] + xWeights[v * 4 + 1] + xWeights[v * 4 + 2] + xWeights[v * 4 + 3];
      expect(Math.abs(sum - 1)).toBeLessThan(1e-6);
      let nonzero = 0;
      for (let k = 0; k < 4; k++) if (xWeights[v * 4 + k] > 1e-9) nonzero++;
      expect(nonzero).toBeLessThanOrEqual(4);
    }

    // A5: output geometry bounds match the input mesh within 1e-4.
    smX.geometry.computeBoundingBox();
    const out = smX.geometry.boundingBox!;
    expect(Math.abs(out.min.x - inputBox.min.x)).toBeLessThan(1e-4);
    expect(Math.abs(out.min.y - inputBox.min.y)).toBeLessThan(1e-4);
    expect(Math.abs(out.min.z - inputBox.min.z)).toBeLessThan(1e-4);
    expect(Math.abs(out.max.x - inputBox.max.x)).toBeLessThan(1e-4);
    expect(Math.abs(out.max.y - inputBox.max.y)).toBeLessThan(1e-4);
    expect(Math.abs(out.max.z - inputBox.max.z)).toBeLessThan(1e-4);

    // Hierarchy parent/child correctness on the bound skeleton.
    const byName = new Map(smX.skeleton.bones.map((b) => [b.name, b]));
    expect(byName.get(JointType.Hips)?.children.map((b) => b.name).sort()).toEqual(
      [JointType.Spine, JointType.LeftUpLeg, JointType.RightUpLeg].sort()
    );
    expect(byName.get(JointType.LeftForeArm)?.parent?.name).toBe(JointType.LeftArm);
    expect(byName.get(JointType.RightFoot)?.parent?.name).toBe(JointType.RightLeg);

    engine.dispose();
  });

  it('runs 50 consecutive bindings without pending-request buildup and releases old geometry', async () => {
    const disposeSpy = vi.spyOn(THREE.BufferGeometry.prototype, 'dispose');
    const engine = new AutoRigger({ requestTimeoutMs: 5000 });
    const mesh = makeMesh(128);

    for (let i = 0; i < 50; i++) {
      const sm = await engine.rig(mesh);
      expect(sm).toBeInstanceOf(THREE.SkinnedMesh);
      expect(engine.pendingCount).toBe(0);
    }
    expect(engine.pendingCount).toBe(0);
    // One worker for the whole successful loop; no worker churn.
    expect(MockRigWorker.controller.instances).toHaveLength(1);
    // The engine reclaims each previous unparented binding's geometry; the
    // final active binding is released by dispose() below.
    expect(disposeSpy.mock.calls.length).toBeGreaterThanOrEqual(49);

    engine.dispose();
    expect(engine.isDisposed).toBe(true);
    expect(MockRigWorker.controller.instances[0].terminated).toBe(true);
    expect(engine.pendingCount).toBe(0);
  });
});

describe('AutoRigger error injection and recovery (A4)', () => {
  let originalWorker: any;
  let originalIsolated: any;

  beforeEach(() => {
    originalWorker = (globalThis as any).Worker;
    originalIsolated = (globalThis as any).crossOriginIsolated;
    (globalThis as any).Worker = MockRigWorker;
    (globalThis as any).crossOriginIsolated = false;
    MockRigWorker.controller = { fault: null, instances: [] };
  });

  afterEach(() => {
    (globalThis as any).Worker = originalWorker;
    if (originalIsolated === undefined) delete (globalThis as any).crossOriginIsolated;
    else (globalThis as any).crossOriginIsolated = originalIsolated;
    vi.restoreAllMocks();
  });

  it('rejects the failed request on worker ERROR and the next binding succeeds', async () => {
    const engine = new AutoRigger({ requestTimeoutMs: 5000 });
    await engine.init();
    const mesh = makeMesh(64);

    MockRigWorker.controller.fault = 'error';
    await expect(engine.rig(mesh)).rejects.toThrow('MOCK_INJECTED_FAILURE');
    expect(engine.pendingCount).toBe(0);

    const sm = await engine.rig(mesh);
    expect(sm).toBeInstanceOf(THREE.SkinnedMesh);
    expect(sm.geometry.getAttribute('skinWeight')).toBeDefined();
    expect(engine.pendingCount).toBe(0);
    engine.dispose();
  });

  it('rejects waiting requests on worker onerror crash and transparently recreates the worker', async () => {
    const engine = new AutoRigger({ requestTimeoutMs: 5000 });
    await engine.init();
    const mesh = makeMesh(64);
    const firstWorker = MockRigWorker.controller.instances[0];

    MockRigWorker.controller.fault = 'crash';
    await expect(engine.rig(mesh)).rejects.toThrow(/Worker failure|MOCK_WORKER_CRASH/);
    expect(engine.pendingCount).toBe(0);
    // The dead worker was terminated and detached.
    expect(firstWorker.terminated).toBe(true);
    expect((engine as any).worker).toBeNull();

    // Subsequent binding boots a fresh worker and completes.
    const sm = await engine.rig(mesh);
    expect(sm).toBeInstanceOf(THREE.SkinnedMesh);
    expect(MockRigWorker.controller.instances.length).toBe(2);
    expect(MockRigWorker.controller.instances[1].terminated).toBe(false);
    expect(engine.pendingCount).toBe(0);
    engine.dispose();
  });

  it('rejects a silently hung request via timeout and recovers afterwards', async () => {
    const engine = new AutoRigger({ requestTimeoutMs: 120 });
    await engine.init();
    const mesh = makeMesh(64);

    MockRigWorker.controller.fault = 'hang';
    const start = Date.now();
    await expect(engine.rig(mesh)).rejects.toThrow(/timed out/);
    expect(Date.now() - start).toBeLessThan(2000);
    expect(engine.pendingCount).toBe(0);

    // Timeout restarts the worker; the next normal binding succeeds.
    const sm = await engine.rig(mesh);
    expect(sm).toBeInstanceOf(THREE.SkinnedMesh);
    expect(engine.pendingCount).toBe(0);
    engine.dispose();
  });

  it('dispose() rejects further rig calls instead of hanging', async () => {
    const engine = new AutoRigger({ requestTimeoutMs: 5000 });
    await engine.init();
    engine.dispose();
    await expect(engine.rig(makeMesh(16))).rejects.toThrow(/disposed/);
  });
});
