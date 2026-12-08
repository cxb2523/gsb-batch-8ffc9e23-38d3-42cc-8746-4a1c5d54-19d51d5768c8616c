import { describe, it, expect } from 'vitest';
import {
  JOINT_ORDER,
  buildProceduralSkeleton,
  computeSkinWeights,
  constructSkeleton,
  orderedJointTypes,
  validateRigPayload
} from '../src/core/rigPipeline';
import { JointType } from '../src/types';

function humanoidPositions(): Float32Array {
  // A simple 12-vertex vertical capsule-ish grid spanning y in [0, 2].
  const pts: number[] = [];
  for (let iy = 0; iy < 6; iy++) {
    const y = (iy / 5) * 2;
    const r = 0.25 * (1 - Math.abs(y - 1) / 1.2);
    for (let ia = 0; ia < 4; ia++) {
      const a = (ia / 4) * Math.PI * 2;
      pts.push(Math.cos(a) * Math.max(r, 0.02), y, Math.sin(a) * Math.max(r, 0.02));
    }
  }
  return new Float32Array(pts);
}

describe('rigPipeline deterministic skeleton', () => {
  it('constructs the canonical 20-joint hierarchy with correct parent links', () => {
    const positions = humanoidPositions();
    const rig = buildProceduralSkeleton(positions);

    expect(orderedJointTypes(rig)).toEqual([...JOINT_ORDER]);
    expect(Object.keys(rig.joints)).toHaveLength(JOINT_ORDER.length);
    expect(JOINT_ORDER).toHaveLength(19);

    // Hips is the single root and sits near the pelvis AABB fraction.
    const hips = rig.joints[JointType.Hips].position;
    expect(hips.y).toBeGreaterThan(0.9);
    expect(hips.y).toBeLessThan(1.2);
    expect(hips.x).toBeCloseTo(0, 6);
    expect(hips.z).toBeCloseTo(0, 6);

    // Every hierarchy edge references existing joints and forms a tree.
    const childSet = new Set<string>();
    for (const [parent, children] of Object.entries(rig.hierarchy)) {
      expect(rig.joints[parent as JointType]).toBeDefined();
      for (const child of children) {
        expect(rig.joints[child]).toBeDefined();
        expect(childSet.has(child)).toBe(false, `joint ${child} has two parents`);
        childSet.add(child);
      }
    }
    // Exactly one root (Hips).
    const roots = JOINT_ORDER.filter((t) => !childSet.has(t));
    expect(roots).toEqual([JointType.Hips]);

    // Child local-offset convention: e.g. Head is above Neck in world coords.
    expect(rig.joints[JointType.Head].position.y).toBeGreaterThan(rig.joints[JointType.Neck].position.y);
    expect(rig.joints[JointType.LeftHand].position.x).toBeLessThan(rig.joints[JointType.Hips].position.x);
    expect(rig.joints[JointType.RightHand].position.x).toBeGreaterThan(rig.joints[JointType.Hips].position.x);
  });

  it('constructSkeleton reads flat keypoint arrays in canonical order', () => {
    const kp = new Float32Array(JOINT_ORDER.length * 3);
    const conf = new Float32Array(JOINT_ORDER.length).fill(0.9);
    JOINT_ORDER.forEach((_, i) => {
      kp[i * 3 + 0] = i;
      kp[i * 3 + 1] = 100 + i;
      kp[i * 3 + 2] = -i;
    });
    const rig = constructSkeleton(kp, conf);
    expect(rig.joints[JOINT_ORDER[0]].position).toEqual({ x: 0, y: 100, z: 0 });
    expect(rig.joints[JOINT_ORDER[3]].position).toEqual({ x: 3, y: 103, z: -3 });
    expect(rig.joints[JointType.Head].confidence).toBeCloseTo(0.9);
  });
});

describe('computeSkinWeights invariants (A2)', () => {
  const positions = humanoidPositions();
  const rig = buildProceduralSkeleton(positions);
  const V = positions.length / 3;

  function solveOn(bufferCtor: typeof ArrayBuffer | typeof SharedArrayBuffer) {
    const idxBuffer = new bufferCtor(V * 4 * 2);
    const wBuffer = new bufferCtor(V * 4 * 4);
    const indices = new Uint16Array(idxBuffer);
    const weights = new Float32Array(wBuffer);
    computeSkinWeights(positions, rig, 2.0, indices, weights);
    return { indices, weights };
  }

  it('writes exactly 4 slots per vertex, normalized with <=4 influences and valid indices', () => {
    const { indices, weights } = solveOn(ArrayBuffer);
    const boneCount = JOINT_ORDER.length;

    for (let v = 0; v < V; v++) {
      const sum = weights[v * 4] + weights[v * 4 + 1] + weights[v * 4 + 2] + weights[v * 4 + 3];
      expect(Math.abs(sum - 1)).toBeLessThan(1e-6, `vertex ${v} sum=${sum}`);

      let nonzero = 0;
      for (let k = 0; k < 4; k++) {
        const w = weights[v * 4 + k];
        const idx = indices[v * 4 + k];
        expect(Number.isFinite(w)).toBe(true);
        expect(w).toBeGreaterThanOrEqual(0);
        if (w > 1e-9) {
          nonzero++;
          expect(idx).toBeGreaterThanOrEqual(0);
          expect(idx).toBeLessThan(boneCount);
        }
      }
      expect(nonzero).toBeLessThanOrEqual(4);
    }
  });

  it('produces byte-identical results for SharedArrayBuffer and ArrayBuffer backing (A1 core)', () => {
    const sab = solveOn(SharedArrayBuffer);
    const ab = solveOn(ArrayBuffer);

    expect(Array.from(sab.indices)).toEqual(Array.from(ab.indices));
    for (let i = 0; i < sab.weights.length; i++) {
      // Exact float32 bit equality is required across transport paths.
      expect(sab.weights[i]).toBe(ab.weights[i]);
    }
  });

  it('is deterministic across repeated solves and falloff values', () => {
    const a = solveOn(ArrayBuffer);
    const b = solveOn(ArrayBuffer);
    expect(Array.from(a.indices)).toEqual(Array.from(b.indices));
    expect(Array.from(a.weights)).toEqual(Array.from(b.weights));

    const w2 = new Float32Array(V * 4);
    computeSkinWeights(positions, rig, 2.5, new Uint16Array(V * 4 * 2), w2);
    // Different falloff must still normalize per vertex.
    for (let v = 0; v < V; v++) {
      const sum = w2[v * 4] + w2[v * 4 + 1] + w2[v * 4 + 2] + w2[v * 4 + 3];
      expect(Math.abs(sum - 1)).toBeLessThan(1e-6);
    }
  });

  it('handles a one-bone rig (test doubles / partial rigs) without throwing', () => {
    const partial: any = {
      joints: { [JointType.Hips]: { type: JointType.Hips, position: { x: 0, y: 0, z: 0 }, confidence: 1 } },
      hierarchy: { [JointType.Hips]: [] }
    };
    const indices = new Uint16Array(V * 4);
    const weights = new Float32Array(V * 4);
    expect(() => computeSkinWeights(positions, partial, 2, indices, weights)).not.toThrow();
    for (let v = 0; v < V; v++) {
      expect(indices[v * 4]).toBe(0);
      expect(weights[v * 4]).toBeCloseTo(1, 6);
      expect(weights[v * 4 + 1]).toBe(0);
    }
  });

  it('validates buffer layout and rejects malformed payloads', () => {
    expect(() => validateRigPayload({})).toThrow(/ERR_INVALID_BUFFER/);
    const pos = new Float32Array(9);
    const badIdx = new ArrayBuffer(99);
    const goodW = new ArrayBuffer(3 * 4 * 4 * 4);
    expect(() =>
      validateRigPayload({ mode: 'SAB', posBuffer: pos.buffer, indicesBuffer: badIdx, weightsBuffer: goodW })
    ).toThrow(/ERR_OUT_OF_BOUNDS/);

    const V = 3;
    const ok = validateRigPayload({
      mode: 'TRANSFERABLE',
      posBuffer: new ArrayBuffer(V * 3 * 4),
      indicesBuffer: new ArrayBuffer(V * 4 * 2),
      weightsBuffer: new ArrayBuffer(V * 4 * 4),
      falloff: 2
    });
    expect(ok.vertexCount).toBe(V);
    expect(ok.falloff).toBe(2);
  });
});
