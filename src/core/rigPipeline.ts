/**
 * rigPipeline.ts — Transport-independent auto-rigging core.
 *
 * This module is the SINGLE source of truth for skeleton construction and
 * skin-weight solving. The Web Worker (src/worker/rigWorker.ts) calls these
 * functions for BOTH transport modes (SharedArrayBuffer zero-copy and
 * transferable ArrayBuffers), so the two environments can never drift in
 * numerical output. The functions are pure apart from writing into the
 * caller-provided output arrays and are isomorphic (no DOM / Worker / three
 * dependency), which makes them directly testable in Node.
 */
import { JointType, SkeletonRig } from '../types';

/** Maximum number of bone influences stored per vertex (GPU skinning limit). */
export const MAX_INFLUENCES = 4;

/** Total floats per vertex in the skin weight buffer (4 influences). */
export const WEIGHT_STRIDE = MAX_INFLUENCES;

/** Bytes per index/weight element. */
export const INDEX_BYTES = Uint16Array.BYTES_PER_ELEMENT;
export const WEIGHT_BYTES = Float32Array.BYTES_PER_ELEMENT;
export const POSITION_BYTES = Float32Array.BYTES_PER_ELEMENT;

/**
 * Canonical joint order. `constructSkeleton` inserts joints in this order and
 * `MeshAnalyzer.createBones` builds `THREE.Skeleton.bones` in the same order,
 * so skin index `i` always addresses the same bone on every path.
 */
export const JOINT_ORDER: readonly JointType[] = Object.values(JointType) as JointType[];

/**
 * Returns the ordered joint types used for weight indices and bone creation.
 * Canonical `JointType` order wins; any extra joints present in a rig (for
 * example from a different estimator) are appended deterministically.
 */
export function orderedJointTypes(rig: SkeletonRig): JointType[] {
  const joints = rig?.joints ?? ({} as Record<JointType, unknown>);
  const ordered: JointType[] = [];
  const seen = new Set<string>();
  for (const type of JOINT_ORDER) {
    if (joints[type]) {
      ordered.push(type);
      seen.add(type);
    }
  }
  for (const key of Object.keys(joints)) {
    if (!seen.has(key)) ordered.push(key as JointType);
  }
  return ordered;
}

/**
 * Builds the canonical 20-joint humanoid skeleton from flat keypoint arrays
 * laid out as `[x0,y0,z0, x1,y1,z1, ...]` in `JOINT_ORDER`.
 */
export function constructSkeleton(keypoints: Float32Array, confidences: Float32Array): SkeletonRig {
  const joints = {} as Record<JointType, import('../types').Joint>;
  // Canonicalize -0 to +0 so serialized / compared joint coordinates are
  // bit-stable across environments and transport paths.
  const zeroSafe = (v: number | undefined): number => {
    const n = v ?? 0;
    return n === 0 ? 0 : n;
  };

  for (let i = 0; i < JOINT_ORDER.length; i++) {
    const type = JOINT_ORDER[i];
    joints[type] = {
      type,
      position: {
        x: zeroSafe(keypoints[i * 3 + 0]),
        y: zeroSafe(keypoints[i * 3 + 1]),
        z: zeroSafe(keypoints[i * 3 + 2])
      },
      confidence: confidences?.[i] ?? 1
    };
  }

  const hierarchy: Record<JointType, JointType[]> = {
    [JointType.Hips]: [JointType.Spine, JointType.LeftUpLeg, JointType.RightUpLeg],
    [JointType.Spine]: [JointType.Chest],
    [JointType.Chest]: [JointType.Neck, JointType.LeftShoulder, JointType.RightShoulder],
    [JointType.Neck]: [JointType.Head],
    [JointType.Head]: [],
    [JointType.LeftShoulder]: [JointType.LeftArm],
    [JointType.LeftArm]: [JointType.LeftForeArm],
    [JointType.LeftForeArm]: [JointType.LeftHand],
    [JointType.LeftHand]: [],
    [JointType.RightShoulder]: [JointType.RightArm],
    [JointType.RightArm]: [JointType.RightForeArm],
    [JointType.RightForeArm]: [JointType.RightHand],
    [JointType.RightHand]: [],
    [JointType.LeftUpLeg]: [JointType.LeftLeg],
    [JointType.LeftLeg]: [JointType.LeftFoot],
    [JointType.LeftFoot]: [],
    [JointType.RightUpLeg]: [JointType.RightLeg],
    [JointType.RightLeg]: [JointType.RightFoot],
    [JointType.RightFoot]: []
  };

  return { joints, hierarchy };
}

/**
 * Procedural joint estimation from a static mesh's positions. The skeleton is
 * derived solely from the mesh AABB, which makes it deterministic and identical
 * regardless of transport path or runtime environment.
 */
export function buildProceduralSkeleton(positions: Float32Array): SkeletonRig {
  const vertexCount = positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < vertexCount; i++) {
    const x = positions[i * 3 + 0];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  // Defensive fallback for empty / degenerate inputs.
  if (!Number.isFinite(minX)) {
    minX = maxX = minY = maxY = minZ = maxZ = 0;
  }

  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const h = Math.max(maxY - minY, 1e-4);

  const keypointMap: Record<JointType, { x: number; y: number; z: number }> = {
    [JointType.Hips]: { x: cx, y: minY + 0.52 * h, z: cz },
    [JointType.Spine]: { x: cx, y: minY + 0.62 * h, z: cz },
    [JointType.Chest]: { x: cx, y: minY + 0.74 * h, z: cz },
    [JointType.Neck]: { x: cx, y: minY + 0.84 * h, z: cz },
    [JointType.Head]: { x: cx, y: minY + 0.94 * h, z: cz },
    [JointType.LeftShoulder]: { x: cx - 0.12 * h, y: minY + 0.80 * h, z: cz },
    [JointType.RightShoulder]: { x: cx + 0.12 * h, y: minY + 0.80 * h, z: cz },
    [JointType.LeftArm]: { x: cx - 0.22 * h, y: minY + 0.72 * h, z: cz },
    [JointType.RightArm]: { x: cx + 0.22 * h, y: minY + 0.72 * h, z: cz },
    [JointType.LeftForeArm]: { x: cx - 0.32 * h, y: minY + 0.55 * h, z: cz },
    [JointType.RightForeArm]: { x: cx + 0.32 * h, y: minY + 0.55 * h, z: cz },
    [JointType.LeftHand]: { x: cx - 0.40 * h, y: minY + 0.40 * h, z: cz },
    [JointType.RightHand]: { x: cx + 0.40 * h, y: minY + 0.40 * h, z: cz },
    [JointType.LeftUpLeg]: { x: cx - 0.08 * h, y: minY + 0.48 * h, z: cz },
    [JointType.RightUpLeg]: { x: cx + 0.08 * h, y: minY + 0.48 * h, z: cz },
    [JointType.LeftLeg]: { x: cx - 0.08 * h, y: minY + 0.26 * h, z: cz },
    [JointType.RightLeg]: { x: cx + 0.08 * h, y: minY + 0.26 * h, z: cz },
    [JointType.LeftFoot]: { x: cx - 0.09 * h, y: minY + 0.04 * h, z: cz + 0.05 * h },
    [JointType.RightFoot]: { x: cx + 0.09 * h, y: minY + 0.04 * h, z: cz + 0.05 * h }
  };

  const keypoints = new Float32Array(JOINT_ORDER.length * 3);
  const confidences = new Float32Array(JOINT_ORDER.length);

  for (let i = 0; i < JOINT_ORDER.length; i++) {
    const pt = keypointMap[JOINT_ORDER[i]] || { x: cx, y: minY + 0.5 * h, z: cz };
    keypoints[i * 3 + 0] = pt.x;
    keypoints[i * 3 + 1] = pt.y;
    keypoints[i * 3 + 2] = pt.z;
    confidences[i] = 1.0;
  }

  return constructSkeleton(keypoints, confidences);
}

/** Point-to-segment distance (segment collapses to a point for zero length). */
export function distToSegment(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const apx = px - ax;
  const apy = py - ay;
  const apz = pz - az;

  const abLenSq = abx * abx + aby * aby + abz * abz;
  if (abLenSq < 1e-8) {
    return Math.sqrt(apx * apx + apy * apy + apz * apz);
  }

  const t = Math.max(0, Math.min(1, (apx * abx + apy * aby + apz * abz) / abLenSq));
  const projX = ax + t * abx;
  const projY = ay + t * aby;
  const projZ = az + t * abz;

  const dx = px - projX;
  const dy = py - projY;
  const dz = pz - projZ;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

interface WeightCandidate {
  /** Bone index into `orderedJointTypes(rig)` / `THREE.Skeleton.bones`. */
  boneIdx: number;
  /** Stable segment insertion order (deterministic tie-break). */
  order: number;
  weight: number;
}

/**
 * Solves bounded, normalized skin weights into the caller's buffers.
 *
 * Contract (enforced for every vertex):
 *  - exactly {@link MAX_INFLUENCES} slots are written;
 *  - at most 4 bones receive non-zero weight;
 *  - weights are non-negative and sum to 1 (a float32 residual correction is
 *    applied to the largest influence so the stored values normalize tightly);
 *  - indices are valid bone indices, with unused slots set to `0`/`0.0`;
 *  - output is deterministic for identical inputs on every transport path.
 */
export function computeSkinWeights(
  positions: Float32Array,
  rig: SkeletonRig,
  falloff: number,
  skinIndices: Uint16Array,
  skinWeights: Float32Array
): void {
  const vertexCount = positions.length / 3;
  const boneTypes = orderedJointTypes(rig);

  // Build bone capsules from the hierarchy. Each non-leaf joint owns the
  // segment to each of its children; leaf joints become point capsules.
  const segments: { boneIdx: number; ax: number; ay: number; az: number; bx: number; by: number; bz: number }[] = [];
  for (let b = 0; b < boneTypes.length; b++) {
    const parentType = boneTypes[b];
    const parentPos = rig.joints[parentType].position;
    const children = rig.hierarchy[parentType] || [];

    if (children.length > 0) {
      for (const childType of children) {
        const childPos = rig.joints[childType]?.position;
        if (!childPos) continue;
        segments.push({
          boneIdx: b,
          ax: parentPos.x, ay: parentPos.y, az: parentPos.z,
          bx: childPos.x, by: childPos.y, bz: childPos.z
        });
      }
    } else {
      segments.push({
        boneIdx: b,
        ax: parentPos.x, ay: parentPos.y, az: parentPos.z,
        bx: parentPos.x, by: parentPos.y, bz: parentPos.z
      });
    }
  }

  const safeFalloff = Number.isFinite(falloff) ? falloff : 2.0;

  for (let i = 0; i < vertexCount; i++) {
    const vx = positions[i * 3 + 0];
    const vy = positions[i * 3 + 1];
    const vz = positions[i * 3 + 2];

    const candidates: WeightCandidate[] = new Array(segments.length);
    for (let s = 0; s < segments.length; s++) {
      const seg = segments[s];
      const dist = distToSegment(vx, vy, vz, seg.ax, seg.ay, seg.az, seg.bx, seg.by, seg.bz);
      candidates[s] = {
        boneIdx: seg.boneIdx,
        order: s,
        weight: 1.0 / Math.pow(dist + 0.001, safeFalloff)
      };
    }

    // Descending weight; deterministic tie-break by bone index then segment
    // order so symmetric meshes yield stable, environment-independent slots.
    candidates.sort((a, b) =>
      b.weight - a.weight || a.boneIdx - b.boneIdx || a.order - b.order
    );

    const top4 = candidates.slice(0, MAX_INFLUENCES);
    let totalWeight = 0;
    for (const c of top4) totalWeight += c.weight;

    const baseIndices = [0, 0, 0, 0];
    const baseWeights = [0, 0, 0, 0];

    if (totalWeight > 0 && Number.isFinite(totalWeight)) {
      for (let k = 0; k < MAX_INFLUENCES; k++) {
        const c = top4[k];
        if (c) {
          baseIndices[k] = c.boneIdx;
          baseWeights[k] = c.weight / totalWeight;
        }
      }
    } else if (candidates.length > 0) {
      // Degenerate defensive fallback: single nearest bone takes full weight.
      baseIndices[0] = candidates[0].boneIdx;
      baseWeights[0] = 1;
    } else {
      baseIndices[0] = 0;
      baseWeights[0] = 1;
    }

    // Write through Float32 views (the GPU buffer type) and correct the
    // rounding residual on the largest slot so the four stored values sum to
    // 1 as closely as float32 allows.
    const outWeights = new Float32Array(MAX_INFLUENCES);
    for (let k = 0; k < MAX_INFLUENCES; k++) outWeights[k] = baseWeights[k];
    let sum32 = 0;
    let largest = 0;
    for (let k = 0; k < MAX_INFLUENCES; k++) {
      sum32 += outWeights[k];
      if (outWeights[k] > outWeights[largest]) largest = k;
    }
    outWeights[largest] = outWeights[largest] + (1 - sum32);

    for (let k = 0; k < MAX_INFLUENCES; k++) {
      skinIndices[i * WEIGHT_STRIDE + k] = baseIndices[k] & 0xffff;
      skinWeights[i * WEIGHT_STRIDE + k] = outWeights[k];
    }
  }
}

export interface RigBufferLayout {
  vertexCount: number;
  positionBytes: number;
  indexBytes: number;
  weightBytes: number;
}

/** Computes the exact byte layout of a RIG message's three buffers. */
export function rigBufferLayout(vertexCount: number): RigBufferLayout {
  return {
    vertexCount,
    positionBytes: vertexCount * 3 * POSITION_BYTES,
    indexBytes: vertexCount * WEIGHT_STRIDE * INDEX_BYTES,
    weightBytes: vertexCount * WEIGHT_STRIDE * WEIGHT_BYTES
  };
}

function isBufferLike(b: unknown): b is ArrayBuffer | SharedArrayBuffer {
  return typeof ArrayBuffer !== 'undefined' && (b instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && b instanceof SharedArrayBuffer));
}

/**
 * Validates a RIG payload's buffers before computation. Throws a coded error
 * (caught by the worker and reported as `ERROR`) for malformed transport data
 * instead of producing corrupt weights or hanging.
 */
export function validateRigPayload(payload: any): RigBufferLayout & {
  posBuffer: ArrayBuffer | SharedArrayBuffer;
  indicesBuffer: ArrayBuffer | SharedArrayBuffer;
  weightsBuffer: ArrayBuffer | SharedArrayBuffer;
  falloff: number;
  mode: string;
} {
  const { mode, posBuffer, indicesBuffer, weightsBuffer, falloff } = payload ?? {};

  if (!isBufferLike(posBuffer)) throw new Error('ERR_INVALID_BUFFER: posBuffer is missing or not an ArrayBuffer/SharedArrayBuffer');
  if (!isBufferLike(indicesBuffer)) throw new Error('ERR_INVALID_BUFFER: indicesBuffer is missing or not an ArrayBuffer/SharedArrayBuffer');
  if (!isBufferLike(weightsBuffer)) throw new Error('ERR_INVALID_BUFFER: weightsBuffer is missing or not an ArrayBuffer/SharedArrayBuffer');

  if (posBuffer.byteLength === 0 || posBuffer.byteLength % (3 * POSITION_BYTES) !== 0) {
    throw new Error(`ERR_INVALID_BUFFER: posBuffer byteLength ${posBuffer.byteLength} is not a multiple of ${3 * POSITION_BYTES}`);
  }

  const vertexCount = posBuffer.byteLength / (3 * POSITION_BYTES);
  const layout = rigBufferLayout(vertexCount);

  if (indicesBuffer.byteLength !== layout.indexBytes) {
    throw new Error(`ERR_OUT_OF_BOUNDS: indicesBuffer byteLength ${indicesBuffer.byteLength} != expected ${layout.indexBytes} for ${vertexCount} vertices`);
  }
  if (weightsBuffer.byteLength !== layout.weightBytes) {
    throw new Error(`ERR_OUT_OF_BOUNDS: weightsBuffer byteLength ${weightsBuffer.byteLength} != expected ${layout.weightBytes} for ${vertexCount} vertices`);
  }

  return {
    ...layout,
    mode: String(mode ?? 'UNKNOWN'),
    posBuffer,
    indicesBuffer,
    weightsBuffer,
    falloff: typeof falloff === 'number' && Number.isFinite(falloff) ? falloff : 2.0
  };
}
