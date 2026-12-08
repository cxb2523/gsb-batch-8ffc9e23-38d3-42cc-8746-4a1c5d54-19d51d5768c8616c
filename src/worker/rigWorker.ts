/**
 * rigWorker.ts — Web Worker entry for the auto-rig pipeline.
 *
 * The worker is a thin transport adapter: all deterministic rig math lives in
 * `../core/rigPipeline` and is shared identically by the SAB and
 * TRANSFERABLE paths. Message handling is serialized through a promise chain
 * so concurrent RIG requests can never interleave their buffer views or the
 * ONNX session, and a failure in one message is reported as an `ERROR` reply
 * without breaking the chain for subsequent requests.
 */
import * as ort from 'onnxruntime-web';
import { SkeletonRig } from '../types';
import {
  constructSkeleton,
  buildProceduralSkeleton,
  computeSkinWeights,
  validateRigPayload
} from '../core/rigPipeline';

let session: ort.InferenceSession | null = null;

function post(message: Record<string, unknown>, transfer?: Transferable[]): void {
  (self as any).postMessage(message, transfer ?? []);
}

/**
 * Optional ONNX joint detection. When no model/session is available (the
 * common local/CI case — the model file is not shipped), the deterministic
 * procedural skeleton is used.
 */
async function detectJoints(positions: Float32Array): Promise<SkeletonRig> {
  if (!session) {
    return buildProceduralSkeleton(positions);
  }

  let tensor: ort.Tensor | null = null;
  let results: Record<string, ort.Tensor> | null = null;
  try {
    tensor = meshToTensor(positions, 64);
    const feeds: Record<string, ort.Tensor> = { input_tensor: tensor };
    results = await session.run(feeds);
    const keypoints = results.output_keypoints?.data as Float32Array | undefined;
    const confidences = results.output_confidences?.data as Float32Array | undefined;
    if (!keypoints || !confidences || keypoints.length < 60) {
      throw new Error('ONNX joint outputs missing or malformed');
    }
    return constructSkeleton(keypoints, confidences);
  } catch (err) {
    // Any model/runtime failure degrades to the deterministic procedural rig
    // rather than failing the binding (and keeps both transport paths equal).
    console.warn('[rigWorker] ONNX joint detection failed, using procedural rig:', err);
    return buildProceduralSkeleton(positions);
  } finally {
    // Release ORT / tensor backing resources per binding so repeated rigs do
    // not accumulate worker-side heap or WASM allocations.
    try {
      (tensor as any)?.dispose?.();
    } catch { /* noop */ }
    if (results) {
      for (const key of Object.keys(results)) {
        try { (results[key] as any)?.dispose?.(); } catch { /* noop */ }
      }
    }
  }
}

function meshToTensor(positions: Float32Array, resolution: number): ort.Tensor {
  const grid = new Float32Array(1 * 1 * resolution * resolution * resolution);
  const vertexCount = positions.length / 3;

  if (vertexCount === 0) {
    return new ort.Tensor('float32', grid, [1, 1, resolution, resolution, resolution]);
  }

  // 1. Compute Axis-Aligned Bounding Box (AABB)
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

  const rangeX = Math.max(maxX - minX, 1e-5);
  const rangeY = Math.max(maxY - minY, 1e-5);
  const rangeZ = Math.max(maxZ - minZ, 1e-5);
  const maxRange = Math.max(rangeX, rangeY, rangeZ);
  const scale = (resolution - 2) / maxRange;

  // 2. Voxelize mesh surface into 3D density grid
  for (let i = 0; i < vertexCount; i++) {
    const x = positions[i * 3 + 0];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];

    const vx = Math.floor((x - minX) * scale) + 1;
    const vy = Math.floor((y - minY) * scale) + 1;
    const vz = Math.floor((z - minZ) * scale) + 1;

    if (vx >= 0 && vx < resolution && vy >= 0 && vy < resolution && vz >= 0 && vz < resolution) {
      const idx = vx + vy * resolution + vz * resolution * resolution;
      grid[idx] = Math.min(1.0, grid[idx] + 0.25);
    }
  }

  return new ort.Tensor('float32', grid, [1, 1, resolution, resolution, resolution]);
}

async function handleInit(payload: any, msgId: number): Promise<void> {
  const modelPath: string | undefined = payload?.modelPath;
  try {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
    session = await ort.InferenceSession.create(modelPath || '/models/joint_estimator_v1.onnx', {
      executionProviders: ['webgpu', 'webgl', 'wasm']
    });
  } catch (err) {
    // Model unavailable (not shipped / offline): fall back gracefully to the
    // deterministic procedural joint estimator.
    console.warn('[rigWorker] ONNX session unavailable, using procedural rig:', err);
    session = null;
  }
  post({ type: 'INIT_DONE', msgId });
}

async function handleRig(payload: any, msgId: number): Promise<void> {
  // Validates buffer types and exact layouts; throws a coded error otherwise.
  const layout = validateRigPayload(payload);

  const positions = new Float32Array(layout.posBuffer);
  const skinIndices = new Uint16Array(layout.indicesBuffer);
  const skinWeights = new Float32Array(layout.weightsBuffer);

  // One shared core implementation for BOTH transport modes.
  const rig = await detectJoints(positions);
  computeSkinWeights(positions, rig, layout.falloff, skinIndices, skinWeights);

  if (layout.mode === 'TRANSFERABLE') {
    // Ownership of the output ArrayBuffers transfers back to the main thread.
    post(
      { type: 'RIG_DONE', payload: { rig, indicesBuffer: layout.indicesBuffer, weightsBuffer: layout.weightsBuffer }, msgId },
      [layout.indicesBuffer as ArrayBuffer, layout.weightsBuffer as ArrayBuffer]
    );
  } else {
    // SAB: the main thread reads the shared buffers directly; only the rig
    // metadata is returned.
    post({ type: 'RIG_DONE', payload: { rig }, msgId });
  }
}

async function handleMessage(e: MessageEvent): Promise<void> {
  const data = e?.data ?? {};
  const { type, payload, msgId } = data;
  try {
    if (type === 'INIT') {
      await handleInit(payload, msgId);
    } else if (type === 'RIG') {
      await handleRig(payload, msgId);
    } else {
      post({ type: 'ERROR', payload: `ERR_UNKNOWN_MESSAGE: ${String(type)}`, msgId });
    }
  } catch (err: any) {
    // Never leave the main-thread request waiting: report the failure with the
    // original msgId so AutoRigger rejects exactly this request.
    const message = err?.message ? String(err.message) : String(err);
    try {
      post({ type: 'ERROR', payload: message, msgId });
    } catch (postErr) {
      console.error('[rigWorker] failed to post ERROR:', postErr);
    }
  }
}

// Serialize the message pipeline. Each handler is fully awaited before the
// next message is processed; the per-message try/catch inside handleMessage
// guarantees the chain never breaks.
let messageChain: Promise<void> = Promise.resolve();
(self as any).onmessage = (e: MessageEvent) => {
  messageChain = messageChain
    .then(() => handleMessage(e))
    .catch((err) => {
      console.error('[rigWorker] message chain failure:', err);
    });
};
