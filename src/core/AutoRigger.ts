import * as THREE from 'three';
import { MeshAnalyzer } from '../topology/MeshAnalyzer';
import { ProceduralIK } from '../ik/ProceduralIK';
import { RiggingOptions, IKTarget, SkeletonRig } from '../types';
import { orderedJointTypes } from '../core/rigPipeline';

export interface AutoRiggerOptions extends RiggingOptions {
  /**
   * Maximum time (ms) to wait for a worker RIG/INIT response before the
   * waiting request is rejected and the worker is restarted.
   * Default: 15000. Set to 0 to disable the timeout safety net.
   */
  requestTimeoutMs?: number;
}

export class RigRequestTimeoutError extends Error {
  readonly code = 'ERR_REQUEST_TIMEOUT';
  constructor(message: string) {
    super(message);
    this.name = 'RigRequestTimeoutError';
  }
}

interface PendingRequest {
  resolve: (value: any) => void;
  reject: (reason?: unknown) => void;
  timer: ReturnType<typeof setTimeout> | null;
}

interface BindingRecord {
  skinnedMesh: THREE.SkinnedMesh;
  geometry: THREE.BufferGeometry;
  skeleton: THREE.Skeleton;
}

/**
 * Dual-Pipe Autonomous Auto-Rigging engine.
 *
 * Transport selection is automatic and per-call:
 *  1. If the page is cross-origin isolated and SharedArrayBuffer is available,
 *     the SAB zero-copy path is used (worker writes shared buffers directly).
 *  2. Otherwise the universal Transferable ArrayBuffer path is used.
 *
 * Both paths execute the SAME deterministic core in the worker
 * (`src/core/rigPipeline.ts`), so weights and hierarchy are numerically
 * identical. The engine owns the worker and all pending requests: worker
 * errors, malformed replies and timeouts reject waiting promises instead of
 * leaving them hanging, and the worker is transparently restarted so later
 * bindings still succeed.
 */
export class AutoRigger {
  private analyzer: MeshAnalyzer;
  private ikSolver: ProceduralIK;
  private worker: Worker | null = null;
  private isInitialized = false;
  private initPromise: Promise<void> | null = null;
  private disposed = false;
  private msgIdCounter = 0;
  private pendingRequests = new Map<number, PendingRequest>();
  private activeBinding: BindingRecord | null = null;
  private activeSkeleton?: THREE.Skeleton;
  private readonly options: AutoRiggerOptions;
  private readonly requestTimeoutMs: number;

  constructor(options: AutoRiggerOptions = {}) {
    this.options = options;
    this.requestTimeoutMs = options.requestTimeoutMs ?? 15_000;
    this.analyzer = new MeshAnalyzer();
    this.ikSolver = new ProceduralIK(options.ikIterations ?? 15);
  }

  /** Number of currently unsettled worker requests (diagnostic / tests). */
  get pendingCount(): number {
    return this.pendingRequests.size;
  }

  /** Whether the engine is disposed and can no longer bind. */
  get isDisposed(): boolean {
    return this.disposed;
  }

  /**
   * Detects the SharedArrayBuffer zero-copy environment. Evaluated on every
   * `rig()` call so toggling cross-origin isolation between runs is respected.
   */
  supportsSharedMemory(): boolean {
    return (
      typeof SharedArrayBuffer !== 'undefined' &&
      typeof (globalThis as any).crossOriginIsolated === 'boolean' &&
      (globalThis as any).crossOriginIsolated === true
    );
  }

  /**
   * Boots the worker and completes the INIT handshake. Idempotent and safe to
   * call concurrently; after a fatal worker failure the next call reboots.
   */
  async init(): Promise<void> {
    if (this.disposed) {
      throw new Error('[AutoRig] Engine has been disposed; create a new AutoRigger.');
    }
    if (this.isInitialized && this.worker) return;
    if (!this.initPromise) {
      this.initPromise = this.startWorker().finally(() => {
        this.initPromise = null;
      });
    }
    await this.initPromise;
  }

  private async startWorker(): Promise<void> {
    this.teardownWorker(false);

    // Fallback URL resolving for both Vite source and plain build output.
    const workerUrl = new URL(
      // @ts-ignore - import.meta.env is provided by bundlers; undefined in plain Node builds
      import.meta.env ? '../worker/rigWorker.ts' : './worker/rigWorker.js',
      import.meta.url
    );

    const worker = new Worker(workerUrl, { type: 'module' });
    this.worker = worker;
    worker.onmessage = (e: MessageEvent) => this.handleWorkerMessage(e);
    worker.onerror = (e: ErrorEvent) => this.handleWorkerError(e);

    try {
      await this.postWorkerMessage(
        'INIT',
        { modelPath: this.options.modelPath || '/models/joint_estimator_v1.onnx' },
        [],
        this.requestTimeoutMs
      );
    } catch (err) {
      this.teardownWorker(true, err instanceof Error ? err : new Error(String(err)));
      throw err;
    }

    this.isInitialized = true;
    console.log('[AutoRig] Ready.');
  }

  /**
   * Tears down the current worker. When `rejectPending` is true every waiting
   * request is rejected first (used on fatal worker errors / timeouts).
   */
  private teardownWorker(rejectPending: boolean, reason?: unknown): void {
    const worker = this.worker;
    if (worker) {
      try {
        worker.onmessage = null;
        worker.onerror = null;
        worker.terminate();
      } catch {
        /* termination is best-effort */
      }
    }
    this.worker = null;
    this.isInitialized = false;
    if (rejectPending) {
      const error = reason instanceof Error ? reason : new Error('[AutoRig] Worker is unavailable.');
      this.failAllPending(error);
    }
  }

  private failAllPending(error: Error): void {
    for (const [msgId, req] of this.pendingRequests) {
      if (req.timer) clearTimeout(req.timer);
      this.pendingRequests.delete(msgId);
      req.reject(error);
    }
  }

  private handleWorkerError(event: ErrorEvent | { message?: string } | any): void {
    const message = event?.message ? String(event.message) : 'Unknown worker error';
    console.error('[AutoRig] Worker error:', event);
    // A worker `error` event means the worker failed at module/load level or
    // escaped its handler. Reject all waiting requests and drop the dead
    // worker; the next rig() transparently starts a replacement.
    this.teardownWorker(true, new Error(`[AutoRig] Worker failure: ${message}`));
  }

  private handleWorkerMessage(e: MessageEvent): void {
    const data = e?.data ?? {};
    const { type, payload, msgId } = data as { type?: string; payload?: any; msgId?: number };
    const req = this.pendingRequests.get(msgId as number);

    if (!req) {
      if (type === 'ERROR') {
        console.error('[AutoRig] Worker error for unknown request:', payload);
      }
      return;
    }

    if (req.timer) clearTimeout(req.timer);
    this.pendingRequests.delete(msgId as number);

    if (type === 'ERROR') {
      const message = typeof payload === 'string'
        ? payload
        : (payload?.message ?? 'Worker reported a binding error');
      req.reject(new Error(message));
      return;
    }

    req.resolve(payload);
  }

  private postWorkerMessage(
    type: string,
    payload: any,
    transfers: Transferable[] = [],
    timeoutMs: number = this.requestTimeoutMs
  ): Promise<any> {
    return new Promise((resolve, reject) => {
      if (!this.worker) {
        reject(new Error('[AutoRig] Worker is not running.'));
        return;
      }

      const msgId = ++this.msgIdCounter;
      const entry: PendingRequest = { resolve, reject, timer: null };

      if (timeoutMs > 0) {
        entry.timer = setTimeout(() => {
          if (!this.pendingRequests.has(msgId)) return;
          this.pendingRequests.delete(msgId);
          entry.timer = null;
          const error = new RigRequestTimeoutError(
            `[AutoRig] ${type} request #${msgId} timed out after ${timeoutMs}ms without a worker response`
          );
          reject(error);
          // A non-responding worker may be stuck; restart it so subsequent
          // bindings are not blocked behind the wedged request.
          this.teardownWorker(true, new Error(`[AutoRig] Worker restarted after ${type} timeout.`));
        }, timeoutMs);
      }

      this.pendingRequests.set(msgId, entry);

      try {
        this.worker.postMessage({ type, payload, msgId }, transfers);
      } catch (err) {
        if (entry.timer) clearTimeout(entry.timer);
        this.pendingRequests.delete(msgId);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  /**
   * Binds `mesh` and returns a usable THREE.SkinnedMesh. The same input mesh
   * produces numerically identical weights and hierarchy under the SAB and
   * Transferable paths.
   */
  async rig(mesh: THREE.Mesh): Promise<THREE.SkinnedMesh> {
    if (this.disposed) {
      throw new Error('[AutoRig] Engine has been disposed; create a new AutoRigger.');
    }

    // Lazy boot / transparent recovery after a worker crash or timeout.
    await this.init();
    if (!this.worker) throw new Error('[AutoRig] Worker unavailable after initialization.');

    const geometry = mesh.geometry;
    const positions = geometry.attributes.position?.array as Float32Array | undefined;
    if (!positions || !(positions instanceof Float32Array)) {
      throw new Error('[AutoRig] Mesh geometry must have a Float32Array "position" attribute.');
    }

    const vertexCount = positions.length / 3;
    if (!Number.isFinite(vertexCount) || vertexCount <= 0 || positions.length % 3 !== 0) {
      throw new Error('[AutoRig] Mesh has no valid vertices to bind.');
    }

    const falloff = this.options.skinningFalloff ?? 2.0;
    let rig: SkeletonRig;
    let skinIndices: Uint16Array;
    let skinWeights: Float32Array;

    if (this.supportsSharedMemory()) {
      // Tier 1: SharedArrayBuffer zero-copy (cross-origin isolated page).
      const posBuffer = new SharedArrayBuffer(positions.length * Float32Array.BYTES_PER_ELEMENT);
      new Float32Array(posBuffer).set(positions);

      const indicesBuffer = new SharedArrayBuffer(vertexCount * 4 * Uint16Array.BYTES_PER_ELEMENT);
      const weightsBuffer = new SharedArrayBuffer(vertexCount * 4 * Float32Array.BYTES_PER_ELEMENT);

      const payload = await this.postWorkerMessage('RIG', {
        mode: 'SAB',
        posBuffer,
        indicesBuffer,
        weightsBuffer,
        falloff
      });

      rig = payload?.rig as SkeletonRig;
      // The worker writes directly into the shared buffers; read them here.
      skinIndices = new Uint16Array(indicesBuffer);
      skinWeights = new Float32Array(weightsBuffer);
    } else {
      // Tier 2: universal Transferable ArrayBuffers (works without COOP/COEP).
      const posBuffer = new Float32Array(positions).buffer;
      const indicesBuffer = new ArrayBuffer(vertexCount * 4 * Uint16Array.BYTES_PER_ELEMENT);
      const weightsBuffer = new ArrayBuffer(vertexCount * 4 * Float32Array.BYTES_PER_ELEMENT);

      const payload = await this.postWorkerMessage(
        'RIG',
        { mode: 'TRANSFERABLE', posBuffer, indicesBuffer, weightsBuffer, falloff },
        [posBuffer, indicesBuffer, weightsBuffer]
      );

      rig = payload?.rig as SkeletonRig;
      // Prefer the buffers returned (and transferred back) by the worker;
      // fall back to the local allocations for test doubles that echo nothing.
      const returnedIndices = (payload?.indicesBuffer as ArrayBuffer | undefined) ?? indicesBuffer;
      const returnedWeights = (payload?.weightsBuffer as ArrayBuffer | undefined) ?? weightsBuffer;
      skinIndices = new Uint16Array(returnedIndices);
      skinWeights = new Float32Array(returnedWeights);
    }

    if (!rig || !rig.joints || !rig.hierarchy || orderedJointTypes(rig).length === 0) {
      throw new Error('[AutoRig] Worker returned an invalid skeleton rig.');
    }
    if (skinIndices.length !== vertexCount * 4 || skinWeights.length !== vertexCount * 4) {
      throw new Error(
        `[AutoRig] Weight buffer layout mismatch: expected ${vertexCount * 4} slots, ` +
        `got indices=${skinIndices.length} weights=${skinWeights.length}`
      );
    }

    const skinnedMesh = this.analyzer.bindSkeletonWithWeights(mesh, rig, skinIndices, skinWeights);

    const previous = this.activeBinding;
    this.activeSkeleton = skinnedMesh.skeleton;
    this.activeBinding = {
      skinnedMesh,
      geometry: skinnedMesh.geometry,
      skeleton: skinnedMesh.skeleton
    };

    // Reclaim the previous binding when the caller never attached it to a
    // scene graph (the repeated-bind loop case). Meshes the caller added to
    // a scene are left under caller ownership.
    if (previous && previous.skinnedMesh !== skinnedMesh && !previous.skinnedMesh.parent) {
      this.releaseBindingResources(previous.skinnedMesh);
    }

    return skinnedMesh;
  }

  /**
   * Alias for `rig(mesh)` for backward compatibility.
   */
  async autoRig(mesh: THREE.Mesh): Promise<THREE.SkinnedMesh> {
    return this.rig(mesh);
  }

  /**
   * Releases GPU/JS resources owned by a bound SkinnedMesh (geometry buffers
   * and skeleton textures). Safe to call for bindings the caller no longer
   * needs; does not terminate the worker.
   */
  disposeBinding(skinnedMesh: THREE.SkinnedMesh | null | undefined): void {
    if (!skinnedMesh) return;
    this.releaseBindingResources(skinnedMesh);
    if (this.activeBinding?.skinnedMesh === skinnedMesh) {
      this.activeBinding = null;
      if (this.activeSkeleton === skinnedMesh.skeleton) this.activeSkeleton = undefined;
    }
  }

  private releaseBindingResources(skinnedMesh: THREE.SkinnedMesh): void {
    try {
      skinnedMesh.geometry?.dispose();
    } catch (err) {
      console.warn('[AutoRig] geometry dispose failed:', err);
    }
    try {
      skinnedMesh.skeleton?.dispose();
    } catch (err) {
      console.warn('[AutoRig] skeleton dispose failed:', err);
    }
    // Detach the root bone from the mesh so the Object3D graph and its
    // matrices become collectable when the caller drops the SkinnedMesh.
    const rootBone = skinnedMesh.skeleton?.bones?.[0];
    if (rootBone && rootBone.parent === skinnedMesh) {
      skinnedMesh.remove(rootBone);
    }
  }

  /**
   * Full engine teardown: rejects any in-flight requests, terminates the
   * worker and releases the active binding's resources. The engine cannot be
   * reused after `dispose()`; construct a new instance.
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.failAllPending(new Error('[AutoRig] Engine was disposed.'));
    this.teardownWorker(false);
    if (this.activeBinding) {
      this.releaseBindingResources(this.activeBinding.skinnedMesh);
      this.activeBinding = null;
    }
    this.activeSkeleton = undefined;
  }

  /** Alias matching the documented `Engine.destroy()` lifecycle. */
  destroy(): void {
    this.dispose();
  }

  animate(): void {
    if (this.activeSkeleton) {
      this.ikSolver.solve(this.activeSkeleton);
    }
  }

  setIKTarget(target: IKTarget): void {
    this.ikSolver.addTarget(target);
  }
}

export { AutoRigger as RiggingEngine };
