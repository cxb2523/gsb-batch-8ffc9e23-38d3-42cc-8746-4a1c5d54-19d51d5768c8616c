# Local Acceptance Probes (A1–A5)

These probes exercise the **real** `src/core/AutoRigger.ts` and the **real**
`src/worker/rigWorker.ts` (bundled with the repo's esbuild) through a faithful
in-process worker bridge that emulates the browser message wire:

- `SharedArrayBuffer` buffers keep shared identity (SAB path);
- `ArrayBuffer` messages are `structuredClone`d with the transfer list, which
  detaches the sender's buffers exactly like a real Worker (Transferable path);
- the real worker message handler runs through its serialized pipeline.

The ONNX runtime is aliased to a small stub in the probe bundle because the
model file is not shipped; the worker's INIT failure path selects the
deterministic procedural skeleton — the same fallback used in production when
the model is unavailable.

## Commands

```bash
# Full acceptance probe: A1 dual-path equality, A2 normalization/<=4 bones,
# A3 50-bind heap sampling, A4 fault injection (ERROR / worker crash / hang),
# A5 bounds, skeleton hierarchy/rest pose, dispose lifecycle.
npm run probe            # builds probe bundle and runs with --expose-gc --strict

# Dedicated multi-round heap drift: 6 rounds x 50 binds (300 binds) on a
# ~1.7k-vertex mesh, alternating SAB / Transferable, GC at every round.
npm run probe:memory

# Repository test gates
npm test                 # Vitest suite under test/ (33 tests, stable across rounds)
npm run test:node        # node:test suites under tests/
node tools/verify.mjs    # runs every tests/*.test.mjs via `node --test`
npm run typecheck && npm run build
```

Equivalent direct invocation:

```bash
node probe/build.mjs
node --expose-gc probe/dist/probe.mjs --strict
node --expose-gc probe/dist/memory-rounds.mjs
```

## What the probes verify

| Check | Criterion | Result (fixed) |
| --- | --- | --- |
| A1 | Same mesh, SAB vs Transferable weights/indices identical | `maxWeightDiff=0`, `indexMismatches=0` for cylinder (723 v) and grid (325 v), repeated rounds and after fault injection; also byte-equal at the shared-core level for SAB vs ArrayBuffer backing |
| A2 | Sum ≈ 1 per vertex, ≤4 non-zero influences, valid indices | All vertices pass (`<1e-6` normalization residual) |
| A5 | Output vs input AABB components within 1e-4 | `bboxDiff=0` |
| Skeleton | 19 joints, canonical parent/child hierarchy, world positions match rig, rest-pose skinning reproduces positions | 0 problems; max rest skinning error ~3–5e-8 |
| A3 | 50 consecutive binds; post-GC heap falls back, no monotonic climb, pending map empty | heap 8.19 → 8.28 MB (peak is a transient GC spike ~12–15 MB); `pending=0` |
| A3 (multi-round) | 6×50 binds across both paths; round-end heap plateaus | post-GC round heaps 6.55/6.59/6.62/6.63/6.66/6.67/6.66 MB → drift **0.07 MB / 300 binds**; geometry dispose counter advances 50/round; `pending=0` |
| A4 | Injected ERROR → request rejects; next bind succeeds | `rejected: INJECTED_BINDING_FAILURE`, recovery bind OK |
| A4 | Injected worker `onerror` crash → waiting request rejects (baseline: hung/timeout) | rejects immediately with `Worker failure: INJECTED_WORKER_CRASH`; dead worker terminated; next bind transparently boots a fresh worker and succeeds |
| A4 | Silent hang → request rejected by timeout (baseline: forever pending) | rejects with `RIG request #… timed out after 2000ms`; worker restarted; subsequent bind succeeds |
| Lifecycle | `dispose()` releases resources and terminates worker; later `rig()` rejects | `pending=0`, `worker=null`, `disposed=true`, worker `terminate()` called, 67 geometry + 67 skeleton disposals across the probe run; post-dispose `rig()` rejects with `Engine has been disposed` |
| A6 | `npm test` repeated | 3 consecutive rounds: 10 files / 33 tests passed, exit 0 |

### Baseline (before the fix) observations

Running the same probe against the pristine snapshot reproduced the reported
failure modes concretely:

- `A4-crash-rejects`: **TIMEOUT** — `AutoRigger.worker.onerror` only logged;
  the pending RIG promise stayed in `pendingRequests` forever (the probe's
  watchdog had to give up at 4 s).
- `A4-silentHang-rejects`: **TIMEOUT** — no request timeout existed.
- Teardown: no `dispose()` API existed; after the two orphaned faults the
  engine still had `pending=2` and a live worker.
- `npm test` exited 1 because Vitest collected the `node:test` files under
  `tests/` as Vitest suites ("No test suite found").

The weight math itself was already shared inside the worker, but both transport
branches duplicated buffer handling and nothing pinned a single deterministic
core contract; the fix extracts `src/core/rigPipeline.ts` as the one
implementation used by the worker for both modes and exports it for direct
verification.
