// State-machine invariants for the PathTracer continuous-operation contract:
//   A1/A2: target-spp changes encode resume-after-convergence vs respect-user-pause vs stop-now;
//   A5:    a device-loss notification stops the loop and releases every GPU resource once.
// These tests drive the real prototype methods on a bare instance (no GPU/DOM); the end-to-end
// behaviour is exercised by the browser lab (pt-verify/run-lab.mjs) and test/browser specs.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PathTracer } from '../js/examples/path-tracer.js';

function bareTracer(overrides = {}) {
    const pt = Object.create(PathTracer.prototype);
    Object.assign(pt, {
        running: false,
        destroyed: false,
        deviceLost: false,
        idleReason: 'idle',     // 'idle' | 'running' | 'paused' | 'converged' | 'lost'
        targetIndex: 4,         // TARGET_SPP[4] = 1024
        sampleCount: 1024,
        fps: 0,
        rafId: 0,
        onStateChange: null,
        onStats: null,
    }, overrides);
    return pt;
}

test('setTargetIndex: raising above a converged target resumes accumulation', () => {
    const pt = bareTracer({ idleReason: 'converged', targetIndex: 4, sampleCount: 1024 });
    const calls = [];
    pt.start = () => calls.push('start');
    pt.requestPresent = () => calls.push('present');
    pt.stopAtTarget = () => calls.push('stop');

    pt.setTargetIndex(5);   // 1024 -> 2048

    assert.equal(pt.targetIndex, 5);
    assert.equal(pt.targetSpp, 2048);
    assert.deepEqual(calls, ['start']);
});

test('setTargetIndex: raising while the user paused mid-run keeps the pause', () => {
    const pt = bareTracer({ idleReason: 'paused', targetIndex: 5, sampleCount: 256 });
    const calls = [];
    pt.start = () => calls.push('start');
    pt.requestPresent = () => calls.push('present');
    pt.stopAtTarget = () => calls.push('stop');

    pt.setTargetIndex(6);   // 2048 -> 4096, still work pending

    assert.equal(pt.targetSpp, 4096);
    assert.equal(pt.running, false);
    assert.deepEqual(calls, [], 'a user pause must not be overridden by the target slider');
});

test('setTargetIndex: lowering below the current count stops the running loop immediately', () => {
    const pt = bareTracer({ running: true, idleReason: 'running', targetIndex: 5, sampleCount: 500 });
    const calls = [];
    pt.start = () => calls.push('start');
    pt.requestPresent = () => calls.push('present');
    pt.stopAtTarget = () => calls.push('stop');

    pt.setTargetIndex(0);   // 2048 -> 64, already at 500 samples

    assert.equal(pt.targetIndex, 0);
    assert.equal(pt.targetSpp, 64);
    assert.deepEqual(calls, ['stop']);
});

test('setTargetIndex: lowering while already stopped triggers no new transition', () => {
    const pt = bareTracer({ running: false, idleReason: 'converged', targetIndex: 5, sampleCount: 2048 });
    const calls = [];
    pt.stopAtTarget = () => calls.push('stop');

    pt.setTargetIndex(0);

    assert.deepEqual(calls, []);
});

test('setTargetIndex: clamps out-of-range indices', () => {
    const pt = bareTracer();
    pt.setTargetIndex(99);
    assert.equal(pt.targetIndex, 6);
    pt.setTargetIndex(-3);
    assert.equal(pt.targetIndex, 0);
});

test('handleDeviceLost stops the loop, cancels rAF and destroys every GPU resource once', () => {
    const destroyed = [];
    const bufferNames = ['accumBuffer', 'primBuffer', 'paramsBuffer', 'displayBuffer', 'counterBuffer', 'readbackBuffer'];
    const pt = bareTracer({ canvas: null, rafId: 1234 });
    for (const name of bufferNames) {
        pt[name] = { name, destroy: () => destroyed.push(name) };
    }
    pt.gpuTimer = { destroy: () => destroyed.push('gpuTimer') };
    let cancelled = 0;
    const originalCancel = globalThis.cancelAnimationFrame;
    globalThis.cancelAnimationFrame = (id) => { if (id === 1234) cancelled++; };
    let stateChanges = 0;
    let stats = 0;
    pt.onStateChange = () => { stateChanges++; };
    pt.onStats = () => { stats++; };

    try {
        pt.handleDeviceLost();

        assert.equal(pt.running, false);
        assert.equal(pt.destroyed, true);
        assert.equal(pt.deviceLost, true);
        assert.equal(pt.idleReason, 'lost');
        assert.equal(cancelled, 1);
        for (const name of bufferNames) assert.ok(destroyed.includes(name), `${name} destroyed`);
        assert.ok(destroyed.includes('gpuTimer'));
        assert.equal(stateChanges + stats, 2, 'UI callbacks fire once');

        // A second loss notification (or a later destroy) must not free anything twice.
        pt.handleDeviceLost();
        pt.destroy();
        assert.equal(destroyed.filter(d => d === 'accumBuffer').length, 1);
        assert.equal(destroyed.length, bufferNames.length + 1);
    } finally {
        if (originalCancel === undefined) delete globalThis.cancelAnimationFrame;
        else globalThis.cancelAnimationFrame = originalCancel;
    }
});

test('destroy removes canvas listeners and is safe without a canvas (compute-only use)', () => {
    const removed = [];
    const pt = bareTracer({ canvas: null });
    for (const name of ['accumBuffer', 'primBuffer', 'paramsBuffer', 'displayBuffer', 'counterBuffer', 'readbackBuffer']) {
        pt[name] = { destroy: () => removed.push(name) };
    }
    pt.gpuTimer = { destroy: () => removed.push('gpuTimer') };
    pt.destroy();
    assert.equal(pt.destroyed, true);
    assert.equal(removed.length, 7);
    // Idempotent for the Measure tab's finally block.
    pt.destroy();
    assert.equal(removed.length, 7);
});
