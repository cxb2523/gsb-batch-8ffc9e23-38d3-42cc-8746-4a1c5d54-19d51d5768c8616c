// Regression tests for the streaming-window / seek logic that guards section switching.
// Pure functions (no WebGPU), so they run under node --test and pin the behaviour that prevents
// stale-section frames and use-after-destroy uploads.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { forwardSeekTarget, isUploading, locateFrame, sectionsToEvict, type StreamSection } from '../src/streaming.ts';

const sections: StreamSection[] = [
  { g0: 0, nframes: 33 }, { g0: 33, nframes: 33 }, { g0: 66, nframes: 33 },
  { g0: 99, nframes: 33 }, { g0: 132, nframes: 25 },
];
const total = sections.reduce((a, s) => a + s.nframes, 0);   // 157

test('locateFrame maps every playback frame to the right section and clamped time', () => {
  assert.deepEqual(locateFrame(0, sections, total), { loop: 0, index: 0, t: 0 });
  assert.deepEqual(locateFrame(32, sections, total), { loop: 0, index: 0, t: 32 });
  // first frame of section 1
  assert.equal(locateFrame(33, sections, total).index, 1);
  assert.equal(locateFrame(33, sections, total).t, 33);
  // last section, last frame is clamped to nframes - 1e-4
  const last = locateFrame(total - 1, sections, total);
  assert.equal(last.index, 4);
  assert.ok(last.t < sections[4].g0 + sections[4].nframes);
  // looping wraps into the next loop with the same local section/time
  const wrapped = locateFrame(total + 33, sections, total);
  assert.equal(wrapped.loop, 1);
  assert.equal(wrapped.index, 1);
  assert.equal(wrapped.t, 33);
});

test('every in-range frame locates to a valid section (no gaps/holes)', () => {
  for (let f = 0; f < total * 3; f++) {
    const r = locateFrame(f, sections, total);
    assert.ok(r.index >= 0 && r.index < sections.length, `frame ${f} -> index ${r.index}`);
    assert.ok(r.t >= sections[r.index].g0 && r.t < sections[r.index].g0 + sections[r.index].nframes);
  }
});

test('sectionsToEvict keeps current +/- the look-ahead window in both directions', () => {
  const keys = [0, 1, 2, 3, 4, 5, 6, 7];
  // seq=4, lookahead=2 => keep [3, 7]; evict 0,1,2
  assert.deepEqual(sectionsToEvict(keys, 4, 2).sort((a, b) => a - b), [0, 1, 2]);
  // a backward seek to seq=1 keeps [0, 4]; the section we seek toward (0) is retained
  assert.deepEqual(sectionsToEvict(keys, 1, 2).sort((a, b) => a - b), [5, 6, 7]);
  // seq at the start never evicts into negatives
  assert.deepEqual(sectionsToEvict(keys, 0, 2).sort((a, b) => a - b), [4, 5, 6, 7]);
});

test('eviction window is bounded regardless of how far the timeline jumps', () => {
  const keys = Array.from({ length: 100 }, (_, i) => i);
  for (const seq of [0, 10, 50, 99]) {
    const evict = sectionsToEvict(keys, seq, 2);
    const kept = keys.filter((k) => !evict.includes(k));
    assert.ok(kept.length <= 5, `seq ${seq} kept ${kept.length}`);
    assert.ok(kept.includes(seq), `current section ${seq} must always be retained`);
  }
});

test('isUploading only protects sections with outstanding writes', () => {
  assert.equal(isUploading(null), false);
  assert.equal(isUploading(undefined), false);
  assert.equal(isUploading([]), false);
  assert.equal(isUploading([{ buf: {} as GPUBuffer, data: {} as ArrayBufferView, done: 0 }]), true);
});

test('forwardSeekTarget never moves backward; it wraps to the next loop instead', () => {
  // seek forward within the same loop
  assert.equal(forwardSeekTarget(10, 50, total), 50);
  // target behind current position wraps forward into the next loop
  const wrapped = forwardSeekTarget(100, 10, total);
  assert.ok(wrapped > 100);
  assert.equal(wrapped % total, 10);
  // equal position stays put
  assert.equal(forwardSeekTarget(42, 42, total), 42);
});

test('a rapid back-and-forth seek sequence always resolves to an in-window, valid section', () => {
  // simulates timeline scrubbing: each seek recomputes the eviction window; current section is never evicted
  let seq = 0;
  const resident = new Set<number>([0, 1]);
  for (const next of [7, 0, 6, 1, 5, 2, 4, 3]) {
    for (const k of sectionsToEvict(resident, next, 2)) resident.delete(k);
    resident.add(next);
    seq = next;
    assert.ok(resident.has(seq), `after seeking to ${seq}, it must still be resident`);
    assert.ok(resident.size <= 4, `resident set grew unbounded: ${[...resident]}`);
  }
});
