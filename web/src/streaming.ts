// Pure streaming-window logic shared by the single-scene player (main.ts) and comparison viewer
// (compare.ts). Kept free of WebGPU/DOM so it can be unit-tested under node --test.

/**
 * Decide which GPU-resident section keys must be released given the current section and look-ahead.
 *
 * The window keeps `seq-1` (a backward seek lands there), `seq` (drawn now) and up to
 * `seq + lookahead + 1` (decode look-ahead plus the prefetched next GPU section). Releasing anything
 * inside the window could free the section an immediate seek or the next frame needs; releasing only
 * keys outside it bounds memory while covering both seek directions.
 */
export function sectionsToEvict(keys: Iterable<number>, seq: number, lookahead: number): number[] {
  const lo = seq - 1;
  const hi = seq + lookahead + 1;
  const out: number[] = [];
  for (const k of keys) if (k < lo || k > hi) out.push(k);
  return out;
}

/** True when a section still has outstanding upload writes and therefore must not be destroyed yet. */
export function isUploading(pending: { length: number } | null | undefined): boolean {
  return !!pending && pending.length > 0;
}

/**
 * Map a (possibly looping) playback position to the section index and frame time.
 * Mirrors main.ts locate(): sections are contiguous in time, each spanning nframes, and the frame
 * time is clamped to just before the section's last frame so a splat dying on the final frame stays
 * evaluated consistently. Pure and deterministic.
 */
export interface StreamSection {
  g0: number;
  nframes: number;
}

export function locateFrame(playFrames: number, sections: StreamSection[], total: number):
  { loop: number; index: number; t: number } {
  const loop = Math.floor(playFrames / total);
  let f = playFrames - loop * total;
  for (let i = 0; i < sections.length; i++) {
    const s = sections[i];
    if (f < s.nframes || i === sections.length - 1) {
      return { loop, index: i, t: s.g0 + Math.min(f, s.nframes - 1e-4) };
    }
    f -= s.nframes;
  }
  throw new Error('locateFrame: unreachable');
}

/**
 * Forward-only seek target in absolute playback frames. The decoder is sequential, so a target behind
 * the current position wraps into the next loop rather than jumping backwards. Equivalent to the
 * setView({t}) rule in main.ts.
 */
export function forwardSeekTarget(playFrames: number, t: number, total: number): number {
  let pf = Math.floor(playFrames / total) * total + (t % total);
  if (pf < playFrames) pf += total;
  return pf;
}
