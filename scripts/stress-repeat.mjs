#!/usr/bin/env node
/**
 * Multi-round repeat probe for the Paint Studio canvas engine.
 *
 * Runs the SAME deterministic edit script (tests/helpers/edit-scenario.mjs)
 * for R rounds in one local Node process, then a long one-engine marathon.
 * Records per round:
 *   - final canonical composite timing (median of batched samples)
 *   - process heap/RSS samples and exact history-snapshot canvas bytes
 *   - final pixel hash (must equal round 0 byte-for-byte)
 *   - screen-vs-export parity violations
 *
 * Budgets from the task acceptance A4/A5/A6:
 *   - last round median composite time / first round median <= 1.30
 *   - per-round history snapshot bytes stay within a fixed upper band and do
 *     not grow linearly with round index
 *   - process heap does not grow linearly across rounds after GC
 *   - every round's final pixel hash equals round 0
 *   - no parity violations anywhere
 *
 * Usage:
 *   node --expose-gc scripts/stress-repeat.mjs [--rounds=8] [--move-steps=240]
 *       [--marathon-cycles=300] [--size=96] [--timing-repeats=31]
 *       [--out=reports/stress-report.json]
 *
 * Exit code is 0 only when every budget passes.
 */

import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { runEditRound, runMarathon, linearTrendSlope } from '../tests/helpers/edit-scenario.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

function parseArgs(argv) {
  const opts = {
    rounds: 8,
    moveSteps: 240,
    marathonCycles: 300,
    size: 96,
    timingRepeats: 31,
    out: path.join(repoRoot, 'reports', 'stress-report.json'),
  };
  for (const arg of argv.slice(2)) {
    const m = arg.match(/^--([a-z-]+)=(.+)$/i);
    if (!m) continue;
    const key = m[1].replace(/-([a-z])/g, (_s, c) => c.toUpperCase());
    if (key === 'out') opts.out = m[2];
    else opts[key] = Number(m[2]);
  }
  return opts;
}

function fmtBytes(n) {
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

async function main() {
  const opts = parseArgs(process.argv);
  const startedAt = new Date().toISOString();
  let gitSha = null;
  try {
    gitSha = execSync('git rev-parse --short HEAD', { cwd: repoRoot, encoding: 'utf8' }).trim();
  } catch {
    // not a git checkout or git unavailable
  }

  console.log(
    `[stress-repeat] node=${process.version} platform=${process.platform} git=${gitSha ?? 'n/a'} ` +
      `rounds=${opts.rounds} moveSteps=${opts.moveSteps} size=${opts.size} marathon=${opts.marathonCycles}`
  );

  const rounds = [];
  for (let r = 0; r < opts.rounds; r++) {
    const result = await runEditRound(r, {
      moveSteps: opts.moveSteps,
      size: opts.size,
      timingRepeats: opts.timingRepeats,
    });
    rounds.push(result);
    const vCount = result.violations.reduce((a, v) => a + v.count, 0);
    console.log(
      `  round ${String(r).padStart(2)}: hash=${result.hash} compositeMedian=${result.timing.medianMs.toFixed(4)}ms ` +
        `heap=${fmtBytes(result.heap.after.heapUsed)} rss=${fmtBytes(result.heap.after.rss)} ` +
        `historyUnique=${fmtBytes(result.history.uniqueBytes)} states=${result.history.states} ` +
        `parityDiffs=${vCount} undo=${result.undos} redo=${result.redos}`
    );
  }

  const first = rounds[0];
  const last = rounds[rounds.length - 1];
  const timeRatio = last.timing.medianMs / Math.max(1e-9, first.timing.medianMs);
  const hashes = rounds.map((r) => r.hash);
  const pixelsIdentical = hashes.every((h) => h === first.hash);
  const allParityClean = rounds.every((r) => r.violations.length === 0);

  const histBytes = rounds.map((r) => r.history.uniqueBytes);
  const heapBytes = rounds.map((r) => r.heap.after.heapUsed);
  const rssBytes = rounds.map((r) => r.heap.after.rss);
  const histMax = Math.max(...histBytes);
  const histSlope = linearTrendSlope(histBytes);
  const heapSlope = linearTrendSlope(heapBytes);
  const rssSlope = linearTrendSlope(rssBytes);

  // Fixed upper bound derived from the capped history (30 states) x document
  // pixels x 4 bytes x the fixture layer count with generous headroom (x4).
  const pixelBytes = opts.size * opts.size * 4;
  const historyUpperBound = 30 * pixelBytes * Math.max(1, first.layerCount) * 4;
  const historyWithinBound = histMax <= historyUpperBound;
  const histMean = histBytes.reduce((a, b) => a + b, 0) / histBytes.length;
  const historyNoLinearGrowth = histSlope <= histMean * 0.02;
  // Heap slope tolerance: 0.5% of heapTotal per round is noise floor; a real
  // leak would be MB/round at these sizes.
  const heapNoLinearGrowth = heapSlope <= process.memoryUsage().heapTotal * 0.005;

  console.log(`\n[stress-repeat] marathon (one long-lived engine, ${opts.marathonCycles} cycles)...`);
  const marathon = await runMarathon(opts.marathonCycles, Math.max(10, Math.round(opts.marathonCycles / 30)), {
    size: opts.size,
    timingRepeats: Math.min(opts.timingRepeats, 15),
  });
  for (const s of marathon.samples) {
    console.log(
      `  cycle ${String(s.cycle).padStart(3)}: compositeMedian=${s.medianMs.toFixed(4)}ms ` +
        `historyUnique=${fmtBytes(s.history.uniqueBytes)} states=${s.history.states} heap=${fmtBytes(s.heapUsed)}`
    );
  }
  const mTimings = marathon.samples.map((s) => s.medianMs);
  const mFirst = mTimings[0] ?? 0;
  const mLast = mTimings[mTimings.length - 1] ?? 0;
  const marathonTimeRatio = mLast / Math.max(1e-9, mFirst);
  const mHist = marathon.samples.map((s) => s.history.uniqueBytes);
  const mHistMax = Math.max(...mHist, 0);
  const mHistBound = 30 * pixelBytes * 4 * 4;
  const marathonHistoryBounded = mHistMax <= mHistBound;
  const marathonHistSlope = linearTrendSlope(mHist);
  const marathonHistMean = mHist.reduce((a, b) => a + b, 0) / Math.max(1, mHist.length);
  const marathonHistoryNoGrowth = marathonHistSlope <= marathonHistMean * 0.05;
  const marathonParityClean = marathon.violations.length === 0;

  const checks = {
    'A4 last/first round composite time ratio <= 1.30': timeRatio <= 1.3,
    'A4 marathon last/first composite ratio <= 1.30': marathonTimeRatio <= 1.3,
    'A5 per-round history bytes within fixed bound': historyWithinBound,
    'A5 per-round history no linear growth (slope <= 2% mean/round)': historyNoLinearGrowth,
    'A5 process heap no linear growth across rounds': heapNoLinearGrowth,
    'A5 marathon history bytes bounded': marathonHistoryBounded,
    'A5 marathon history no linear growth': marathonHistoryNoGrowth,
    'A6 all round pixel hashes equal round 0': pixelsIdentical,
    'A1/A2 screen-vs-export parity clean every round': allParityClean,
    'A1/A2 marathon parity clean': marathonParityClean,
    'A5 history state cap never exceeded (30)': rounds.every((r) => r.history.states <= 30),
  };

  console.log('\n[stress-repeat] budget results:');
  for (const [name, ok] of Object.entries(checks)) {
    console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}`);
  }
  console.log(
    `\n  timeRatio(round last/first) = ${timeRatio.toFixed(3)} ` +
      `(first ${first.timing.medianMs.toFixed(4)}ms, last ${last.timing.medianMs.toFixed(4)}ms)`
  );
  console.log(
    `  marathon timeRatio = ${marathonTimeRatio.toFixed(3)} ` +
      `(first ${mFirst.toFixed(4)}ms, last ${mLast.toFixed(4)}ms)`
  );
  console.log(
    `  history unique bytes per round: min=${fmtBytes(Math.min(...histBytes))} max=${fmtBytes(histMax)} ` +
      `slope=${histSlope.toFixed(1)}B/round bound=${fmtBytes(historyUpperBound)}`
  );
  console.log(
    `  heap bytes per round: ${heapBytes.map((b) => fmtBytes(b)).join(', ')} slope=${heapSlope.toFixed(0)}B/round`
  );
  console.log(`  marathon history max=${fmtBytes(mHistMax)} bound=${fmtBytes(mHistBound)} finalHash=${marathon.finalHash}`);
  console.log(`  round hashes: ${hashes.join(', ')}`);

  const report = {
    startedAt,
    finishedAt: new Date().toISOString(),
    node: process.version,
    platform: process.platform,
    gitSha,
    opts,
    budgets: {
      timeRatioMax: 1.3,
      historyUpperBoundBytes: historyUpperBound,
      marathonHistoryBoundBytes: mHistBound,
      growthSlopeTolerancePerRound: histMean * 0.02,
    },
    summary: {
      timeRatio,
      marathonTimeRatio,
      hashes,
      pixelsIdentical,
      allParityClean,
      historyBytes: histBytes,
      heapBytes,
      rssBytes,
      historySlope: histSlope,
      heapSlope,
      rssSlope,
      marathonHistoryMaxBytes: mHistMax,
      marathonHistorySlope: marathonHistSlope,
      marathonFinalHash: marathon.finalHash,
      marathonViolations: marathon.violations,
      checks,
      pass: Object.values(checks).every(Boolean),
    },
    rounds: rounds.map((r) => ({
      round: r.round,
      hash: r.hash,
      compositeMedianMs: r.timing.medianMs,
      compositeMinMs: r.timing.minMs,
      compositeMaxMs: r.timing.maxMs,
      history: r.history,
      heapAfter: r.heap.after,
      heapDelta: r.heap.delta,
      violations: r.violations,
      undos: r.undos,
      redos: r.redos,
    })),
    marathon: {
      cycles: marathon.cycles,
      samples: marathon.samples,
      violations: marathon.violations,
      finalHash: marathon.finalHash,
      history: marathon.history,
    },
  };

  fs.mkdirSync(path.dirname(opts.out), { recursive: true });
  fs.writeFileSync(opts.out, JSON.stringify(report, null, 2), 'utf8');
  console.log(`\n[stress-repeat] report written to ${opts.out}`);

  if (!report.summary.pass) {
    console.error('[stress-repeat] BUDGET CHECKS FAILED');
    process.exitCode = 1;
  } else {
    console.log('[stress-repeat] ALL BUDGET CHECKS PASSED');
  }
}

main().catch((err) => {
  console.error('[stress-repeat] fatal error:', err);
  process.exit(2);
});
