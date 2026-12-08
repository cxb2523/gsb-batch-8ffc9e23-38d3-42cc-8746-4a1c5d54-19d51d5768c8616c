#!/usr/bin/env node
/**
 * Aggregate multi-round probe artifacts into a single markdown + JSON summary.
 *
 * Usage: node scripts/aggregate-probe.mjs <report-dir> [out-md] [out-json]
 *
 * Reads stress-cli-*.json reports produced by scripts/stress-repeat.mjs and
 * extracts the A4/A5/A6 metrics and gate results across independent processes.
 */

import fs from 'node:fs';
import path from 'node:path';

const dir = path.resolve(process.argv[2] ?? 'reports/multi-round');
const outMd = process.argv[3] ?? path.join(dir, 'summary.md');
const outJson = process.argv[4] ?? path.join(dir, 'summary.json');

const files = fs
  .readdirSync(dir)
  .filter((f) => /^stress-cli-\d+\.json$/.test(f))
  .sort();

if (files.length === 0) {
  console.error(`No stress-cli-*.json reports found in ${dir}`);
  process.exit(2);
}

const runs = files.map((f) => {
  const r = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
  return {
    file: f,
    gitSha: r.gitSha,
    node: r.node,
    size: r.opts.size,
    rounds: r.opts.rounds,
    moveSteps: r.opts.moveSteps,
    marathonCycles: r.opts.marathonCycles,
    timeRatio: r.summary.timeRatio,
    marathonTimeRatio: r.summary.marathonTimeRatio,
    hashes: r.summary.hashes,
    pixelsIdentical: r.summary.pixelsIdentical,
    parityClean: r.summary.allParityClean && r.summary.marathonViolations.length === 0,
    historyBytes: r.summary.historyBytes,
    historySlope: r.summary.historySlope,
    heapSlope: r.summary.heapSlope,
    marathonHistoryMax: r.summary.marathonHistoryMaxBytes,
    checks: r.summary.checks,
    pass: r.summary.pass,
  };
});

const allPass = runs.every((r) => r.pass);
const maxTimeRatio = Math.max(...runs.map((r) => r.timeRatio));
const maxMarathonRatio = Math.max(...runs.map((r) => r.marathonTimeRatio));
const allHashesEqual = new Set(runs.flatMap((r) => r.hashes)).size === 1;
const allRoundHashesInside = runs.every((r) => r.hashes.every((h) => h === r.hashes[0]));

const lines = [];
lines.push('# Multi-round probe summary (task A1–A7)');
lines.push('');
lines.push(`- Generated: ${new Date().toISOString()}`);
lines.push(`- Node: ${runs[0].node} · platform: ${process.platform} · git: ${runs[0].gitSha ?? 'n/a'}`);
lines.push(`- Independent CLI probe processes: ${runs.length}`);
lines.push(`- Workload per process: ${runs[0].rounds} edit rounds × ${runs[0].moveSteps} move events @ ${runs[0].size}px + ${runs[0].marathonCycles}-cycle marathon`);
lines.push('');
lines.push('## Cross-process gates');
lines.push('');
lines.push('| Gate | Budget | Observed | Result |');
lines.push('| --- | --- | --- | --- |');
lines.push(`| Last/first round composite time ratio (worst process) | ≤ 1.30 | ${maxTimeRatio.toFixed(3)} | ${maxTimeRatio <= 1.3 ? 'PASS' : 'FAIL'} |`);
lines.push(`| Marathon last/first composite ratio (worst) | ≤ 1.30 | ${maxMarathonRatio.toFixed(3)} | ${maxMarathonRatio <= 1.3 ? 'PASS' : 'FAIL'} |`);
lines.push(`| All round hashes identical within every process | yes | ${allRoundHashesInside} | ${allRoundHashesInside ? 'PASS' : 'FAIL'} |`);
lines.push(`| Same final hash across all processes | yes | ${allHashesEqual ? runs[0].hashes[0] : 'MISMATCH'} | ${allHashesEqual ? 'PASS' : 'FAIL'} |`);
lines.push(`| Screen/export parity clean everywhere | zero diffs | ${runs.every((r) => r.parityClean)} | ${runs.every((r) => r.parityClean) ? 'PASS' : 'FAIL'} |`);
lines.push(`| Every process report's built-in checks | all true | ${runs.filter((r) => r.pass).length}/${runs.length} | ${allPass ? 'PASS' : 'FAIL'} |`);
lines.push('');
lines.push('## Per-process metrics');
lines.push('');
lines.push('| Report | Round time ratio | Marathon ratio | Round hash | History bytes/round (unique) | Hist slope B/round | Heap slope B/round | Marathon hist max | Pass |');
lines.push('| --- | --- | --- | --- | --- | --- | --- | --- | --- |');
for (const r of runs) {
  lines.push(
    `| ${r.file} | ${r.timeRatio.toFixed(3)} | ${r.marathonTimeRatio.toFixed(3)} | ${r.hashes[0]} | ` +
      `${r.historyBytes.map((b) => (b / 1024).toFixed(0) + 'KiB').join('/')} | ${r.historySlope.toFixed(0)} | ` +
      `${r.heapSlope.toFixed(0)} | ${(r.marathonHistoryMax / 1024 / 1024).toFixed(2)}MiB | ${r.pass ? '✅' : '❌'} |`
  );
}
lines.push('');
lines.push('The `node --test` repetition logs (`parity-*.log`, `stress-test-*.log`) in this directory');
lines.push('contain the A1–A3 pixel assertions and the in-process 5-round stress gates.');
lines.push('');

fs.writeFileSync(outMd, lines.join('\n'), 'utf8');
fs.writeFileSync(outJson, JSON.stringify({ generatedAt: new Date().toISOString(), allPass, maxTimeRatio, maxMarathonRatio, allHashesEqual, runs }, null, 2), 'utf8');
console.log(lines.join('\n'));
console.log(`\n[aggregate] wrote ${outMd} and ${outJson}`);
if (!allPass || maxTimeRatio > 1.3 || maxMarathonRatio > 1.3 || !allHashesEqual) {
  process.exitCode = 1;
}
