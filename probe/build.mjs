// Bundles the local acceptance probes with the repo's esbuild.
// Usage: node probe/build.mjs
// Outputs:
//   probe/dist/probe.mjs         — full A1-A5 + fault-injection acceptance probe
//   probe/dist/memory-rounds.mjs — 6x50 multi-round heap drift driver
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const dist = resolve(here, 'dist');
const ortStub = resolve(here, 'stub-ort.ts');

const base = {
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node20',
  alias: { 'onnxruntime-web': ortStub },
  logLevel: 'warning',
  sourcemap: false
};

await build({ ...base, entryPoints: [resolve(here, 'probe.ts')], outfile: resolve(dist, 'probe.mjs') });
await build({ ...base, entryPoints: [resolve(here, 'memory-rounds.ts')], outfile: resolve(dist, 'memory-rounds.mjs') });

console.log('probes bundled -> probe/dist/probe.mjs, probe/dist/memory-rounds.mjs');
