// Runner for the A1-A6 multi-round CRT consistency probe.
// Usage: node probe/run.mjs [rounds]
import { build } from 'esbuild';
import { chromium } from 'playwright';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { writeFile, mkdir } from 'node:fs/promises';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..');
const rounds = Number(process.argv[2] || process.env.PROBE_ROUNDS || 20);
const outDir = 'D:/workspace/12-09/68327/A/attempt-1/temp/probe';
await mkdir(outDir, { recursive: true });

const bundle = await build({
  entryPoints: [join(repoRoot, 'examples', 'probe-fixture.js')],
  bundle: true, write: false, format: 'iife', platform: 'browser', target: 'es2022',
  logLevel: 'warning',
});
const bundleText = bundle.outputFiles[0].text;

const channel = process.env.CRT_TEST_BROWSER_CHANNEL || 'chrome';
const browser = await chromium.launch({
  headless: true,
  ...(channel ? { channel } : {}),
  args: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
});
const context = await browser.newContext({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 1 });
const pageErrors = [];
const consoleErrors = [];
const page = await context.newPage();
page.on('pageerror', e => pageErrors.push(String(e?.stack || e)));
page.on('console', msg => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });

let report;
try {
  await page.setContent('<html><head><style>html,body{margin:0;background:#0b0b0e}</style></head><body></body></html>');
  await page.addScriptTag({ content: bundleText, type: 'text/javascript' });
  await page.waitForFunction(() => window.__probeReady === true, null, { timeout: 30_000 });
  report = await page.evaluate(async (r) => {
    // The fixture defaults to 20 rounds; allow override through a global hook.
    if (window.__setProbeRounds) window.__setProbeRounds(r);
    return await window.runProbe();
  }, rounds);
} finally {
  // Dev-server leg runs on its own page; keep the probe page for a moment.
}

// ---- Dev server leg: exercise the real Vite-served examples ----
const dev = { enabled: process.env.PROBE_SKIP_DEV !== '1', pages: [] };
if (dev.enabled) {
  const devPageErrors = [];
  const devPage = await context.newPage();
  devPage.on('pageerror', e => devPageErrors.push(String(e?.stack || e)));
  devPage.on('console', msg => { if (msg.type() === 'error') devPageErrors.push(msg.text()); });
  try {
    await devPage.goto('http://127.0.0.1:5193/three/', { waitUntil: 'networkidle', timeout: 30_000 });
    await devPage.waitForFunction(() => window.example?.ready === true, null, { timeout: 30_000 });
    const threeDev = await devPage.evaluate(async () => {
      const { example } = window;
      const { renderer, crt, composer } = example;
      const gl = renderer.getContext();
      const readDefault = () => {
        const old = gl.getParameter(gl.FRAMEBUFFER_BINDING);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        const w = gl.canvas.width, h = gl.canvas.height;
        const bytes = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
        gl.bindFramebuffer(gl.FRAMEBUFFER, old);
        const top = new Uint8Array(bytes.length), stride = w * 4;
        for (let y = 0; y < h; y++) top.set(bytes.subarray(y * stride, (y + 1) * stride), (h - 1 - y) * stride);
        return { w, h, data: top };
      };
      const countColors = d => { const s = new Set(); for (let i = 0; i < d.length; i += 4) s.add((d[i] << 16) | (d[i + 1] << 8) | d[i + 2]); return s.size; };
      const f0 = readDefault();
      crt.setOptions({ exposure: 1.21, beam: 0.33 }); composer.render();
      const f1 = readDefault();
      crt.setOptions({ inputResolution: 24 }); composer.render();
      const sizes1 = { input: crt.inputSize, output: crt.stats.outputSize, targets: crt.stats.targets };
      const f2 = readDefault();
      crt.setOptions({ inputResolution: 64, exposure: 1.0 }); composer.render();
      const sizes2 = { input: crt.inputSize, output: crt.stats.outputSize, targets: crt.stats.targets };
      const f3 = readDefault();
      const diffCount = (a, b) => { let n = 0, max = 0; for (let i = 0; i < a.data.length; i++) { const d = Math.abs(a.data[i] - b.data[i]); if (d) n++; if (d > max) max = d; } return { changed: n, max }; };
      return {
        canvas: { w: f0.w, h: f0.h },
        colors0: countColors(f0.data), colors2: countColors(f2.data),
        paramChange: diffCount(f0, f1), resSwitch24: diffCount(f1, f2), resBack64: diffCount(f2, f3),
        sizes1, sizes2,
        prepTarget: (() => { const p = crt.pipeline.targets.get(`prepare-${crt.pipeline.counters.preparationPasses - 1}`); return p ? { w: p.width, h: p.height } : null; })(),
        stats: crt.stats,
      };
    });
    dev.pages.push({ route: '/three/', ok: true, threeDev, errors: devPageErrors });
    await devPage.close();

    const vanPage = await context.newPage();
    const vanErrors = [];
    vanPage.on('pageerror', e => vanErrors.push(String(e?.stack || e)));
    vanPage.on('console', msg => { if (msg.type() === 'error') vanErrors.push(msg.text()); });
    await vanPage.goto('http://127.0.0.1:5193/vanilla/', { waitUntil: 'networkidle', timeout: 30_000 });
    await vanPage.waitForFunction(() => window.example?.ready === true, null, { timeout: 30_000 });
    const van = await vanPage.evaluate(() => {
      const c = window.example.canvas;
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let lit = 0; const colors = new Set();
      for (let i = 0; i < d.length; i += 4) { if (d[i] > 24 || d[i + 1] > 24 || d[i + 2] > 24) lit++; colors.add((d[i] << 16) | (d[i + 1] << 8) | d[i + 2]); }
      return { w: c.width, h: c.height, litRatio: lit / (c.width * c.height), colors: colors.size };
    });
    dev.pages.push({ route: '/vanilla/', ok: van.colors > 32 && van.litRatio > 0.05, vanilla: van, errors: vanErrors });
    await vanPage.close();
  } catch (e) {
    dev.error = { message: e?.message, stack: String(e?.stack || e).slice(0, 2000), pageErrors: devPageErrors };
  }
}

await context.close();
await browser.close();

const output = {
  generatedAt: new Date().toISOString(), rounds,
  probe: report,
  pageErrors, consoleErrors: consoleErrors.slice(0, 20),
  dev,
};
await writeFile(join(outDir, 'report-latest.json'), JSON.stringify(output, null, 2));
await writeFile(join(outDir, `report-${Date.now()}.json`), JSON.stringify(output, null, 2));

// ---- Console summary ----
console.log('\\n================ CRT MULTI-ROUND PROBE ================');
console.log(`rounds=${rounds}  allPassed=${report?.allPassed}  fatal=${report?.fatal ? report.fatal.message : 'none'}`);
if (report) {
  console.log('mismatch summary:', JSON.stringify(report.mismatchSummary));
  for (const c of report.checks) console.log(`  [${c.ok ? 'PASS' : 'FAIL'}] ${c.id} ${c.name}${c.ok ? '' : ' :: ' + JSON.stringify(c.detail)}`);
  console.log('meter end:', JSON.stringify(report.meterEnd), 'liveContexts:', report.liveContextsEnd, 'created:', report.contextsCreated);
  for (const p of ['image', 'webgl', 'three']) {
    const r = report[p];
    if (r?.finalStats) console.log(`${p} final stats:`, JSON.stringify({ ...r.finalStats, stageDraws: r.finalStats.stageDraws, handles: undefined }));
  }
  if (report.runtimeRecovery) console.log('runtime recovery cycles:', report.runtimeRecovery.cycles.map(c => ({ cycle: c.cycle, max: c.parityMax, ctx: c.contextsAfterLoss, liveCtx: c.liveContexts })));
}
console.log('dev server leg:', JSON.stringify(dev, (k, v) => k === 'stats' ? undefined : v, 2).slice(0, 3000));
if (pageErrors.length) console.log('PAGE ERRORS:', pageErrors.slice(0, 5));
console.log(`\\nreport written to ${join(outDir, 'report-latest.json')}`);

const devOk = dev.enabled ? (!dev.error && dev.pages.every(p => p.ok && (!p.errors || p.errors.length === 0))) : true;
const probeOk = !!report?.allPassed && pageErrors.length === 0;
process.exit(probeOk && devOk ? 0 : 2);
