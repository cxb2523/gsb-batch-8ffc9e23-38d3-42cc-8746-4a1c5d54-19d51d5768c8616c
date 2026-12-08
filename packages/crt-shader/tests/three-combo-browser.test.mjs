import assert from 'node:assert/strict';
import test from 'node:test';
import {build} from 'esbuild';
import {fileURLToPath} from 'node:url';
import {chromium} from 'playwright';

// Locks the Three.js CRTPipeline combination-switch fix: a preset-anchored
// partial update must reset omitted effect keys to preset defaults (no stale
// values from an earlier combination) and reproduce the cold-start frame.
test('Three CRT pipeline combination switches match cold start and reset stale settings', async () => {
  const bundle = await build({
    entryPoints: [fileURLToPath(new URL('./three-combo-fixture.js', import.meta.url))],
    bundle: true, write: false, format: 'esm',
  });
  const browser = await chromium.launch({
    headless: true,
    channel: process.env.CRT_TEST_BROWSER_CHANNEL || 'chrome',
  });
  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    await page.setContent('<html><body></body></html>');
    await page.addScriptTag({content: bundle.outputFiles[0].text, type: 'module'});
    await page.waitForFunction(() => typeof window.verifyThreeCombo === 'function');
    const result = await page.evaluate(() => window.verifyThreeCombo());
    assert.deepEqual(pageErrors, [], 'no page errors');
    assert.equal(result.ok, true, JSON.stringify(result.failures, null, 2));
    assert.equal(result.parity.max, 0, 'cycled combination is byte-identical to cold start');
  } finally {
    await browser.close();
  }
});
