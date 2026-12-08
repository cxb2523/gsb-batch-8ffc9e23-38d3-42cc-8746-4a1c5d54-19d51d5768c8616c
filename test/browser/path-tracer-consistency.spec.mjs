// 20. Path tracer continuous-operation consistency.
//
// Regression coverage for the state/statistics/resource contract described in task 68328:
//   A1 exposure/tone mapping never clears samples; camera/scene/light-transport changes do;
//   A2 raising the target after convergence continues, lowering it stops new submissions;
//   A3/A4 scene/resolution/pause/reset cycles keep the accumulator, stats and ray bounds aligned;
//   A5 a (simulated) device loss stops the loop and releases the example's buffers;
//   A6 repeated switching does not grow live GPU objects.
// Like the rest of test/browser this is CI-only (the guard refuses outside the Linux software-GPU
// job); the local terminal probe lives in the task's pt-verify lab, not in this repository.
import { test, expect, openSite, trackGpuResources, controllableDeviceLoss, gpuResources } from './fixtures.mjs';

const RES_DIMS = [[800, 600], [600, 450], [400, 300]];
const SCENES = ['cornell', 'spheres', 'caustics', 'materials'];

// Ground-truth snapshot of the LIVE instance via the shared module registry (the page's module
// map is shared with main.js, so this is the same object the UI drives).
function ptState(page) {
    return page.evaluate(async () => {
        const { getExampleInstance } = await import('/js/teach/app-state.js');
        const pt = getExampleInstance('canvas-pt');
        if (!pt) return null;
        return {
            sceneKey: pt.sceneKey,
            scaleIndex: pt.scaleIndex,
            renderWidth: pt.renderWidth,
            renderHeight: pt.renderHeight,
            pixels: pt.renderWidth * pt.renderHeight,
            sampleCount: pt.sampleCount,
            targetIndex: pt.targetIndex,
            targetSpp: pt.targetSpp,
            running: pt.running,
            converged: pt.converged,
            destroyed: !!pt.destroyed,
            deviceLost: !!pt.deviceLost,
            idleReason: pt.idleReason,
            exposureEV: pt.exposureEV,
            toneMap: pt.toneMap,
            raysLastFrame: pt.raysLastFrame,
            raysSize: pt.raysSize ? { w: pt.raysSize.w, h: pt.raysSize.h } : null,
        };
    });
}

// Range inputs use their own value domain: #pt-target's value is the TARGET_SPP index (0..6).
async function setRange(page, id, value) {
    await page.locator(`#${id}`).evaluate((el, v) => {
        el.value = String(v);
        el.dispatchEvent(new Event('input', { bubbles: true }));
    }, value);
}

async function setSelect(page, id, value) {
    await page.locator(`#${id}`).evaluate((el, v) => {
        el.value = String(v);
        el.dispatchEvent(new Event('change', { bubbles: true }));
    }, value);
}

async function readyPathTracer(page) {
    await openSite(page, 'index.html#path-tracer');
    await page.locator('#canvas-pt').scrollIntoViewIfNeeded();
    await expect(page.locator('#output-pt')).toContainText('Path Tracer Active', { timeout: 30_000 });
    await expect.poll(async () => await ptState(page), { timeout: 20_000 })
        .not.toBeNull();
    await page.locator('#canvas-pt').scrollIntoViewIfNeeded();
}

test('A1: exposure and tone mapping keep the samples; a scene switch resets and re-converges', async ({ page }) => {
    test.setTimeout(120_000);
    await readyPathTracer(page);

    await setRange(page, 'pt-target', 0);          // 64 spp
    await page.locator('#btn-pt-start').click();
    await expect(page.locator('#output-pt')).toContainText('Converged at 64 spp', { timeout: 90_000 });

    let st = await ptState(page);
    expect(st.converged).toBe(true);
    expect(st.sampleCount).toBe(64);

    // Display-only changes must not touch the accumulation.
    await setRange(page, 'pt-exposure', 1.5);
    await setSelect(page, 'pt-tonemap', '1');      // Reinhard
    await page.waitForTimeout(500);
    st = await ptState(page);
    expect(st.sampleCount).toBe(64);
    expect(st.exposureEV).toBe(1.5);
    expect(st.toneMap).toBe(1);
    await expect(page.locator('#output-pt')).toContainText('Samples per pixel: 64 / 64');

    // Changing the scene is a light-transport change: the count returns to zero and rebuilds.
    await page.locator('.pt-scene[data-scene="spheres"]').click();
    await expect.poll(async () => (await ptState(page)).sampleCount, { timeout: 5_000 })
        .toBeLessThan(5);
    await page.locator('#btn-pt-start').click();
    await expect(page.locator('#output-pt')).toContainText('Converged at 64 spp', { timeout: 90_000 });
    st = await ptState(page);
    expect(st.sceneKey).toBe('spheres');
    expect(st.sampleCount).toBe(64);
});

test('A2: raising the target after convergence continues; lowering stops without new samples', async ({ page }) => {
    test.setTimeout(120_000);
    await readyPathTracer(page);

    await setRange(page, 'pt-target', 0);          // 64
    await page.locator('#btn-pt-start').click();
    await expect(page.locator('#output-pt')).toContainText('Converged at 64 spp', { timeout: 90_000 });

    await setRange(page, 'pt-target', 1);          // 128: the run was auto-stopped at 64
    await expect.poll(async () => (await ptState(page)).sampleCount, { timeout: 60_000 })
        .toBeGreaterThan(72);
    let st = await ptState(page);
    expect(st.targetSpp).toBe(128);
    expect(st.running).toBe(true);

    // Lower below the current count: the loop must stop at once and stay stopped.
    await setRange(page, 'pt-target', 0);          // 64
    await expect.poll(async () => (await ptState(page)).running, { timeout: 5_000 }).toBe(false);
    const frozen = await ptState(page);
    await page.waitForTimeout(1500);
    const again = await ptState(page);
    expect(again.running).toBe(false);
    expect(again.sampleCount).toBe(frozen.sampleCount);
});

test('A3/A4/A6: resolution/scene/pause/reset cycles keep ray stats aligned and leak no GPU objects', async ({ page }) => {
    test.setTimeout(180_000);
    await page.addInitScript(trackGpuResources);
    await readyPathTracer(page);
    await setRange(page, 'pt-target', 0);          // 64, so background runs are short

    const scales = [0, 1, 2, 0, 2, 1, 0];
    let baseline = null;
    for (let i = 0; i < scales.length; i++) {
        const scale = scales[i];
        await setSelect(page, 'pt-resolution', String(scale));
        await page.locator(`.pt-scene[data-scene="${SCENES[i % SCENES.length]}"]`).click();

        if (i % 2 === 0) {
            await page.locator('#btn-pt-start').click();
            await page.waitForTimeout(350);
            await page.locator('#btn-pt-start').click();   // pause
        } else {
            await page.locator('#btn-pt-reset').click();
            await page.locator('#btn-pt-start').click();
            await page.waitForTimeout(350);
            await page.locator('#btn-pt-start').click();   // pause
        }
        await page.waitForTimeout(800);                 // let the tagged ray readback land

        const st = await ptState(page);
        const [w, h] = RES_DIMS[scale];
        expect(st.renderWidth).toBe(w);
        expect(st.renderHeight).toBe(h);
        expect(st.pixels).toBe(w * h);
        if (st.raysLastFrame > 0 && st.raysSize) {
            expect(st.raysSize.w).toBe(w);
            expect(st.raysSize.h).toBe(h);
            // Hard workload bound: at most 17 rays/pixel (9 path segments + 8 shadow rays).
            expect(st.raysLastFrame).toBeLessThanOrEqual(17 * st.pixels);
        }
        const counts = await gpuResources(page);
        if (i === 0) baseline = counts;
        // Lazy neighbours may initialize during the first scroll/click; after the first cycle the
        // live count is the baseline and later cycles must not grow it.
        if (i > 0) {
            expect(counts.buffer).toBeLessThanOrEqual(baseline.buffer);
            expect(counts.texture).toBeLessThanOrEqual(baseline.texture);
            expect(counts.querySet).toBeLessThanOrEqual(baseline.querySet);
        }
    }
});

test('A5: a lost device stops the tracer, disables controls and releases its buffers', async ({ page }) => {
    test.setTimeout(120_000);
    await page.addInitScript(trackGpuResources);
    await page.addInitScript(controllableDeviceLoss);
    await readyPathTracer(page);

    await setRange(page, 'pt-target', 0);
    await page.locator('#btn-pt-start').click();
    await page.waitForTimeout(1500);
    expect((await ptState(page)).running).toBe(true);

    await page.evaluate(() => window.__loseTestDevice('path-tracer browser test'));

    await expect(page.locator('#gpu-status'))
        .toHaveText('GPU device lost: path-tracer browser test', { timeout: 10_000 });
    await expect(page.locator('#btn-reload')).toBeVisible();
    const controlsDisabled = await page.evaluate(() =>
        [...document.querySelectorAll('#path-tracer button:not(.tab), #path-tracer input, #path-tracer select')]
            .every((c) => c.disabled));
    expect(controlsDisabled).toBe(true);

    await expect.poll(async () => (await ptState(page))?.destroyed, { timeout: 5_000 }).toBe(true);
    const st = await ptState(page);
    expect(st.running).toBe(false);
    expect(st.deviceLost).toBe(true);

    // The six buffers created directly by PathTracer.setupBuffers must be destroyed (the resource
    // tracker attributes each live object to its creating /js/ frame).
    const leakedPtObjects = await page.evaluate(() =>
        window.__gpuResources.liveSince(0)
            .filter((e) => /js\/examples\/path-tracer\.js/.test(e.site))
            .map((e) => e.seq));
    expect(leakedPtObjects).toEqual([]);
});
