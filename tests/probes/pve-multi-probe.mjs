/**
 * Multi-round PVE consistency probe for BrainChop (A1..A6).
 *
 * Drives the REAL app in Chromium via window.__brainchop:
 *   - runs the PVE tissue model once (CPU/WASM under SwiftShader here)
 *   - measures opacity-slider frame path cost (A4)
 *   - captures all-tissue stats reference, then isolates each tissue and reads
 *     the Stats modal rows + CSV (A1, A6)
 *   - triggers Native exports while isolated, saves downloads, parses NIfTI
 *     headers/voxels and verifies value identity + orientation vs the screen
 *     RAS geometry (A2, A3)
 *   - samples JS heap + live WebGL texture counts across isolation cycles and
 *     repeated full PVE runs (A5)
 *
 * Env:
 *   BC_URL          page URL (default http://127.0.0.1:4173/?backend=cpu)
 *   BC_CHROME_PATH  chromium executable
 *   BC_OUT          JSON report path
 *   BC_DLDIR        download/screenshot directory
 *   BC_PVE_RERUNS   extra full PVE runs for memory sampling (default 0)
 *   BC_ISO_CYCLES   isolation cycles per tissue round (default 1)
 */
import { chromium } from '@playwright/test'
import { preview as vitePreview } from 'vite'
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const ATTEMPT = path.resolve(ROOT, '..') // A/attempt-2
const SCRATCH = path.join(ATTEMPT, 'scratch')
const RUN_TAG = new Date().toISOString().replace(/[:.)]/g, '-').slice(0, 19)
const DL_DIR = process.env.BC_DLDIR || path.join(SCRATCH, 'probe-downloads', RUN_TAG)
const OUT = process.env.BC_OUT || path.join(SCRATCH, 'probe-report.json')
const EXE =
  process.env.BC_CHROME_PATH ||
  'D:/workspace/12-09/68331/A/attempt-1/config-home/LocalAppData/ms-playwright/chromium-1255/chrome-win64/chrome.exe'
const PVE_RERUNS = Number(process.env.BC_PVE_RERUNS || 0)
const ISO_CYCLES = Number(process.env.BC_ISO_CYCLES || 1)

fs.mkdirSync(DL_DIR, { recursive: true })

// Start an in-process production preview (COOP/COEP headers come from vite.config).
let previewServer = null
let URL = process.env.BC_URL || ''
if (!URL) {
  previewServer = await vitePreview({
    root: ROOT,
    build: { outDir: process.env.BC_DIST_DIR || 'dist' },
    preview: { host: '127.0.0.1', port: 0, strictPort: false },
  })
  const origin = previewServer.resolvedUrls.local[0].replace(/\/?$/, '/')
  URL = `${origin}?backend=cpu`
  console.log(`In-process preview (${process.env.BC_DIST_DIR || 'dist'}) at ${origin}`)
}

// ---------------------------------------------------------------- NIfTI parser
function parseNiftiGzFile(filePath) {
  const rawBuf = fs.readFileSync(filePath)
  const raw = rawBuf[0] === 0x1f && rawBuf[1] === 0x8b ? zlib.gunzipSync(rawBuf) : rawBuf
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
  const i16 = (o) => dv.getInt16(o, true)
  const i32 = (o) => dv.getInt32(o, true)
  const f32 = (o) => dv.getFloat32(o, true)
  const dims = [i16(40), i16(42), i16(44), i16(46), i16(48), i16(50), i16(52), i16(54)]
  const datatype = i16(70)
  const bitpix = i16(72)
  const pixdim = [76, 80, 84, 88, 92, 96, 100, 104].map(f32)
  const voxOffset = Math.max(352, Math.round(f32(108)))
  const slopeRaw = f32(112)
  const interRaw = f32(116)
  const sclSlope = Number.isFinite(slopeRaw) && slopeRaw !== 0 ? slopeRaw : 1
  const sclInter = Number.isFinite(interRaw) ? interRaw : 0
  const qformCode = i16(252)
  const sformCode = i16(254)
  const quatern = [f32(256), f32(260), f32(264)]
  const qoffset = [f32(268), f32(272), f32(276)]
  const sform = [0, 1, 2].map((r) => [280 + r * 16, 284 + r * 16, 288 + r * 16, 292 + r * 16].map(f32))
  const nvox = dims[1] * dims[2] * dims[3]
  const body = raw.subarray(voxOffset)
  let voxels
  if (datatype === 2) voxels = new Uint8Array(body.buffer, body.byteOffset, nvox)
  else if (datatype === 4) voxels = new Int16Array(body.buffer, body.byteOffset % 2 ? Uint8Array.from(body).buffer : body.buffer, nvox)
  else if (datatype === 16) voxels = new Float32Array(body.buffer, body.byteOffset % 4 ? Uint8Array.from(body).buffer : body.buffer, nvox)
  else throw new Error(`Unexpected datatype ${datatype} in ${filePath}`)
  return { dims, datatype, bitpix, pixdim, sclSlope, sclInter, qformCode, sformCode, quatern, qoffset, sform, voxels, bytes: raw.length }
}

// FNV-1a 32-bit over typed array bytes (same algorithm used in-page).
function fnv1a(arr) {
  let h = 0x811c9dc5
  const u8 = arr instanceof Uint8Array ? arr : new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength)
  for (let i = 0; i < u8.length; i++) {
    h ^= u8[i]
    h = Math.imul(h, 0x01000193)
  }
  return (h >>> 0).toString(16).padStart(8, '0')
}

function worldFromAffine(A, i, j, k) {
  return [
    A[0][0] * i + A[0][1] * j + A[0][2] * k + A[0][3],
    A[1][0] * i + A[1][1] * j + A[1][2] * k + A[1][3],
    A[2][0] * i + A[2][1] * j + A[2][2] * k + A[2][3],
  ]
}

// ---------------------------------------------------------------- browser
const browser = await chromium.launch({
  executablePath: EXE,
  headless: true,
  args: [
    '--ignore-gpu-blocklist',
    '--enable-unsafe-swiftshader',
    '--enable-precise-memory-info',
    '--js-flags=--expose-gc',
  ],
})
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true })
const page = await context.newPage()
const pageErrors = []
const consoleErrors = []
page.on('pageerror', (e) => pageErrors.push(e.message))
page.on('console', (m) => {
  if (m.type() === 'error') consoleErrors.push(m.text().slice(0, 500))
})

await page.addInitScript(() => {
  const stats = { created: 0, deleted: 0, live: 0 }
  window.__texStats = stats
  for (const protoName of ['WebGL2RenderingContext', 'WebGLRenderingContext']) {
    const proto = window[protoName]?.prototype
    if (!proto) continue
    const oc = proto.createTexture
    const od = proto.deleteTexture
    proto.createTexture = function (...a) {
      const t = oc.apply(this, a)
      stats.created++
      stats.live++
      return t
    }
    proto.deleteTexture = function (t) {
      if (t) stats.live = Math.max(0, stats.live - 1)
      return od.apply(this, arguments)
    }
  }
})

const downloadRecords = []
page.on('download', (dl) => {
  downloadRecords.push({ name: dl.suggestedFilename(), dl, savedPath: null })
})
const saveRecord = async (rec, dest) => {
  await rec.dl.saveAs(dest)
  rec.savedPath = dest
  return dest
}

const report = {
  tag: RUN_TAG,
  url: URL,
  dlDir: DL_DIR,
  startedAt: new Date().toISOString(),
  pageErrors,
  consoleErrors,
  checks: [],
  rounds: [],
  memorySamples: [],
  timing: {},
}
const check = (id, pass, detail) => {
  report.checks.push({ id, pass: !!pass, detail })
  console.log(`  [${pass ? 'PASS' : 'FAIL'}] ${id} ${typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 400)}`)
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const twoFrames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))))
const memSample = async (label) =>
  page.evaluate((label) => {
    const m = performance.memory
    return {
      label,
      t: Date.now(),
      usedJSHeap: m ? m.usedJSHeapSize : null,
      totalJSHeap: m ? m.totalJSHeapSize : null,
      limitJSHeap: m ? m.jsHeapSizeLimit : null,
      tex: { ...window.__texStats },
      volumes: window.__brainchop?.nv?.volumes?.length ?? null,
      segKind: window.__brainchop?.seg?.kind ?? null,
    }
  }, label)

try {
  console.log(`\n=== PVE multi-probe → ${URL} ===`)
  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 90_000 })
  await page.waitForFunction(
    () => window.__brainchop?.nv?.volumes?.length >= 1 && window.__brainchop.nv.volumes[0].img?.length > 0,
    null,
    { timeout: 60_000 },
  )
  await twoFrames()
  await sleep(1500)

  report.environment = await page.evaluate(() => ({
    ua: navigator.userAgent,
    crossOriginIsolated: window.crossOriginIsolated,
    backendText: document.getElementById('backendStatus')?.textContent,
    webgpu: !!navigator.gpu,
  }))
  console.log('Environment:', JSON.stringify(report.environment))

  // ------------------------------------------------------------ run PVE
  console.log('\n--- Running PVE model (real inference) ---')
  const tRun0 = Date.now()
  await page.evaluate(() => {
    window.__pveFinished = false
    window.__pveError = null
    window.__brainchop
      .runModelById('pve')
      .then(() => {
        window.__pveFinished = true
      })
      .catch((e) => {
        window.__pveError = String(e && e.stack || e)
        window.__pveFinished = true
      })
  })
  await page.waitForFunction(() => window.__pveFinished === true, null, { timeout: 900_000, polling: 2000 })
  report.pveRunMs = Date.now() - tRun0
  const runInfo = await page.evaluate(() => {
    const bc = window.__brainchop
    const seg = bc.seg
    const base = bc.nv.volumes[0]
    const gmRaw = seg?.rawTissues?.gm
    const hdrFromBuf = (buf) => {
      if (!buf) return null
      const dv = new DataView(buf)
      const f32 = (o) => dv.getFloat32(o, true)
      const i16 = (o) => dv.getInt16(o, true)
      return {
        dims: [i16(40), i16(42), i16(44), i16(46)],
        datatype: i16(70),
        bitpix: i16(72),
        pixdim0: f32(76),
        pixdim: [f32(80), f32(84), f32(88)],
        sclSlope: f32(112),
        sclInter: f32(116),
        qform: i16(252),
        sform: i16(254),
        sformRow0: [280, 284, 288, 292].map(f32),
        sformRow1: [296, 300, 304, 308].map(f32),
        sformRow2: [312, 316, 320, 324].map(f32),
      }
    }
    const hash = (arr) => {
      let h = 0x811c9dc5
      const u8 = arr instanceof Uint8Array ? arr : new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength)
      for (let i = 0; i < u8.length; i++) {
        h ^= u8[i]
        h = Math.imul(h, 0x01000193)
      }
      return (h >>> 0).toString(16).padStart(8, '0')
    }
    return {
      pveError: window.__pveError,
      backend: bc.lastRun?.backend,
      elapsedMs: bc.lastRun?.elapsedMs,
      segKind: seg?.kind,
      mapInfo: seg?.maps?.map((m) => ({ ctor: m.constructor.name, len: m.length, hash: hash(m), max: m.reduce((a, b) => (b > a ? b : a), 0) })),
      rawHeaders: { gm: hdrFromBuf(seg?.rawTissues?.gm), wm: hdrFromBuf(seg?.rawTissues?.wm), csf: hdrFromBuf(seg?.rawTissues?.csf) },
      baseGeom: {
        name: base.name,
        dims: base.hdr.dims,
        pixDims: base.hdr.pixDims,
        affine: base.hdr.affine,
        matRAS: Array.from(base.matRAS || []),
        dimsRAS: base.dimsRAS,
        img2RASstart: base.img2RASstart,
        img2RASstep: base.img2RASstep,
        qformCode: base.hdr.qform_code,
        sformCode: base.hdr.sform_code,
      },
      overlayGeom: bc.nv.volumes[1]
        ? {
            name: bc.nv.volumes[1].name,
            datatype: bc.nv.volumes[1].hdr.datatypeCode,
            dims: bc.nv.volumes[1].hdr.dims,
            affine: bc.nv.volumes[1].hdr.affine,
            dimsRAS: bc.nv.volumes[1].dimsRAS,
            img2RASstart: bc.nv.volumes[1].img2RASstart,
            img2RASstep: bc.nv.volumes[1].img2RASstep,
            imgLen: bc.nv.volumes[1].img?.length,
            opacity: bc.nv.volumes[1].opacity,
            rgbaHash: hash(seg.rgba),
          }
        : null,
      slider1: document.getElementById('opacitySlider1').value,
    }
  })
  report.runInfo = runInfo
  console.log('Run info:', JSON.stringify({ ...runInfo, baseGeom: undefined, overlayGeom: undefined }, null, 1).slice(0, 1800))
  if (runInfo.pveError) console.log('PVE ERROR:', runInfo.pveError)
  check('pve-run', runInfo.segKind === 'tissues' && !runInfo.pveError, `backend=${runInfo.backend} wall=${(report.pveRunMs / 1000).toFixed(1)}s elapsed=${runInfo.elapsedMs}`)
  if (runInfo.segKind !== 'tissues') throw new Error('PVE did not produce tissue seg: ' + runInfo.pveError)

  await page.evaluate(() => {
    if (window.gc) window.gc()
  })
  report.memorySamples.push(await memSample('after-pve'))

  // ------------------------------------------------- instrument render paths
  await page.evaluate(() => {
    const nv = window.__brainchop.nv
    window.__perf = { drawScene: [], updateVolumeData: [], drawSceneCalls: 0, updateDataCalls: 0 }
    const origDraw = nv.drawScene
    nv.drawScene = function (...a) {
      window.__perf.drawSceneCalls++
      const t0 = performance.now()
      const r = origDraw.apply(this, a)
      window.__perf.drawScene.push(performance.now() - t0)
      return r
    }
    if (typeof nv.updateVolumeData === 'function') {
      const origUpd = nv.updateVolumeData.bind(nv)
      nv.updateVolumeData = async function (...a) {
        window.__perf.updateDataCalls++
        const t0 = performance.now()
        const r = await origUpd(...a)
        window.__perf.updateVolumeData.push(performance.now() - t0)
        return r
      }
    }
  })

  // ----------------------------- reference: all-tissue stats via modal + CSV
  console.log('\n--- Reference all-tissue Stats ---')
  await page.click('#saveStatsBtn')
  await page.waitForSelector('#statsPanel', { timeout: 10_000 })
  await twoFrames()
  const refRows = await page.$$eval('#statsRows .stat-row', (els) =>
    els.map((e) => ({
      label: Number(e.dataset.label),
      name: e.dataset.name,
      text: e.querySelector('.stat-val')?.textContent?.trim(),
    })),
  )
  report.referenceModalRows = refRows
  const refStateStats = await page.evaluate(() =>
    window.__brainchop.seg.stats?.rows?.map((r) => ({
      tissueIndex: r.tissueIndex,
      key: r.tissueKey,
      name: r.name,
      volume_mm3: r.volume_mm3,
      effectiveVoxels: r.effectiveVoxels,
      mean: r.mean,
      stdev: r.stdev,
      centroidVox: r.centroidVox,
    })),
  )
  report.referenceStateStats = refStateStats
  check('A1-reference-3-rows', refRows.length === 3 && refStateStats?.length === 3, `modalRows=${refRows.length} stateRows=${refStateStats?.length}`)
  // reference CSV
  const refCsvPromise = page.waitForEvent('download', { timeout: 15_000 })
  await page.click('#statsDownloadBtn')
  const refCsvDl = await refCsvPromise
  await refCsvDl.saveAs(path.join(DL_DIR, 'reference_all_stats.csv'))
  report.referenceCsv = fs.readFileSync(path.join(DL_DIR, 'reference_all_stats.csv'), 'utf8')
  await page.click('#dialogXBtn')
  await page.waitForFunction(() => !document.getElementById('appDialog')?.open, null, { timeout: 5000 }).catch(() => {})
  await sleep(300)

  // ------------------------------------------------- A4 opacity drag timing
  console.log('\n--- A4 opacity slider drag timing ---')
  const sliderStepMs = []
  for (const v of [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]) {
    const t0 = Date.now()
    await page.evaluate((val) => {
      const sl = document.getElementById('opacitySlider1')
      sl.value = String(val)
      sl.dispatchEvent(new Event('input', { bubbles: true }))
    }, v)
    await twoFrames()
    sliderStepMs.push(Date.now() - t0)
  }
  await sleep(400)
  const perf = await page.evaluate(() => ({
    drawSceneCalls: window.__perf.drawSceneCalls,
    updateDataCalls: window.__perf.updateDataCalls,
    drawMax: Math.max(0, ...window.__perf.drawScene),
    drawAvg: window.__perf.drawScene.reduce((a, b) => a + b, 0) / Math.max(1, window.__perf.drawScene.length),
    updMax: Math.max(0, ...window.__perf.updateVolumeData),
    updAvg: window.__perf.updateVolumeData.reduce((a, b) => a + b, 0) / Math.max(1, window.__perf.updateVolumeData.length),
  }))
  report.timing.opacity = { sliderStepMs, perf }
  console.log('slider 2-frame step ms:', sliderStepMs.join(','), 'perf:', JSON.stringify(perf))
  // Visual screenshots at two opacities (evidence; the pixel oracle below is
  // the deterministic assertion — Playwright canvas captures can lag the async
  // GL upload on contended software-GL hosts).
  await page.evaluate(() => {
    const sl = document.getElementById('opacitySlider1')
    sl.value = '0.05'
    sl.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await twoFrames()
  await sleep(250)
  await page.locator('#gl1').screenshot({ path: path.join(DL_DIR, 'opacity_005.png') })
  await page.evaluate(() => {
    const sl = document.getElementById('opacitySlider1')
    sl.value = '0.95'
    sl.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await twoFrames()
  await sleep(250)
  await page.locator('#gl1').screenshot({ path: path.join(DL_DIR, 'opacity_095.png') })

  // CPU bake cost micro-benchmark using the seg's stored active offsets/base
  // alphas — the same O(active-voxel) loop the slider runs.
  const bakeBench = await page.evaluate(() => {
    const seg = window.__brainchop.seg
    const rgba = seg.rgba
    const offs = seg.activeAlphaOffsets
    const base = seg.activeBaseAlpha
    const opScale = Math.round(0.7 * 256)
    const t0 = performance.now()
    for (let k = 0; k < offs.length; k++) rgba[offs[k]] = (base[k] * opScale + 128) >> 8
    return { bakeMs: performance.now() - t0, activeVoxels: offs.length }
  })
  report.timing.opacity.bakeBench = bakeBench

  // Deterministic pixel oracle: drive the real slider at near-zero vs full,
  // flush the GPU upload, force a NiiVue render + canvas capture, and count
  // overlay-tinted pixels.
  const oracle = await page.evaluate(async () => {
    const bc = window.__brainchop
    const nv = bc.nv
    const classify = () => {
      const img = nv.getCanvasImage()
      if (!img) return null
      const d = img.data
      let red = 0
      let white = 0
      let blue = 0
      for (let i = 0; i < d.length; i += 4) {
        const r = d[i]
        const g = d[i + 1]
        const b = d[i + 2]
        if (r > 150 && g < 120 && b < 120) red++
        if (r > 200 && g > 200 && b > 200) white++
        if (b > 150 && r < 130 && g < 190) blue++
      }
      return { red, white, blue, overlay: red + white + blue, w: img.width, h: img.height }
    }
    const sl = document.getElementById('opacitySlider1')
    const drive = async (v) => {
      sl.value = String(v)
      sl.dispatchEvent(new Event('input', { bubbles: true }))
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
      await new Promise((r) => setTimeout(r, 150))
      await nv.updateVolumeData(1) // ensure the baked buffer is uploaded
    }
    await drive(0.02)
    const low = classify()
    await drive(1.0)
    const high = classify()
    return { low, high }
  })
  report.timing.opacity.oracle = oracle
  console.log('bake bench:', JSON.stringify(bakeBench), 'oracle:', JSON.stringify(oracle))
  check('A4-bake-fast', bakeBench.bakeMs < 100, `bake ${bakeBench.bakeMs.toFixed(1)}ms over ${bakeBench.activeVoxels} active voxels`)
  const ovRatio = oracle.low && oracle.high ? oracle.high.overlay / Math.max(1, oracle.low.overlay) : 0
  check(
    'A4-opacity-pixels-track-slider',
    Boolean(oracle.low && oracle.high) &&
      oracle.high.overlay > oracle.low.overlay * 2.5 &&
      oracle.high.white > oracle.low.white * 2,
    `low=${JSON.stringify(oracle.low)} high=${JSON.stringify(oracle.high)} ratio=${ovRatio.toFixed(2)}`,
  )
  check(
    'A4-slider-no-pathology',
    Math.max(...sliderStepMs) < 1500,
    `max2frame=${Math.max(...sliderStepMs)}ms (shared-host contention; RAF-coalesced O(active) bake + one upload/frame)`,
  )

  // reset slider to 0.5 for isolation rounds (dispatch + settle)
  await page.evaluate(() => {
    const sl = document.getElementById('opacitySlider1')
    sl.value = '0.5'
    sl.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await twoFrames()
  await sleep(300)

  // ----------------- A1/A2/A3/A6: isolate each tissue -> stats -> export
  const tissueNames = ['gm', 'wm', 'csf']
  for (let round = 0; round < ISO_CYCLES; round++) {
    for (let t = 0; t < 3; t++) {
      const rid = `r${round}-t${t}-${tissueNames[t]}`
      console.log(`\n--- Isolation round ${round}: ${tissueNames[t]} (index ${t}) ---`)
      await page.evaluate((idx) => window.__brainchop.isolateTissue(idx), t)
      await twoFrames()
      await sleep(500)
      const hud = (await page.locator('#isoHud').textContent().catch(() => '')) || ''
      const isoState = await page.evaluate((t) => {
        const seg = window.__brainchop.seg
        const rgba = seg.rgba
        let alphaNz = 0
        let alphaSum = 0
        for (let i = 3; i < rgba.length; i += 4) {
          if (rgba[i]) {
            alphaNz++
            alphaSum += rgba[i]
          }
        }
        return {
          hudHidden: document.getElementById('isoHud').hidden,
          hudText: document.getElementById('isoHud').textContent,
          overlayOpacity: window.__brainchop.nv.volumes[1]?.opacity,
          rgbaLen: rgba.length,
          alphaNonZero: alphaNz,
          alphaSum,
          mapHash: seg.maps[t] ? (() => {
            const arr = seg.maps[t]
            let h = 0x811c9dc5
            for (let i = 0; i < arr.length; i++) {
              h ^= arr[i]
              h = Math.imul(h, 0x01000193)
            }
            return (h >>> 0).toString(16).padStart(8, '0')
          })() : null,
        }
      }, t)
      await page.locator('#gl1').screenshot({ path: path.join(DL_DIR, `iso_${tissueNames[t]}.png`) })

      // Stats modal while isolated
      await page.click('#saveStatsBtn')
      await page.waitForSelector('#statsPanel', { timeout: 10_000 })
      await twoFrames()
      const isoRows = await page.$$eval('#statsRows .stat-row', (els) =>
        els.map((e) => ({
          label: Number(e.dataset.label),
          name: e.dataset.name,
          val: e.querySelector('.stat-val')?.textContent?.trim(),
          cm3: e.querySelector('.stat-val')?.dataset?.cm3 || '',
        })),
      )
      const unitLabel = await page.locator('#statsUnitLabel').textContent().catch(() => '')
      const isoCsvPromise = page.waitForEvent('download', { timeout: 15_000 })
      await page.click('#statsDownloadBtn')
      const isoCsvDl = await isoCsvPromise
      const isoCsvPath = path.join(DL_DIR, `iso_${tissueNames[t]}_stats.csv`)
      await isoCsvDl.saveAs(isoCsvPath)
      const isoCsv = fs.readFileSync(isoCsvPath, 'utf8')
      await page.click('#dialogXBtn')
      await page.waitForFunction(() => !document.getElementById('appDialog')?.open, null, { timeout: 5000 }).catch(() => {})
      await sleep(200)

      // Native export while isolated
      await page.click('#saveBtn')
      await page.waitForSelector('.save-sheet', { timeout: 10_000 })
      const nativeBefore = downloadRecords.filter((r) => r.name.includes('_native.nii.gz')).length
      await page.click('.save-opt:has-text("Native space")')
      await page.waitForFunction(() => !window.__brainchop.busy, null, { timeout: 180_000, polling: 500 })
      // wait for the native download record(s) to appear and be savable
      const deadline = Date.now() + 60_000
      while (Date.now() < deadline) {
        const nativeNow = downloadRecords.filter((r) => r.name.includes('_native.nii.gz')).length
        if (nativeNow > nativeBefore) {
          await sleep(1200) // let the sequential export loop finish initiating
          break
        }
        await sleep(250)
      }
      await sleep(1200)
      const newRecs = downloadRecords.filter((r) => r.name.includes('_native.nii.gz')).slice(nativeBefore)
      for (let i = 0; i < newRecs.length; i++) {
        const rec = newRecs[i]
        const dest = path.join(DL_DIR, `${rid}_${rec.name.replace(/[\\/]/g, '_')}`)
        try {
          await saveRecord(rec, dest)
        } catch (e) {
          rec.saveError = String(e)
        }
      }
      await page.click('#dialogXBtn').catch(() => {})
      await page.waitForFunction(() => !document.getElementById('appDialog')?.open, null, { timeout: 5000 }).catch(() => {})
      await sleep(300)

      // Parse exports
      const exportReports = []
      for (const d of newRecs) {
        if (d.saveError || !d.savedPath || !fs.existsSync(d.savedPath)) {
          exportReports.push({ name: d.name, error: d.saveError || 'missing file' })
          continue
        }
        const file = d.savedPath
        const parsed = parseNiftiGzFile(file)
        const hash = fnv1a(parsed.voxels)
        const g = runInfo.baseGeom
        let maxIdx = 0
        let maxV = -1
        for (let i = 0; i < parsed.voxels.length; i++) if (parsed.voxels[i] > maxV) { maxV = parsed.voxels[i]; maxIdx = i }
        const nx = parsed.dims[1]
        const ny = parsed.dims[2]
        const nz = parsed.dims[3]
        const lk = { i: maxIdx % nx, j: Math.floor(maxIdx / nx) % ny, k: Math.floor(maxIdx / (nx * ny)) % nz }
        const Aexp = [
          [parsed.sform[0][0], parsed.sform[0][1], parsed.sform[0][2], parsed.sform[0][3]],
          [parsed.sform[1][0], parsed.sform[1][1], parsed.sform[1][2], parsed.sform[1][3]],
          [parsed.sform[2][0], parsed.sform[2][1], parsed.sform[2][2], parsed.sform[2][3]],
          [0, 0, 0, 1],
        ]
        const worldExport = worldFromAffine(Aexp, lk.i, lk.j, lk.k)

        // Detect whether the export buffer is already in NiiVue RAS order
        // (dims + sform match the screen overlay geometry) or native storage order.
        const rasDimsMatch =
          parsed.dims[1] === g.dimsRAS[1] && parsed.dims[2] === g.dimsRAS[2] && parsed.dims[3] === g.dimsRAS[3]
        const mat = g.matRAS
        const sformMatchesMatRAS =
          mat.length === 16 &&
          Math.abs(parsed.sform[0][0] - mat[0]) < 1e-3 && Math.abs(parsed.sform[0][3] - mat[3]) < 1e-2 &&
          Math.abs(parsed.sform[1][1] - mat[5]) < 1e-3 && Math.abs(parsed.sform[1][3] - mat[7]) < 1e-2 &&
          Math.abs(parsed.sform[2][2] - mat[10]) < 1e-3 && Math.abs(parsed.sform[2][3] - mat[11]) < 1e-2
        const isRasLayout = Boolean(rasDimsMatch && sformMatchesMatRAS)

        // Expected hash of the isolated map in the export's layout.
        let expectedHash = isoState.mapHash
        let layoutNote = 'native-order'
        if (isRasLayout) {
          layoutNote = 'ras-order'
          // Reorder seg.maps[t] (native) into RAS order with the same mapping the
          // compositor uses, then hash the resulting Uint8 buffer.
          const [, nxR, nyR, nzR] = g.dimsRAS
          const [sx, sy, sz] = g.img2RASstart
          const [stx, sty, stz] = g.img2RASstep
          const native = await page.evaluate((idx) => {
            const arr = window.__brainchop.seg.maps[idx]
            // return a compact base64 of the raw bytes (Uint8 zero-copy view)
            let bin = ''
            const CH = 0x8000
            for (let i = 0; i < arr.length; i += CH) bin += String.fromCharCode.apply(null, arr.subarray(i, i + CH))
            return btoa(bin)
          }, t)
          const nativeU8 = Uint8Array.from(Buffer.from(native, 'base64'))
          const ras = new Uint8Array(nxR * nyR * nzR)
          let dst = 0
          for (let rz = 0; rz < nzR; rz++) {
            const zOff = sx + sy + sz + rz * stz
            for (let ry = 0; ry < nyR; ry++) {
              let srcIdx = zOff + ry * sty
              for (let rx = 0; rx < nxR; rx++, dst++, srcIdx += stx) ras[dst] = nativeU8[srcIdx]
            }
          }
          expectedHash = fnv1a(ras)
        }

        // Screen-side world position of the same landmark.
        let worldScreen = null
        let orientErrMm = null
        if (isRasLayout) {
          worldScreen = [
            mat[0] * lk.i + mat[1] * lk.j + mat[2] * lk.k + mat[3],
            mat[4] * lk.i + mat[5] * lk.j + mat[6] * lk.k + mat[7],
            mat[8] * lk.i + mat[9] * lk.j + mat[10] * lk.k + mat[11],
          ]
        } else {
          const A0 = g.affine
          worldScreen = worldFromAffine(A0, lk.i, lk.j, lk.k)
        }
        orientErrMm = Math.hypot(worldExport[0] - worldScreen[0], worldExport[1] - worldScreen[1], worldExport[2] - worldScreen[2])

        const expectedKey = tissueNames[t]
        const nameMatchesTissue = d.name.includes(`_${expectedKey}_native.nii.gz`) || d.name.includes(`_${expectedKey}_`)
        exportReports.push({
          name: d.name,
          savedAs: path.basename(file),
          bytes: fs.statSync(file).size,
          layout: layoutNote,
          dims: parsed.dims.slice(0, 4),
          datatype: parsed.datatype,
          sclSlope: parsed.sclSlope,
          sformCode: parsed.sformCode,
          qformCode: parsed.qformCode,
          sform: parsed.sform,
          maxRaw: maxV,
          voxelHash: hash,
          expectedHash,
          hashMatchesMap: hash === expectedHash,
          nameMatchesTissue,
          landmark: lk,
          worldExport,
          worldScreen,
          orientErrMm,
        })
      }

      const roundReport = {
        id: rid,
        tissue: t,
        hud,
        isoState,
        modalRows: isoRows,
        unitLabel,
        csv: isoCsv,
        csvDataLines: isoCsv.trim().split('\n').length - 1,
        downloads: exportReports,
      }
      report.rounds.push(roundReport)

      // ---- A1 assertions
      const refVol = refStateStats?.find((r) => r.tissueIndex === t)?.volume_mm3
      const isoRow = isoRows.find((r) => Number(r.label) === t || r.name === tissueNames[t])
      const isoCm3 = Number(String(isoRow?.cm3 || '').replace(/,/g, ''))
      check(`A1-${tissueNames[t]}-modal-only`, isoRows.length === 1 && /Gray|White|CSF/i.test(isoRows[0]?.name || ''), `rows=${isoRows.length} [${isoRows.map((r) => r.name).join(',')}] label=${isoRows[0]?.label}`)
      check(
        `A1-${tissueNames[t]}-volume-unchanged`,
        isoRow && Number.isFinite(isoCm3) && refVol != null && Math.abs(isoCm3 * 1000 - refVol) < Math.max(5, refVol * 0.01),
        `modalCm3=${isoRow?.cm3} (${(isoCm3 * 1000).toFixed(1)}mm3) refMm3=${refVol?.toFixed(1)}`,
      )
      check(`A1-${tissueNames[t]}-csv-only`, roundReport.csvDataLines === 1 && new RegExp(`^${tissueNames[t]},`, 'm').test(isoCsv), `dataLines=${roundReport.csvDataLines} csv=${isoCsv.replace(/\n/g, ' | ').slice(0, 220)}`)
      check(`A6-${tissueNames[t]}-no-stale-state`, hud.includes(['Gray Matter', 'White Matter', 'CSF'][t]), `hud=${hud.slice(0, 80)}`)

      // ---- A2/A3 assertions on exports
      const nativeExports = exportReports.filter((e) => e.name && e.name.endsWith('.nii.gz'))
      const isoExport = nativeExports.find((e) => e.nameMatchesTissue)
      check(`A2-${tissueNames[t]}-single-export`, nativeExports.length === 1 && !!isoExport, `exports=${nativeExports.map((e) => e.name).join(',') || 'none'}`)
      if (isoExport) {
        check(`A2-${tissueNames[t]}-values-match-map`, isoExport.hashMatchesMap, `layout=${isoExport.layout} fileHash=${isoExport.voxelHash} expectedHash=${isoExport.expectedHash}`)
        check(`A2-${tissueNames[t]}-quantized-header`, isoExport.datatype === 2 && Math.abs(isoExport.sclSlope - 1 / 255) < 1e-6, `dt=${isoExport.datatype} slope=${isoExport.sclSlope}`)
        // ---- A3 orientation: exported header/buffer must place the max
        // probability landmark at the same world coordinate as the screen geometry.
        check(
          `A3-${tissueNames[t]}-orientation-world`,
          isoExport.orientErrMm != null && isoExport.orientErrMm < 0.05,
          `layout=${isoExport.layout} orientErr=${isoExport.orientErrMm?.toFixed(4)}mm exportWorld=${isoExport.worldExport?.map((x) => x.toFixed(2))} screenWorld=${isoExport.worldScreen?.map((x) => x.toFixed(2))}`,
        )
      }
      report.memorySamples.push(await memSample(`iso-${tissueNames[t]}`))
      await page.evaluate(() => { if (window.gc) window.gc() })
    }
    // restore full overlay
    await page.evaluate(() => window.__brainchop.isolateTissue(null))
    await twoFrames()
    await sleep(400)
    report.memorySamples.push(await memSample('after-isolation-cycles'))
  }

  // ------------------------------------------------- A5 repeated full runs
  for (let r = 0; r < PVE_RERUNS; r++) {
    console.log(`\n--- A5 repeated PVE run #${r + 1}/${PVE_RERUNS} ---`)
    const t0 = Date.now()
    await page.evaluate(() => {
      window.__pveFinished = false
      window.__pveError = null
      window.__brainchop.runModelById('pve').then(() => { window.__pveFinished = true }).catch((e) => { window.__pveError = String(e); window.__pveFinished = true })
    })
    await page.waitForFunction(() => window.__pveFinished === true, null, { timeout: 900_000, polling: 2000 })
    const ok = await page.evaluate(() => window.__brainchop.seg?.kind === 'tissues')
    report.rounds.push({ id: `rerun-${r}`, runMs: Date.now() - t0, ok })
    await page.evaluate(() => { if (window.gc) window.gc() })
    await sleep(500)
    report.memorySamples.push(await memSample(`pve-rerun-${r}`))
  }

  // Extra isolation churn for texture/heap lifecycle
  for (let i = 0; i < 8; i++) {
    await page.evaluate((i) => window.__brainchop.isolateTissue(i % 4 === 3 ? null : i % 3), i)
    await twoFrames()
  }
  await page.evaluate(() => window.__brainchop.isolateTissue(null))
  await twoFrames()
  await page.evaluate(() => { if (window.gc) window.gc() })
  await sleep(500)
  report.memorySamples.push(await memSample('after-churn-gc'))

  report.pageErrors = pageErrors
  report.consoleErrors = consoleErrors.slice(-30)
  fs.writeFileSync(OUT, JSON.stringify(report, null, 2))
  console.log(`\nReport written: ${OUT}`)
  console.log(`Downloads dir: ${DL_DIR}`)
} catch (e) {
  report.fatal = String(e && e.stack || e)
  fs.writeFileSync(OUT, JSON.stringify(report, null, 2))
  console.error('PROBE FATAL:', e)
} finally {
  await browser.close().catch(() => {})
  if (previewServer?.httpServer) {
    await new Promise((resolve) => previewServer.httpServer.close(() => resolve()))
  }
}

const failed = report.checks.filter((c) => !c.pass)
console.log(`\n=== SUMMARY: ${report.checks.length - failed.length}/${report.checks.length} checks passed; ${failed.length} failed ===`)
for (const c of failed) console.log(`  FAIL ${c.id}: ${c.detail}`)
process.exit(report.fatal ? 3 : failed.length ? 2 : 0)
