// npm run probe: many rounds of zoom, pan, resize and context-loss on two lanes over 172.8M samples, with the
// frame-time distribution and a pixel comparison of every round against the first, printed as a table.
import { open } from './browser.js'
import { writeFileSync } from 'node:fs'

let { browser, page } = await open({ gpu: true })

let res = await page.evaluate(async ({ rounds }) => {
  let { default: Waveform } = await import('/index.js'), { default: voice } = await import('/example/voice.js')
  let W = 1440, H = 200, pr = 2, c = document.createElement('canvas')
  c.width = W * pr; c.height = 2 * H * pr
  document.body.append(c)
  let lanes = [0, 1].map(i => new Waveform(c, { pixelRatio: pr, viewport: [0, i * H, W, H] }))
  let gl = lanes[0].gl, now = () => performance.now()
  let n = 172.8e6, d = new Float32Array(n); voice(1)(d, 0, n)
  lanes[0].update({ data: d, range: null }); lanes[1].update({ data: d, range: null })
  for (let wf of lanes) { wf.clear(); wf.render() }
  gl.finish()
  await new Promise(done => { let t0 = now(); requestAnimationFrame(function f() { now() - t0 < 1000 ? requestAnimationFrame(f) : done() }) })

  let stats = t => { t = t.slice().sort((a, b) => a - b); let m = t.reduce((a, b) => a + b, 0) / t.length; return { mean: +m.toFixed(2), p50: +t[t.length >> 1].toFixed(2), p95: +t[Math.floor(t.length * .95)].toFixed(2), max: +t.at(-1).toFixed(2), n: t.length } }
  let read = () => { let w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, a = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, a); return a }
  let hash = a => { let h = 0; for (let i = 3; i < a.length; i += 4) h = ((h << 5) - h + a[i]) | 0; return h >>> 0 }
  let differ = (a, b) => { let n = 0, mx = 0; for (let i = 0; i < a.length; i++) { let e = Math.abs(a[i] - b[i]); if (e) { n++; if (e > mx) mx = e } } return { n, mx } }
  let frame = range => { let t = now(); for (let wf of lanes) wf.update({ range }).clear().render(); gl.finish(); return now() - t }
  let out = { rounds, gpu: (() => { let e = gl.getExtension('WEBGL_debug_renderer_info'); return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) })() }

  // the frame the rounds are compared by: a fixed zoom and a fixed pan, drawn identically every round
  let zoomRef = [n * .4 - 300 * W * pr * .4, n * .4 + 300 * W * pr * .6], panRef = [n * .3, n * .3 + 1000 * W * pr]
  let drawRef = () => { for (let wf of lanes) wf.update({ range: zoomRef }).clear().render(); for (let wf of lanes) wf.update({ range: panRef }).clear().render(); gl.finish(); return read() }
  let want = drawRef()

  // A: continuously zoom from the whole file to 0.01 samples per px and back, repeated
  let tZoom = [], zoomDiff = { n: 0, mx: 0 }
  for (let round = 0; round < rounds; round++) {
    for (let k = 0; k <= 240; k++) {
      let z = k <= 120 ? k / 120 : (240 - k) / 120, spp = (n / (W * pr)) * Math.pow(.01 / (n / (W * pr)), z)
      let span = spp * W * pr, at = n * .4
      tZoom.push(frame([at - span * .4, at + span * .6]))
    }
    let dd = differ(drawRef(), want); zoomDiff.n += dd.n; zoomDiff.mx = Math.max(zoomDiff.mx, dd.mx)
  }
  out.zoom = { time: stats(tZoom), diffAfter: zoomDiff }

  // B: pan at 1000 samples per px, 7 CSS px a frame, repeated
  let tPan = [], panDiff = { n: 0, mx: 0 }
  for (let round = 0; round < rounds; round++) {
    let spp = 1000, from = n * .3
    for (let k = 0; k < 240; k++) tPan.push(frame([from + k * 7 * pr * spp, from + k * 7 * pr * spp + spp * W * pr]))
    let dd = differ(drawRef(), want); panDiff.n += dd.n; panDiff.mx = Math.max(panDiff.mx, dd.mx)
  }
  out.pan = { time: stats(tPan), diffAfter: panDiff }

  // C: an unchanged frame redrawn: update({ range }) with the same range, clear, render
  let tIdle = []
  for (let k = 0; k < 240; k++) tIdle.push(frame(panRef))
  out.idle = { time: stats(tIdle) }

  // D: grow then shrink the canvas, lanes re-viewported; after each round the reference frame must still match
  let tResize = [], resizeDiff = { n: 0, mx: 0 }
  let sizes = [[W, H * 2], [900, 240], [600, 160], [W, H * 2]]
  for (let round = 0; round < rounds; round++) {
    let [w, h] = sizes[round % sizes.length]
    c.width = w * pr; c.height = h * pr
    for (let i = 0; i < 2; i++) lanes[i].update({ viewport: [0, i * h / 2, w, h / 2] })
    let t = now(); for (let wf of lanes) wf.update({ range: panRef }).clear().render(); gl.finish(); tResize.push(now() - t)
    c.width = W * pr; c.height = H * 2 * pr
    for (let i = 0; i < 2; i++) lanes[i].update({ viewport: [0, i * H, W, H] })
    let dd = differ(drawRef(), want); resizeDiff.n += dd.n; resizeDiff.mx = Math.max(resizeDiff.mx, dd.mx)
  }
  out.resize = { time: stats(tResize), diffAfter: resizeDiff }

  // E: context loss and restore, both lanes redrawn; the reference frame must match afterwards, texture allocations bounded
  let ext = gl.getExtension('WEBGL_lose_context'), tLoss = [], lossDiff = { n: 0, mx: 0 }, errors = []
  let created = 0, deleted = 0, ct = gl.createTexture.bind(gl), dt = gl.deleteTexture.bind(gl)
  gl.createTexture = (...a) => (created++, ct(...a)); gl.deleteTexture = (...a) => (deleted++, dt(...a))
  for (let round = 0; round < rounds; round++) {
    let t = now()
    let lost = new Promise(r => c.addEventListener('webglcontextlost', r, { once: true }))
    ext.loseContext(); await lost
    try { for (let wf of lanes) { wf.update({ range: panRef }); wf.render(); wf.clear() } } catch (e) { errors.push(e.message) }
    await new Promise(r => setTimeout(r, 20))
    let restored = new Promise(r => c.addEventListener('webglcontextrestored', r, { once: true }))
    ext.restoreContext(); await restored
    await new Promise(r => setTimeout(r, 20))
    let dd = differ(drawRef(), want); lossDiff.n += dd.n; lossDiff.mx = Math.max(lossDiff.mx, dd.mx)
    tLoss.push(now() - t)
  }
  out.loss = { time: stats(tLoss), diffAfter: lossDiff, textures: { created, deleted }, errors: errors.slice(0, 4) }
  out.finalDiff = differ(read(), want)
  lanes.forEach(w => w.destroy()); c.remove()
  return out
}, { rounds: +process.argv[2] || 200 })

await browser.close()

let f = v => v < 10 ? v.toFixed(2) : v.toFixed(1)
console.log(`GPU: ${res.gpu}\n2 lanes × 1440×200 CSS px at DPR 2, 172.8M samples; ${res.rounds} rounds of each scenario; a frame is update({ range }) + clear() + render() on both lanes + gl.finish()\n`)
console.log('scenario | frames | mean ms | p50 ms | p95 ms | max ms | pixel difference vs round 0')
console.log('---------|--------|---------|--------|--------|--------|---------------------------')
for (let [name, r] of Object.entries({ zoom: res.zoom, pan: res.pan, resize: res.resize, idle: res.idle }))
  console.log(`${name.padEnd(8)} | ${String(r.time.n).padStart(6)} | ${String(f(r.time.mean)).padStart(7)} | ${String(f(r.time.p50)).padStart(6)} | ${String(f(r.time.p95)).padStart(6)} | ${String(f(r.time.max)).padStart(6)} | ${r.diffAfter ? (r.diffAfter.n ? `${r.diffAfter.n} channels, max ${r.diffAfter.mx}` : 'identical') : '—'}`)
console.log(`loss     | ${String(res.loss.time.n).padStart(6)} | ${String(f(res.loss.time.mean)).padStart(7)} | ${String(f(res.loss.time.p50)).padStart(6)} | ${String(f(res.loss.time.p95)).padStart(6)} | ${String(f(res.loss.time.max)).padStart(6)} | ${res.loss.diffAfter.n ? `${res.loss.diffAfter.n} channels, max ${res.loss.diffAfter.mx}` : 'identical'}`)
console.log(`\ntextures over ${res.rounds} loss cycles: created ${res.loss.textures.created}, deleted ${res.loss.textures.deleted}; throws while lost: ${res.loss.errors.length ? JSON.stringify(res.loss.errors) : 'none'}`)
console.log(`final frame vs round 0: ${res.finalDiff.n ? `${res.finalDiff.n} channels differ, max ${res.finalDiff.mx}` : 'identical'}`)
if (process.env.PROBE_OUT) writeFileSync(process.env.PROBE_OUT, JSON.stringify(res, null, 1))
