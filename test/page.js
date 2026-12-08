// Browser side of the tests: a brute-force reference for pick(), and pixel probes over gl.readPixels
import Waveform from '../index.js'

// Seeded PRNG (mulberry32), so failures reproduce
export const random = seed => () => {
  seed = seed + 0x6D2B79F5 | 0
  let t = Math.imul(seed ^ seed >>> 15, 1 | seed)
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t
  return ((t ^ t >>> 14) >>> 0) / 4294967296
}

export function canvas(w, h) {
  let c = document.createElement('canvas')
  c.width = w; c.height = h
  document.body.append(c)
  return c
}

// ── statistics ──────────────────────────────────────────────────────────

// What pick() promises for device column c of a W px wide view: samples per px spp = (to - from) / W; above 1 the
// column holds samples [edge(c), edge(c+1)), edge(c) = ceil((q+c)·spp) with q = floor(from / spp), rounded to a
// multiple of 256 from 1024 samples per px on, and reports their exact min, max and RMS over non-NaN samples; at or
// below 1 it reports the sample nearest the column center.
export function reference(get, n, [r0, r1], W, c) {
  let spp = (r1 - r0) / W
  if (!(spp > 0 && spp < Infinity)) return null
  if (spp <= 1) {
    let k = Math.round(r0 + (c + .5) * spp), v = k >= 0 && k < n ? get(k) : NaN
    return Number.isNaN(v) ? null : { from: k, to: k + 1, min: v, max: v, rms: Math.abs(v) }
  }
  let q = Math.floor(r0 / spp), edge = c => spp >= 1024 ? Math.round(Math.ceil((q + c) * spp) / 256) * 256 : Math.ceil((q + c) * spp)
  let from = Math.max(edge(c), 0), to = Math.min(edge(c + 1), n)
  let min = Infinity, max = -Infinity, sum = 0, count = 0
  for (let i = from; i < to; i++) {
    let v = get(i)
    if (Number.isNaN(v)) continue
    if (v < min) min = v
    if (v > max) max = v
    sum += v * v
    count++
  }
  return count ? { from, to, min, max, rms: Math.sqrt(sum / count) } : null
}

const same = (a, b) => !a || !b ? a === b :
  a.from === b.from && a.to === b.to && a.min === b.min && a.max === b.max &&
  (a.rms === b.rms || Math.abs(a.rms - b.rms) <= 1e-6 * Math.abs(b.rms))

// Every column of wf against the reference
export function compare(wf, get, W, pr) {
  let bad = [], n = wf.length, range = wf.range
  for (let c = 0; c < W; c++) {
    let got = wf.pick((c + .5) / pr), want = reference(get, n, range, W, c)
    if (!same(got, want)) bad.push({ c, range, got, want })
  }
  return bad
}

// Uniform noise in ±1, some samples beyond ±1, NaN runs up to ~70k long, scattered ±Infinity
export function noise(n, r, { nan = 0, inf = 0 } = {}) {
  let d = new Float32Array(n)
  for (let i = 0; i < n; i++) d[i] = (r() * 2 - 1) * (r() < .01 ? 3 : 1)
  for (let k = 0; k < nan; k++) { let a = Math.floor(r() * n); d.fill(NaN, a, a + Math.floor(r() ** 3 * 7e4)) }
  for (let k = 0; k < inf; k++) d[Math.floor(r() * n)] = r() < .5 ? Infinity : -Infinity
  return d
}

// A random view W px wide: 1e-3..1e5 samples per px, log-uniform, starting anywhere from before the data to past it
export function view(r, n, W) {
  let spp = 10 ** (r() * 8 - 3), from = (r() * 1.4 - .2) * Math.max(n, 1) + r() * 10 - 5
  return [from, from + spp * W]
}

// Fixed data, many views
export function views({ seed, n, nan, inf, count, W, pr }) {
  let r = random(seed), d = noise(n, r, { nan, inf }), wf = new Waveform(canvas(W, 8), { pixelRatio: pr, data: d })
  let bad = [], cols = 0
  for (let k = 0; k < count; k++) {
    wf.update({ range: view(r, n, W) })
    bad.push(...compare(wf, i => d[i], W, pr))
    cols += W
  }
  wf.update({ range: null })
  bad.push(...compare(wf, i => d[i], W, pr))
  wf.canvas.remove()
  return { cols: cols + W, bad: bad.slice(0, 3), nbad: bad.length }
}

// Leaves of 256 samples, [min, max, Σx², count] each, as a host that holds the samples elsewhere sends them (Float32)
export function leaves(d) {
  let n = Math.ceil(d.length / 256), v = new Float32Array(n * 4)
  for (let j = 0; j < n; j++) {
    let lo = Infinity, hi = -Infinity, q = 0, k = 0
    for (let i = j * 256; i < Math.min(d.length, j * 256 + 256); i++) { let x = d[i]; if (x !== x) continue; if (x < lo) lo = x; if (x > hi) hi = x; q += x * x; k++ }
    v.set([lo, hi, q, k], j * 4)
  }
  return v
}

// Samples held only as peaks, some chunks of them set and some of those dropped again: zoomed out to 1024 samples a
// px or more every column is exact, and zoomed in wherever the samples are held
export function peaked({ seed, n, W, pr, count }) {
  let r = random(seed), d = noise(n, r, { nan: 2 }), wf = new Waveform(canvas(W, 8), { pixelRatio: pr })
  let C = 65536, held = new Set()
  // in two halves, as they would come
  let half = Math.floor(n / 512) * 256, all = leaves(d)
  wf.peaks(all.subarray(half / 256 * 4), half)
  wf.peaks(all.subarray(0, half / 256 * 4), 0)
  for (let k = 0; k < 4; k++) { let j = Math.floor(r() * Math.ceil(n / C)); wf.set(d.subarray(j * C, (j + 1) * C), j * C); held.add(j) }
  let gone = [...held][0]
  wf.drop(gone * C, (gone + 1) * C)
  held.delete(gone)
  let bad = [], cols = 0
  if (wf.length !== n) return { cols, bad: [{ length: wf.length, expected: n }], nbad: 1 }
  for (let k = 0; k < count; k++) {
    let spp = 1024 * 10 ** (r() * 3), from = r() * n - spp * W / 2
    wf.update({ range: [from, from + spp * W] })
    bad.push(...compare(wf, i => d[i], W, pr))
    cols += W
    // zoomed in, within a chunk held
    let j = [...held][Math.floor(r() * held.size)], s = 10 ** (r() * 5 - 3), a = j * C + r() * (C - s * W)
    if (j == null || a + s * W > Math.min(n, (j + 1) * C)) continue
    wf.update({ range: [a, a + s * W] })
    bad.push(...compare(wf, i => d[i], W, pr))
    cols += W
  }
  wf.canvas.remove()
  return { cols, bad: bad.slice(0, 3), nbad: bad.length }
}

// Data built by push() and set(), including writes past the end, checked against a plain array kept alongside
export function edits({ seed, steps, W, pr }) {
  let r = random(seed), wf = new Waveform(canvas(W, 8), { pixelRatio: pr }), ref = new Float32Array(0), n = 0
  let put = (s, at) => {
    if (at + s.length > ref.length) { let g = new Float32Array(Math.max(at + s.length, ref.length * 2)).fill(NaN); g.set(ref.subarray(0, n)); ref = g }
    ref.set(s, at); n = Math.max(n, at + s.length)
  }
  let bad = [], cols = 0
  for (let k = 0; k < steps; k++) {
    let s = noise(Math.floor(r() ** 2 * 7e4) + 1, r, { nan: r() < .2 ? 1 : 0, inf: r() < .1 ? 2 : 0 })
    let op = r()
    if (op < .5) { put(s, n); wf.push(s) }
    else if (op < .8) { let at = Math.floor(r() * n); put(s, at); wf.set(s, at) }
    else { let at = n + Math.floor(r() * 3e5); put(s, at); wf.set(Array.from(s), at) }
    if (wf.length !== n) return { cols, bad: [{ length: wf.length, expected: n }], nbad: 1 }
    for (let v = 0; v < 3; v++) {
      wf.update({ range: v ? view(r, n, W) : null })
      bad.push(...compare(wf, i => ref[i], W, pr))
      cols += W
    }
  }
  wf.canvas.remove()
  return { cols, bad: bad.slice(0, 3), nbad: bad.length }
}

// A view panned as a playhead is followed: by whole columns, by parts of one, back, from a range before the data to
// past its end; now and then zoomed a little, or the samples under it set anew. Each column then takes the stats of
// the column before over the same samples, or its own: either way as the reference has them
export function pans({ seed, n, W, pr, spp, steps }) {
  let r = random(seed), d = noise(n, r, { nan: 3, inf: 4 }), wf = new Waveform(canvas(W, 8), { pixelRatio: pr, data: d })
  let from = -spp * W * .3, bad = [], cols = 0
  for (let k = 0; k < steps; k++) {
    let op = r()
    if (op < .5) from += Math.round(r() * 8 - 2) * spp
    else if (op < .8) from += (r() * 8 - 2) * spp
    else if (op < .9) spp *= 1 + (r() - .5) * .02
    else { let s = noise(Math.min(n, Math.floor(r() * spp * 4) + 1), r), at = Math.max(0, Math.min(n - s.length, Math.floor(from + r() * spp * W))); d.set(s, at); wf.set(s, at) }
    if (k % 7 === 6) from += spp * W * .9
    wf.update({ range: [from, from + spp * W] })
    bad.push(...compare(wf, i => d[i], W, pr))
    cols += W
  }
  wf.canvas.remove()
  return { cols, bad: bad.slice(0, 3), nbad: bad.length }
}

// Samples at ~1e9: a 3000-sample island after a NaN gap, viewed from far out down to 1e-3 samples per px
export function far({ seed, W, pr }) {
  let r = random(seed), at = 1e9 - 1000, s = noise(3000, r, { inf: 3 }), wf = new Waveform(canvas(W, 8), { pixelRatio: pr })
  wf.set(s, at)
  let get = i => i >= at && i < at + s.length ? s[i - at] : NaN, bad = [], cols = 0
  for (let k = 0; k < 60; k++) {
    let spp = 10 ** (r() * 6 - 3), from = at - 200 + r() * 3200 - spp * W / 2
    wf.update({ range: [from, from + spp * W] })
    bad.push(...compare(wf, get, W, pr))
    cols += W
  }
  for (let range of [null, [at - 1, at + 1], [at + 0.5, at + 0.5 + W * 1e-3]]) {
    wf.update({ range })
    bad.push(...compare(wf, get, W, pr))
    cols += W
  }
  let length = wf.length
  wf.canvas.remove()
  return { cols, length, bad: bad.slice(0, 3), nbad: bad.length }
}

// ── pixels ──────────────────────────────────────────────────────────────

// Drawing buffer as rows from the top: [r, g, b, a] at (x, y) is at 4·(y·w + x)
export function read(gl) {
  let w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, raw = new Uint8Array(w * h * 4), img = new Uint8Array(w * h * 4)
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw)
  for (let y = 0; y < h; y++) img.set(raw.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4)
  return { w, h, img, a: (x, y) => img[4 * (y * w + x) + 3], px: (x, y) => [...img.subarray(4 * (y * w + x), 4 * (y * w + x) + 4)] }
}

// Covered rows (alpha > 0) of column x: [top, bottom] or null
const span = (p, x, y0 = 0, y1 = p.h) => {
  let top = -1, bot = -1
  for (let y = y0; y < y1; y++) if (p.a(x, y)) { if (top < 0) top = y; bot = y }
  return top < 0 ? null : [top, bot]
}

// One sample of 1 in 10M zeros, fully zoomed out
export function spike() {
  let n = 1e7, k = 6543210, d = new Float32Array(n), wf = new Waveform(canvas(400, 100), { pixelRatio: 1 })
  d[k] = 1
  wf.update({ data: d }).render()
  let p = read(wf.gl), col = -1, others = 0
  for (let c = 0; c < 400; c++) { let s = wf.pick(c + .5); if (s.from <= k && k < s.to) col = c }
  for (let c = 0; c < 400; c++) if (Math.abs(c - col) > 2) { let s = span(p, c); if (s[0] < 48) others++ }
  let res = { col, spike: span(p, col), others, pick: wf.pick(col + .5) }
  wf.canvas.remove()
  return res
}

// A sine at .8 zoomed out, with and without density: alpha on the zero line and at 90 % of the peak; a square wave's
// the same way (index.js FRAG: g of the column's RMS, the rest in peaks graded to the extreme).
export function density() {
  let n = 1e5, sine = Float32Array.from({ length: n }, (_, i) => Math.sin(i * 2 * Math.PI / 200) * .8)
  let square = Float32Array.from({ length: n }, (_, i) => (i % 200 < 100 ? .8 : -.8))
  let wf = new Waveform(canvas(400, 101), { pixelRatio: 1, color: [1, 1, 1, 1], rms: false }), out = {}
  out.invalid = ['histogram', 'toString'].map(d => { try { wf.update({ density: d }); return 'accepted' } catch (e) { return e.name } })
  // the zero line is row 50; .9 of .8 is 36 rows up, .5 of it 20
  for (let [name, data, dense] of [['plain', sine, false], ['sine', sine, true], ['square', square, 'gaussian'], ['laplace', sine, 'laplace'], ['flat', sine, 'flat']]) {
    wf.clear().update({ data, density: dense }).render()
    let p = read(wf.gl)
    out[name] = { zero: p.a(200, 50), mid: p.a(200, 30), high: p.a(200, 14) }
  }
  // peaks red: the body white on the axis, red mixed in past it
  wf.clear().update({ data: sine, density: true, peaks: [1, 0, 0, 1] }).render()
  let p = read(wf.gl)
  out.peaks = { zero: p.px(200, 50), high: p.px(200, 14) }
  wf.canvas.remove()
  return out
}

// Silence, and a signal far under a pixel, zoomed out with density at 2 device px a CSS px, the zero line on a pixel
// edge (a 2 px line): the alpha of the two rows the line covers, and of the rows just past it, each density's
export function silence() {
  let n = 1e5, out = {}
  let wf = new Waveform(canvas(400, 100), { pixelRatio: 2, color: [1, 1, 1, 1], rms: false })
  for (let dense of ['gaussian', 'laplace', 'flat']) for (let [name, amp] of [['zero', 0], ['tiny', 1e-5]]) {
    wf.clear().update({ data: Float32Array.from({ length: n }, (_, i) => Math.sin(i * 2 * Math.PI / 200) * amp), density: dense }).render()
    let p = read(wf.gl)
    out[`${dense} ${name}`] = [p.a(200, 48), p.a(200, 49), p.a(200, 50), p.a(200, 51)]
  }
  wf.canvas.remove()
  return out
}

// A sine at 40 px per sample: the line passes through every column where the samples say, nothing far from it is drawn
export function line() {
  let d = Float32Array.from({ length: 1000 }, (_, i) => Math.sin(i * 2 * Math.PI / 64) * .8)
  let wf = new Waveform(canvas(400, 100), { pixelRatio: 1, data: d, range: [100.25, 110.25] })
  wf.render()
  let p = read(wf.gl), miss = [], stray = 0
  for (let x = 0; x < 400; x++) {
    let s = 100.25 + (x + .5) / 40, i = Math.floor(s), v = d[i] + (s - i) * (d[i + 1] - d[i])
    let y = 99 - Math.floor(50.5 + v * 50)  // row holding the line; 50.5 is the midline, on a pixel center for a 1 px line
    if (p.a(x, y) < 128) miss.push([x, y, p.a(x, y)])
    for (let r = 0; r < 100; r++) if (Math.abs(r - y) > 5 && p.a(x, r)) stray++
  }
  let dots = 0 // sample points are dots of 2 px radius: covered 2 px above and below, where a 1 px line is not
  for (let k = 101; k <= 109; k++) { let x = Math.floor((k - 100.25) * 40), y = 99 - Math.floor(50.5 + d[k] * 50); if (p.a(x, y - 2) && p.a(x, y + 2)) dots++ }
  wf.canvas.remove()
  return { miss: miss.slice(0, 5), nmiss: miss.length, stray, dots }
}

// Two lanes on one canvas and one context: neither draws or clears outside its viewport; one program serves both
export function lanes() {
  let c = canvas(300, 200), r = random(7), gl = c.getContext('webgl2', { preserveDrawingBuffer: true }), programs = 0, create = gl.createProgram
  gl.createProgram = () => (programs++, create.call(gl))
  let a = new Waveform(c, { pixelRatio: 1, viewport: [0, 0, 300, 100], data: noise(5e4, r).map(v => v * 4), thickness: 4 })
  let b = new Waveform(a.gl, { pixelRatio: 1, viewport: [0, 100, 300, 100], data: noise(5e4, r).map(v => v * 4), thickness: 4 })
  let ink = (p, y0, y1) => { let s = 0; for (let y = y0; y < y1; y++) for (let x = 0; x < 300; x++) s += p.a(x, y) > 0; return s }
  let eq = (p, q, y0, y1) => p.img.subarray(y0 * 1200, y1 * 1200).every((v, i) => v === q.img[y0 * 1200 + i])
  a.render()
  let p1 = read(a.gl)
  b.render()
  let p2 = read(a.gl)
  a.clear()
  let p3 = read(a.gl)
  let res = {
    aInk: ink(p1, 0, 100), bleedA: ink(p1, 100, 200), bInk: ink(p2, 100, 200),
    aKept: eq(p1, p2, 0, 100), aCleared: ink(p3, 0, 100), bKept: eq(p2, p3, 100, 200), programs
  }
  c.remove()
  return res
}

// Zoomed-out sine on a transparent canvas: nothing outside the envelope, opaque inside, premultiplied everywhere
export function transparent() {
  let d = Float32Array.from({ length: 1e5 }, (_, i) => Math.sin(i * 2 * Math.PI / 200) * .5)
  let wf = new Waveform(canvas(400, 100), { pixelRatio: 1, data: d, color: [1, .5, 0, 1] })
  wf.render()
  let p = read(wf.gl), outside = 0, inside = 0, notOpaque = 0, notPremul = 0
  for (let y = 0; y < 100; y++) for (let x = 0; x < 400; x++) {
    let [R, G, B, A] = p.px(x, y)
    if (R > A || G > A || B > A) notPremul++
    if (y < 24 || y > 76) outside += A > 0 // envelope rows 25..75 (±0.5 around 50.5), stroke adds half a pixel
    else if (y > 26 && y < 74) { inside++; notOpaque += A !== 255 }
  }
  // a half-transparent color composites to half alpha
  wf.clear().update({ color: [1, .5, 0, .5], rms: false }).render()
  let half = read(wf.gl).px(200, 50)
  wf.canvas.remove()
  return { outside, inside, notOpaque, notPremul, half }
}

// A steep ramp at 1.5 samples per px: 1–2 samples per column, yet neighbouring columns always connect
export function joined() {
  let d = Float32Array.from({ length: 4000 }, (_, i) => Math.abs((i % 40) / 20 - 1) * 1.8 - .9)
  let wf = new Waveform(canvas(400, 100), { pixelRatio: 1, data: d, range: [0, 600] })
  wf.render()
  let p = read(wf.gl), gaps = []
  for (let x = 0; x < 399; x++) {
    let s = span(p, x), t = span(p, x + 1)
    if (!s || !t || s[1] + 1 < t[0] || t[1] + 1 < s[0]) gaps.push([x, s, t])
  }
  wf.canvas.remove()
  return { gaps: gaps.slice(0, 5), ngaps: gaps.length }
}

// A sine just above (envelope) and just below (line) one sample per px: same peaks, same ink per sample
export function transition() {
  let d = Float32Array.from({ length: 4000 }, (_, i) => Math.sin(i * 2 * Math.PI / 50) * .8)
  let wf = new Waveform(canvas(400, 100), { pixelRatio: 1, data: d })
  let look = spp => {
    wf.clear().update({ range: [1000, 1000 + 400 * spp] }).render()
    let p = read(wf.gl), ink = 0, top = 100, bot = 0
    for (let y = 0; y < 100; y++) for (let x = 0; x < 400; x++) { let a = p.a(x, y); ink += a / 255; if (a > 127) top = Math.min(top, y), bot = Math.max(bot, y) }
    return { ink: ink / (400 * spp), top, bot }
  }
  let res = { above: look(1.005), below: look(0.995) }
  wf.canvas.remove()
  return res
}

// NaN runs are gaps; ±Infinity reaches the viewport edge without disturbing the neighbours
export function gaps() {
  let d = Float32Array.from({ length: 4e4 }, (_, i) => Math.sin(i / 30) * .3)
  d.fill(NaN, 16000, 24000)
  d[6000] = Infinity; d[34000] = -Infinity
  let wf = new Waveform(canvas(400, 100), { pixelRatio: 1, data: d })
  wf.render()
  let p = read(wf.gl), inGap = 0, col = k => { for (let c = 0; c < 400; c++) { let s = wf.pick(c + .5); if (s && s.from <= k && k < s.to) return c } }
  for (let x = 162; x < 238; x++) inGap += span(p, x) != null
  let up = col(6000), down = col(34000)
  let res = { inGap, gapPick: wf.pick(200), up: span(p, up), down: span(p, down), beside: [span(p, up - 3), span(p, down + 3)], upPick: wf.pick(up + .5) }
  wf.canvas.remove()
  return res
}

// CSS colors, oklch included, come out as a 2D canvas draws them; bad colors throw
export function colors() {
  let wf = new Waveform(canvas(20, 20), { pixelRatio: 1, data: new Float32Array(100), thickness: 20 }), out = {}
  for (let color of ['oklch(0.7 0.15 250)', 'rebeccapurple', '#0f08']) {
    wf.clear().update({ color, rms: false }).render()
    let ctx = document.createElement('canvas').getContext('2d')
    ctx.fillStyle = color; ctx.fillRect(0, 0, 1, 1)
    let [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data
    out[color] = { gl: read(wf.gl).px(10, 10), css: [r * a / 255, g * a / 255, b * a / 255, a].map(Math.round) }
  }
  try { wf.update({ color: 'not-a-color' }); out.invalid = 'accepted' } catch (e) { out.invalid = e.message }
  wf.canvas.remove()
  return out
}

// Losing the context throws nowhere; on restore the waveform draws itself again
export async function lose() {
  let c = canvas(200, 50), wf = new Waveform(c, { pixelRatio: 1, data: Float32Array.from({ length: 1000 }, (_, i) => Math.sin(i / 9)) })
  let ext = wf.gl.getExtension('WEBGL_lose_context'), errors = []
  wf.render()
  let on = type => new Promise((res, rej) => { c.addEventListener(type, res, { once: true }); setTimeout(() => rej(Error(type + ' never fired')), 5000) })
  let lost = on('webglcontextlost')
  ext.loseContext()
  await lost
  await new Promise(res => setTimeout(res)) // restoring is allowed once the lost event has been fully dispatched
  for (let call of [() => wf.update({ range: [0, 500] }), () => wf.push([.5, .5]), () => wf.render(), () => wf.clear(), () => wf.pick(10), () => wf.set([1], 3)])
    try { call() } catch (e) { errors.push(e.message) }
  let restored = on('webglcontextrestored')
  ext.restoreContext()
  await restored
  await new Promise(res => setTimeout(res))
  let p = read(wf.gl), ink = 0
  for (let y = 0; y < 50; y++) for (let x = 0; x < 200; x++) ink += p.a(x, y) > 0
  c.remove()
  return { errors, ink, length: wf.length }
}

// Constructor and option errors, getters, the default range following push(), data referenced not copied, destroy()
export function api() {
  let out = { errors: {} }, c2d = canvas(10, 10)
  c2d.getContext('2d')
  try { new Waveform(c2d); out.ctor = 'accepted' } catch (e) { out.ctor = e.name }
  let d = new Float32Array(7e4), wf = new Waveform(canvas(100, 20), { pixelRatio: 1, data: d }) // a full chunk and a partial one
  for (let o of [{ range: [0, NaN] }, { amplitude: 1 }, { viewport: [0, 0, 10] }, { thickness: 'x' }, { pixelRatio: 'x' }])
    try { wf.update(o); out.errors[Object.keys(o)[0]] = 'accepted' } catch (e) { out.errors[Object.keys(o)[0]] = e.name }
  try { wf.set([1], -1); out.offset = 'accepted' } catch (e) { out.offset = e.name }
  wf.push([1, 2, 3])
  out.length = wf.length
  out.range = wf.range
  wf.set([5], 3)
  out.shared = [d[3], wf.update({ range: [0, 13] }).pick(23.5)?.max]
  wf.update({ range: [2, 4], amplitude: [1, -1] })
  out.getters = [wf.range, wf.amplitude]
  wf.update({ range: null, amplitude: null })
  out.defaults = [wf.range, wf.amplitude]
  wf.destroy()
  wf.render()
  let p = read(wf.gl), ink = 0
  for (let i = 3; i < p.img.length; i += 4) ink += p.img[i] > 0
  out.afterDestroy = [wf.length, ink]
  wf.canvas.remove(); c2d.remove()
  return out
}

// With the default viewport, a resized canvas is filled on the next render without an update()
export function resize() {
  let c = canvas(200, 50), wf = new Waveform(c, { pixelRatio: 1, data: Float32Array.from({ length: 2000 }, (_, i) => Math.sin(i / 7) * .5) })
  let right = () => { let p = read(wf.gl), s = 0; for (let y = 0; y < p.h; y++) for (let x = p.w / 2; x < p.w; x++) s += p.a(x, y) > 0; return s }
  wf.render()
  let before = right()
  c.width = 400
  wf.render()
  let after = right()
  c.remove()
  return { before, after }
}

// The same samples at offset 1e9 and at offset 1000 draw the same pixels, across sub-sample pans at deep zoom
export function farPixels() {
  let r = random(41), s = noise(3000, r).map(v => v * .8), D = 1e9 - 2000, worst = 0, frames = 0, ink = 0
  let near = new Waveform(canvas(400, 100), { pixelRatio: 1 }), far = new Waveform(canvas(400, 100), { pixelRatio: 1 })
  near.set(s, 1000); far.set(s, 1000 + D)
  for (let spp of [.5, .05, .005]) for (let k = 0; k < 8; k++) {
    let from = 2100 + k * .137
    let a = read(near.clear().update({ range: [from, from + 400 * spp] }).render().gl).img
    let b = read(far.clear().update({ range: [from + D, from + D + 400 * spp] }).render().gl).img
    for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]))
    for (let i = 3; i < a.length; i += 4) ink += a[i] > 0
    frames++
  }
  near.canvas.remove(); far.canvas.remove()
  return { worst, frames, ink }
}

// A sine zoomed out, 250 samples a px: the RMS band in the line's color, the envelope around it lighter, or as peaks says
export function twoTone() {
  let data = Float32Array.from({ length: 1e5 }, (_, i) => Math.sin(i * 2 * Math.PI / 200) * .8)
  let wf = new Waveform(canvas(400, 101), { pixelRatio: 1, data, color: [0, 0, 1, 1] }), out = {}
  // the zero line is row 50; .9 of .8 is 36 rows up, beyond the band's ±.566
  for (let [name, o] of [['default', {}], ['peaks', { peaks: [1, 0, 0, 1] }], ['none', { rms: false, peaks: null }]]) {
    wf.clear().update(o).render()
    let p = read(wf.gl)
    out[name] = { band: p.px(200, 50), edge: p.px(200, 14) }
  }
  wf.canvas.remove()
  return out
}

// ── lanes, resizes, context loss, zoom: the cases a drawing buffer must survive ──

// Raw drawing buffer in GL order (row 0 is the bottom). Tests that splice lanes by device row use this, not read(),
// which flips to CSS order.
export const raw = gl => {
  let w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, a = new Uint8Array(w * h * 4)
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, a)
  return { w, h, a }
}

// [x0, y0, w, h] device px, GL order, cut out of a drawing buffer
export const cut = (r, x0, y0, w, h) => {
  let o = new Uint8Array(w * h * 4)
  for (let y = 0; y < h; y++) o.set(r.a.subarray(((y0 + y) * r.w + x0) * 4, ((y0 + y) * r.w + x0 + w) * 4), y * w * 4)
  return o
}

// Pixels differing between two equally sized buffers, and the max channel difference
export const differ = (a, b) => {
  let n = 0, mx = 0
  for (let i = 0; i < a.length; i++) { let d = Math.abs(a[i] - b[i]); if (d) { n++; if (d > mx) mx = d } }
  return { n, mx }
}

// Lanes of one canvas at varied sizes, DPRs and fractional lane heights; after every zoom, pan, option change and
// resize, each lane's device rect matches a fresh render of exactly that rect (no stale column, no bleed)
export function laneFrames() {
  let r = random(61)
  let n = 4e5, d = [0, 1, 2].map(() => noise(n, r))
  let pr = 2, Wcss = 360, Hcss = 240
  let c = canvas(Wcss * pr, Hcss * pr)
  let colors = [[.9, .2, .3, 1], [.2, .5, .9, 1], [.2, .8, .4, 1]]
  let st = d.map((data, i) => ({ data, color: colors[i], range: [0, n] }))
  let laneH = Hcss / 3
  let lanes = d.map((data, i) => new Waveform(c, { data, color: colors[i], pixelRatio: pr, viewport: [0, i * laneH, Wcss, laneH], range: [0, n] }))
  let ref = canvas(4, 4), refwf = null, bad = []
  let fresh = s => {
    ref.width = s.w; ref.height = s.h
    if (!refwf) refwf = new Waveform(ref, {})
    refwf.update({ data: s.data, viewport: [0, 0, s.w / s.pr, s.h / s.pr], pixelRatio: s.pr, color: s.color, thickness: s.thickness, density: s.density, rms: s.rms, peaks: s.peaks, amplitude: s.amplitude, range: s.range })
    refwf.clear(); refwf.render()
    return raw(refwf.gl)
  }
  let gapPx = 0 // ink in the two gaps between the three lanes, counted once each
  let check = tag => {
    let img = raw(lanes[0].gl), CW = c.width, CH = c.height
    let rowRects = [0, 1, 2].map(i => { let yt = Math.round((i + 1) * laneH * pr), yb = Math.round(i * laneH * pr); return { ygl: CH - yt, h: yt - yb } })
    // with the lanes splitting the canvas into thirds, only the rounding of fractional lane heights leaves unowned
    // device rows; count ink in those, once
    let owned = new Uint8Array(CH)
    for (let q of rowRects) for (let y = q.ygl; y < q.ygl + q.h; y++) owned[y] = 1
    for (let y = 0; y < CH; y++) if (!owned[y]) for (let x = 0; x < CW; x++) gapPx += img.a[4 * (y * CW + x) + 3] > 0
    for (let i = 0; i < 3; i++) {
      let q = rowRects[i]
      let got = cut(img, 0, q.ygl, CW, q.h)
      let want = fresh({ data: st[i].data, w: CW, h: q.h, pr, color: st[i].color, thickness: st[i].thickness, density: st[i].density, rms: st[i].rms, peaks: st[i].peaks, amplitude: st[i].amplitude, range: st[i].range })
      let dd = differ(got, want.a)
      if (dd.n) { bad.push({ tag, lane: i, pr, size: [Wcss, Hcss], d: dd }); return }
    }
  }
  let ops = 0
  for (let k = 0; k < 100; k++) {
    let op = r()
    if (op < .35) { let spp = 10 ** (r() * 7 - 2), from = r() * n - 2000; for (let i = 0; i < 3; i++) st[i].range = [from, from + spp * Wcss * pr]; lanes.forEach(w => w.update({ range: st[0].range })) }
    else if (op < .5) { let p = [1, 2, 3][Math.floor(r() * 3)]; pr = p; c.width = Wcss * pr; c.height = Hcss * pr; st.forEach(s => s.pr = p); lanes.forEach(w => w.update({ pixelRatio: p }) ) }
    else if (op < .65) { Wcss = [360, 520, 200][Math.floor(r() * 3)]; Hcss = [240, 360, 150][Math.floor(r() * 3)]; c.width = Wcss * pr; c.height = Hcss * pr; laneH = Hcss / 3; lanes.forEach((w, i) => w.update({ viewport: [0, i * laneH, Wcss, laneH] })) }
    else if (op < .75) { let th = [1, 4, 6][Math.floor(r() * 3)]; st.forEach(s => s.thickness = th); lanes.forEach(w => w.update({ thickness: th })) }
    else if (op < .85) { let de = [null, 'gaussian', 'laplace', 'flat'][Math.floor(r() * 4)]; st.forEach(s => s.density = de); lanes.forEach(w => w.update({ density: de })) }
    else if (op < .92) { let amp = [[-1, 1], [1, -1], [.5, -.5]][Math.floor(r() * 3)]; st.forEach(s => s.amplitude = amp); lanes.forEach(w => w.update({ amplitude: amp })) }
    else { let rms = [null, false, [0, .6, 0, 1]][Math.floor(r() * 3)]; st.forEach(s => s.rms = rms); lanes.forEach(w => w.update({ rms })) }
    for (let i = 2; i >= 0; i--) lanes[i].clear()
    for (let i = 0; i < 3; i++) lanes[i].render()
    check(k); ops++
    if (bad.length > 2) break
  }
  lanes.forEach(w => w.destroy()); c.remove(); ref.remove()
  return { ops, nbad: bad.length, bad: bad.slice(0, 2), gapPx }
}

// A canvas drawn, grown and shrunk back: after each resize, the default viewport fills exactly the new buffer, and the
// drawn pixels match a fresh render at the same size
export function resizeFrames() {
  let r = random(62), n = 2e5, d = noise(n, r), pr = 2, out = []
  let c = canvas(300 * pr, 100 * pr), wf = new Waveform(c, { data: d, pixelRatio: pr })
  let ref = canvas(4, 4), refwf = null
  let fresh = (w, h, range) => {
    ref.width = w; ref.height = h
    if (!refwf) refwf = new Waveform(ref, {})
    refwf.update({ data: d, pixelRatio: pr, viewport: null, range, color: null, thickness: null, density: null, rms: null, peaks: null, amplitude: null })
    refwf.clear(); refwf.render()
    return raw(refwf.gl)
  }
  for (let [w, h, range] of [[300, 100, [0, n]], [520, 180, [0, n]], [180, 60, [0, n], ], [520, 180, [1e4, 6e4]], [300, 100, [0, n]], [420, 260, [2e4, 5e4]]]) {
    c.width = w * pr; c.height = h * pr
    wf.update({ range })
    wf.clear(); wf.render()
    let got = raw(wf.gl), want = fresh(w * pr, h * pr, range)
    out.push({ size: [w, h], d: differ(got.a, want.a), ink: got.a.reduce((s, v, i) => s + (i % 4 === 3 && v ? 1 : 0), 0) })
  }
  wf.destroy(); c.remove(); ref.remove()
  return out
}

// Two lanes on one context through repeated context loss and restore: nothing throws while lost, each lane redraws the
// same pixels after restore as a fresh render, and texture allocations do not grow with the cycles
export async function lossCycles({ cycles = 12 } = {}) {
  let r = random(63), n = 2e5, dA = noise(n, r), dB = noise(n, r), pr = 2, Wcss = 300, laneH = 80
  let c = canvas(Wcss * pr, laneH * 2 * pr)
  let gl = c.getContext('webgl2', { premultipliedAlpha: true, preserveDrawingBuffer: true, antialias: false, depth: false, stencil: false })
  let created = 0, deleted = 0, ct = gl.createTexture.bind(gl), dt = gl.deleteTexture.bind(gl)
  gl.createTexture = (...x) => (created++, ct(...x)); gl.deleteTexture = (...x) => (deleted++, dt(...x))
  let a = new Waveform(gl, { data: dA, pixelRatio: pr, viewport: [0, 0, Wcss, laneH], range: [0, n] })
  let b = new Waveform(gl, { data: dB, pixelRatio: pr, viewport: [0, laneH, Wcss, laneH], range: [0, n] })
  let ext = gl.getExtension('WEBGL_lose_context'), errors = [], perCycle = []
  b.clear(); a.clear(); a.render(); b.render()
  let ref = canvas(4, 4), refwf = null
  let fresh = (data, w, h) => {
    ref.width = w; ref.height = h
    if (!refwf) refwf = new Waveform(ref, {})
    refwf.update({ data, pixelRatio: pr, viewport: [0, 0, w / pr, h / pr], range: [0, n], color: null, thickness: null, density: null, rms: null, peaks: null, amplitude: null })
    refwf.clear(); refwf.render()
    return raw(refwf.gl).a
  }
  for (let k = 0; k < cycles; k++) {
    let lost = new Promise(res => c.addEventListener('webglcontextlost', res, { once: true }))
    ext.loseContext(); await lost
    try { a.update({ range: [0, n] }); a.render(); a.clear(); a.push([0]); b.pick(30) } catch (e) { errors.push(e.message) }
    await new Promise(res => setTimeout(res, 30))
    let restored = new Promise(res => c.addEventListener('webglcontextrestored', res, { once: true }))
    ext.restoreContext(); await restored
    await new Promise(res => setTimeout(res, 30))
    b.clear(); a.clear(); a.render(); b.render()
    let img = raw(gl), half = laneH * pr, CW = c.width, CH = c.height
    let gotA = cut(img, 0, CH - half, CW, half), gotB = cut(img, 0, 0, CW, half)
    perCycle.push({ a: differ(gotA, fresh(dA, CW, half)), b: differ(gotB, fresh(dB, CW, half)) })
  }
  let counts = { created, deleted }
  a.destroy(); b.destroy(); c.remove(); ref.remove()
  return { errors, perCycle, counts }
}

// Zoomed from 1e-2 to 1e5 samples per device px and back in 121 steps, then panned in fractional columns: each frame's
// pixels equal a fresh render of that range. Then the samples under one device column match a direct min/max/rms over
// the column's samples, NaN gaps and ±Infinity included
export function zoomSweep() {
  let r = random(64), n = 1e6, d = noise(n, r, { nan: 3, inf: 6 })
  let pr = 2, Wcss = 300, Hcss = 100, c = canvas(Wcss * pr, Hcss * pr)
  let wf = new Waveform(c, { data: d, pixelRatio: pr, viewport: [0, 0, Wcss, Hcss] })
  let ref = canvas(Wcss * pr, Hcss * pr), refwf = new Waveform(ref, { data: d, pixelRatio: pr, viewport: [0, 0, Wcss, Hcss] })
  let bad = [], frames = 0
  let from = n * .45, lo = 1e-2, hi = Math.floor(n / (Wcss * pr)), span
  for (let k = 0, N = 60; k <= 2 * N; k++) {
    let z = k <= N ? k / N : (2 * N - k) / N
    span = hi * Math.pow(lo / hi, z)
    let range = [from - span / 2, from + span / 2]
    wf.update({ range }).clear().render()
    refwf.clear().update({ range }).render()
    let dd = differ(raw(wf.gl).a, raw(refwf.gl).a)
    frames++
    if (dd.n) bad.push({ k, spp: span / (Wcss * pr), d: dd })
  }
  // panned in fractions of a column at each zoom level: the same frames redrawn after a pan must equal fresh renders
  for (let spp of [.02, .3, 2.5, 40, 700, 1e4]) {
    for (let k = 0; k < 8; k++) {
      let range = [from + k * spp * .37, from + k * spp * .37 + spp * Wcss * pr]
      wf.update({ range }).clear().render()
      refwf.clear().update({ range }).render()
      let dd = differ(raw(wf.gl).a, raw(refwf.gl).a)
      frames++
      if (dd.n) bad.push({ spp, k, d: dd })
    }
  }
  wf.canvas.remove(); ref.remove()
  return { frames, nbad: bad.length, bad: bad.slice(0, 3) }
}

// At a deep zoom, one device column's pick() equals a direct min/max/rms over the samples it holds, NaN skipped and
// ±Infinity kept, at 121 zoom levels from under one sample per px up
export function columnStats() {
  let r = random(65), n = 8e5, d = noise(n, r, { nan: 4, inf: 8 }), pr = 2, Wcss = 300
  let c = canvas(Wcss * pr, 50)
  let wf = new Waveform(c, { data: d, pixelRatio: pr, viewport: [0, 0, Wcss, 50] })
  let bad = [], cols = 0
  for (let spp of [.002, .05, .4, 1.001, 1.4, 2.2, 3.9, 9, 64, 999, 1024, 4000]) {
    let from = n * .3
    wf.update({ range: [from, from + spp * Wcss * pr] })
    for (let k = 0; k < Wcss * pr; k += 7) {
      let got = wf.pick((k + .5) / pr)
      let want = reference(i => d[i], n, wf.range, Wcss * pr, k)
      let same = !got || !want ? got === want : got.from === want.from && got.to === want.to && got.min === want.min && got.max === want.max && (got.rms === want.rms || Math.abs(got.rms - want.rms) <= 1e-6 * Math.abs(want.rms))
      if (!same) bad.push({ spp, k, got, want })
      cols++
    }
  }
  wf.canvas.remove()
  return { cols, nbad: bad.length, bad: bad.slice(0, 3) }
}

// Destroy one lane of three on a shared canvas: the survivors still draw, each exactly as a fresh render, and the
// destroyed lane's rows no longer hold its ink
export function destroyLane() {
  let r = random(66), n = 2e5, dA = noise(n, r, { nan: 2 }), dB = noise(n, r), dC = noise(n, r), pr = 2, Wcss = 300, laneH = 60
  let c = canvas(Wcss * pr, laneH * 3 * pr)
  let a = new Waveform(c, { data: dA, pixelRatio: pr, viewport: [0, 0, Wcss, laneH], range: [0, n] })
  let b = new Waveform(c, { data: dB, pixelRatio: pr, viewport: [0, laneH, Wcss, laneH], range: [0, n] })
  let cc = new Waveform(c, { data: dC, pixelRatio: pr, viewport: [0, laneH * 2, Wcss, laneH], range: [0, n] })
  for (let w of [cc, b, a]) w.clear()
  for (let w of [a, b, cc]) w.render()
  b.destroy()
  for (let w of [cc, a]) w.clear()
  a.render(); cc.render()
  let img = raw(a.gl), CH = c.height, half = laneH * pr
  let got = [cut(img, 0, CH - half, c.width, half), cut(img, 0, 0, c.width, half)]
  let ref = canvas(4, 4), refwf = null
  let fresh = (data, h) => {
    ref.width = c.width; ref.height = h
    if (!refwf) refwf = new Waveform(ref, {})
    refwf.update({ data, pixelRatio: pr, viewport: [0, 0, Wcss, laneH], range: [0, n], color: null, thickness: null, density: null, rms: null, peaks: null, amplitude: null })
    refwf.clear(); refwf.render()
    return raw(refwf.gl).a
  }
  let res = { a: differ(got[0], fresh(dA, half)), c: differ(got[1], fresh(dC, half)), midInk: 0 }
  // lane B's old rows, now untouched by anyone, should be empty after clearing the survivors (they never clear it)
  for (let y = half; y < 2 * half; y++) for (let x = 0; x < c.width; x++) res.midInk += img.a[4 * (y * c.width + x) + 3] > 0
  a.destroy(); cc.destroy(); c.remove(); ref.remove()
  return res
}

// Two lanes side by side on one canvas, each a different window of its own data (as a stereo pair split across the
// width, or two signals compared column by column): after zoom, pan and a resize, each lane's rect equals a fresh
// render of that rect, and no ink from one lane sits in the other's columns
export function sideLanes() {
  let r = random(67), n = 3e5, dA = noise(n, r, { nan: 2 }), dB = noise(n, r, { inf: 3 }), pr = 2
  let Wcss = 480, Hcss = 120, halfW = Wcss / 2, c = canvas(Wcss * pr, Hcss * pr)
  let a = new Waveform(c, { data: dA, color: [.9, .2, .3, 1], pixelRatio: pr, viewport: [0, 0, halfW, Hcss], range: [0, n] })
  let b = new Waveform(c, { data: dB, color: [.2, .5, .9, 1], pixelRatio: pr, viewport: [halfW, 0, halfW, Hcss], range: [0, n] })
  let ref = canvas(4, 4), refwf = null, bad = []
  let fresh = (data, color, w, range, hcss) => {
    ref.width = w; ref.height = Math.round(hcss * pr)
    if (!refwf) refwf = new Waveform(ref, {})
    refwf.update({ data, viewport: [0, 0, w / pr, hcss], pixelRatio: pr, color, thickness: null, density: null, rms: null, peaks: null, amplitude: null, range })
    refwf.clear(); refwf.render()
    return raw(refwf.gl).a
  }
  let halfDev = Math.round(halfW * pr), check = tag => {
    let img = raw(a.gl)
    let gotA = cut(img, 0, 0, halfDev, c.height), gotB = cut(img, halfDev, 0, halfDev, c.height)
    let ddA = differ(gotA, fresh(dA, [.9, .2, .3, 1], halfDev, a.range, Hcss)), ddB = differ(gotB, fresh(dB, [.2, .5, .9, 1], halfDev, b.range, Hcss))
    if (ddA.n || ddB.n) bad.push({ tag, a: ddA, b: ddB })
  }
  for (let k = 0; k < 40; k++) {
    let spp = 10 ** (r() * 6 - 1), fromA = r() * n * .8
    let sppB = spp * (1 + (r() - .5) * .6), fromB = Math.max(0, fromA + (r() - .5) * 2000)
    a.update({ range: [fromA, fromA + spp * halfDev] }); b.update({ range: [fromB, fromB + sppB * halfDev] })
    if (k % 10 === 5) { Wcss = [480, 640, 360][Math.floor(r() * 3)]; Hcss = [120, 200][Math.floor(r() * 2)]; halfW = Wcss / 2; c.width = Wcss * pr; c.height = Hcss * pr; a.update({ viewport: [0, 0, halfW, Hcss] }); b.update({ viewport: [halfW, 0, halfW, Hcss] }); halfDev = Math.round(halfW * pr) }
    b.clear(); a.clear(); a.render(); b.render()
    check(k)
    if (bad.length > 2) break
  }
  a.destroy(); b.destroy(); c.remove(); ref.remove()
  return { nbad: bad.length, bad: bad.slice(0, 2) }
}

