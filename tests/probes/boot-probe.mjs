// Boot + backend capability probe for the BrainChop PVE consistency work.
// Usage: node tests/probes/boot-probe.mjs [baseUrl]
import { chromium } from '@playwright/test'

const BASE_URL = process.env.BC_URL || process.argv[2] || 'http://127.0.0.1:5173/'
const EXE =
  process.env.BC_CHROME_PATH ||
  'D:/workspace/12-09/68331/A/attempt-1/config-home/LocalAppData/ms-playwright/chromium-1255/chrome-win64/chrome.exe'

const browser = await chromium.launch({
  executablePath: EXE,
  headless: true,
  args: [
    '--ignore-gpu-blocklist',
    '--enable-unsafe-swiftshader',
    '--use-angle=swiftshader',
    '--enable-features=Vulkan',
  ],
})
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
const logs = []
page.on('console', (m) => logs.push(`${m.type()}: ${m.text().slice(0, 300)}`))
page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`))

await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' })
await page.waitForFunction(
  () => window.__brainchop?.nv?.volumes?.length >= 1 && window.__brainchop.nv.volumes[0].img?.length > 0,
  { timeout: 60_000 },
)
await page.waitForTimeout(3000)

const info = await page.evaluate(async () => {
  const gl = document.createElement('canvas').getContext('webgl2')
  let renderer = null
  if (gl) {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info')
    renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)
  }
  let gpu = null
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter()
      if (adapter) {
        gpu = {
          vendor: adapter.info?.vendor || null,
          architecture: adapter.info?.architecture || null,
          device: adapter.info?.device || null,
          description: adapter.info?.description || null,
          isFallbackAdapter: adapter.isFallbackAdapter,
          features: [...adapter.features].slice(0, 20),
        }
      }
    }
  } catch (e) {
    gpu = { error: String(e) }
  }
  const bc = window.__brainchop
  const base = bc.nv.volumes[0]
  return {
    ua: navigator.userAgent,
    crossOriginIsolated: window.crossOriginIsolated,
    webgl2Renderer: renderer,
    webgpu: gpu,
    backendText: document.getElementById('backendStatus')?.textContent,
    capabilities: bc.capabilities
      ? {
          gpu: { supported: bc.capabilities.gpu?.supported, software: bc.capabilities.gpu?.software, reasons: bc.capabilities.gpu?.reasons },
          gl: { supported: bc.capabilities.gl?.supported, software: bc.capabilities.gl?.software, reasons: bc.capabilities.gl?.reasons },
          cpu: { supported: bc.capabilities.cpu?.supported, reasons: bc.capabilities.cpu?.reasons },
        }
      : null,
    base: {
      name: base.name,
      dims: base.hdr?.dims,
      pixDims: base.hdr?.pixDims,
      datatype: base.hdr?.datatypeCode,
      dimsRAS: base.dimsRAS,
      img2RASstart: base.img2RASstart,
      img2RASstep: base.img2RASstep,
      qform_code: base.hdr?.qform_code,
      sform_code: base.hdr?.sform_code,
      affine: base.hdr?.affine,
      matRAS: base.matRAS,
      quatern: [base.hdr?.quatern_b, base.hdr?.quatern_c, base.hdr?.quatern_d],
      qoffset: [base.hdr?.qoffset_x, base.hdr?.qoffset_y, base.hdr?.qoffset_z],
    },
  }
})
console.log(JSON.stringify(info, null, 2))
console.log('--- console tail ---')
console.log(logs.slice(-25).join('\n'))
await browser.close()
