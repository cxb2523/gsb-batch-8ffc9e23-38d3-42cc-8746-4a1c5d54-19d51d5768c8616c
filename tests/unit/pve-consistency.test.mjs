import test from 'node:test'
import assert from 'node:assert/strict'
import {
  computeCatLiteStats,
  reorderTissueMapToRas,
  buildRasTissueHeaderOverrides,
} from '../../src/pve-overlay.js'

const TISSUES_ENTRY = null // default GM/WM/CSF tints & names

test('computeCatLiteStats isolatedIndex scopes statistics to one tissue with identical values', () => {
  const dims = [2, 2, 2]
  const baseImg = new Uint8Array([10, 40, 80, 120, 160, 190, 210, 240])
  // Distinct, non-zero maps so all three tissues have rows in full mode.
  const gm = new Uint8Array([255, 200, 128, 0, 0, 64, 255, 128])
  const wm = new Uint8Array([0, 128, 255, 200, 128, 0, 64, 255])
  const csf = new Uint8Array([128, 0, 0, 64, 255, 200, 0, 128])
  const maps = [gm, wm, csf]
  const voxelVol = 1.5

  const full = computeCatLiteStats(baseImg, maps, voxelVol, dims, TISSUES_ENTRY, { slope: 1, inter: 0 })
  assert.equal(full.rows.length, 3)
  const fullGm = full.rows.find((r) => r.tissueKey === 'gm')
  const fullWm = full.rows.find((r) => r.tissueKey === 'wm')
  const fullCsf = full.rows.find((r) => r.tissueKey === 'csf')

  for (const [idx, fullRow, key] of [
    [0, fullGm, 'gm'],
    [1, fullWm, 'wm'],
    [2, fullCsf, 'csf'],
  ]) {
    const scoped = computeCatLiteStats(baseImg, maps, voxelVol, dims, TISSUES_ENTRY, {
      slope: 1,
      inter: 0,
      isolatedIndex: idx,
    })
    assert.equal(scoped.rows.length, 1, `isolated ${key} must yield exactly one row`)
    assert.equal(scoped.rows[0].tissueKey, key)
    // The isolated row is the same voxel accumulation as the full run.
    assert.equal(scoped.rows[0].volume_mm3, fullRow.volume_mm3)
    assert.equal(scoped.rows[0].effectiveVoxels, fullRow.effectiveVoxels)
    assert.equal(scoped.rows[0].supportVoxels, fullRow.supportVoxels)
    assert.ok(Math.abs(scoped.rows[0].mean - fullRow.mean) < 1e-12)
    assert.deepEqual(scoped.rows[0].centroidVox, fullRow.centroidVox)
    // The scoped ICV is just that tissue's volume (no other tissue pollutes it).
    assert.ok(Math.abs(scoped.icvMm3 - fullRow.volume_mm3) < 1e-9)
  }

  // Invalid isolation values fall back to all tissues.
  const fallback = computeCatLiteStats(baseImg, maps, voxelVol, dims, TISSUES_ENTRY, {
    isolatedIndex: 9,
  })
  assert.equal(fallback.rows.length, 3)
})

test('reorderTissueMapToRas uses the compositor img2RAS mapping exactly', () => {
  // Same layout contract exercised by the composite parity tests:
  // RAS(rx,ry,rz) -> native idx = 1 - rx + 2*ry + 4*rz.
  const rasLayout = {
    dimsRAS: [3, 2, 2, 2],
    img2RASstart: [1, 0, 0],
    img2RASstep: [-1, 2, 4],
  }
  const native = new Uint8Array([10, 11, 12, 13, 14, 15, 16, 17])
  const ras = reorderTissueMapToRas(native, rasLayout)
  assert.ok(ras instanceof Uint8Array)
  assert.deepEqual(Array.from(ras), [11, 10, 13, 12, 15, 14, 17, 16])

  // The reorder is a permutation: multiset and length preserved.
  assert.equal(ras.length, native.length)
  assert.deepEqual(Array.from(ras).sort((a, b) => a - b), Array.from(native).sort((a, b) => a - b))

  // Float32 maps are supported and produce a fresh Float32Array.
  const f32 = new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
  const rasF32 = reorderTissueMapToRas(f32, rasLayout)
  assert.ok(rasF32 instanceof Float32Array)
  assert.deepEqual(Array.from(rasF32).map((v) => Number(v.toFixed(3))), [0.2, 0.1, 0.4, 0.3, 0.6, 0.5, 0.8, 0.7])

  // Missing layout returns the input unchanged (identity geometry path).
  assert.equal(reorderTissueMapToRas(native, null), native)
  assert.equal(reorderTissueMapToRas(native, { dimsRAS: [3, 2, 2, 2] }), native)
})

test('buildRasTissueHeaderOverrides combines RAS geometry with native storage scaling', () => {
  const matRAS = [
    1, 0, 0, -127.4,
    0, 1, 0, -133.48,
    0, 0, 1, -120.52,
    0, 0, 0, 1,
  ]
  const base = {
    hdr: { pixDims: [-1, 1, 1, 1, 1, 1, 1, 1], sform_code: 2, qform_code: 0 },
    pixDimsRAS: [1, 1, 1, 1],
    matRAS,
  }
  const u8map = new Uint8Array(8)
  const ov = buildRasTissueHeaderOverrides(base, { dimsRAS: [3, 2, 2, 2] }, u8map)
  assert.deepEqual(ov.dims, [3, 2, 2, 2, 1, 1, 1, 1])
  assert.equal(ov.datatypeCode, 2)
  assert.equal(ov.numBitsPerVoxel, 8)
  assert.ok(Math.abs(ov.scl_slope - 1 / 255) < 1e-9)
  assert.equal(ov.scl_inter, 0)
  assert.equal(ov.qform_code, 0)
  assert.equal(ov.sform_code, 2)
  assert.deepEqual(
    ov.affine.flat(),
    matRAS,
  )
  assert.deepEqual(ov.pixDims.slice(0, 4), [1, 1, 1, 1])

  const f32map = new Float32Array(8)
  const ovF32 = buildRasTissueHeaderOverrides(base, { dimsRAS: [3, 2, 2, 2] }, f32map)
  assert.equal(ovF32.datatypeCode, 16)
  assert.equal(ovF32.numBitsPerVoxel, 32)
  assert.equal(ovF32.scl_slope, 1)
})
