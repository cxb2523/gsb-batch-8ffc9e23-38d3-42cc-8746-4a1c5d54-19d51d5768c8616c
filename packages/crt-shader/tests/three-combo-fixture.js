// Regression fixture: switching preset-anchored parameter combinations on the
// Three.js CRTPipeline must resolve each combination from its preset base
// (no stale keys from an earlier partial update) and reproduce the cold frame.
import { CRTPipeline } from '../three-pipeline.js';
import { resolveSettings } from '../input.js';
import { PRESETS } from '../presets.js';
import * as THREE from 'three';

function createPattern() {
  const canvas = document.createElement('canvas');
  canvas.width = 64; canvas.height = 48;
  const c = canvas.getContext('2d');
  c.fillStyle = '#000'; c.fillRect(0, 0, 64, 48);
  const colors = ['#ee6c62', '#f4c66a', '#96cb80', '#70bfca', '#809cf0', '#c98bc8'];
  colors.forEach((color, i) => { c.fillStyle = color; c.fillRect(2 + i * 10, 2, 9, 7); });
  for (let y = 12; y < 28; y++) for (let x = 2; x < 30; x++) {
    const lit = x < 16 ? ((x >> 2) + (y >> 2)) % 2 : (x + y) % 2;
    c.fillStyle = lit ? '#dfdfd5' : '#243347'; c.fillRect(x, y, 1, 1);
  }
  c.fillStyle = '#70bfca';
  for (let y = 0; y < 15; y++) { const half = 7 - Math.abs(7 - y); c.fillRect(44 - half, 12 + y, half * 2 + 1, 1); }
  c.fillStyle = '#ee6c62';
  for (let step = 0; step < 6; step++) c.fillRect(3 + step * 4, 41 - step * 2, 4, 4 + step * 2);
  colors.forEach((color, i) => { c.fillStyle = color; c.fillRect(34 + i * 5, 34, 1, 1); c.fillRect(34 + i * 5, 40, 3, 3); });
  return canvas;
}

// Three distinct partial parameter combinations, each anchored to the reference preset.
const COMBO_A = { preset: 'reference', inputResolution: 32, exposure: 1.18, beam: 0.31 };
const COMBO_B = { preset: 'reference', inputResolution: 48, spread: 0.72, bleed: 0.55, gamma: 1.35, mask: 0.22, cameraBlur: 0.04 };
const COMBO_C = { preset: 'reference', inputResolution: 24, exposure: 0.92, focus: 0.12, glow: 0.14, redGain: 1.08, blueGain: 0.94, maskPitch: 0.12 };

function readOutput(renderer, rt) {
  const raw = new Uint8Array(rt.width * rt.height * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, rt.width, rt.height, raw);
  const top = new Uint8Array(raw.length), stride = rt.width * 4;
  for (let y = 0; y < rt.height; y++) top.set(raw.subarray(y * stride, (y + 1) * stride), (rt.height - 1 - y) * stride);
  return top;
}
function diff(a, b) {
  let max = 0, changed = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) { changed++; if (Math.abs(a[i] - b[i]) > max) max = Math.abs(a[i] - b[i]); }
  return { max, changed };
}

window.verifyThreeCombo = async () => {
  const failures = [];
  const assert = (cond, message, detail) => { if (!cond) failures.push({ message, detail }); };

  const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1); renderer.setSize(384, 288, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.toneMapping = THREE.NoToneMapping;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x000000);
  const camera = new THREE.OrthographicCamera(-4 / 3, 4 / 3, 1, -1, 0.1, 10); camera.position.z = 2;
  const texture = new THREE.CanvasTexture(createPattern());
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = texture.magFilter = THREE.NearestFilter; texture.generateMipmaps = false;
  const geometry = new THREE.PlaneGeometry(8 / 3, 2);
  const material = new THREE.MeshBasicMaterial({ map: texture });
  scene.add(new THREE.Mesh(geometry, material));
  const input = new THREE.WebGLRenderTarget(64, 48, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  renderer.setRenderTarget(input); renderer.render(scene, camera); renderer.setRenderTarget(null);

  const outA = new THREE.WebGLRenderTarget(160, 120, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });
  const outB = new THREE.WebGLRenderTarget(160, 120, { colorSpace: THREE.NoColorSpace, depthBuffer: false, stencilBuffer: false });

  // Cold reference: a fresh pipeline whose first render is COMBO_A.
  const cold = new CRTPipeline({ sourceVersion: 1 });
  cold.setOptions(COMBO_A);
  cold.render(renderer, input, outA, {});
  const coldFrame = readOutput(renderer, outA);
  const expectedSettings = resolveSettings('reference', { exposure: COMBO_A.exposure, beam: COMBO_A.beam });

  // Cycled pipeline: B -> C -> A. The final A omits every key B/C overrode; with the
  // preset-anchor fix those keys must return to reference defaults and the frame must
  // equal the cold COMBO_A render byte-for-byte.
  const cycled = new CRTPipeline({ sourceVersion: 1 });
  cycled.setOptions(COMBO_B); cycled.render(renderer, input, outB, {});
  cycled.setOptions(COMBO_C); cycled.render(renderer, input, outB, {});
  cycled.setOptions(COMBO_A); cycled.render(renderer, input, outB, {});
  const cycledFrame = readOutput(renderer, outB);
  const parity = diff(cycledFrame, coldFrame);
  assert(parity.max === 0, 'cycled COMBO_A frame differs from cold COMBO_A', parity);

  const s = cycled.settings;
  assert(s.spread === PRESETS.reference.spread, 'omitted spread leaked from COMBO_B', { got: s.spread, expected: PRESETS.reference.spread, stale: COMBO_B.spread });
  assert(s.gamma === PRESETS.reference.gamma, 'omitted gamma leaked from COMBO_B', { got: s.gamma, expected: PRESETS.reference.gamma, stale: COMBO_B.gamma });
  assert(s.mask === PRESETS.reference.mask, 'omitted mask leaked from COMBO_B', { got: s.mask, expected: PRESETS.reference.mask, stale: COMBO_B.mask });
  assert(s.cameraBlur === PRESETS.reference.cameraBlur, 'omitted cameraBlur leaked from COMBO_B', { got: s.cameraBlur, expected: PRESETS.reference.cameraBlur, stale: COMBO_B.cameraBlur });
  assert(s.exposure === COMBO_A.exposure && s.beam === COMBO_A.beam, 'COMBO_A overrides not applied', { exposure: s.exposure, beam: s.beam });
  assert(s.spread === expectedSettings.spread && s.gamma === expectedSettings.gamma, 'settings disagree with resolveSettings');

  // The historical incremental-merge contract for calls that omit preset is preserved:
  // exposure set earlier survives a later override-only update.
  const incremental = new CRTPipeline({ sourceVersion: 1 });
  incremental.setOptions({ preset: 'reference', inputResolution: 32 });
  incremental.setOptions({ exposure: 1.2 });
  assert(incremental.settings.exposure === 1.2, 'incremental exposure not applied');
  assert(incremental.options.inputResolution === 32, 'inputResolution lost during incremental merge');
  incremental.setOptions({ beam: 0.4 });
  assert(incremental.settings.exposure === 1.2 && incremental.settings.beam === 0.4, 'incremental updates must accumulate');

  // Documented contract (docs/scenes.mdx): a pure preset switch preserves numeric
  // overrides; only a call that submits effect keys together with the preset
  // re-anchors the combination.
  const preserve = new CRTPipeline({ sourceVersion: 1 });
  preserve.setOptions({ preset: 'reference', inputResolution: 32, exposure: 1.25 });
  preserve.setOptions({ preset: 'clean' });
  assert(preserve.settings.exposure === 1.25, 'pure preset switch must preserve numeric override', { got: preserve.settings.exposure });
  assert(preserve.settings.beam === PRESETS.clean.beam, 'pure preset switch must adopt the new preset base', { got: preserve.settings.beam, expected: PRESETS.clean.beam });

  cold.dispose(); cycled.dispose(); incremental.dispose(); preserve.dispose();
  outA.dispose(); outB.dispose(); input.dispose(); geometry.dispose(); material.dispose(); texture.dispose();
  renderer.dispose();

  return { ok: failures.length === 0, failures, parity };
};
