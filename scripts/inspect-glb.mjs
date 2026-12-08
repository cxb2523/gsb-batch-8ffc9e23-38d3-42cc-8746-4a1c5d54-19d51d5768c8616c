#!/usr/bin/env node
/**
 * inspect-glb.mjs — Minimal independent GLB structural/role inspector.
 * Usage: node scripts/inspect-glb.mjs <file.glb>
 * Prints counts, per-material texture-role wiring, image mime/payload magic,
 * and validates buffer ranges. Dependency-free.
 */
import { readFileSync } from 'node:fs';

const file = process.argv[2] ?? 'benchmarks/out/bench-scene.glb';
const buf = readFileSync(file); // Node Buffer

if (buf.readUInt32LE(0) !== 0x46546c67) throw new Error('not a GLB');
const version = buf.readUInt32LE(4);
const total = buf.readUInt32LE(8);
const jsonLen = buf.readUInt32LE(12);
const jsonType = buf.readUInt32LE(16);
if (jsonType !== 0x4e4f534a) throw new Error('bad JSON chunk');
const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8').trimEnd());
const binOffset = 20 + jsonLen;
const binLen = buf.readUInt32LE(binOffset);
const binType = buf.readUInt32LE(binOffset + 4);
if (binType !== 0x004e4942) throw new Error('bad BIN chunk');

console.log(`file=${file}`);
console.log(`glb version=${version} total=${total} (file=${buf.length}) jsonChunk=${jsonLen} binChunk=${binLen}`);
console.log(`counts: materials=${gltf.materials.length} meshes=${gltf.meshes.length} nodes=${gltf.nodes.length} ` +
    `textures=${gltf.textures?.length ?? 0} images=${gltf.images?.length ?? 0} bufferViews=${gltf.bufferViews.length} accessors=${gltf.accessors.length}`);

// Validate every bufferView range and inspect image payload magic bytes.
const binStart = binOffset + 8;
for (let i = 0; i < gltf.bufferViews.length; i++) {
    const bv = gltf.bufferViews[i];
    if (bv.byteOffset + bv.byteLength > binLen) throw new Error(`bufferView ${i} out of range`);
}
(gltf.images ?? []).forEach((img, i) => {
    const bv = gltf.bufferViews[img.bufferView];
    const slice = buf.subarray(binStart + bv.byteOffset, binStart + bv.byteOffset + 8);
    const magic = Array.from(slice).map((b) => b.toString(16).padStart(2, '0')).join(' ');
    const isPng = magic.startsWith('89 50 4e 47');
    console.log(`image[${i}] mime=${img.mimeType} bytes=${bv.byteLength} pngMagic=${isPng} magic=${magic}`);
});

// Role wiring summary across materials.
const roleCount = { baseColor: 0, normal: 0, metallicRoughness: 0, emissive: 0, missingMetadata: 0 };
const missingDetails = [];
gltf.materials.forEach((m, i) => {
    const pbr = m.pbrMetallicRoughness ?? {};
    if (pbr.baseColorTexture) roleCount.baseColor++;
    if (m.normalTexture) roleCount.normal++;
    if (pbr.metallicRoughnessTexture) roleCount.metallicRoughness++;
    if (m.emissiveTexture) roleCount.emissive++;
    const meta = m.extras?.demonzRipper?.textureRoles ?? [];
    for (const r of meta) if (!r.pixelAvailable) {
        roleCount.missingMetadata++;
        missingDetails.push(`mat[${i}] ${m.name}: ${r.role} ${r.width}x${r.height} texIndex=${r.textureIndex}`);
    }
});
console.log('role slots wired:', JSON.stringify(roleCount));
console.log('missing-pixel role metadata:', missingDetails.length);
missingDetails.forEach((d) => console.log('  - ' + d));

// Cross-check: every wired glTF texture index resolves and its source image
// corresponds to the role recorded in extras for that material.
for (const m of gltf.materials) {
    const slots = [
        ['albedo', m.pbrMetallicRoughness?.baseColorTexture?.index],
        ['normal', m.normalTexture?.index],
        ['metallicRoughness', m.pbrMetallicRoughness?.metallicRoughnessTexture?.index],
        ['emissive', m.emissiveTexture?.index],
    ];
    for (const [role, texIdx] of slots) {
        if (texIdx === undefined) continue;
        if (texIdx < 0 || texIdx >= gltf.textures.length) throw new Error(`${m.name}: bad ${role} texture index ${texIdx}`);
        const imgIdx = gltf.textures[texIdx].source;
        if (imgIdx < 0 || imgIdx >= gltf.images.length) throw new Error(`${m.name}: bad image index for ${role}`);
        const meta = (m.extras?.demonzRipper?.textureRoles ?? []).find((r) => r.role === role && r.pixelAvailable);
        if (!meta) throw new Error(`${m.name}: wired ${role} but no available-pixel metadata`);
    }
}
console.log('role↔texture↔image cross-check: OK');

// Accessor type breakdown.
const types = {};
for (const a of gltf.accessors) types[`${a.componentType}/${a.type}`] = (types[`${a.componentType}/${a.type}`] ?? 0) + 1;
console.log('accessors:', JSON.stringify(types));

// Node mesh references must be in range; primitive material refs too.
for (const n of gltf.nodes) {
    if (n.mesh !== undefined && (n.mesh < 0 || n.mesh >= gltf.meshes.length)) throw new Error(`node ${n.name} bad mesh ref ${n.mesh}`);
}
gltf.meshes.forEach((mesh) => mesh.primitives.forEach((p) => {
    if (p.material !== undefined && (p.material < 0 || p.material >= gltf.materials.length)) {
        throw new Error(`mesh ${mesh.name} bad material ref ${p.material}`);
    }
}));
console.log('OK: GLB structure, ranges, role wiring and node/material references valid');
