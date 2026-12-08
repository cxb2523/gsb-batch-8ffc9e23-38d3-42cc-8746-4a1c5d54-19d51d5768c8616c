/**
 * benchmark-export.ts — Reproducible export benchmark for the Dedup/consistency
 * requirements.
 *
 * Builds a deterministic stress scene containing:
 *   - many materials sharing the same texture payloads (and byte-identical
 *     duplicate texture entries),
 *   - many models sharing the same vertex/index typed arrays,
 *   - a few CORS-unreadable textures (metadata only),
 *   - index buffers with out-of-range faces that must be dropped.
 *
 * Then runs the single-file GLB export `--rounds` times on ONE long-lived
 * exporter instance and records per round:
 *   - GLB byte count + sha256 (stability),
 *   - texture / vertex reuse counts from GLTFExportStats,
 *   - elapsed milliseconds,
 *   - process RSS / heap memory (after optional --expose-gc collection).
 *
 * It also runs the naive (deduplicate:false) path once for the byte-savings
 * comparison and the separated glTF + .bin path once, writing artifacts to
 * benchmarks/out and a markdown/json report to benchmarks/.
 *
 * Run:
 *   NODE_OPTIONS=--expose-gc node node_modules/vite-node/vite-node.mjs \
 *     scripts/benchmark-export.ts --rounds=8
 * or:  npm run benchmark -- --rounds=8
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { createHash } from 'node:crypto';
import { GLTFExporter } from '@platform/export-formats';
import type {
    RipScene,
    RipMesh,
    RipNode,
    RipMaterial,
    RipTexture,
    RipMetadata,
} from '@platform/webgl-ripper';

/* ------------------------------------------------------------------ */
/*  CLI args                                                           */
/* ------------------------------------------------------------------ */

function parseArgs(argv: string[]): { rounds: number; tag: string; root: string } {
    let rounds = 7;
    let tag = 'default';
    for (const arg of argv.slice(2)) {
        const m = /^--rounds=(\d+)$/.exec(arg);
        if (m) rounds = Math.max(1, parseInt(m[1], 10));
        const t = /^--tag=(.+)$/.exec(arg);
        if (t) tag = t[1];
    }
    const here = dirname(fileURLToPath(import.meta.url));
    return { rounds, tag, root: resolve(here, '..') };
}

/* ------------------------------------------------------------------ */
/*  Deterministic PNG encoder (no external image dependency)            */
/* ------------------------------------------------------------------ */

const CRC_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
        table[n] = c >>> 0;
    }
    return table;
})();

function crc32(bytes: Uint8Array): number {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
    const typeBytes = Buffer.from(type, 'ascii');
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length, 0);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([typeBytes, data])), 0);
    return Buffer.concat([length, typeBytes, data, crc]);
}

/** Encode an RGBA pixel buffer as a valid 8-bit RGBA PNG. */
function encodePng(width: number, height: number, rgba: Uint8Array): ArrayBuffer {
    const stride = width * 4;
    const raw = Buffer.alloc((stride + 1) * height);
    for (let y = 0; y < height; y++) {
        const rowStart = y * (stride + 1);
        raw[rowStart] = 0; // filter: None
        Buffer.from(rgba.buffer, rgba.byteOffset + y * stride, stride).copy(raw, rowStart + 1);
    }
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(width, 0);
    ihdr.writeUInt32BE(height, 4);
    ihdr[8] = 8;  // bit depth
    ihdr[9] = 6;  // color type RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    const png = Buffer.concat([
        Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
        pngChunk('IHDR', ihdr),
        pngChunk('IDAT', zlib.deflateSync(raw, { level: 6 })),
        pngChunk('IEND', Buffer.alloc(0)),
    ]);
    return png.buffer.slice(png.byteOffset, png.byteOffset + png.byteLength) as ArrayBuffer;
}

/** Seeded LCG so every process/round builds byte-identical fixtures. */
function makeLcg(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 0x100000000;
    };
}

function makePngTexture(index: number, role: string, size = 256): RipTexture {
    const rnd = makeLcg(0x9e3779b9 ^ (index * 2654435761));
    const rgba = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const i = (y * size + x) * 4;
            // Smooth deterministic gradient plus seeded noise (realistic,
            // partially incompressible image payloads).
            const noise = Math.floor(rnd() * 48);
            const wave = Math.floor(40 * Math.sin((x + index * 13) / 18) + 40 * Math.cos((y + index * 7) / 23));
            const base = (index * 37 + role.length * 29) & 0xff;
            rgba[i + 0] = Math.max(0, Math.min(255, base + wave + noise));
            rgba[i + 1] = Math.max(0, Math.min(255, ((index * 91) & 0xff) + wave * 0.6 + noise));
            rgba[i + 2] = Math.max(0, Math.min(255, ((index * 173) & 0xff) + wave * 0.3 + noise));
            rgba[i + 3] = 255;
        }
    }
    const data = encodePng(size, size, rgba);
    return {
        name: `T_${role}_${index}`,
        width: size,
        height: size,
        data,
        format: 'rgba',
        compressed: false,
        mimeType: 'image/png',
        role: role as RipTexture['role'],
        roleSource: 'sampler-name',
        samplerName: `u_${role}Map`,
        pixelAvailable: true,
    };
}

/* ------------------------------------------------------------------ */
/*  Deterministic stress scene                                         */
/* ------------------------------------------------------------------ */

const GRID_SEGMENTS = 40;          // 41×41 = 1681 vertices per variant
const GEOM_VARIANTS = 6;
const MODEL_COUNT = 48;
const GL_RGBA8 = 0x8058;
const FAMILY_ROLES = ['albedo', 'normal', 'metallicRoughness', 'emissive'] as const;

interface GeometryVariant {
    positions: Float32Array;
    normals: Float32Array;
    uvs: Float32Array;
    indices: Uint16Array; // includes 2 OOB bad triangles appended
    vertexCount: number;
}

function buildGeometryVariant(variant: number): GeometryVariant {
    const n = GRID_SEGMENTS + 1;
    const vertexCount = n * n;
    const positions = new Float32Array(vertexCount * 3);
    const normals = new Float32Array(vertexCount * 3);
    const uvs = new Float32Array(vertexCount * 2);

    for (let y = 0; y < n; y++) {
        for (let x = 0; x < n; x++) {
            const v = y * n + x;
            const fx = x / GRID_SEGMENTS;
            const fy = y / GRID_SEGMENTS;
            positions[v * 3 + 0] = (fx - 0.5) * 4 + variant * 0.01;
            positions[v * 3 + 1] = (fy - 0.5) * 4;
            positions[v * 3 + 2] = Math.sin(fx * Math.PI * 2 + variant) * 0.25 * Math.cos(fy * Math.PI);
            normals[v * 3 + 0] = 0;
            normals[v * 3 + 1] = 0;
            normals[v * 3 + 2] = 1;
            uvs[v * 2 + 0] = fx;
            uvs[v * 2 + 1] = fy;
        }
    }

    const triCount = GRID_SEGMENTS * GRID_SEGMENTS * 2;
    // +2 deliberately bad triangles (indices far outside vertexCount) to verify
    // face dropping at export.
    const indices = new Uint16Array(triCount * 3 + 6);
    let p = 0;
    for (let y = 0; y < GRID_SEGMENTS; y++) {
        for (let x = 0; x < GRID_SEGMENTS; x++) {
            const a = y * n + x;
            const b = a + 1;
            const c = a + n;
            const d = c + 1;
            indices[p++] = a; indices[p++] = c; indices[p++] = b;
            indices[p++] = b; indices[p++] = c; indices[p++] = d;
        }
    }
    const oob = vertexCount + 100;
    indices[p++] = oob; indices[p++] = oob + 1; indices[p++] = oob + 2;
    indices[p++] = oob + 10; indices[p++] = oob + 11; indices[p++] = oob + 12;

    return { positions, normals, uvs, indices, vertexCount };
}

function buildStressScene(): RipScene {
    const textures: RipTexture[] = [];

    // Two material families × four role textures = 8 unique payloads.
    for (let family = 0; family < 2; family++) {
        FAMILY_ROLES.forEach((role, r) => {
            textures.push(makePngTexture(family * 4 + r, role, 256));
        });
    }
    // Four extra texture ENTRIES with byte-identical payloads to family A
    // (simulates the same image captured under different texture ids).
    for (let r = 0; r < 4; r++) {
        const dup = makePngTexture(8 + r, FAMILY_ROLES[r], 256);
        dup.data = textures[r].data.slice(0); // identical pixels
        dup.name = `T_${FAMILY_ROLES[r]}_dup${r}`;
        textures.push(dup);
    }
    // Two CORS-blocked textures: metadata only, no pixels.
    textures.push({
        name: 'T_cors_normal', width: 1024, height: 1024, data: new ArrayBuffer(0),
        format: GL_RGBA8, compressed: false, mimeType: 'image/png',
        role: 'normal', roleSource: 'sampler-name', samplerName: 'u_normalMap', pixelAvailable: false,
    });
    textures.push({
        name: 'T_cors_albedo', width: 2048, height: 2048, data: new ArrayBuffer(0),
        format: GL_RGBA8, compressed: false, mimeType: 'image/png',
        role: 'albedo', roleSource: 'slot', pixelAvailable: false,
    });

    const materials: RipMaterial[] = [];
    // 30 materials sharing the 8 family textures (15 per family).
    for (let i = 0; i < 30; i++) {
        const family = i % 2;
        const base = family * 4;
        materials.push({
            name: `Mat_F${family}_${i}`,
            programId: 1 + (i % 4),
            baseColor: [1, 1, 1, 1],
            metallic: 0.3 + (i % 5) * 0.1,
            roughness: 0.4 + (i % 7) * 0.05,
            emissive: i % 10 === 0 ? [0.2, 0.1, 0.05] : [0, 0, 0],
            albedoTextureIndex: base + 0,
            normalTextureIndex: base + 1,
            metallicRoughnessTextureIndex: base + 2,
            emissiveTextureIndex: base + 3,
            doubleSided: i % 3 === 0,
            alphaMode: 'OPAQUE',
            alphaCutoff: 0.5,
            vertexShaderSource: '',
            fragmentShaderSource: '',
        });
    }
    // 4 materials referencing the duplicate-content entries.
    for (let r = 0; r < 4; r++) {
        materials.push({
            name: `Mat_Dup_${r}`, programId: 2,
            baseColor: [1, 1, 1, 1], metallic: 0.2, roughness: 0.6, emissive: [0, 0, 0],
            albedoTextureIndex: 8 + r,
            normalTextureIndex: null, metallicRoughnessTextureIndex: null, emissiveTextureIndex: null,
            doubleSided: false, alphaMode: 'OPAQUE', alphaCutoff: 0.5,
            vertexShaderSource: '', fragmentShaderSource: '',
        });
    }
    // 2 materials with CORS-missing textures.
    materials.push({
        name: 'Mat_Cors_Normal', programId: 3,
        baseColor: [0.9, 0.9, 0.9, 1], metallic: 0, roughness: 0.8, emissive: [0, 0, 0],
        albedoTextureIndex: null, normalTextureIndex: 12,
        metallicRoughnessTextureIndex: null, emissiveTextureIndex: null,
        doubleSided: false, alphaMode: 'OPAQUE', alphaCutoff: 0.5,
        vertexShaderSource: '', fragmentShaderSource: '',
    });
    materials.push({
        name: 'Mat_Cors_Albedo', programId: 3,
        baseColor: [0.8, 0.2, 0.2, 1], metallic: 0, roughness: 0.7, emissive: [0, 0, 0],
        albedoTextureIndex: 13, normalTextureIndex: null,
        metallicRoughnessTextureIndex: null, emissiveTextureIndex: null,
        doubleSided: false, alphaMode: 'OPAQUE', alphaCutoff: 0.5,
        vertexShaderSource: '', fragmentShaderSource: '',
    });

    // Six geometry variants; models cycle variants and share the typed arrays.
    const variants = Array.from({ length: GEOM_VARIANTS }, (_, i) => buildGeometryVariant(i));

    const meshes: RipMesh[] = [];
    const nodes: RipNode[] = [];
    for (let m = 0; m < MODEL_COUNT; m++) {
        const g = variants[m % GEOM_VARIANTS];
        const materialIndex = m % materials.length;
        meshes.push({
            name: `SharedMesh_${m}`,
            primitives: [{
                positions: g.positions,
                normals: g.normals,
                tangents: null,
                uvs: g.uvs,
                uvs2: null,
                colors: null,
                jointIndices: null,
                jointWeights: null,
                indices: g.indices,
                materialIndex,
                mode: 4,
                vertexCount: g.vertexCount,
            }],
        });
        nodes.push({
            name: `Node_${m}`,
            meshIndex: m,
            children: [],
            translation: [0, 0, 0],
            rotation: [0, 0, 0, 1],
            scale: [1, 1, 1],
        });
    }

    const metadata: RipMetadata = {
        sourceUrl: 'https://benchmark.local/stress-scene',
        capturedAt: '2026-12-09T00:00:00.000Z',
        totalDrawCalls: MODEL_COUNT,
        totalBuffers: GEOM_VARIANTS * 4,
        totalTextures: textures.length,
        totalShaders: 8,
        captureTimeMs: 0,
        rendererInfo: 'benchmark-deterministic',
        canvasSize: [1920, 1080],
    };

    return { name: 'BenchmarkStressScene', nodes, meshes, materials, textures, metadata };
}

/* ------------------------------------------------------------------ */
/*  GLB structural validation (lightweight, dependency-free)           */
/* ------------------------------------------------------------------ */

function validateGlbBufferRanges(glb: ArrayBuffer): { jsonBytes: number; binLength: number } {
    const view = new DataView(glb);
    if (view.getUint32(0, true) !== 0x46546c67) throw new Error('bad GLB magic');
    if (view.getUint32(4, true) !== 2) throw new Error('unsupported GLB version');
    if (view.getUint32(8, true) !== glb.byteLength) throw new Error('GLB length mismatch');
    const jsonChunkLength = view.getUint32(12, true);
    if (view.getUint32(16, true) !== 0x4e4f534a) throw new Error('bad JSON chunk type');
    const jsonText = new TextDecoder().decode(new Uint8Array(glb, 20, jsonChunkLength)).trimEnd();
    const json = JSON.parse(jsonText) as {
        bufferViews: { byteOffset: number; byteLength: number }[];
        buffers: { byteLength: number }[];
        accessors: { bufferView: number; count: number }[];
    };
    const binHeaderOffset = 20 + jsonChunkLength;
    const binLength = view.getUint32(binHeaderOffset, true);
    if (view.getUint32(binHeaderOffset + 4, true) !== 0x004e4942) throw new Error('bad BIN chunk type');
    for (const bv of json.bufferViews) {
        if (bv.byteOffset + bv.byteLength > binLength) {
            throw new Error(`bufferView range out of bounds: ${bv.byteOffset}+${bv.byteLength} > ${binLength}`);
        }
    }
    for (const acc of json.accessors) {
        if (acc.count <= 0) throw new Error(`accessor count ${acc.count} invalid`);
    }
    if (json.buffers[0].byteLength !== binLength) {
        throw new Error(`buffer.byteLength ${json.buffers[0].byteLength} != BIN chunk ${binLength}`);
    }
    return { jsonBytes: jsonChunkLength, binLength };
}

/* ------------------------------------------------------------------ */
/*  Metrics + reporting                                                */
/* ------------------------------------------------------------------ */

interface RoundRecord {
    round: number;
    tag: string;
    glbBytes: number;
    sha256: string;
    elapsedMs: number;
    rssMbBefore: number;
    heapUsedMbBefore: number;
    heapUsedMbAfter: number;
    textureRoleReferences: number;
    textureLinks: number;
    missingTextureReferences: number;
    uniqueTextureEntries: number;
    uniqueImages: number;
    textureReferenceReuses: number;
    textureContentReuses: number;
    textureBytesRequested: number;
    textureBytesWritten: number;
    attributeRequests: number;
    attributePayloadsWritten: number;
    attributeReuseHits: number;
    geometryBytesRequested: number;
    geometryBytesWritten: number;
    indicesDroppedFaces: number;
    indicesDroppedValues: number;
    accessorCount: number;
    bufferViewCount: number;
}

function mb(bytes: number): number {
    return Math.round((bytes / 1024 / 1024) * 1024) / 1024;
}

function gcMaybe(): void {
    const g = (globalThis as { gc?: () => void }).gc;
    if (typeof g === 'function') g();
}

function percentile(sorted: number[], p: number): number {
    if (sorted.length === 0) return 0;
    const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
    return sorted[idx];
}

function main(): void {
    const { rounds, tag, root } = parseArgs(process.argv);
    const outDir = resolve(root, 'benchmarks');
    const artifactDir = resolve(outDir, 'out');
    mkdirSync(artifactDir, { recursive: true });

    const scene = buildStressScene();

    // ---- Baseline: naive (no dedup) single-file export ----
    const naiveExporter = new GLTFExporter();
    gcMaybe();
    const naiveStart = performance.now();
    const naive = naiveExporter.export(scene, { embedBinary: true, deduplicate: false });
    const naiveMs = performance.now() - naiveStart;
    validateGlbBufferRanges(naive.glb!);
    const naiveRecord = {
        glbBytes: naive.glb!.byteLength,
        elapsedMs: Math.round(naiveMs * 1000) / 1000,
        images: naive.json.images!.length,
        accessors: naive.json.accessors.length,
        binaryBytes: naive.binary.byteLength,
    };

    // ---- Separated glTF + .bin export (artifacts + sizes) ----
    const splitExporter = new GLTFExporter();
    const split = splitExporter.export(scene, { embedBinary: false });
    const gltfJsonBytes = new TextEncoder().encode(JSON.stringify(split.json)).byteLength;
    writeFileSync(resolve(artifactDir, 'bench-scene.gltf'), JSON.stringify(split.json, null, 2), 'utf8');
    writeFileSync(resolve(artifactDir, 'bench-scene.bin'), Buffer.from(split.binary));

    // ---- Optimized GLB artifact from a fresh exporter ----
    const artifactExporter = new GLTFExporter();
    const artifact = artifactExporter.export(scene, { embedBinary: true });
    validateGlbBufferRanges(artifact.glb!);
    writeFileSync(resolve(artifactDir, 'bench-scene.glb'), Buffer.from(artifact.glb!));

    // ---- Measured repeated rounds on ONE long-lived exporter ----
    const exporter = new GLTFExporter();
    const records: RoundRecord[] = [];
    const stabilityHashes = new Set<string>();

    for (let round = 1; round <= rounds; round++) {
        gcMaybe();
        const memBefore = process.memoryUsage();
        const t0 = performance.now();
        const result = exporter.export(scene, { embedBinary: true });
        const elapsedMs = performance.now() - t0;
        const memAfter = process.memoryUsage();

        validateGlbBufferRanges(result.glb!);
        const hash = createHash('sha256').update(new Uint8Array(result.glb!)).digest('hex');
        stabilityHashes.add(hash);

        const s = result.stats;
        const record: RoundRecord = {
            round,
            tag,
            glbBytes: result.glb!.byteLength,
            sha256: hash,
            elapsedMs: Math.round(elapsedMs * 1000) / 1000,
            rssMbBefore: mb(memBefore.rss),
            heapUsedMbBefore: mb(memBefore.heapUsed),
            heapUsedMbAfter: mb(memAfter.heapUsed),
            textureRoleReferences: s.textureRoleReferences,
            textureLinks: s.textureLinks,
            missingTextureReferences: s.missingTextureReferences,
            uniqueTextureEntries: s.uniqueTextureEntries,
            uniqueImages: s.uniqueImages,
            textureReferenceReuses: s.textureReferenceReuses,
            textureContentReuses: s.textureContentReuses,
            textureBytesRequested: s.textureBytesRequested,
            textureBytesWritten: s.textureBytesWritten,
            attributeRequests: s.attributeRequests,
            attributePayloadsWritten: s.attributePayloadsWritten,
            attributeReuseHits: s.attributeReuseHits,
            geometryBytesRequested: s.geometryBytesRequested,
            geometryBytesWritten: s.geometryBytesWritten,
            indicesDroppedFaces: s.indicesDroppedFaces,
            indicesDroppedValues: s.indicesDroppedValues,
            accessorCount: s.accessorCount,
            bufferViewCount: s.bufferViewCount,
        };
        records.push(record);

        // Machine-readable per-round line (captured in terminal logs).
        console.log(`BENCH_ROUND ${JSON.stringify(record)}`);

        // Drop the result promptly; only metrics/hash survive the round.
        void result;
    }

    // ---- Aggregate stats ----
    const times = records.map((r) => r.elapsedMs).sort((a, b) => a - b);
    const heaps = records.map((r) => r.heapUsedMbBefore);
    const rss = records.map((r) => r.rssMbBefore);
    const first = records[0];
    const last = records[records.length - 1];
    const optimizedBytes = first.glbBytes;
    const savingsBytes = naiveRecord.glbBytes - optimizedBytes;
    const savingsPct = (savingsBytes / naiveRecord.glbBytes) * 100;

    const summary = {
        generatedAt: new Date().toISOString(),
        tag,
        nodeVersion: process.version,
        platform: process.platform,
        arch: process.arch,
        exposedGc: typeof (globalThis as { gc?: () => void }).gc === 'function',
        fixture: {
            materials: scene.materials.length,
            meshes: scene.meshes.length,
            nodes: scene.nodes.length,
            textures: scene.textures.length,
            geometryVariants: GEOM_VARIANTS,
            gridSegments: GRID_SEGMENTS,
            texturePngSize: 256,
        },
        rounds: records.length,
        stability: {
            uniqueGlbHashes: stabilityHashes.size,
            allBytesEqual: new Set(records.map((r) => r.glbBytes)).size === 1,
            hash: first.sha256,
        },
        naiveBaseline: naiveRecord,
        optimized: {
            glbBytes: optimizedBytes,
            splitGltfJsonBytes: gltfJsonBytes,
            splitBinBytes: split.binary.byteLength,
        },
        savings: {
            bytesSaved: savingsBytes,
            percentSmaller: Math.round(savingsPct * 100) / 100,
            ratioNaiveOverOptimized: Math.round((naiveRecord.glbBytes / optimizedBytes) * 100) / 100,
        },
        timingMs: {
            min: times[0],
            median: percentile(times, 50),
            p95: percentile(times, 95),
            max: times[times.length - 1],
            mean: Math.round((times.reduce((a, b) => a + b, 0) / times.length) * 1000) / 1000,
        },
        memoryMb: {
            rssFirst: rss[0],
            rssLast: rss[rss.length - 1],
            rssMax: Math.max(...rss),
            heapFirst: heaps[0],
            heapLast: heaps[heaps.length - 1],
            heapMax: Math.max(...heaps),
            heapDeltaLastMinusFirst: Math.round((heaps[heaps.length - 1] - heaps[0]) * 1024) / 1024,
        },
        reuse: {
            textureReferences: first.textureRoleReferences,
            textureLinks: first.textureLinks,
            missingTextureReferences: first.missingTextureReferences,
            uniqueTextureEntries: first.uniqueTextureEntries,
            uniqueImages: first.uniqueImages,
            textureReferenceReuses: first.textureReferenceReuses,
            textureContentReuses: first.textureContentReuses,
            textureReuseTotal: first.textureReferenceReuses + first.textureContentReuses,
            textureBytesRequested: first.textureBytesRequested,
            textureBytesWritten: first.textureBytesWritten,
            attributeRequests: first.attributeRequests,
            attributePayloadsWritten: first.attributePayloadsWritten,
            attributeReuseHits: first.attributeReuseHits,
            vertexReuseTotal: first.attributeReuseHits,
            geometryBytesRequested: first.geometryBytesRequested,
            geometryBytesWritten: first.geometryBytesWritten,
            indicesDroppedFacesPerRound: first.indicesDroppedFaces,
        },
        records,
    };

    // Tag-specific report files (each process run keeps its own evidence).
    const reportBase = tag === 'default' ? 'export-benchmark-report' : `export-benchmark-report-${tag}`;
    writeFileSync(resolve(outDir, `${reportBase}.json`), JSON.stringify(summary, null, 2), 'utf8');
    // The 8-round driver stage also publishes the canonical report names.
    if (tag === 'default' || tag === 'multiround') {
        writeFileSync(resolve(outDir, 'export-benchmark-report.json'), JSON.stringify(summary, null, 2), 'utf8');
    }

    // ---- Markdown report ----
    const md: string[] = [];
    md.push('# Export Benchmark Report');
    md.push('');
    md.push(`- Generated: ${summary.generatedAt}`);
    md.push(`- Tag: \`${tag}\``);
    md.push(`- Runtime: Node ${process.version} (${process.platform}/${process.arch}), explicit GC: ${summary.exposedGc}`);
    md.push(`- Fixture: ${scene.materials.length} materials, ${scene.meshes.length} models/nodes, ${scene.textures.length} textures, ${GEOM_VARIANTS} shared geometry variants (${GRID_SEGMENTS}×${GRID_SEGMENTS} grid)`);
    md.push('');
    md.push('## Per-round metrics (optimized single-file GLB, one exporter instance)');
    md.push('');
    md.push('| Round | GLB bytes | sha256 (first 12) | Time (ms) | RSS (MB) | Heap before (MB) | Heap after (MB) | Tex reuse | Vertex reuse | Dropped faces |');
    md.push('|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|');
    for (const r of records) {
        md.push(`| ${r.round} | ${r.glbBytes.toLocaleString('en-US')} | \`${r.sha256.slice(0, 12)}\` | ${r.elapsedMs} | ${r.rssMbBefore} | ${r.heapUsedMbBefore} | ${r.heapUsedMbAfter} | ${r.textureReferenceReuses + r.textureContentReuses} | ${r.attributeReuseHits} | ${r.indicesDroppedFaces} |`);
    }
    md.push('');
    md.push('## Dedup vs naive per-write baseline');
    md.push('');
    md.push('| Export path | Bytes | Images/accessors |');
    md.push('|---|---:|---:|');
    md.push(`| Naive GLB (\`deduplicate:false\`) | ${naiveRecord.glbBytes.toLocaleString('en-US')} | ${naiveRecord.images} images / ${naiveRecord.accessors} accessors |`);
    md.push(`| Optimized GLB (this run) | ${optimizedBytes.toLocaleString('en-US')} | ${first.uniqueImages} images / ${first.accessorCount} accessors |`);
    md.push(`| Separated glTF JSON | ${gltfJsonBytes.toLocaleString('en-US')} | — |`);
    md.push(`| Separated scene.bin | ${split.binary.byteLength.toLocaleString('en-US')} | — |`);
    md.push('');
    md.push(`**Byte reduction: ${savingsBytes.toLocaleString('en-US')} bytes (${summary.savings.percentSmaller}% smaller, ${summary.savings.ratioNaiveOverOptimized}× less).**`);
    md.push('');
    md.push('## Reuse counts (per round, identical every round)');
    md.push('');
    md.push('- Texture role references: ' + first.textureRoleReferences);
    md.push(`- Distinct texture entries referenced: ${first.uniqueTextureEntries}; distinct pixel images written: ${first.uniqueImages}`);
    md.push(`- Texture reference reuses (same scene texture → one glTF texture): ${first.textureReferenceReuses}`);
    md.push(`- Texture content reuses (byte-identical entries share pixels): ${first.textureContentReuses}`);
    md.push(`- Missing-pixel (CORS) references preserved with metadata: ${first.missingTextureReferences}`);
    md.push(`- Texture payload bytes requested (naive accounting): ${first.textureBytesRequested.toLocaleString('en-US')}; written: ${first.textureBytesWritten.toLocaleString('en-US')}`);
    md.push(`- Vertex/attribute requests: ${first.attributeRequests}; payloads written: ${first.attributePayloadsWritten}; accessor reuse hits: ${first.attributeReuseHits}`);
    md.push(`- Geometry bytes requested: ${first.geometryBytesRequested.toLocaleString('en-US')}; written: ${first.geometryBytesWritten.toLocaleString('en-US')}`);
    md.push(`- Out-of-range index faces dropped: ${first.indicesDroppedFaces} (${first.indicesDroppedValues} bad index values)`);
    md.push('');
    md.push('## Stability / memory');
    md.push('');
    md.push(`- Unique GLB hashes across ${records.length} rounds: ${stabilityHashes.size} (all bytes equal: ${summary.stability.allBytesEqual})`);
    md.push(`- Time min/median/p95/max/mean (ms): ${summary.timingMs.min} / ${summary.timingMs.median} / ${summary.timingMs.p95} / ${summary.timingMs.max} / ${summary.timingMs.mean}`);
    md.push(`- RSS MB first/last/max: ${summary.memoryMb.rssFirst} / ${summary.memoryMb.rssLast} / ${summary.memoryMb.rssMax}`);
    md.push(`- Heap MB first/last/max: ${summary.memoryMb.heapFirst} / ${summary.memoryMb.heapLast} / ${summary.memoryMb.heapMax} (delta last−first: ${summary.memoryMb.heapDeltaLastMinusFirst})`);
    md.push('');
    md.push('Artifacts: `benchmarks/out/bench-scene.glb`, `bench-scene.gltf`, `bench-scene.bin`.');
    writeFileSync(resolve(outDir, `${reportBase}.md`), md.join('\n'), 'utf8');
    if (tag === 'default' || tag === 'multiround') {
        writeFileSync(resolve(outDir, 'export-benchmark-report.md'), md.join('\n'), 'utf8');
    }

    // ---- Human-readable console summary ----
    console.log('');
    console.log('=== Export benchmark summary ===');
    console.log(`rounds=${records.length} tag=${tag} node=${process.version} gc=${summary.exposedGc}`);
    console.log(`GLB bytes per round: ${records.map((r) => r.glbBytes).join(', ')}`);
    console.log(`GLB sha stable across rounds: ${stabilityHashes.size === 1}`);
    console.log(`Naive GLB: ${naiveRecord.glbBytes} bytes -> Optimized GLB: ${optimizedBytes} bytes (${summary.savings.percentSmaller}% smaller, ${summary.savings.ratioNaiveOverOptimized}x)`);
    console.log(`Texture reuse: refReuses=${first.textureReferenceReuses} contentReuses=${first.textureContentReuses} uniqueImages=${first.uniqueImages} refs=${first.textureRoleReferences} corsMissing=${first.missingTextureReferences}`);
    console.log(`Vertex reuse: hits=${first.attributeReuseHits} written=${first.attributePayloadsWritten} requests=${first.attributeRequests}`);
    console.log(`Dropped OOB faces/round: ${first.indicesDroppedFaces}`);
    console.log(`Time ms: min=${summary.timingMs.min} median=${summary.timingMs.median} max=${summary.timingMs.max} mean=${summary.timingMs.mean}`);
    console.log(`Memory MB: rss ${summary.memoryMb.rssFirst}->${summary.memoryMb.rssLast} (max ${summary.memoryMb.rssMax}); heap ${summary.memoryMb.heapFirst}->${summary.memoryMb.heapLast} (delta ${summary.memoryMb.heapDeltaLastMinusFirst})`);
    console.log(`Report: benchmarks/${reportBase}.json / .md${tag === 'multiround' ? ' (also canonical export-benchmark-report.*)' : ''}`);

    // Hard fail if the core guarantees are violated by this run.
    if (stabilityHashes.size !== 1) throw new Error('GLB output not stable across rounds');
    if (optimizedBytes >= naiveRecord.glbBytes) throw new Error('dedup export is not smaller than naive baseline');
    if (first.textureReferenceReuses + first.textureContentReuses < 50) throw new Error('texture reuse count unexpectedly low');
    if (first.attributeReuseHits < 50) throw new Error('vertex reuse count unexpectedly low');
    if (first.indicesDroppedFaces !== MODEL_COUNT * 2) throw new Error(`expected ${MODEL_COUNT * 2} dropped faces, got ${first.indicesDroppedFaces}`);
}

main();
