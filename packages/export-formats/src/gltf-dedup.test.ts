/**
 * Tests for GLTFExporter resource deduplication, cross-mode consistency,
 * missing-texture resilience, index safety, and repeated-export stability.
 */

import { describe, it, expect } from 'vitest';
import { createHash } from 'node:crypto';
import { GLTFExporter, type GLTFExportResult } from './gltf-exporter';
import type {
    RipScene,
    RipNode,
    RipMesh,
    RipPrimitive,
    RipMaterial,
    RipTexture,
    RipMetadata,
} from '@platform/webgl-ripper';

/* ------------------------------------------------------------------ */
/*  Fixture builders                                                   */
/* ------------------------------------------------------------------ */

function metadata(): RipMetadata {
    return {
        sourceUrl: 'https://example.com/scene',
        capturedAt: '2026-01-01T00:00:00.000Z',
        totalDrawCalls: 1,
        totalBuffers: 1,
        totalTextures: 0,
        totalShaders: 2,
        captureTimeMs: 1,
        rendererInfo: 'test',
        canvasSize: [256, 256],
    };
}

function makeTexture(index: number, byteSize: number, fill: number, mimeType = 'image/png'): RipTexture {
    const data = new ArrayBuffer(byteSize);
    new Uint8Array(data).fill(fill & 0xff);
    // Deterministic variation so content hashes differ per texture.
    const bytes = new Uint8Array(data);
    for (let i = 0; i < Math.min(byteSize, 4096); i += 37) bytes[i] = (fill + i * 7 + index) & 0xff;
    return {
        name: `Texture_${index}`,
        width: 64,
        height: 64,
        data,
        format: 'rgba',
        compressed: false,
        mimeType,
        pixelAvailable: true,
    };
}

function makeMaterial(overrides: Partial<RipMaterial> = {}): RipMaterial {
    return {
        name: 'Material',
        programId: 1,
        baseColor: [1, 1, 1, 1],
        metallic: 0.2,
        roughness: 0.6,
        emissive: [0, 0, 0],
        albedoTextureIndex: null,
        normalTextureIndex: null,
        metallicRoughnessTextureIndex: null,
        emissiveTextureIndex: null,
        doubleSided: false,
        alphaMode: 'OPAQUE',
        alphaCutoff: 0.5,
        vertexShaderSource: '',
        fragmentShaderSource: '',
        ...overrides,
    };
}

/** A small valid triangle primitive with caller-supplied arrays. */
function trianglePrimitive(overrides: Partial<RipPrimitive> = {}): RipPrimitive {
    return {
        positions: new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]),
        normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
        tangents: null,
        uvs: new Float32Array([0, 0, 1, 0, 0.5, 1]),
        uvs2: null,
        colors: null,
        jointIndices: null,
        jointWeights: null,
        indices: new Uint16Array([0, 1, 2]),
        materialIndex: 0,
        mode: 4,
        vertexCount: 3,
        ...overrides,
    };
}

function nodeFor(meshIndex: number, name = `Node_${meshIndex}`): RipNode {
    return {
        name,
        meshIndex,
        children: [],
        translation: [0, 0, 0],
        rotation: [0, 0, 0, 1],
        scale: [1, 1, 1],
    };
}

function sceneWith(params: {
    textures?: RipTexture[];
    materials?: RipMaterial[];
    meshes?: RipMesh[];
    nodes?: RipNode[];
}): RipScene {
    const meshes = params.meshes ?? [{ name: 'Mesh_0', primitives: [trianglePrimitive()] }];
    const materials = params.materials ?? [makeMaterial()];
    const nodes = params.nodes ?? meshes.map((_, i) => nodeFor(i));
    return {
        name: 'TestScene',
        nodes,
        meshes,
        materials,
        textures: params.textures ?? [],
        metadata: metadata(),
    };
}

function sha256(buffer: ArrayBuffer): string {
    return createHash('sha256').update(new Uint8Array(buffer)).digest('hex');
}

/** Minimal structural validation of a GLB: header, chunks, and buffer ranges. */
function validateGlb(result: GLTFExportResult): void {
    expect(result.glb).not.toBeNull();
    const glb = result.glb!;
    const view = new DataView(glb);
    expect(view.getUint32(0, true)).toBe(0x46546c67);
    expect(view.getUint32(4, true)).toBe(2);
    expect(view.getUint32(8, true)).toBe(glb.byteLength);
    expect(glb.byteLength % 4).toBe(0);

    // Parse JSON chunk.
    const jsonChunkLength = view.getUint32(12, true);
    expect(view.getUint32(16, true)).toBe(0x4e4f534a);
    const jsonBytes = new Uint8Array(glb, 20, jsonChunkLength);
    const json = JSON.parse(new TextDecoder().decode(jsonBytes).replace(/ +$/, ''));

    // Every bufferView range must fit inside the BIN chunk / binary buffer.
    const binOffset = 20 + jsonChunkLength + 8;
    const binLength = view.getUint32(20 + jsonChunkLength, true);
    for (const bv of json.bufferViews) {
        expect(bv.byteOffset + bv.byteLength).toBeLessThanOrEqual(binLength);
        expect(bv.byteOffset).toBeGreaterThanOrEqual(0);
    }
    // Accessor counts must be consistent with their bufferView element size.
    for (const acc of json.accessors) {
        expect(acc.count).toBeGreaterThan(0);
        const bv = json.bufferViews[acc.bufferView];
        expect(bv).toBeDefined();
        expect(bv.byteLength).toBeGreaterThan(0);
        expect(bv.byteOffset + bv.byteLength).toBeLessThanOrEqual(binLength);
        void binOffset;
    }
    // The returned binary must equal the GLB BIN payload length (logical).
    expect(result.binary.byteLength).toBe(json.buffers[0].byteLength);
}

/* ------------------------------------------------------------------ */
/*  Tests                                                              */
/* ------------------------------------------------------------------ */

describe('GLTFExporter texture deduplication', () => {
    it('writes shared texture pixels once when many materials reference it', () => {
        const shared = makeTexture(0, 64 * 1024, 11);
        const materialCount = 12;
        const materials: RipMaterial[] = [];
        for (let i = 0; i < materialCount; i++) {
            materials.push(makeMaterial({
                name: `Mat_${i}`,
                albedoTextureIndex: 0,
                normalTextureIndex: 0, // same texture reused in another role
            }));
        }
        const meshes: RipMesh[] = [{
            name: 'Mesh_0',
            primitives: [trianglePrimitive({ materialIndex: 0 })],
        }];
        const scene = sceneWith({ textures: [shared], materials, meshes });

        const exporter = new GLTFExporter();
        const result = exporter.export(scene, { embedBinary: true });

        // One image + one glTF texture despite 24 role references.
        expect(result.json.images).toHaveLength(1);
        expect(result.json.textures).toHaveLength(1);
        expect(result.stats.textureRoleReferences).toBe(materialCount * 2);
        expect(result.stats.uniqueImages).toBe(1);
        expect(result.stats.textureReferenceReuses).toBe(materialCount * 2 - 1);

        validateGlb(result);

        // The deduplicated GLB must be dramatically smaller than the naive
        // per-reference write path.
        const naive = new GLTFExporter().export(scene, { embedBinary: true, deduplicate: false });
        expect(naive.json.images).toHaveLength(materialCount * 2);
        expect(result.glb!.byteLength).toBeLessThan(naive.glb!.byteLength * 0.25);
        expect(naive.glb!.byteLength - result.glb!.byteLength).toBeGreaterThan(1_000_000);
    });

    it('deduplicates byte-identical texture entries captured under different ids', () => {
        const a = makeTexture(0, 8 * 1024, 7);
        const b = makeTexture(1, 8 * 1024, 7);
        // Force identical payloads.
        b.data = a.data.slice(0);
        const materials = [
            makeMaterial({ name: 'M0', albedoTextureIndex: 0 }),
            makeMaterial({ name: 'M1', albedoTextureIndex: 1 }),
        ];
        const scene = sceneWith({ textures: [a, b], materials });

        const result = new GLTFExporter().export(scene, { embedBinary: true });
        // Two glTF textures (one per scene texture index) but one image payload.
        expect(result.json.textures).toHaveLength(2);
        expect(result.json.images).toHaveLength(1);
        expect(result.stats.textureContentReuses).toBe(1);
    });

    it('keeps distinct textures distinct', () => {
        const textures = [makeTexture(0, 4096, 1), makeTexture(1, 4096, 2), makeTexture(2, 4096, 3)];
        const materials = textures.map((t, i) => makeMaterial({ name: `M${i}`, albedoTextureIndex: i }));
        const scene = sceneWith({ textures, materials });
        const result = new GLTFExporter().export(scene);
        expect(result.json.images).toHaveLength(3);
        expect(result.stats.uniqueImages).toBe(3);
    });
});

describe('GLTFExporter vertex/accessor reuse', () => {
    it('reuses one accessor for a shared typed-array vertex payload', () => {
        const sharedPositions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const sharedNormals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
        const sharedUvs = new Float32Array([0, 0, 1, 0, 0.5, 1]);
        const sharedIndices = new Uint16Array([0, 1, 2]);

        const meshes: RipMesh[] = [
            { name: 'SharedMesh_A', primitives: [trianglePrimitive({ positions: sharedPositions, normals: sharedNormals, uvs: sharedUvs, indices: sharedIndices })] },
            { name: 'SharedMesh_B', primitives: [trianglePrimitive({ positions: sharedPositions, normals: sharedNormals, uvs: sharedUvs, indices: sharedIndices })] },
            { name: 'SharedMesh_C', primitives: [trianglePrimitive({ positions: sharedPositions, normals: sharedNormals, uvs: sharedUvs, indices: sharedIndices })] },
        ];
        const nodes = meshes.map((_, i) => nodeFor(i));
        const scene = sceneWith({ meshes, nodes });

        const result = new GLTFExporter().export(scene, { embedBinary: false });
        // Each primitive requests POSITION + NORMAL + TEXCOORD_0 + indices = 4
        // accessors; shared views are cached → only 4 accessors total vs 12.
        expect(result.json.accessors).toHaveLength(4);
        expect(result.stats.attributeRequests).toBe(12);
        expect(result.stats.attributeReuseHits).toBe(8);
        expect(result.stats.attributePayloadsWritten).toBe(4);

        const naive = new GLTFExporter().export(scene, { embedBinary: false, deduplicate: false });
        expect(naive.json.accessors).toHaveLength(12);
        expect(result.binary.byteLength).toBeLessThan(naive.binary.byteLength * 0.5);
    });

    it('reuses accessors for byte-identical but separately allocated arrays', () => {
        const mk = () => new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const meshes: RipMesh[] = [
            { name: 'A', primitives: [trianglePrimitive({ positions: mk() })] },
            { name: 'B', primitives: [trianglePrimitive({ positions: mk() })] },
        ];
        const scene = sceneWith({ meshes, nodes: meshes.map((_, i) => nodeFor(i)) });
        const result = new GLTFExporter().export(scene);
        // POSITION payloads are content-identical → second reuses accessor.
        const posAccessors = result.json.accessors.filter((a) => a.type === 'VEC3' && a.componentType === 5126 && a.min);
        expect(posAccessors).toHaveLength(1);
        expect(result.stats.attributeReuseHits).toBeGreaterThan(0);
    });
});

describe('GLTFExporter missing / unsafe data', () => {
    it('keeps the material valid and records role metadata when pixels are missing', () => {
        const missing: RipTexture = {
            name: 'Texture_0', width: 2048, height: 1024,
            data: new ArrayBuffer(0), format: 'rgba', compressed: false,
            mimeType: 'image/png', role: 'normal', roleSource: 'sampler-name', pixelAvailable: false,
        };
        const material = makeMaterial({ name: 'CorsMat', normalTextureIndex: 0, albedoTextureIndex: null });
        const scene = sceneWith({ textures: [missing], materials: [material] });

        const result = new GLTFExporter().export(scene, { embedBinary: true });
        expect(result.glb).not.toBeNull();
        const mat = result.json.materials[0];
        expect(mat.name).toBe('CorsMat');
        expect(mat.pbrMetallicRoughness.baseColorFactor).toEqual([1, 1, 1, 1]);
        expect(mat.normalTexture).toBeUndefined();
        const roleMeta = mat.extras!.demonzRipper!.textureRoles[0];
        expect(roleMeta).toMatchObject({ role: 'normal', width: 2048, height: 1024, pixelAvailable: false });
        expect(result.stats.missingTextureReferences).toBe(1);
        // No image/buffer view added for the absent pixels.
        expect(result.json.images ?? []).toHaveLength(0);
        validateGlb(result);
    });

    it('drops out-of-range index faces at export and never emits OOB accessors', () => {
        const positions = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]); // 4 verts
        const indices = new Uint16Array([0, 1, 2, 99, 100, 101, 2, 3, 0]);
        const prim = trianglePrimitive({ positions, indices, vertexCount: 4 });
        const scene = sceneWith({ meshes: [{ name: 'BadIdx', primitives: [prim] }] });

        const result = new GLTFExporter().export(scene, { embedBinary: true });
        const idxAccessor = result.json.accessors.find((a) => a.type === 'SCALAR')!;
        expect(idxAccessor.count).toBe(6); // two valid triangles
        expect(result.stats.indicesDroppedFaces).toBe(1);
        expect(result.stats.indicesDroppedValues).toBe(3);
        validateGlb(result);

        // The GLB index bytes must contain only valid values (< 4).
        const bv = result.json.bufferViews[idxAccessor.bufferView];
        const bin = result.binary;
        const indexBytes = new Uint16Array(bin, bv.byteOffset + idxAccessor.byteOffset, idxAccessor.count);
        for (const v of indexBytes) expect(v).toBeLessThan(4);
        expect(Array.from(indexBytes)).toEqual([0, 1, 2, 2, 3, 0]);
    });

    it('survives an entirely invalid index buffer with a degenerate valid primitive', () => {
        const prim = trianglePrimitive({
            positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
            indices: new Uint16Array([50, 51, 52]),
            vertexCount: 3,
        });
        const scene = sceneWith({ meshes: [{ name: 'AllBad', primitives: [prim] }] });
        const result = new GLTFExporter().export(scene, { embedBinary: true });
        expect(result.glb).not.toBeNull();
        expect(result.stats.degeneratePrimitives).toBe(1);
        validateGlb(result);
    });

    it('ignores out-of-range material references instead of emitting invalid glTF', () => {
        const prim = trianglePrimitive({ materialIndex: 99 });
        const scene = sceneWith({ meshes: [{ name: 'BadMat', primitives: [prim] }], materials: [makeMaterial()] });
        const result = new GLTFExporter().export(scene);
        expect(result.json.meshes[0].primitives[0].material).toBeUndefined();
        expect(result.stats.invalidMaterialReferences).toBe(1);
    });
});

describe('GLTFExporter cross-mode consistency and stability', () => {
    function richScene(): RipScene {
        const texA = makeTexture(0, 16 * 1024, 5);
        const texN = makeTexture(1, 16 * 1024, 9);
        const texMR = makeTexture(2, 8 * 1024, 13);
        const materials = [
            makeMaterial({ name: 'MatA', albedoTextureIndex: 0, normalTextureIndex: 1, metallicRoughnessTextureIndex: 2 }),
            makeMaterial({ name: 'MatB', albedoTextureIndex: 0, normalTextureIndex: 1 }),
        ];
        const sharedPos = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
        const meshes: RipMesh[] = [
            { name: 'Mesh0', primitives: [trianglePrimitive({ positions: sharedPos, materialIndex: 0 })] },
            { name: 'Mesh1', primitives: [trianglePrimitive({ positions: sharedPos, materialIndex: 1 })] },
        ];
        return sceneWith({ textures: [texA, texN, texMR], materials, meshes, nodes: meshes.map((_, i) => nodeFor(i)) });
    }

    it('single-file GLB and separated glTF+bin share identical JSON structure and binary', () => {
        const scene = richScene();
        const glbResult = new GLTFExporter().export(scene, { embedBinary: true });
        const splitResult = new GLTFExporter().export(scene, { embedBinary: false });

        expect(glbResult.binary.byteLength).toBe(splitResult.binary.byteLength);
        // Compare the JSON trees excluding the packaging-only buffer URI.
        const glbJson = JSON.parse(JSON.stringify(glbResult.json));
        const splitJson = JSON.parse(JSON.stringify(splitResult.json));
        delete splitJson.buffers[0].uri;
        expect(glbJson).toEqual(splitJson);
        expect(glbResult.json.materials).toHaveLength(2);
        expect(splitResult.json.buffers[0].uri).toBe('scene.bin');
    });

    it('produces byte-identical output across five repeated exports on one exporter', () => {
        const scene = richScene();
        const exporter = new GLTFExporter();
        const hashes: string[] = [];
        const byteLengths: number[] = [];
        for (let round = 0; round < 5; round++) {
            const r = exporter.export(scene, { embedBinary: true });
            hashes.push(sha256(r.glb!));
            byteLengths.push(r.glb!.byteLength);
        }
        expect(new Set(hashes).size).toBe(1);
        expect(new Set(byteLengths).size).toBe(1);

        // A fresh exporter on the same scene yields the same bytes too.
        const fresh = new GLTFExporter().export(scene, { embedBinary: true });
        expect(sha256(fresh.glb!)).toBe(hashes[0]);
    });

    it('does not accumulate state across repeated exports (stats stay bounded)', () => {
        const scene = richScene();
        const exporter = new GLTFExporter();
        let lastStats = exporter.export(scene).stats;
        for (let i = 0; i < 10; i++) {
            const r = exporter.export(scene);
            expect(r.stats.accessorCount).toBe(lastStats.accessorCount);
            expect(r.stats.uniqueImages).toBe(lastStats.uniqueImages);
            expect(r.stats.textureReferenceReuses).toBe(lastStats.textureReferenceReuses);
            lastStats = r.stats;
        }
    });
});
