/**
 * End-to-end tests for SceneReconstructor using real extractors and synthetic
 * captured draw calls. Verifies:
 *  - index buffers are resolved per VAO/model and never cross-used,
 *  - out-of-range index faces are dropped against the primitive's vertex count,
 *  - texture roles are resolved from sampler names / formats / slots,
 *  - CORS-unreadable textures keep size + role metadata and still export.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { SceneReconstructor } from './scene-reconstructor';
import { BufferExtractor } from '../capture/buffer-extractor';
import { TextureExtractor } from '../capture/texture-extractor';
import { ShaderExtractor } from '../capture/shader-extractor';
import type { CapturedDrawCall } from '../types';

const ARRAY_BUFFER = 0x8892;
const ELEMENT_ARRAY_BUFFER = 0x8893;
const TEXTURE_2D = 0x0de1;
const FLOAT = 5126;
const UNSIGNED_SHORT = 0x1403;
const RGBA = 0x1908;
const RG = 0x8227;
const RG8 = 0x822b;
const RGBA8 = 0x8058;
const VERTEX_SHADER = 0x8b31;
const FRAGMENT_SHADER = 0x8b30;

function makeDrawCall(overrides: Partial<CapturedDrawCall> = {}): CapturedDrawCall {
    return {
        index: 0,
        mode: 4, // TRIANGLES
        count: 3,
        offset: 0,
        instanceCount: 1,
        programId: 1,
        vaoId: 1,
        textureBindings: [],
        uniformSnapshot: {},
        framebufferId: 0,
        viewport: [0, 0, 256, 256],
        depthTest: true,
        blend: false,
        cullFace: true,
        indexed: true,
        indexType: UNSIGNED_SHORT,
        ...overrides,
    };
}

function registerProgram(shaders: ShaderExtractor, programId: number, fsSource = 'precision mediump float;'): void {
    shaders.captureShaderSource(programId * 10 + 1, VERTEX_SHADER, 'attribute vec3 a_position;');
    shaders.captureShaderSource(programId * 10 + 2, FRAGMENT_SHADER, fsSource);
    shaders.captureLinkProgram(programId, programId * 10 + 1, programId * 10 + 2);
}

function setupVao(
    be: BufferExtractor,
    vaoId: number,
    posBufferId: number,
    positions: Float32Array,
    indexBufferId: number,
    indices: Uint16Array,
): void {
    be.captureBufferData(posBufferId, ARRAY_BUFFER, positions.slice().buffer, 0x88e4);
    be.captureBufferData(indexBufferId, ELEMENT_ARRAY_BUFFER, indices.slice().buffer, 0x88e4);
    be.onBindVertexArray(vaoId);
    be.onBindBuffer(ARRAY_BUFFER, posBufferId);
    be.captureVertexAttribPointer(0, 3, FLOAT, false, 12, 0);
    be.onBindBuffer(ELEMENT_ARRAY_BUFFER, indexBufferId);
}

function normalPixels(w = 4, h = 4): ArrayBuffer {
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
        data[i * 4] = 128;
        data[i * 4 + 1] = 128;
        data[i * 4 + 2] = 255;
        data[i * 4 + 3] = 255;
    }
    return data.buffer;
}

function colorfulPixels(w = 4, h = 4): ArrayBuffer {
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
        data[i * 4] = (i * 17) % 256;
        data[i * 4 + 1] = (i * 41) % 256;
        data[i * 4 + 2] = (i * 97) % 256;
        data[i * 4 + 3] = 255;
    }
    return data.buffer;
}

function rgPixels(w = 4, h = 4): ArrayBuffer {
    const data = new Uint8Array(w * h * 2);
    for (let i = 0; i < w * h; i++) {
        data[i * 2] = 128; // R (AO/metallic-ish)
        data[i * 2 + 1] = 180; // G roughness
    }
    return data.buffer;
}

describe('SceneReconstructor — per-model index binding', () => {
    let be: BufferExtractor;
    let te: TextureExtractor;
    let se: ShaderExtractor;

    beforeEach(() => {
        be = new BufferExtractor();
        te = new TextureExtractor();
        se = new ShaderExtractor();
        registerProgram(se, 1);
    });

    it('resolves each VAO to its own index buffer (no cross-model use)', () => {
        // Model A (VAO 1): triangle with index order [0,1,2]
        setupVao(be, 1, 100, new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]), 10, new Uint16Array([0, 1, 2]));
        // Model B (VAO 2): same vertex count but distinct index order [2,0,1]
        setupVao(be, 2, 200, new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 20, new Uint16Array([2, 0, 1]));

        const dcA = makeDrawCall({ index: 0, vaoId: 1, count: 3 });
        const dcB = makeDrawCall({ index: 1, vaoId: 2, count: 3 });

        const scene = new SceneReconstructor(be, te, se).reconstruct([dcA, dcB], 'https://example.com/model', 1);

        expect(scene.meshes).toHaveLength(2);
        const idxA = Array.from(scene.meshes[0].primitives[0].indices!);
        const idxB = Array.from(scene.meshes[1].primitives[0].indices!);
        expect(idxA).toEqual([0, 1, 2]);
        expect(idxB).toEqual([2, 0, 1]);

        // The extractor's per-VAO map is the source of truth.
        expect(be.getIndexBufferForVao(1)?.id).toBe(10);
        expect(be.getIndexBufferForVao(2)?.id).toBe(20);
    });

    it('drops only faces whose indices exceed the primitive vertex count', () => {
        // 4 vertices → valid indices 0..3. Nine indices = 3 triangles; the
        // middle triangle references 99/100/101 and must be removed.
        const positions = new Float32Array([
            0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
        ]);
        const indices = new Uint16Array([0, 1, 2, 99, 100, 101, 2, 3, 0]);
        setupVao(be, 1, 100, positions, 10, indices);

        const dc = makeDrawCall({ vaoId: 1, count: 9 });
        const reconstructor = new SceneReconstructor(be, te, se);
        const scene = reconstructor.reconstruct([dc], 'https://example.com', 1);

        expect(scene.meshes).toHaveLength(1);
        const out = scene.meshes[0].primitives[0].indices!;
        expect(Array.from(out)).toEqual([0, 1, 2, 2, 3, 0]);
        expect(out).toBeInstanceOf(Uint16Array);
        expect(reconstructor.getWarnings().join('\n')).toContain('dropped 1 face');
    });

    it('omits a primitive whose every face is out of range instead of crashing', () => {
        const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]); // 3 verts
        const indices = new Uint16Array([50, 51, 52]); // all OOB
        setupVao(be, 1, 100, positions, 10, indices);

        const dc = makeDrawCall({ vaoId: 1, count: 3 });
        const reconstructor = new SceneReconstructor(be, te, se);
        const scene = reconstructor.reconstruct([dc], 'https://example.com', 1);

        expect(scene.meshes).toHaveLength(0);
        expect(scene.nodes).toHaveLength(0);
        expect(reconstructor.getWarnings().length).toBeGreaterThan(0);
    });

    it('does not fall back to an unrelated ELEMENT_ARRAY_BUFFER', () => {
        // VAO 1 has an index buffer with valid [0,1,2]. A second, unrelated
        // index buffer (id 30) exists in the extractor but is bound to no VAO
        // used by this draw. The reconstructed indices must come from VAO 1's
        // own binding, proving the "any buffer" legacy scan is gone.
        setupVao(be, 1, 100, new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 10, new Uint16Array([0, 1, 2]));
        be.captureBufferData(30, ELEMENT_ARRAY_BUFFER, new Uint16Array([7, 8, 9]).slice().buffer, 0x88e4);

        const dc = makeDrawCall({ vaoId: 1, count: 3 });
        const scene = new SceneReconstructor(be, te, se).reconstruct([dc], 'https://example.com', 1);
        expect(Array.from(scene.meshes[0].primitives[0].indices!)).toEqual([0, 1, 2]);
    });
});

describe('SceneReconstructor — texture role resolution', () => {
    let be: BufferExtractor;
    let te: TextureExtractor;
    let se: ShaderExtractor;

    beforeEach(() => {
        be = new BufferExtractor();
        te = new TextureExtractor();
        se = new ShaderExtractor();
        registerProgram(se, 1, 'uniform sampler2D u_albedoMap; uniform sampler2D u_normalMap;');
        setupVao(be, 1, 100, new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 10, new Uint16Array([0, 1, 2]));
    });

    it('binds named samplers to the correct PBR role slots', () => {
        te.captureTexImage2D(1, TEXTURE_2D, 0, RGBA8, 4, 4, RGBA, 5121, new Uint8Array(normalPixels()));
        te.captureTexImage2D(2, TEXTURE_2D, 0, RGBA8, 4, 4, RGBA, 5121, new Uint8Array(colorfulPixels()));
        te.captureTexImage2D(3, TEXTURE_2D, 0, RG8, 4, 4, RG, 5121, new Uint8Array(rgPixels()));
        te.captureTexImage2D(4, TEXTURE_2D, 0, RGBA8, 4, 4, RGBA, 5121, new Uint8Array(colorfulPixels()));

        const dc = makeDrawCall({
            vaoId: 1,
            textureBindings: [
                { unit: 0, target: TEXTURE_2D, textureId: 1, samplerUniform: 'u_normalMap' },
                { unit: 1, target: TEXTURE_2D, textureId: 2, samplerUniform: 'u_albedoMap' },
                { unit: 2, target: TEXTURE_2D, textureId: 3, samplerUniform: 'u_metallicRoughnessMap' },
                { unit: 3, target: TEXTURE_2D, textureId: 4, samplerUniform: 'u_emissiveMap' },
            ],
        });

        const scene = new SceneReconstructor(be, te, se).reconstruct([dc], 'https://fab.example.com/model', 1);
        const mat = scene.materials[0];

        // Textures are added in binding order → export indices 0..3.
        expect(scene.textures).toHaveLength(4);
        expect(mat.normalTextureIndex).toBe(0);
        expect(mat.albedoTextureIndex).toBe(1);
        expect(mat.metallicRoughnessTextureIndex).toBe(2);
        expect(mat.emissiveTextureIndex).toBe(3);

        expect(scene.textures[0].role).toBe('normal');
        expect(scene.textures[0].roleSource).toBe('sampler-name');
        expect(scene.textures[2].role).toBe('metallicRoughness');
    });

    it('uses slot fallback when sampler names are missing (normal on unit 1)', () => {
        te.captureTexImage2D(1, TEXTURE_2D, 0, RGBA8, 2, 2, RGBA, 5121, new Uint8Array(colorfulPixels(2, 2)));
        te.captureTexImage2D(2, TEXTURE_2D, 0, RGBA8, 2, 2, RGBA, 5121, new Uint8Array(normalPixels(2, 2)));

        const dc = makeDrawCall({
            vaoId: 1,
            textureBindings: [
                { unit: 0, target: TEXTURE_2D, textureId: 1, samplerUniform: '' },
                { unit: 1, target: TEXTURE_2D, textureId: 2, samplerUniform: '' },
            ],
        });

        const scene = new SceneReconstructor(be, te, se).reconstruct([dc], 'https://example.com', 1);
        const mat = scene.materials[0];
        expect(mat.albedoTextureIndex).toBe(0);
        expect(mat.normalTextureIndex).toBe(1);
    });

    it('preserves size and role metadata for CORS-blocked pixels', () => {
        // captureTexImage2D with null pixels models a texture whose pixels
        // could not be read (cross-origin / readback failure).
        te.captureTexImage2D(9, TEXTURE_2D, 0, RGBA8, 1024, 512, RGBA, 5121, null);

        const dc = makeDrawCall({
            vaoId: 1,
            textureBindings: [
                { unit: 0, target: TEXTURE_2D, textureId: 9, samplerUniform: 'u_albedoMap' },
            ],
        });

        const reconstructor = new SceneReconstructor(be, te, se);
        const scene = reconstructor.reconstruct([dc], 'https://example.com', 1);

        expect(scene.textures).toHaveLength(1);
        const tex = scene.textures[0];
        expect(tex.width).toBe(1024);
        expect(tex.height).toBe(512);
        expect(tex.data.byteLength).toBe(0);
        expect(tex.pixelAvailable).toBe(false);
        expect(tex.role).toBe('albedo');
        expect(tex.roleSource).toBe('sampler-name');
        expect(scene.materials[0].albedoTextureIndex).toBe(0);

        // Geometry reconstruction is unaffected by the missing texture.
        expect(scene.meshes).toHaveLength(1);
        const prim = scene.meshes[0].primitives[0];
        expect(prim.positions.length).toBe(9);
        expect(prim.indices).toBeInstanceOf(Uint16Array);
        expect(Array.from(prim.indices!)).toEqual([0, 1, 2]);
    });
});
