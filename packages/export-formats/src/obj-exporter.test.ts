/**
 * Tests for OBJExporter consistency: per-primitive index bounds filtering,
 * role-correct MTL texture keywords, and deduplicated texture payload files.
 */

import { describe, it, expect } from 'vitest';
import { OBJExporter } from './obj-exporter';
import type { RipScene, RipMaterial, RipTexture } from '@platform/webgl-ripper';

function tex(index: number, bytes = 1024): RipTexture {
    return {
        name: `Texture_${index}`,
        width: 8,
        height: 8,
        data: new ArrayBuffer(bytes),
        format: 'rgba',
        compressed: false,
        mimeType: 'image/png',
        pixelAvailable: true,
    };
}

function material(over: Partial<RipMaterial> = {}): RipMaterial {
    return {
        name: 'Mat',
        programId: 1,
        baseColor: [0.8, 0.2, 0.2, 1],
        metallic: 0.4,
        roughness: 0.6,
        emissive: [0.1, 0.1, 0.1],
        albedoTextureIndex: null,
        normalTextureIndex: null,
        metallicRoughnessTextureIndex: null,
        emissiveTextureIndex: null,
        doubleSided: false,
        alphaMode: 'OPAQUE',
        alphaCutoff: 0.5,
        vertexShaderSource: '',
        fragmentShaderSource: '',
        ...over,
    };
}

function buildScene(): RipScene {
    const textures = [tex(0), tex(1), tex(2), tex(3)];
    const materials = [material({
        albedoTextureIndex: 0,
        normalTextureIndex: 1,
        metallicRoughnessTextureIndex: 2,
        emissiveTextureIndex: 3,
    })];
    // 4 vertices; index stream has a valid triangle, an OOB triangle, and a
    // final valid triangle.
    const positions = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]);
    const indices = new Uint16Array([0, 1, 2, 99, 100, 101, 2, 3, 0]);
    return {
        name: 'ObjScene',
        nodes: [{ name: 'N0', meshIndex: 0, children: [], translation: [0, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1] }],
        meshes: [{
            name: 'Mesh0',
            primitives: [{
                positions,
                normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
                tangents: null,
                uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
                uvs2: null,
                colors: null,
                jointIndices: null,
                jointWeights: null,
                indices,
                materialIndex: 0,
                mode: 4,
                vertexCount: 4,
            }],
        }],
        materials,
        textures,
        metadata: {
            sourceUrl: 'https://example.com', capturedAt: '2026-01-01', totalDrawCalls: 1,
            totalBuffers: 1, totalTextures: 4, totalShaders: 2, captureTimeMs: 1,
            rendererInfo: 'test', canvasSize: [1, 1],
        },
    };
}

describe('OBJExporter', () => {
    it('drops out-of-range faces and emits only valid OBJ face indices', () => {
        const { obj } = new OBJExporter().export(buildScene());
        const faceLines = obj.split('\n').filter((l) => l.startsWith('f '));
        // Two valid triangles survive (the OOB triple is dropped).
        expect(faceLines).toHaveLength(2);
        for (const line of faceLines) {
            const corners = line.slice(2).trim().split(/\s+/);
            for (const corner of corners) {
                // v/vt/vn form: first component is the global vertex index.
                const vIndex = parseInt(corner.split('/')[0], 10);
                // Global offset starts at 1 and this is the first/only primitive
                // with 4 local vertices → valid global indices 1..4.
                expect(vIndex).toBeGreaterThanOrEqual(1);
                expect(vIndex).toBeLessThanOrEqual(4);
            }
        }
    });

    it('emits role-correct MTL keywords and one payload file per role texture', () => {
        const { mtl, textureFiles } = new OBJExporter().export(buildScene());
        expect(mtl).toContain('map_Kd Texture_0_albedo.png');
        expect(mtl).toContain('map_Bump Texture_1_normal.png');
        expect(mtl).toContain('map_Pm Texture_2_metallicRoughness.png');
        expect(mtl).toContain('map_Ke Texture_3_emissive.png');
        expect(mtl).toContain('Pm 0.4000');
        expect(mtl).toContain('Pr 0.6000');
        // Four distinct role files registered.
        expect(textureFiles.size).toBe(4);
        for (const [name, data] of textureFiles) {
            expect(name.endsWith('.png')).toBe(true);
            expect(data.byteLength).toBe(1024);
        }
    });

    it('deduplicates a shared texture filename across many materials', () => {
        const scene = buildScene();
        const shared = tex(0, 2048);
        scene.textures = [shared];
        scene.materials = Array.from({ length: 6 }, (_, i) => material({
            name: `M${i}`,
            albedoTextureIndex: 0,
        }));
        scene.meshes = scene.meshes.map((m) => ({
            ...m,
            primitives: m.primitives.map((p) => ({ ...p, materialIndex: 0 })),
        }));
        const { mtl, textureFiles } = new OBJExporter().export(scene);
        // The same role filename is registered once even though 6 MTL entries
        // reference it; each material still emits its map_Kd line.
        expect(textureFiles.size).toBe(1);
        expect(mtl.split('map_Kd Texture_0_albedo.png')).toHaveLength(7); // 6 occurrences + split
    });

    it('skips missing-pixel textures without invalidating the material', () => {
        const scene = buildScene();
        scene.textures[0] = { ...scene.textures[0], data: new ArrayBuffer(0), pixelAvailable: false };
        const { mtl, textureFiles } = new OBJExporter().export(scene);
        expect(mtl).toContain('newmtl Mat');
        expect(mtl).not.toContain('map_Kd Texture_0_albedo.png');
        // Other role textures still exported.
        expect(textureFiles.size).toBe(3);
    });
});
