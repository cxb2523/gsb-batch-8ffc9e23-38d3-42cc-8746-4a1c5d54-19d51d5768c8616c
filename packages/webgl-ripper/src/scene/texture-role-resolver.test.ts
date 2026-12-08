/**
 * Unit tests for TextureRoleResolver.
 *
 * Covers sampler-name classification, pixel-format fallback, slot fallback
 * semantics, and the historical bug where a named normal map on slot 0 was
 * re-assigned as albedo while MR/emissive maps were lost.
 */

import { describe, it, expect } from 'vitest';
import {
    classifyRoleByName,
    classifyRoleByPixelFormat,
    resolveTextureRole,
    resolveMaterialTextureRoles,
    formatChannelCount,
    SLOT_ROLE_BY_INDEX,
    GL,
    type MaterialTextureEntry,
} from './texture-role-resolver';

describe('classifyRoleByName', () => {
    it.each([
        ['u_normalMap', 'normal'],
        ['u_Normal', 'normal'],
        ['normalMap', 'normal'],
        ['u_normal_map', 'normal'],
        ['u_bumpMap', 'normal'],
        ['u_nrm', 'normal'],
        ['u_albedoMap', 'albedo'],
        ['u_Albedo', 'albedo'],
        ['u_diffuseMap', 'albedo'],
        ['u_baseColor', 'albedo'],
        ['u_base_color_map', 'albedo'],
        ['map_Kd', 'albedo'],
        ['u_metallicRoughnessMap', 'metallicRoughness'],
        ['u_mrMap', 'metallicRoughness'],
        ['u_ormMap', 'metallicRoughness'],
        ['u_ORM', 'metallicRoughness'],
        ['u_roughnessMap', 'metallicRoughness'],
        ['u_metallicMap', 'metallicRoughness'],
        ['u_specularMap', 'metallicRoughness'],
        ['u_emissiveMap', 'emissive'],
        ['u_emission', 'emissive'],
        ['u_glowMap', 'emissive'],
        ['u_aoMap', 'occlusion'],
        ['u_ambientOcclusion', 'occlusion'],
    ])('classifies "%s" as %s', (name, expected) => {
        const decision = classifyRoleByName(name);
        expect(decision).not.toBeNull();
        expect(decision!.role).toBe(expected);
        expect(decision!.source).toBe('sampler-name');
        expect(decision!.locked).toBe(true);
    });

    it('does not match short tokens inside unrelated words', () => {
        // "uniform" contains "orm" but must not be classified as MR.
        expect(classifyRoleByName('u_uniformSampler')?.role ?? 'unknown').toBe('unknown');
        // Empty / missing names yield no decision.
        expect(classifyRoleByName('')).toBeNull();
        expect(classifyRoleByName(null)).toBeNull();
        expect(classifyRoleByName(undefined)).toBeNull();
    });

    it('prioritizes normal when a name mentions normal and color', () => {
        const d = classifyRoleByName('u_normalColorMap');
        expect(d?.role).toBe('normal');
    });
});

describe('classifyRoleByPixelFormat', () => {
    it('maps two-channel RG8/RG formats to metallicRoughness without pixels', () => {
        const d = classifyRoleByPixelFormat({ format: GL.RG8, internalFormat: GL.RG8, width: 64, height: 64, data: null });
        expect(d?.role).toBe('metallicRoughness');
        expect(d?.source).toBe('pixel-format');
        expect(d?.locked).toBe(true);
    });

    it('maps one-channel R8/RED formats to occlusion', () => {
        const d = classifyRoleByPixelFormat({ format: GL.R8, internalFormat: GL.R8 });
        expect(d?.role).toBe('occlusion');
    });

    it('uses the extractor label as a format-derived signal', () => {
        const d = classifyRoleByPixelFormat({ label: 'metallic-roughness', format: GL.RGBA8 });
        expect(d?.role).toBe('metallicRoughness');
    });

    it('detects tangent-space normal pixel signatures', () => {
        const w = 8, h = 8;
        const data = new Uint8Array(w * h * 4);
        for (let i = 0; i < w * h; i++) {
            data[i * 4 + 0] = 128 + ((i % 5) - 2);
            data[i * 4 + 1] = 128 + ((i % 3) - 1);
            data[i * 4 + 2] = 250;
            data[i * 4 + 3] = 255;
        }
        const d = classifyRoleByPixelFormat({
            format: GL.RGBA, width: w, height: h, data: data.buffer,
        });
        expect(d?.role).toBe('normal');
        expect(d?.confidence).toBe('high');
    });

    it('does not run pixel statistics on encoded PNG payloads', () => {
        // PNG magic + random-looking bytes; must not be read as raw pixels.
        const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, ...new Array(64).fill(128)]);
        const d = classifyRoleByPixelFormat({ format: GL.RGBA, width: 4, height: 4, data: png.buffer });
        // Format RGBA alone gives no role; encoded payload is skipped → null.
        expect(d).toBeNull();
    });

    it('returns null for generic RGBA with no usable stats', () => {
        const data = new Uint8Array(4 * 4 * 4).fill(200);
        const d = classifyRoleByPixelFormat({ format: GL.RGBA8, internalFormat: GL.RGBA8, width: 4, height: 4, data: data.buffer });
        // Uniform gray: not normal signature, not colorful → no decision.
        expect(d).toBeNull();
    });

    it('reports channel counts for format tags', () => {
        expect(formatChannelCount('rgba')).toBe(4);
        expect(formatChannelCount('rgb')).toBe(3);
        expect(formatChannelCount('rg')).toBe(2);
        expect(formatChannelCount('r')).toBe(1);
        expect(formatChannelCount(GL.RG)).toBe(2);
    });
});

describe('resolveTextureRole precedence', () => {
    it('prefers an explicit sampler name over generic format signals', () => {
        const d = resolveTextureRole({ samplerName: 'u_albedoMap', format: GL.RG8 });
        expect(d.role).toBe('albedo');
        expect(d.source).toBe('sampler-name');
        expect(d.locked).toBe(true);
    });

    it('falls back to pixel format when the name is empty', () => {
        const d = resolveTextureRole({ samplerName: '', format: GL.RG8 });
        expect(d.role).toBe('metallicRoughness');
    });

    it('returns unknown when no signal is available', () => {
        const d = resolveTextureRole({});
        expect(d.role).toBe('unknown');
        expect(d.locked).toBe(false);
    });
});

describe('resolveMaterialTextureRoles — assignment + slot fallback', () => {
    function entry(partial: Partial<MaterialTextureEntry> & { textureIndex: number; order: number }): MaterialTextureEntry {
        return { units: [partial.order], ...partial };
    }

    it('assigns four unnamed bindings by canonical unit slot 0..3', () => {
        const entries: MaterialTextureEntry[] = [
            entry({ textureIndex: 0, order: 0, units: [0], format: GL.RGBA8 }),
            entry({ textureIndex: 1, order: 1, units: [1], format: GL.RGBA8 }),
            entry({ textureIndex: 2, order: 2, units: [2], format: GL.RG8 }),
            entry({ textureIndex: 3, order: 3, units: [3], format: GL.RGBA8 }),
        ];
        const a = resolveMaterialTextureRoles(entries);
        expect(a.albedo).toBe(0);
        expect(a.normal).toBe(1);
        // RG8 format independently decides MR for texture 2 — either path wins.
        expect(a.metallicRoughness).toBe(2);
        expect(a.emissive).toBe(3);
        expect(a.fallbackRoles).toContain('albedo');
        expect(a.fallbackRoles).toContain('normal');
        expect(a.fallbackRoles).toContain('emissive');
    });

    it('does not let slot fallback steal a named normal on slot 0 (the regression)', () => {
        // The exact failure from the field: normal map bound on unit 0 with a
        // real sampler name; albedo/MR/emissive on units 1..3 unnamed.
        const entries: MaterialTextureEntry[] = [
            entry({ textureIndex: 0, order: 0, units: [0], samplerName: 'u_normalMap' }),
            entry({ textureIndex: 1, order: 1, units: [1], samplerName: '' }),
            entry({ textureIndex: 2, order: 2, units: [2], samplerName: '' }),
            entry({ textureIndex: 3, order: 3, units: [3], samplerName: '' }),
        ];
        const a = resolveMaterialTextureRoles(entries);

        // Named normal stays on the normal slot and is NOT duplicated as albedo.
        expect(a.normal).toBe(0);
        expect(a.albedo).toBe(1);
        expect(a.metallicRoughness).toBe(2);
        expect(a.emissive).toBe(3);

        // Texture 0 must be assigned to exactly one role.
        const assigned = [a.albedo, a.normal, a.metallicRoughness, a.emissive];
        expect(assigned.filter((i) => i === 0)).toHaveLength(1);
    });

    it('preserves explicitly decided roles when names are scattered out of slot order', () => {
        // Albedo named on unit 2, normal named on unit 0, others unnamed.
        const entries: MaterialTextureEntry[] = [
            entry({ textureIndex: 10, order: 0, units: [0], samplerName: 'u_normal' }),
            entry({ textureIndex: 11, order: 1, units: [1], samplerName: '' }),
            entry({ textureIndex: 12, order: 2, units: [2], samplerName: 'u_albedo' }),
            entry({ textureIndex: 13, order: 3, units: [3], samplerName: '' }),
        ];
        const a = resolveMaterialTextureRoles(entries);
        expect(a.normal).toBe(10);
        expect(a.albedo).toBe(12);
        // Remaining open slots MR + emissive filled by the unresolved textures
        // (units 1 and 3) without touching locked ones.
        expect([a.metallicRoughness, a.emissive].sort()).toEqual([11, 13]);
        for (const idx of [10, 12]) {
            expect([a.albedo, a.normal, a.metallicRoughness, a.emissive].filter((i) => i === idx)).toHaveLength(1);
        }
    });

    it('keeps CORS-metadata-only textures resolvable by slot with no pixel data', () => {
        const entries: MaterialTextureEntry[] = [
            entry({ textureIndex: 0, order: 0, units: [0], width: 1024, height: 1024, data: null, format: GL.RGBA8 }),
            entry({ textureIndex: 1, order: 1, units: [1], width: 1024, height: 1024, data: null, format: GL.RGBA8 }),
        ];
        const a = resolveMaterialTextureRoles(entries);
        expect(a.albedo).toBe(0);
        expect(a.normal).toBe(1);
        // Decisions are recorded even without pixels.
        expect(a.decisions.get(0)?.role).toBe('albedo');
        expect(a.decisions.get(1)?.role).toBe('normal');
    });

    it('canonical slot table is albedo/normal/MR/emissive', () => {
        expect([...SLOT_ROLE_BY_INDEX]).toEqual(['albedo', 'normal', 'metallicRoughness', 'emissive']);
    });
});
