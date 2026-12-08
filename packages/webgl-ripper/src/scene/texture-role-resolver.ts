/**
 * TextureRoleResolver — Determines the PBR role of a captured texture binding.
 *
 * The ripper must never confuse a normal map with the base color map or lose
 * the metallic-roughness map. Role resolution uses three independent signals:
 *
 *   1. Sampler uniform name (e.g. `u_NormalMap`, `u_albedoMap`, `u_mrMap`) —
 *      the shader's own binding semantics, strongest signal.
 *   2. Pixel format / pixel statistics (e.g. RG8 → metallic-roughness,
 *      tangent-space normal signature ~ (128,128,255)). Works even when the
 *      pixel payload is unavailable (CORS), because format metadata survives.
 *   3. Binding slot (texture unit / ordinal) — used ONLY when neither of the
 *      above yields a decision. Slot fallback fills still-empty role slots and
 *      can never overwrite a role that was explicitly decided.
 *
 * Every decision carries a `locked` flag: once a role is decided by a sampler
 * name or strong pixel-format evidence, the slot fallback must not move that
 * texture to another role.
 */

/* ------------------------------------------------------------------ */
/*  Types                                                              */
/* ------------------------------------------------------------------ */

import type { TextureRole } from '../types';

export type { TextureRole };

export type RoleDecisionSource = 'sampler-name' | 'pixel-format' | 'slot' | 'none';
export type RoleConfidence = 'high' | 'medium' | 'low' | 'none';

/** Signals available for one texture binding. Every field is optional so the
 *  resolver can be driven from either captured GPU data or a hand-built scene. */
export interface TextureRoleSignal {
    /** Sampler uniform name captured via getUniformLocation + uniform1i. */
    samplerName?: string | null;
    /** Extractor-derived label (e.g. 'metallic-roughness' | 'unknown'). */
    label?: string | null;
    /** GL format enum (CapturedTexture.format / RipTexture.format) or a
     *  human-readable channel tag ('rgba' | 'rgb' | 'rg' | 'r'). */
    format?: number | string | null;
    /** GL internalFormat enum (e.g. RGBA8, RG8, R8, SRGB8_ALPHA8). */
    internalFormat?: number | null;
    width?: number;
    height?: number;
    /** Raw pixel bytes (null/empty when a cross-origin readback was blocked). */
    data?: ArrayBuffer | ArrayBufferView | Uint8Array | null;
    /** GL texture unit the texture is bound to (0 = TEXTURE0). */
    unit?: number | null;
    /** 0-based ordinal of the binding in the material's binding list. */
    slotOrdinal?: number | null;
}

export interface TextureRoleDecision {
    role: TextureRole;
    source: RoleDecisionSource;
    confidence: RoleConfidence;
    /** Human-readable explanation of the decision (for logs/metadata). */
    reason: string;
    /** Explicit decisions must not be overridden by slot fallback. */
    locked: boolean;
}

/** One unique texture as seen by a material during capture. */
export interface MaterialTextureEntry {
    /** Index into RipScene.textures. */
    textureIndex: number;
    samplerName?: string | null;
    label?: string | null;
    format?: number | string | null;
    internalFormat?: number | null;
    width?: number;
    height?: number;
    data?: ArrayBuffer | null;
    /** Distinct texture units this texture was bound on for the material. */
    units?: number[];
    /** First-seen order across the material's draw calls (deterministic tie-break). */
    order: number;
}

export interface MaterialRoleAssignment {
    albedo: number | null;
    normal: number | null;
    metallicRoughness: number | null;
    emissive: number | null;
    /** Per-texture resolved decision, keyed by RipScene.textures index. */
    decisions: Map<number, TextureRoleDecision>;
    /** Roles that were ultimately filled by slot fallback. */
    fallbackRoles: TextureRole[];
}

/* ------------------------------------------------------------------ */
/*  GL format constants                                                */
/* ------------------------------------------------------------------ */

export const GL = {
    RGBA: 0x1908,
    RGB: 0x1907,
    RG: 0x8227,
    RED: 0x1903,
    ALPHA: 0x1906,
    LUMINANCE: 0x1909,
    LUMINANCE_ALPHA: 0x190a,
    RGBA8: 0x8058,
    RGB8: 0x8051,
    RG8: 0x822b,
    R8: 0x8229,
    RGBA16F: 0x881a,
    RGB16F: 0x881b,
    RG16F: 0x822f,
    R16F: 0x822d,
    SRGB8_ALPHA8: 0x8c43,
    SRGB8: 0x8c41,
    RGBA4: 0x8056,
    RGB5_A1: 0x8057,
    RGB565: 0x8d62,
} as const;

/** Canonical slot → role table used when names/formats are unavailable.
 *  Slot 0 = base color/albedo, 1 = normal, 2 = metallic-roughness,
 *  3 = emissive (the conventional PBR sampler order). */
export const SLOT_ROLE_BY_INDEX: readonly TextureRole[] = [
    'albedo',
    'normal',
    'metallicRoughness',
    'emissive',
];

const MATERIAL_ROLES: readonly TextureRole[] = [
    'albedo',
    'normal',
    'metallicRoughness',
    'emissive',
];

/* ------------------------------------------------------------------ */
/*  Name-based classification                                          */
/* ------------------------------------------------------------------ */

interface NameRule {
    role: TextureRole;
    /** Strong, role-specific tokens → high confidence. Matched as
     *  separator-tolerant substrings against the lowercased sampler name. */
    strong: RegExp;
    /** Weak/generic tokens → medium confidence. */
    weak?: RegExp;
}

/**
 * Rules match against the lowercased raw uniform name (camelCase is already
 * lowercased, and separators inside multi-word tokens are made optional with
 * `[_\-\s]?`). Long role words are matched as substrings because sampler names
 * commonly append a `Map` suffix with no separator (`u_normalColorMap`);
 * trailing-boundary anchors there would reject the match. Short acronyms
 * (`orm`, `mr`, `ao`) keep explicit guards so they do not match inside
 * unrelated words such as `uniform` or `data`.
 */
const NAME_RULES: NameRule[] = [
    {
        role: 'normal',
        strong: /normal|nrm|bump|height[_\-\s]?map|heightmap|tangent[_\-\s]?normal/,
        weak: /\bnmap\b/,
    },
    {
        role: 'metallicRoughness',
        strong: /metallic[_\-\s]?roughness|metal[_\-\s]?rough(?:ness)?|metallicrough(?:ness)?|roughness[_\-\s]?metallic|metalness|metallic|roughness|(?:^|[^a-z0-9])orm(?:[_\-\s]?map)?(?=$|[^a-z0-9]|map)|(?:^|[^a-z0-9])rma(?:[_\-\s]?map)?(?=$|[^a-z0-9])|(?:^|[^a-z0-9])mr[_\-\s]?map(?=$|[^a-z0-9])|mrmap/,
        weak: /specular|glossiness|gloss|rough|metal(?:lic)?(?!l)/,
    },
    {
        role: 'emissive',
        strong: /emissive|emission|emiss|glow/,
        weak: /emit/,
    },
    {
        role: 'occlusion',
        strong: /occlusion|ambient[_\-\s]?occlusion|ao[_\-\s]?map|aomap/,
        weak: /(?:^|[^a-z0-9])ao(?=$|[^a-z0-9])/,
    },
    {
        role: 'albedo',
        strong: /albedo|diffuse|base[_\-\s]?colou?r|basecolou?r|colou?r[_\-\s]?map|colormap|s[_\-\s]?colou?r|map[_\-\s]?kd|kd[_\-\s]?map/,
        weak: /colou?r|(?:^|[^a-z0-9])kd(?=$|[^a-z0-9])|\balb\b|diff/,
    },
];

/** Role priority when one name matches multiple roles (normal first — the
 *  headline misassignment we must prevent). */
const ROLE_PRIORITY: Record<string, number> = {
    normal: 0,
    metallicRoughness: 1,
    emissive: 2,
    occlusion: 3,
    albedo: 4,
    unknown: 5,
};

interface NameMatch {
    role: TextureRole;
    score: number;
    pattern: string;
}

/** Classify a sampler uniform / texture label by name alone. */
export function classifyRoleByName(name: string | null | undefined): TextureRoleDecision | null {
    if (!name) return null;
    const normalized = name.toLowerCase();

    const matches: NameMatch[] = [];
    for (const rule of NAME_RULES) {
        const strongHit = rule.strong.exec(normalized);
        if (strongHit) {
            matches.push({ role: rule.role, score: 100, pattern: strongHit[0] });
            continue;
        }
        if (rule.weak) {
            const weakHit = rule.weak.exec(normalized);
            if (weakHit) matches.push({ role: rule.role, score: 60, pattern: weakHit[0] });
        }
    }

    if (matches.length === 0) return null;

    // Highest score wins; ties broken by role priority.
    matches.sort((a, b) => {
        if (b.score !== a.score) return b.score - a.score;
        return (ROLE_PRIORITY[a.role] ?? 99) - (ROLE_PRIORITY[b.role] ?? 99);
    });
    const best = matches[0];
    const confidence: RoleConfidence = best.score >= 100 ? 'high' : 'medium';

    return {
        role: best.role,
        source: 'sampler-name',
        confidence,
        reason: `sampler name "${name}" matched ${best.role} token "${best.pattern.trim()}"`,
        // A name-derived role is an explicit binding decision and is never
        // overwritten by the slot fallback.
        locked: true,
    };
}

/* ------------------------------------------------------------------ */
/*  Pixel-format / pixel-statistics classification                     */
/* ------------------------------------------------------------------ */

/** Number of channels for a GL format enum or string tag. */
export function formatChannelCount(format: number | string | null | undefined): number {
    if (format === null || format === undefined) return 4;
    switch (format) {
        case GL.RGBA:
        case GL.RGBA8:
        case GL.SRGB8_ALPHA8:
        case GL.RGBA4:
        case GL.RGB5_A1:
        case GL.RGBA16F:
            return 4;
        case GL.RGB:
        case GL.RGB8:
        case GL.SRGB8:
        case GL.RGB565:
        case GL.RGB16F:
            return 3;
        case GL.RG:
        case GL.RG8:
        case GL.RG16F:
        case GL.LUMINANCE_ALPHA:
            return 2;
        case GL.RED:
        case GL.R8:
        case GL.R16F:
        case GL.ALPHA:
        case GL.LUMINANCE:
            return 1;
        case 'rgba':
            return 4;
        case 'rgb':
            return 3;
        case 'rg':
        case 'la':
            return 2;
        case 'r':
        case 'a':
        case 'l':
            return 1;
        default:
            return 4;
    }
}

/** True when the byte payload is an encoded image (PNG/JPEG/WebP) rather
 *  than raw GPU pixels — pixel-stat heuristics must not run on it. */
export function isEncodedImagePayload(data: ArrayBuffer | ArrayBufferView | Uint8Array | null | undefined): boolean {
    const bytes = toUint8(data);
    if (!bytes || bytes.length < 4) return false;
    // PNG signature: 89 50 4E 47
    if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return true;
    // JPEG: FF D8 FF
    if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return true;
    // WebP: "RIFF" .... "WEBP"
    if (bytes.length >= 12 &&
        bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
        bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50) {
        return true;
    }
    return false;
}

function toUint8(data: ArrayBuffer | ArrayBufferView | Uint8Array | null | undefined): Uint8Array | null {
    if (!data) return null;
    if (data instanceof Uint8Array) return data;
    if (data instanceof ArrayBuffer) return new Uint8Array(data);
    // ArrayBufferView (DataView / typed array)
    const view = data as ArrayBufferView;
    return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
}

interface PixelStats {
    avgR: number;
    avgG: number;
    avgB: number;
    /** Fraction of sampled pixels with the tangent-space normal signature
     *  (blue dominates, R ≈ G near 128). */
    normalLikeFraction: number;
    /** Fraction of sampled pixels with strong chromatic variation. */
    colorfulFraction: number;
    sampled: number;
}

function computePixelStats(bytes: Uint8Array, channels: number, width: number, height: number): PixelStats | null {
    const pixelCount = width > 0 && height > 0 ? width * height : Math.floor(bytes.length / channels);
    if (pixelCount <= 0 || channels <= 0) return null;

    // Defensive: never read past the payload.
    const availablePixels = Math.floor(bytes.length / channels);
    const usable = Math.min(pixelCount, availablePixels);
    if (usable <= 0) return null;

    const sampleCount = Math.min(1200, usable);
    const step = Math.max(1, Math.floor(usable / sampleCount));

    let sumR = 0, sumG = 0, sumB = 0;
    let normalLike = 0;
    let colorful = 0;
    let samples = 0;

    for (let i = 0; i < usable; i += step) {
        const o = i * channels;
        const r = bytes[o];
        const g = channels > 1 ? bytes[o + 1] : r;
        const b = channels > 2 ? bytes[o + 2] : r;
        sumR += r; sumG += g; sumB += b;
        if (b > r + 20 && b > g + 10 && Math.abs(r - g) < 26) normalLike++;
        if (Math.abs(r - g) > 20 || Math.abs(g - b) > 20 || Math.abs(r - b) > 20) colorful++;
        samples++;
    }

    return {
        avgR: sumR / samples,
        avgG: sumG / samples,
        avgB: sumB / samples,
        normalLikeFraction: normalLike / samples,
        colorfulFraction: colorful / samples,
        sampled: samples,
    };
}

/**
 * Classify by pixel format and (when raw pixels are readable) pixel statistics.
 * Returns null when no format-based decision can be made.
 */
export function classifyRoleByPixelFormat(signal: TextureRoleSignal): TextureRoleDecision | null {
    const fmt = signal.format;
    const internal = signal.internalFormat ?? null;
    const label = (signal.label ?? '').toLowerCase();

    // The extractor's own label is itself a format-derived hint.
    if (/metallic[_\-]?roughness|^mr$|orm/.test(label)) {
        return {
            role: 'metallicRoughness', source: 'pixel-format', confidence: 'medium',
            reason: `captured texture label "${signal.label}" indicates metallic-roughness`,
            locked: true,
        };
    }
    if (/normal|bump|nrm/.test(label)) {
        return {
            role: 'normal', source: 'pixel-format', confidence: 'medium',
            reason: `captured texture label "${signal.label}" indicates a normal map`,
            locked: true,
        };
    }

    // Channel-count / internal-format conventions (valid even with no pixels).
    const twoChannelFormats = new Set<number>([GL.RG, GL.RG8, GL.RG16F, GL.LUMINANCE_ALPHA]);
    const oneChannelFormats = new Set<number>([GL.RED, GL.R8, GL.R16F, GL.ALPHA, GL.LUMINANCE]);

    if ((typeof fmt === 'number' && twoChannelFormats.has(fmt)) ||
        (internal !== null && twoChannelFormats.has(internal)) ||
        fmt === 'rg' || fmt === 'la') {
        return {
            role: 'metallicRoughness', source: 'pixel-format', confidence: 'medium',
            reason: `two-channel pixel format 0x${(fmt ?? internal ?? 0).toString(16)} is the conventional metallic-roughness (G=roughness, B=metallic) layout`,
            locked: true,
        };
    }

    if ((typeof fmt === 'number' && oneChannelFormats.has(fmt)) ||
        (internal !== null && oneChannelFormats.has(internal)) ||
        fmt === 'r' || fmt === 'a' || fmt === 'l') {
        return {
            role: 'occlusion', source: 'pixel-format', confidence: 'medium',
            reason: `single-channel pixel format 0x${(fmt ?? internal ?? 0).toString(16)} is typically an occlusion/roughness scalar map`,
            locked: true,
        };
    }

    // Pixel-statistics analysis — only for raw, uncompressed payloads.
    const bytes = toUint8(signal.data);
    if (bytes && bytes.length > 0 && !isEncodedImagePayload(bytes)) {
        const channels = formatChannelCount(fmt);
        const stats = computePixelStats(bytes, channels, signal.width ?? 0, signal.height ?? 0);
        if (stats) {
            // Tangent-space normal maps cluster around (128,128,255).
            const avgNormalish =
                Math.abs(stats.avgR - 128) < 34 &&
                Math.abs(stats.avgG - 128) < 34 &&
                stats.avgB > 190;
            if (avgNormalish || stats.normalLikeFraction > 0.6) {
                return {
                    role: 'normal', source: 'pixel-format',
                    confidence: avgNormalish ? 'high' : 'medium',
                    reason: `pixel statistics match tangent-space normals (avg=(${stats.avgR.toFixed(0)},${stats.avgG.toFixed(0)},${stats.avgB.toFixed(0)}), normal-like fraction=${stats.normalLikeFraction.toFixed(2)})`,
                    locked: true,
                };
            }

            // Strong chroma → color/albedo map.
            if (stats.colorfulFraction > 0.3) {
                return {
                    role: 'albedo', source: 'pixel-format', confidence: 'low',
                    reason: `pixel statistics show chromatic variation (colorful fraction=${stats.colorfulFraction.toFixed(2)}) consistent with a color map`,
                    locked: false, // weak evidence: slot fallback may still refine placement
                };
            }
        }
    }

    return null;
}

/* ------------------------------------------------------------------ */
/*  Combined resolver for one signal                                   */
/* ------------------------------------------------------------------ */

/**
 * Resolve the role of a single binding. Precedence: sampler name → pixel
 * format/stats → unknown (caller applies slot fallback).
 */
export function resolveTextureRole(signal: TextureRoleSignal): TextureRoleDecision {
    const byName = classifyRoleByName(signal.samplerName);
    if (byName) {
        // Pixel evidence is inspected and recorded as corroboration but the
        // shader-declared sampler name remains authoritative.
        const byFormat = classifyRoleByPixelFormat(signal);
        if (byFormat && byFormat.role !== byName.role && byFormat.confidence === 'high') {
            return {
                ...byName,
                confidence: 'medium',
                reason: `${byName.reason}; note: pixel stats strongly suggested ${byFormat.role} (${byFormat.reason})`,
            };
        }
        return byName;
    }

    const byFormat = classifyRoleByPixelFormat(signal);
    if (byFormat) return byFormat;

    return {
        role: 'unknown',
        source: 'none',
        confidence: 'none',
        reason: 'no sampler name or usable pixel-format signal; slot fallback required',
        locked: false,
    };
}

/* ------------------------------------------------------------------ */
/*  Material-level assignment (name/format decisions + slot fallback)  */
/* ------------------------------------------------------------------ */

/**
 * Resolve all texture roles for one material.
 *
 * Explicit decisions (sampler name or locked pixel-format evidence) are
 * assigned first and can never be displaced. Remaining textures are assigned
 * to still-empty role slots using the binding slot (texture unit) table,
 * then in binding order — without stealing a texture already decided.
 */
export function resolveMaterialTextureRoles(entries: MaterialTextureEntry[]): MaterialRoleAssignment {
    const assignment: MaterialRoleAssignment = {
        albedo: null,
        normal: null,
        metallicRoughness: null,
        emissive: null,
        decisions: new Map(),
        fallbackRoles: [],
    };

    const slotOfRole = (role: TextureRole): keyof Omit<MaterialRoleAssignment, 'decisions' | 'fallbackRoles'> | null => {
        switch (role) {
            case 'albedo': return 'albedo';
            case 'normal': return 'normal';
            case 'metallicRoughness': return 'metallicRoughness';
            case 'emissive': return 'emissive';
            default: return null;
        }
    };

    const assignedTexture = new Set<number>();

    // 1) Per-texture decisions.
    for (const entry of [...entries].sort((a, b) => a.order - b.order || a.textureIndex - b.textureIndex)) {
        const decision = resolveTextureRole({
            samplerName: entry.samplerName,
            label: entry.label,
            format: entry.format,
            internalFormat: entry.internalFormat,
            width: entry.width,
            height: entry.height,
            data: entry.data,
            unit: entry.units?.[0] ?? null,
            slotOrdinal: entry.order,
        });
        assignment.decisions.set(entry.textureIndex, decision);

        const slotKey = slotOfRole(decision.role);
        if (slotKey && decision.locked) {
            if (assignment[slotKey] === null && !assignedTexture.has(entry.textureIndex)) {
                assignment[slotKey] = entry.textureIndex;
                assignedTexture.add(entry.textureIndex);
            }
        }
    }

    // 2) Slot fallback for unresolved roles/textures.
    const emptyRoles = (): TextureRole[] =>
        MATERIAL_ROLES.filter((role) => assignment[slotOfRole(role)!] === null);

    const unresolved = entries
        .filter((e) => !assignedTexture.has(e.textureIndex))
        .sort((a, b) => {
            const ua = a.units && a.units.length > 0 ? Math.min(...a.units) : Number.MAX_SAFE_INTEGER;
            const ub = b.units && b.units.length > 0 ? Math.min(...b.units) : Number.MAX_SAFE_INTEGER;
            return ua - ub || a.order - b.order || a.textureIndex - b.textureIndex;
        });

    const claim = (entry: MaterialTextureEntry, role: TextureRole): boolean => {
        const slotKey = slotOfRole(role);
        if (!slotKey || assignment[slotKey] !== null) return false;
        if (assignedTexture.has(entry.textureIndex)) return false;
        assignment[slotKey] = entry.textureIndex;
        assignedTexture.add(entry.textureIndex);
        assignment.fallbackRoles.push(role);
        // Record the fallback decision on the texture metadata.
        assignment.decisions.set(entry.textureIndex, {
            role,
            source: 'slot',
            confidence: 'low',
            reason: `assigned by binding slot (unit=${entry.units?.join(',') ?? '?'}, order=${entry.order}) after no explicit role signal`,
            locked: true, // once assigned by fallback it is the material's binding; later passes keep it
        });
        return true;
    };

    // 2a) Direct unit → canonical slot mapping for textures sitting on the
    //     conventional units 0..3 whose canonical role is still open.
    for (const entry of unresolved) {
        if (assignedTexture.has(entry.textureIndex)) continue;
        const units = entry.units ?? [];
        for (const unit of units) {
            if (unit < 0 || unit >= SLOT_ROLE_BY_INDEX.length) continue;
            const role = SLOT_ROLE_BY_INDEX[unit];
            if (emptyRoles().includes(role)) {
                claim(entry, role);
                break;
            }
        }
    }

    // 2b) Rank fill: remaining unresolved textures in slot/order order fill the
    //     remaining canonical role queue. This fixes the historical bug where a
    //     named normal on slot 0 caused the fallback to reassign that same
    //     texture to albedo and leave MR/emissive unbound.
    for (const entry of unresolved) {
        if (assignedTexture.has(entry.textureIndex)) continue;
        const roles = emptyRoles();
        if (roles.length === 0) break;
        claim(entry, roles[0]);
    }

    return assignment;
}
