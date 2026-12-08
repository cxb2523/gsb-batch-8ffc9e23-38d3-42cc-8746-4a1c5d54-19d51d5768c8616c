/**
 * SceneReconstructor — Post-capture analysis that rebuilds a logical
 * scene graph from intercepted WebGL draw calls.
 *
 * Groups draw calls by program → material, maps vertex attribute
 * pointers → mesh primitives, links textures to materials via sampler
 * uniform bindings, and deduplicates shared resources.
 */

import type {
    CapturedDrawCall,
    RipScene,
    RipNode,
    RipMesh,
    RipPrimitive,
    RipMaterial,
    RipTexture,
    RipMetadata,
    VertexAttribute,
} from '../types';
import type { BufferExtractor } from '../capture/buffer-extractor';
import type { TextureExtractor } from '../capture/texture-extractor';
import type { ShaderExtractor } from '../capture/shader-extractor';
import {
    resolveMaterialTextureRoles,
    type MaterialRoleAssignment,
    type MaterialTextureEntry,
} from './texture-role-resolver';
import { sanitizeIndexFaces } from './index-utils';

/** glTF attribute semantics the reconstructor knows how to extract. */
const KNOWN_ATTRIBUTE_SEMANTICS = new Set([
    'POSITION',
    'NORMAL',
    'TANGENT',
    'TEXCOORD_0',
    'TEXCOORD_1',
    'COLOR_0',
    'JOINTS_0',
    'WEIGHTS_0',
]);

export class SceneReconstructor {
    /** Non-fatal reconstruction diagnostics (dropped faces, missing resources). */
    private warnings: string[] = [];

    constructor(
        private bufferExtractor: BufferExtractor,
        private textureExtractor: TextureExtractor,
        private shaderExtractor: ShaderExtractor,
    ) { }

    /** Warnings collected during the most recent reconstruct() call. */
    getWarnings(): string[] {
        return [...this.warnings];
    }

    reconstruct(drawCalls: CapturedDrawCall[], sourceUrl: string, captureTimeMs: number): RipScene {
        this.warnings = [];
        // Filter to main-pass draws: null (pre-IMP-10) or 0 (default framebuffer after IMP-10)
        const mainPassCalls = drawCalls.filter((dc) => dc.framebufferId === null || dc.framebufferId === 0);

        // Group draw calls by program → material
        const programGroups = this.groupByProgram(mainPassCalls);

        // Build materials
        const materials: RipMaterial[] = [];
        const meshes: RipMesh[] = [];
        const textures: RipTexture[] = [];
        const textureIdMap = new Map<number, number>(); // capturedTexId → export index
        const nodes: RipNode[] = [];

        let meshIndex = 0;

        for (const [programId, calls] of programGroups) {
            const program = this.shaderExtractor.getProgram(programId);
            if (!program) continue;

            // Parse attribute bindings from GLSL for accurate semantic names.
            // Only apply recognized glTF semantics: an unrecognized raw GLSL
            // name must not overwrite the location-table guess (which is how
            // POSITION/NORMAL/... are found during extraction).
            const attrBindings = this.shaderExtractor.parseAttributeBindings(
                program.vertexShader.source,
            );
            for (const dc of calls) {
                const attrs = this.bufferExtractor.getAttributes(dc.vaoId);
                for (const attr of attrs) {
                    const parsed = attrBindings.get(attr.location);
                    if (parsed && KNOWN_ATTRIBUTE_SEMANTICS.has(parsed)) {
                        attr.name = parsed;
                    }
                }
            }

            // Analyze shader for material properties
            const analysis = this.shaderExtractor.analyzeMaterialFromShader(programId);

            // Extract texture bindings for this material
            const matTextures = this.resolveTextureBindings(calls, textureIdMap, textures);

            // Infer alpha mode from draw call state and shader
            const hasBlend = calls.some((dc) => dc.blend);
            const hasDiscard = program.fragmentShader.source.includes('discard');
            const alphaMode = hasDiscard ? 'MASK' : hasBlend ? 'BLEND' : 'OPAQUE';

            const material: RipMaterial = {
                name: `Material_${materials.length}`,
                programId,
                baseColor: [1, 1, 1, 1],
                metallic: analysis.isPBR ? 0.5 : 0,
                roughness: analysis.isPBR ? 0.5 : 1,
                emissive: [0, 0, 0],
                albedoTextureIndex: matTextures.albedo,
                normalTextureIndex: matTextures.normal,
                metallicRoughnessTextureIndex: matTextures.metallicRoughness,
                emissiveTextureIndex: matTextures.emissive,
                doubleSided: false,
                alphaMode,
                alphaCutoff: hasDiscard ? 0.5 : 0.5,
                vertexShaderSource: program.vertexShader.source,
                fragmentShaderSource: program.fragmentShader.source,
            };
            const materialIndex = materials.length;
            materials.push(material);

            // Group calls by VAO → mesh
            const vaoGroups = this.groupByVAO(calls);

            for (const [vaoId, vaoCalls] of vaoGroups) {
                const primitives: RipPrimitive[] = [];

                for (const dc of vaoCalls) {
                    const prim = this.extractPrimitive(dc, vaoId, materialIndex);
                    if (prim) primitives.push(prim);
                }

                if (primitives.length > 0) {
                    meshes.push({
                        name: `Mesh_${meshIndex}`,
                        primitives,
                    });
                    nodes.push({
                        name: `Node_${meshIndex}`,
                        meshIndex,
                        children: [],
                        translation: [0, 0, 0],
                        rotation: [0, 0, 0, 1],
                        scale: [1, 1, 1],
                    });
                    meshIndex++;
                }
            }
        }

        const metadata: RipMetadata = {
            sourceUrl,
            capturedAt: new Date().toISOString(),
            totalDrawCalls: drawCalls.length,
            totalBuffers: this.bufferExtractor.getBufferCount(),
            totalTextures: this.textureExtractor.getTextureCount(),
            totalShaders: this.shaderExtractor.getShaderCount(),
            captureTimeMs,
            rendererInfo: '',
            canvasSize: [0, 0],
        };

        let sceneName: string;
        try {
            sceneName = `Ripped_${new URL(sourceUrl).hostname}`;
        } catch {
            sceneName = `Ripped_scene`;
        }

        return {
            name: sceneName,
            nodes,
            meshes,
            materials,
            textures,
            metadata,
        };
    }

    /* ---- Grouping helpers ---- */

    private groupByProgram(calls: CapturedDrawCall[]): Map<number, CapturedDrawCall[]> {
        const groups = new Map<number, CapturedDrawCall[]>();
        for (const dc of calls) {
            if (!groups.has(dc.programId)) groups.set(dc.programId, []);
            groups.get(dc.programId)!.push(dc);
        }
        return groups;
    }

    private groupByVAO(calls: CapturedDrawCall[]): Map<number, CapturedDrawCall[]> {
        const groups = new Map<number, CapturedDrawCall[]>();
        for (const dc of calls) {
            if (!groups.has(dc.vaoId)) groups.set(dc.vaoId, []);
            groups.get(dc.vaoId)!.push(dc);
        }
        return groups;
    }

    /* ---- Primitive extraction ---- */

    private extractPrimitive(
        dc: CapturedDrawCall,
        vaoId: number,
        materialIndex: number,
    ): RipPrimitive | null {
        const attrs = this.bufferExtractor.getAttributes(vaoId);
        if (attrs.length === 0) return null;

        const positions = this.extractAttribData(attrs, 'POSITION');
        if (!positions) return null; // must have positions at minimum

        // For indexed draws, dc.count is the index count, not vertex count.
        // Derive actual vertex count from the positions array; every index is
        // validated against THIS primitive's vertex range.
        const vertexCount = positions.length / 3;

        let indices: RipPrimitive['indices'] = dc.indexed ? this.extractIndices(dc, vaoId) : null;
        let mode = dc.mode;

        if (indices) {
            const sanitized = sanitizeIndexFaces(indices, vertexCount, dc.mode);
            if (sanitized.droppedFaces > 0 || sanitized.droppedIndices > 0) {
                this.warnings.push(
                    `draw#${dc.index} vao=${vaoId}: dropped ${sanitized.droppedFaces} face(s) ` +
                    `(${sanitized.droppedIndices} out-of-range index value(s), vertexCount=${vertexCount})`,
                );
            }
            indices = sanitized.indices;
            mode = sanitized.mode;
            if (!indices) {
                // Every face referenced vertices outside this model's range —
                // the index binding is unusable for this primitive. Drop the
                // primitive rather than emit an out-of-bounds access.
                this.warnings.push(
                    `draw#${dc.index} vao=${vaoId}: all faces out of range; primitive omitted`,
                );
                return null;
            }
        }

        return {
            positions,
            normals: this.extractAttribData(attrs, 'NORMAL'),
            tangents: this.extractAttribData(attrs, 'TANGENT'),
            uvs: this.extractAttribData(attrs, 'TEXCOORD_0'),
            uvs2: this.extractAttribData(attrs, 'TEXCOORD_1'),
            colors: this.extractAttribData(attrs, 'COLOR_0'),
            jointIndices: this.extractAttribDataUint16(attrs, 'JOINTS_0'),
            jointWeights: this.extractAttribData(attrs, 'WEIGHTS_0'),
            indices,
            materialIndex,
            mode,
            vertexCount,
        };
    }

    /**
     * Extract vertex attribute data, properly handling interleaved (strided) buffers.
     * Copies strided data into a compact Float32Array.
     */
    private extractAttribData(attrs: VertexAttribute[], name: string): Float32Array | null {
        const attr = attrs.find((a) => a.name === name);
        if (!attr) return null;

        // Vertex attributes must have 1–4 components; 0 causes division by zero
        if (attr.size <= 0 || attr.size > 4) return null;

        const buffer = this.bufferExtractor.getBuffer(attr.bufferId);
        if (!buffer) return null;

        if (!buffer.data || buffer.data.byteLength === 0) return null;

        const bytesPerComponent = 4; // FLOAT
        const bytesPerVertex = attr.size * bytesPerComponent;
        // stride=0 in WebGL means tightly packed
        const stride = attr.stride === 0 ? bytesPerVertex : (attr.stride || bytesPerVertex);

        // Calculate vertex count from available data after offset
        const availableBytes = buffer.data.byteLength - attr.offset;
        if (availableBytes < bytesPerVertex) return null;
        const vertexCount = 1 + Math.floor((availableBytes - bytesPerVertex) / stride);
        if (vertexCount <= 0) return null;

        // If tightly packed (stride === element size) AND offset is 4-byte aligned, fast path
        if (stride === bytesPerVertex && (attr.offset % 4 === 0)) {
            // Bounds check: ensure we don't read past buffer end
            const neededBytes = attr.offset + vertexCount * bytesPerVertex;
            if (neededBytes > buffer.data.byteLength) return null;
            return new Float32Array(buffer.data, attr.offset, vertexCount * attr.size);
        }

        // De-interleave: copy strided data into a compact array
        const out = new Float32Array(vertexCount * attr.size);
        const src = new DataView(buffer.data);
        for (let i = 0; i < vertexCount; i++) {
            const baseOffset = attr.offset + i * stride;
            // Bounds check each vertex read
            if (baseOffset + bytesPerVertex > buffer.data.byteLength) break;
            for (let c = 0; c < attr.size; c++) {
                out[i * attr.size + c] = src.getFloat32(
                    baseOffset + c * bytesPerComponent, true
                );
            }
        }
        return out;
    }

    /**
     * Extract Uint16 attribute data with stride handling.
     */
    private extractAttribDataUint16(attrs: VertexAttribute[], name: string): Uint16Array | null {
        const attr = attrs.find((a) => a.name === name);
        if (!attr) return null;

        const buffer = this.bufferExtractor.getBuffer(attr.bufferId);
        if (!buffer) return null;

        if (!buffer.data || buffer.data.byteLength === 0) return null;

        const bytesPerComponent = 2; // UNSIGNED_SHORT
        const bytesPerVertex = attr.size * bytesPerComponent;
        // stride=0 in WebGL means tightly packed
        const stride = attr.stride === 0 ? bytesPerVertex : (attr.stride || bytesPerVertex);

        const availableBytes = buffer.data.byteLength - attr.offset;
        if (availableBytes < bytesPerVertex) return null;
        const vertexCount = 1 + Math.floor((availableBytes - bytesPerVertex) / stride);
        if (vertexCount <= 0) return null;

        if (stride === bytesPerVertex && (attr.offset % 2 === 0)) {
            const neededBytes = attr.offset + vertexCount * bytesPerVertex;
            if (neededBytes > buffer.data.byteLength) return null;
            return new Uint16Array(buffer.data, attr.offset, vertexCount * attr.size);
        }

        const out = new Uint16Array(vertexCount * attr.size);
        const src = new DataView(buffer.data);
        for (let i = 0; i < vertexCount; i++) {
            const baseOffset = attr.offset + i * stride;
            if (baseOffset + bytesPerVertex > buffer.data.byteLength) break;
            for (let c = 0; c < attr.size; c++) {
                out[i * attr.size + c] = src.getUint16(
                    baseOffset + c * bytesPerComponent, true
                );
            }
        }
        return out;
    }

    /**
     * Extract index data using THIS draw call's own index buffer binding.
     *
     * Resolution order (never touches unrelated models' buffers):
     *   1. The ELEMENT_ARRAY_BUFFER recorded for the draw's VAO — authoritative,
     *      because the element buffer binding is VAO state.
     *   2. The extractor's currently-bound element buffer — equivalent for
     *      VAO-less / default-VAO rendering and for captures where the VAO bind
     *      callback was not observed.
     *
     * We deliberately do NOT scan for "any" ELEMENT_ARRAY_BUFFER: that legacy
     * fallback could attach another model's index buffer to this primitive,
     * producing shifted faces or out-of-range indices.
     */
    private extractIndices(dc: CapturedDrawCall, vaoId: number): Uint16Array | Uint32Array | null {
        let indexBuffer = this.bufferExtractor.getIndexBufferForVao(vaoId);

        if (!indexBuffer) {
            indexBuffer = this.bufferExtractor.getActiveIndexBuffer();
        }

        if (!indexBuffer || !indexBuffer.data || indexBuffer.data.byteLength === 0) return null;

        // Use DataView to safely handle arbitrary byte offsets (avoids RangeError
        // on unaligned offsets that Uint16Array/Uint32Array constructors would throw)
        const dv = new DataView(indexBuffer.data);

        if (dc.indexType === 0x1401 /* UNSIGNED_BYTE */) {
            const endByte = dc.offset + dc.count;
            if (endByte > indexBuffer.data.byteLength) return null; // bounds check
            const out = new Uint16Array(dc.count); // promote to Uint16 for glTF compat
            for (let i = 0; i < dc.count; i++) {
                out[i] = dv.getUint8(dc.offset + i);
            }
            return out;
        }
        if (dc.indexType === 0x1403 /* UNSIGNED_SHORT */) {
            const endByte = dc.offset + dc.count * 2;
            if (endByte > indexBuffer.data.byteLength) return null; // bounds check
            const out = new Uint16Array(dc.count);
            for (let i = 0; i < dc.count; i++) {
                out[i] = dv.getUint16(dc.offset + i * 2, true);
            }
            return out;
        }
        if (dc.indexType === 0x1405 /* UNSIGNED_INT */) {
            const endByte = dc.offset + dc.count * 4;
            if (endByte > indexBuffer.data.byteLength) return null; // bounds check
            const out = new Uint32Array(dc.count);
            for (let i = 0; i < dc.count; i++) {
                out[i] = dv.getUint32(dc.offset + i * 4, true);
            }
            return out;
        }
        return null;
    }

    /* ---- Texture resolution ---- */

    /**
     * Collect the material's unique texture bindings, add each captured texture
     * to the scene list (preserving size/format metadata even when pixels are
     * unavailable), and resolve roles via sampler name + pixel format + slot.
     *
     * The returned indices refer to the shared `textures` array (and the
     * shared `textureIdMap`), so the same captured texture used by several
     * materials maps to one scene texture entry.
     */
    private resolveTextureBindings(
        calls: CapturedDrawCall[],
        textureIdMap: Map<number, number>,
        textures: RipTexture[],
    ): MaterialRoleAssignment {
        interface CollectedBinding {
            texId: number;
            order: number;
            samplerNames: string[];
            units: Set<number>;
        }

        const collected = new Map<number, CollectedBinding>();
        let order = 0;

        // Gather every binding seen across this program's draw calls. A texture
        // may appear in several calls with different sampler names/units; keep
        // all signals so the best one can be chosen.
        for (const dc of calls) {
            for (const binding of dc.textureBindings) {
                if (binding.textureId === 0) continue;
                let entry = collected.get(binding.textureId);
                if (!entry) {
                    entry = {
                        texId: binding.textureId,
                        order: order++,
                        samplerNames: [],
                        units: new Set<number>(),
                    };
                    collected.set(binding.textureId, entry);
                }
                if (binding.samplerUniform) entry.samplerNames.push(binding.samplerUniform);
                entry.units.add(binding.unit);
            }
        }

        const entries: MaterialTextureEntry[] = [];

        for (const c of collected.values()) {
            const captured = this.textureExtractor.getTexture(c.texId);
            if (!captured) continue;

            let exportIndex = textureIdMap.get(c.texId);
            if (exportIndex === undefined) {
                exportIndex = textures.length;
                textureIdMap.set(c.texId, exportIndex);

                const hasPixels = !!captured.data && captured.data.byteLength > 0;
                // Cross-origin readback failures leave `data === null`; keep the
                // dimensions/format/role signals and an empty payload placeholder
                // so exporters can skip pixels without dropping the texture.
                textures.push({
                    name: `Texture_${exportIndex}`,
                    width: captured.width,
                    height: captured.height,
                    data: captured.data ? captured.data.slice(0) : new ArrayBuffer(0),
                    format: captured.format,
                    compressed: captured.compressed,
                    mimeType: captured.compressed ? 'application/octet-stream' : 'image/png',
                    pixelAvailable: hasPixels,
                });
            }

            entries.push({
                textureIndex: exportIndex,
                samplerName: pickPreferredSamplerName(c.samplerNames),
                label: captured.label ?? '',
                format: captured.format,
                internalFormat: captured.internalFormat,
                width: captured.width,
                height: captured.height,
                data: captured.data ?? null,
                units: Array.from(c.units).sort((a, b) => a - b),
                order: c.order,
            });
        }

        const assignment = resolveMaterialTextureRoles(entries);

        // Stamp role metadata onto the scene texture entries so every consumer
        // (preview, OBJ, glTF) sees the same resolved role.
        for (const entry of entries) {
            const tex = textures[entry.textureIndex];
            if (!tex) continue;
            const decision = assignment.decisions.get(entry.textureIndex);
            if (decision && decision.role !== 'unknown') {
                tex.role = decision.role;
                tex.roleSource = decision.source;
            }
            if (entry.samplerName) tex.samplerName = entry.samplerName;
        }

        return assignment;
    }
}

/**
 * Choose the most trustworthy sampler name observed for a texture: the most
 * frequent non-empty name wins; ties break by first occurrence.
 */
function pickPreferredSamplerName(names: string[]): string {
    if (names.length === 0) return '';
    const counts = new Map<string, { count: number; first: number }>();
    names.forEach((name, i) => {
        const existing = counts.get(name);
        if (existing) existing.count++;
        else counts.set(name, { count: 1, first: i });
    });
    let best = names[0];
    let bestScore = -1;
    for (const [name, info] of counts) {
        // Prefer names carrying role keywords, then frequency, then earliest.
        const keywordBonus = /normal|albedo|diffuse|color|colour|rough|metal|orm|emiss|glow|ao|occl/i.test(name) ? 1000 : 0;
        const score = keywordBonus + info.count * 100 - info.first;
        if (score > bestScore) {
            bestScore = score;
            best = name;
        }
    }
    return best;
}
