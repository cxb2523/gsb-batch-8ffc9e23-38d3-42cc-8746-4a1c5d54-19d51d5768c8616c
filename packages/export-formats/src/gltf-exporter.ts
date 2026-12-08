/**
 * GLTFExporter — Converts a RipScene to glTF 2.0 JSON + binary (or single .glb).
 *
 * Maps captured vertex layouts to glTF accessors/bufferViews,
 * textures to glTF images/samplers, and shader-derived materials
 * to PBR metallic-roughness materials.
 *
 * Consistency and resource guarantees:
 *  - The same scene produces identical geometry/roles in GLB (single file)
 *    and glTF+.bin (separated) output — both share one build path.
 *  - A texture referenced by many materials/roles is written to the binary
 *    exactly once (deduplicated by scene texture index and by pixel content).
 *  - Shared vertex payloads (same typed-array view or byte-identical data)
 *    reuse one accessor instead of being rewritten per draw/primitive.
 *  - Textures whose pixels could not be read (CORS) keep their size/role
 *    metadata in `material.extras`; the material still exports fully.
 *  - Index faces referencing vertices outside the primitive's vertex count are
 *    dropped (via sanitizeIndexFaces) instead of producing out-of-range accessors.
 *  - All per-export caches are local to `export()`; repeated exports of the same
 *    scene are byte-stable and leave no growing state on the exporter instance.
 */

import type {
    RipScene,
    RipPrimitive,
    RipMaterial,
    RipTexture,
    TextureRole,
} from '@platform/webgl-ripper';
import { sanitizeIndexFaces, type IndexArray } from '@platform/webgl-ripper';

/* ---- glTF JSON types (subset) ---- */

interface GLTFRoot {
    asset: { version: string; generator: string };
    scene: number;
    scenes: { name: string; nodes: number[] }[];
    nodes: { name: string; mesh?: number; children?: number[]; translation?: number[]; rotation?: number[]; scale?: number[] }[];
    meshes: { name: string; primitives: GLTFPrimitiveJSON[] }[];
    accessors: GLTFAccessor[];
    bufferViews: GLTFBufferView[];
    buffers: { byteLength: number; uri?: string }[];
    materials: GLTFMaterialJSON[];
    textures?: { source: number; sampler?: number }[];
    images?: { uri?: string; bufferView?: number; mimeType?: string }[];
    samplers?: { magFilter: number; minFilter: number; wrapS: number; wrapT: number }[];
}

interface GLTFPrimitiveJSON {
    attributes: Record<string, number>;
    indices?: number;
    material?: number;
    mode?: number;
}

interface GLTFAccessor {
    bufferView: number;
    byteOffset: number;
    componentType: number;
    count: number;
    type: string;
    max?: number[];
    min?: number[];
}

interface GLTFBufferView {
    buffer: number;
    byteOffset: number;
    byteLength: number;
    target?: number;
    byteStride?: number;
}

interface GLTFTextureRoleMetadata {
    role: TextureRole;
    textureIndex: number;
    name: string;
    width: number;
    height: number;
    pixelAvailable: boolean;
    reason?: string;
}

interface GLTFMaterialJSON {
    name: string;
    pbrMetallicRoughness: {
        baseColorFactor?: number[];
        metallicFactor?: number;
        roughnessFactor?: number;
        baseColorTexture?: { index: number };
        metallicRoughnessTexture?: { index: number };
    };
    normalTexture?: { index: number };
    emissiveFactor?: number[];
    emissiveTexture?: { index: number };
    doubleSided?: boolean;
    alphaMode?: string;
    alphaCutoff?: number;
    extras?: {
        demonzRipper?: {
            textureRoles: GLTFTextureRoleMetadata[];
        };
        [key: string]: unknown;
    };
}

/* ---- Export result / stats ---- */

export interface GLTFExportOptions {
    /** Embed the binary buffer in a single GLB (default true). When false,
     *  the JSON references `scene.bin` and `result.binary` is written beside it. */
    embedBinary?: boolean;
    /** Deduplicate identical texture pixels and shared vertex payloads
     *  (default true). Set false for the naive per-reference write path used
     *  as a benchmark baseline. */
    deduplicate?: boolean;
}

export interface GLTFExportStats {
    deduplicated: boolean;
    /* Textures */
    textureRoleReferences: number;
    textureLinks: number;
    missingTextureReferences: number;
    uniqueTextureEntries: number;
    uniqueImages: number;
    /** Role references that reused an already-created glTF texture. */
    textureReferenceReuses: number;
    /** Distinct scene textures whose pixel content was already written. */
    textureContentReuses: number;
    textureBytesRequested: number;
    textureBytesWritten: number;
    /* Geometry / accessors */
    attributeRequests: number;
    attributePayloadsWritten: number;
    attributeReuseHits: number;
    geometryBytesRequested: number;
    geometryBytesWritten: number;
    /* Indices / safety */
    indicesDroppedFaces: number;
    indicesDroppedValues: number;
    degeneratePrimitives: number;
    invalidMaterialReferences: number;
    /* Output */
    jsonBytes: number;
    binaryBytes: number;
    glbBytes: number | null;
    accessorCount: number;
    bufferViewCount: number;
    materialCount: number;
    meshCount: number;
}

export interface GLTFExportResult {
    json: GLTFRoot;
    binary: ArrayBuffer;
    glb: ArrayBuffer | null;
    stats: GLTFExportStats;
}

/* ---- Per-export writer state ---- */

interface AccessorCacheEntry {
    accessorIndex: number;
    /** Kept for collision-safe content comparison. */
    data: Float32Array | Uint16Array | Uint32Array;
}

interface ImageCacheEntry {
    imageIndex: number;
    /** Pixel bytes kept for collision-safe content comparison. */
    bytes: Uint8Array;
}

/* ---- Exporter ---- */

export class GLTFExporter {
    /* State is reset on every export() so one long-lived exporter instance
       never accumulates buffers/caches across repeated exports. */
    private binaryChunks: ArrayBuffer[] = [];
    private currentByteOffset = 0;
    private deduplicate = true;

    private accessorByView = new Map<ArrayBufferView, number>();
    private accessorByContent = new Map<string, AccessorCacheEntry>();
    private textureBySceneIndex = new Map<number, number>();
    private imageByContent = new Map<string, ImageCacheEntry>();

    private stats: GLTFExportStats = this.emptyStats();

    private emptyStats(): GLTFExportStats {
        return {
            deduplicated: true,
            textureRoleReferences: 0,
            textureLinks: 0,
            missingTextureReferences: 0,
            uniqueTextureEntries: 0,
            uniqueImages: 0,
            textureReferenceReuses: 0,
            textureContentReuses: 0,
            textureBytesRequested: 0,
            textureBytesWritten: 0,
            attributeRequests: 0,
            attributePayloadsWritten: 0,
            attributeReuseHits: 0,
            geometryBytesRequested: 0,
            geometryBytesWritten: 0,
            indicesDroppedFaces: 0,
            indicesDroppedValues: 0,
            degeneratePrimitives: 0,
            invalidMaterialReferences: 0,
            jsonBytes: 0,
            binaryBytes: 0,
            glbBytes: null,
            accessorCount: 0,
            bufferViewCount: 0,
            materialCount: 0,
            meshCount: 0,
        };
    }

    export(scene: RipScene, options?: GLTFExportOptions): GLTFExportResult {
        // Reset all per-export state (no cross-export retention / memory growth).
        this.binaryChunks = [];
        this.currentByteOffset = 0;
        this.accessorByView.clear();
        this.accessorByContent.clear();
        this.textureBySceneIndex.clear();
        this.imageByContent.clear();
        this.uniqueTextureEntries.clear();
        this.deduplicate = options?.deduplicate ?? true;
        this.stats = this.emptyStats();
        this.stats.deduplicated = this.deduplicate;

        const gltf: GLTFRoot = {
            asset: { version: '2.0', generator: 'DemonZ Ripper GLTFExporter' },
            scene: 0,
            scenes: [{ name: scene.name, nodes: scene.nodes.map((_: unknown, i: number) => i) }],
            nodes: [],
            meshes: [],
            accessors: [],
            bufferViews: [],
            buffers: [],
            materials: [],
        };

        // Materials (and their texture payloads) first.
        for (const mat of scene.materials) {
            gltf.materials.push(this.buildMaterial(mat, scene.textures, gltf));
        }
        this.stats.materialCount = gltf.materials.length;

        // Meshes + primitives.
        for (let i = 0; i < scene.meshes.length; i++) {
            const mesh = scene.meshes[i];
            const gltfPrims: GLTFPrimitiveJSON[] = [];

            for (const prim of mesh.primitives) {
                const built = this.buildPrimitive(prim, gltf, scene);
                if (built) gltfPrims.push(built);
            }

            gltf.meshes.push({ name: mesh.name, primitives: gltfPrims });
        }
        this.stats.meshCount = gltf.meshes.length;

        // Nodes (guard mesh references against out-of-range indices).
        for (const node of scene.nodes) {
            const meshRef = node.meshIndex !== null && node.meshIndex >= 0 && node.meshIndex < scene.meshes.length
                ? node.meshIndex
                : undefined;
            gltf.nodes.push({
                name: node.name,
                mesh: meshRef,
                children: node.children.length > 0 ? node.children : undefined,
                translation: node.translation,
                rotation: node.rotation,
                scale: node.scale,
            });
        }

        // Finalize buffer.
        const totalBinary = this.concatBuffers(this.binaryChunks);
        gltf.buffers = [{ byteLength: totalBinary.byteLength }];
        this.stats.binaryBytes = totalBinary.byteLength;
        this.stats.accessorCount = gltf.accessors.length;
        this.stats.bufferViewCount = gltf.bufferViews.length;

        const embedBinary = options?.embedBinary ?? true;
        let glb: ArrayBuffer | null = null;

        if (embedBinary) {
            glb = this.buildGLB(gltf, totalBinary);
            this.stats.glbBytes = glb.byteLength;
        } else {
            gltf.buffers[0].uri = 'scene.bin';
        }

        // Measure serialized JSON size the same way the GLB chunk is encoded.
        this.stats.jsonBytes = new TextEncoder().encode(JSON.stringify(gltf)).byteLength;

        return { json: gltf, binary: totalBinary, glb, stats: { ...this.stats } };
    }

    /* ---- Primitive building ---- */

    private buildPrimitive(prim: RipPrimitive, gltf: GLTFRoot, scene: RipScene): GLTFPrimitiveJSON | null {
        const result: GLTFPrimitiveJSON = { attributes: {}, mode: prim.mode };

        // Positions (required) — compute min/max for bounding box.
        result.attributes['POSITION'] = this.addAccessor(
            gltf, prim.positions, 'VEC3', 5126 /* FLOAT */, 34962 /* ARRAY_BUFFER */, true,
        );

        // Optional attributes.
        if (prim.normals) {
            result.attributes['NORMAL'] = this.addAccessor(
                gltf, prim.normals, 'VEC3', 5126, 34962,
            );
        }
        if (prim.tangents) {
            result.attributes['TANGENT'] = this.addAccessor(
                gltf, prim.tangents, 'VEC4', 5126, 34962,
            );
        }
        if (prim.uvs) {
            result.attributes['TEXCOORD_0'] = this.addAccessor(
                gltf, prim.uvs, 'VEC2', 5126, 34962,
            );
        }
        if (prim.uvs2) {
            result.attributes['TEXCOORD_1'] = this.addAccessor(
                gltf, prim.uvs2, 'VEC2', 5126, 34962,
            );
        }
        if (prim.colors) {
            result.attributes['COLOR_0'] = this.addAccessor(
                gltf, prim.colors, 'VEC4', 5126, 34962,
            );
        }
        if (prim.jointIndices) {
            result.attributes['JOINTS_0'] = this.addAccessor(
                gltf, prim.jointIndices, 'VEC4', 5123 /* UNSIGNED_SHORT */, 34962,
            );
        }
        if (prim.jointWeights) {
            result.attributes['WEIGHTS_0'] = this.addAccessor(
                gltf, prim.jointWeights, 'VEC4', 5126, 34962,
            );
        }

        // Indices — validate against THIS primitive's vertex count and drop
        // faces that reference out-of-range vertices.
        if (prim.indices) {
            const vertexCount = prim.vertexCount > 0
                ? prim.vertexCount
                : Math.floor(prim.positions.length / 3);

            const sanitized = sanitizeIndexFaces(prim.indices as IndexArray, vertexCount, prim.mode);
            this.stats.indicesDroppedFaces += sanitized.droppedFaces;
            this.stats.indicesDroppedValues += sanitized.droppedIndices;

            let safeIndices: IndexArray;
            if (sanitized.indices) {
                safeIndices = sanitized.indices;
                result.mode = sanitized.mode;
            } else {
                // Every face was invalid: keep the primitive structurally valid
                // with one degenerate triangle referencing vertex 0 (zero-area,
                // renders nothing) instead of emitting an out-of-range accessor.
                safeIndices = prim.indices instanceof Uint32Array
                    ? new Uint32Array([0, 0, 0])
                    : new Uint16Array([0, 0, 0]);
                result.mode = 4; // TRIANGLES
                this.stats.degeneratePrimitives++;
            }

            const componentType = safeIndices instanceof Uint16Array ? 5123 : 5125;
            result.indices = this.addAccessor(
                gltf, safeIndices, 'SCALAR', componentType, 34963 /* ELEMENT_ARRAY_BUFFER */,
            );
        }

        // Material reference (bounds-checked).
        if (prim.materialIndex >= 0 && prim.materialIndex < scene.materials.length) {
            result.material = prim.materialIndex;
        } else {
            this.stats.invalidMaterialReferences++;
        }

        return result;
    }

    private addAccessor(
        gltf: GLTFRoot,
        data: Float32Array | Uint16Array | Uint32Array,
        type: string,
        componentType: number,
        target: number,
        computeMinMax = false,
    ): number {
        this.stats.attributeRequests++;
        this.stats.geometryBytesRequested += data.byteLength;

        // ---- Dedup lookup (shared view reference or identical content) ----
        if (this.deduplicate) {
            const byView = this.accessorByView.get(data);
            if (byView !== undefined) {
                this.stats.attributeReuseHits++;
                return byView;
            }

            const contentKey = this.accessorContentKey(data, type, componentType);
            const existing = this.accessorByContent.get(contentKey);
            if (existing && this.arraysEqual(data, existing.data)) {
                this.accessorByView.set(data, existing.accessorIndex);
                this.stats.attributeReuseHits++;
                return existing.accessorIndex;
            }
        }

        // ---- Write payload (4-byte aligned) ----
        const byteOffset = this.currentByteOffset;
        const byteLength = data.byteLength;

        const padding = (4 - (byteLength % 4)) % 4;
        const paddedBuffer = new ArrayBuffer(byteLength + padding);
        new Uint8Array(paddedBuffer).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
        this.binaryChunks.push(paddedBuffer);
        this.currentByteOffset += paddedBuffer.byteLength;

        const bufferViewIndex = gltf.bufferViews.length;
        gltf.bufferViews.push({
            buffer: 0,
            byteOffset,
            byteLength,
            target,
        });

        const componentsPerElement = this.typeToComponents(type);
        const bytesPerComponent = this.componentTypeToBytes(componentType);
        const elementSize = componentsPerElement * bytesPerComponent;
        if (elementSize === 0) {
            throw new Error(`Invalid accessor: type=${type}, componentType=${componentType}`);
        }
        const count = Math.floor(byteLength / elementSize);
        if (count <= 0) {
            throw new Error(`Accessor has zero elements: byteLength=${byteLength}, elementSize=${elementSize}`);
        }

        const accessor: GLTFAccessor = {
            bufferView: bufferViewIndex,
            byteOffset: 0,
            componentType,
            count,
            type,
        };

        // Compute min/max (required for POSITION, useful for validation).
        if (computeMinMax && data instanceof Float32Array && componentsPerElement > 0) {
            const min = new Array(componentsPerElement).fill(Infinity);
            const max = new Array(componentsPerElement).fill(-Infinity);

            for (let i = 0; i < count; i++) {
                for (let c = 0; c < componentsPerElement; c++) {
                    const val = data[i * componentsPerElement + c];
                    if (val < min[c]) min[c] = val;
                    if (val > max[c]) max[c] = val;
                }
            }

            const isFinite = (v: number) => Number.isFinite(v);
            if (min.every(isFinite) && max.every(isFinite)) {
                accessor.min = min;
                accessor.max = max;
            }
        }

        const accessorIndex = gltf.accessors.length;
        gltf.accessors.push(accessor);

        this.stats.attributePayloadsWritten++;
        this.stats.geometryBytesWritten += byteLength;

        if (this.deduplicate) {
            this.accessorByView.set(data, accessorIndex);
            const key = this.accessorContentKey(data, type, componentType);
            // Hash collisions are resolved by the arraysEqual guard above; on
            // a verified-equal content key we store under the primary key.
            if (!this.accessorByContent.has(key)) {
                this.accessorByContent.set(key, { accessorIndex, data });
            } else {
                // Extremely unlikely collision with different content: keep a
                // unique key so this payload is still cached for its own views.
                let suffix = 1;
                let uniqueKey = `${key}#${suffix}`;
                while (this.accessorByContent.has(uniqueKey)) {
                    suffix++;
                    uniqueKey = `${key}#${suffix}`;
                }
                this.accessorByContent.set(uniqueKey, { accessorIndex, data });
            }
        }

        return accessorIndex;
    }

    private accessorContentKey(
        data: Float32Array | Uint16Array | Uint32Array,
        type: string,
        componentType: number,
    ): string {
        const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        return `${type}:${componentType}:${data.byteLength}:${GLTFExporter.fnv1a(bytes)}`;
    }

    private arraysEqual(
        a: Float32Array | Uint16Array | Uint32Array,
        b: Float32Array | Uint16Array | Uint32Array,
    ): boolean {
        if (a.length !== b.length || a.constructor !== b.constructor) return false;
        for (let i = 0; i < a.length; i++) {
            if (a[i] !== b[i]) return false;
        }
        return true;
    }

    /* ---- Material building ---- */

    private buildMaterial(
        mat: RipMaterial,
        textures: RipTexture[],
        gltf: GLTFRoot,
    ): GLTFMaterialJSON {
        // Ensure texture arrays exist.
        if (!gltf.textures) gltf.textures = [];
        if (!gltf.images) gltf.images = [];
        if (!gltf.samplers) {
            gltf.samplers = [{
                magFilter: 9729, /* LINEAR */
                minFilter: 9987, /* LINEAR_MIPMAP_LINEAR */
                wrapS: 10497,    /* REPEAT */
                wrapT: 10497,
            }];
        }

        const result: GLTFMaterialJSON = {
            name: mat.name,
            pbrMetallicRoughness: {
                baseColorFactor: [...mat.baseColor],
                metallicFactor: mat.metallic,
                roughnessFactor: mat.roughness,
            },
            doubleSided: mat.doubleSided,
            alphaMode: mat.alphaMode,
            extras: { demonzRipper: { textureRoles: [] } },
        };

        if (mat.alphaMode === 'MASK' && mat.alphaCutoff !== 0.5) {
            result.alphaCutoff = mat.alphaCutoff;
        }

        // Link each role slot through the dedup-aware texture writer. Missing
        // pixels do not invalidate the material: role/size metadata is recorded
        // in extras and the PBR factors remain intact.
        this.linkRoleTexture(gltf, result, textures, 'albedo', mat.albedoTextureIndex, (texIdx) => {
            result.pbrMetallicRoughness.baseColorTexture = { index: texIdx };
        });
        this.linkRoleTexture(gltf, result, textures, 'metallicRoughness', mat.metallicRoughnessTextureIndex, (texIdx) => {
            result.pbrMetallicRoughness.metallicRoughnessTexture = { index: texIdx };
        });
        this.linkRoleTexture(gltf, result, textures, 'normal', mat.normalTextureIndex, (texIdx) => {
            result.normalTexture = { index: texIdx };
        });
        this.linkRoleTexture(gltf, result, textures, 'emissive', mat.emissiveTextureIndex, (texIdx) => {
            result.emissiveTexture = { index: texIdx };
        });

        // Emit emissive factor if any channel is non-zero (with or without texture).
        if (mat.emissive[0] > 0 || mat.emissive[1] > 0 || mat.emissive[2] > 0) {
            result.emissiveFactor = [...mat.emissive];
        }

        return result;
    }

    /**
     * Resolve one material→role→texture reference. Handles index validation,
     * pixel-missing metadata preservation, and dedup writes.
     */
    private linkRoleTexture(
        gltf: GLTFRoot,
        material: GLTFMaterialJSON,
        textures: RipTexture[],
        role: TextureRole,
        textureIndex: number | null,
        apply: (gltfTextureIndex: number) => void,
    ): void {
        if (textureIndex === null || textureIndex < 0 || textureIndex >= textures.length) return;

        this.stats.textureRoleReferences++;
        const tex = textures[textureIndex];
        this.countUniqueTextureEntry(textureIndex);
        const metadata: GLTFTextureRoleMetadata = {
            role,
            textureIndex,
            name: tex?.name ?? `Texture_${textureIndex}`,
            width: tex?.width ?? 0,
            height: tex?.height ?? 0,
            pixelAvailable: !!tex?.data && tex.data.byteLength > 0,
        };

        if (!tex || !tex.data || tex.data.byteLength === 0) {
            // CORS-blocked / readback-failed texture: skip pixel bytes but keep
            // the role + dimensions so the material's intent survives export.
            this.stats.missingTextureReferences++;
            metadata.reason = 'pixel data unavailable (cross-origin readback blocked or capture failed)';
            material.extras!.demonzRipper!.textureRoles.push(metadata);
            return;
        }

        const texIdx = this.addTextureToGLTF(gltf, tex, textureIndex);
        if (texIdx >= 0) {
            this.stats.textureLinks++;
            apply(texIdx);
            material.extras!.demonzRipper!.textureRoles.push(metadata);
        } else {
            this.stats.missingTextureReferences++;
            metadata.reason = 'texture writer rejected payload';
            material.extras!.demonzRipper!.textureRoles.push(metadata);
        }
    }

    private uniqueTextureEntries = new Set<number>();

    private countUniqueTextureEntry(index: number): void {
        if (this.uniqueTextureEntries.has(index)) return;
        this.uniqueTextureEntries.add(index);
        this.stats.uniqueTextureEntries = this.uniqueTextureEntries.size;
    }

    private addTextureToGLTF(gltf: GLTFRoot, ripTex: RipTexture, sceneTextureIndex: number): number {
        if (!ripTex.data || ripTex.data.byteLength === 0) return -1;

        this.stats.textureBytesRequested += ripTex.data.byteLength;

        // Same scene texture referenced by multiple materials/roles → reuse the
        // single glTF texture (and its image/buffer bytes).
        if (this.deduplicate) {
            const cachedTexture = this.textureBySceneIndex.get(sceneTextureIndex);
            if (cachedTexture !== undefined) {
                this.stats.textureReferenceReuses++;
                return cachedTexture;
            }
        }

        // Content dedup: byte-identical payloads (e.g. the same image captured
        // under two texture IDs) share one image/bufferView write. The FNV key
        // is only a fast index; a hash hit is verified byte-for-byte so a
        // collision can never merge two different textures.
        let imageIndex: number;
        if (this.deduplicate) {
            const bytesView = new Uint8Array(ripTex.data);
            const contentKey = `img:${ripTex.mimeType}:${ripTex.data.byteLength}:${GLTFExporter.fnv1a(bytesView)}`;
            const cachedImage = this.imageByContent.get(contentKey);
            if (cachedImage && GLTFExporter.bytesEqual(bytesView, cachedImage.bytes)) {
                imageIndex = cachedImage.imageIndex;
                this.stats.textureContentReuses++;
            } else {
                imageIndex = this.writeTexturePayload(gltf, ripTex);
                let cacheKey = contentKey;
                if (cachedImage) {
                    // Hash collision with different content: store under a unique key.
                    let suffix = 1;
                    cacheKey = `${contentKey}#${suffix}`;
                    while (this.imageByContent.has(cacheKey)) {
                        suffix++;
                        cacheKey = `${contentKey}#${suffix}`;
                    }
                }
                this.imageByContent.set(cacheKey, { imageIndex, bytes: bytesView });
                this.stats.uniqueImages++;
                this.stats.textureBytesWritten += ripTex.data.byteLength;
            }
        } else {
            imageIndex = this.writeTexturePayload(gltf, ripTex);
            this.stats.uniqueImages++;
            this.stats.textureBytesWritten += ripTex.data.byteLength;
        }

        const texIndex = gltf.textures!.length;
        gltf.textures!.push({
            source: imageIndex,
            sampler: 0,
        });

        if (this.deduplicate) {
            this.textureBySceneIndex.set(sceneTextureIndex, texIndex);
        }
        return texIndex;
    }

    /** Append one texture payload (4-byte aligned) and its image/bufferView. */
    private writeTexturePayload(gltf: GLTFRoot, ripTex: RipTexture): number {
        const imageByteOffset = this.currentByteOffset;
        const imageData = ripTex.data;
        const padding = (4 - (imageData.byteLength % 4)) % 4;
        const paddedBuffer = new ArrayBuffer(imageData.byteLength + padding);
        new Uint8Array(paddedBuffer).set(new Uint8Array(imageData));
        this.binaryChunks.push(paddedBuffer);
        this.currentByteOffset += paddedBuffer.byteLength;

        const imageBufferViewIndex = gltf.bufferViews.length;
        gltf.bufferViews.push({
            buffer: 0,
            byteOffset: imageByteOffset,
            byteLength: imageData.byteLength,
        });

        const imageIndex = gltf.images!.length;
        gltf.images!.push({
            bufferView: imageBufferViewIndex,
            mimeType: ripTex.mimeType,
        });
        return imageIndex;
    }

    /* ---- GLB packing ---- */

    private buildGLB(gltf: GLTFRoot, binary: ArrayBuffer): ArrayBuffer {
        const jsonStr = JSON.stringify(gltf);
        const jsonBytes = new TextEncoder().encode(jsonStr);

        // Pad JSON to 4-byte alignment
        const jsonPadding = (4 - (jsonBytes.byteLength % 4)) % 4;
        const jsonChunkLength = jsonBytes.byteLength + jsonPadding;

        // Pad binary to 4-byte alignment
        const binPadding = (4 - (binary.byteLength % 4)) % 4;
        const binChunkLength = binary.byteLength + binPadding;

        // GLB header (12) + JSON chunk header (8) + JSON + optional BIN chunk
        const hasBin = binary.byteLength > 0;
        const totalLength = 12 + 8 + jsonChunkLength + (hasBin ? (8 + binChunkLength) : 0);
        const glb = new ArrayBuffer(totalLength);
        const view = new DataView(glb);
        const bytes = new Uint8Array(glb);

        // GLB header
        view.setUint32(0, 0x46546C67, true); // magic: "glTF"
        view.setUint32(4, 2, true);           // version: 2
        view.setUint32(8, totalLength, true);  // total length

        // JSON chunk
        view.setUint32(12, jsonChunkLength, true);       // chunk length
        view.setUint32(16, 0x4E4F534A, true);            // chunk type: "JSON"
        bytes.set(jsonBytes, 20);
        // Pad with spaces (0x20)
        for (let i = 0; i < jsonPadding; i++) bytes[20 + jsonBytes.byteLength + i] = 0x20;

        // BIN chunk (only if there's binary data)
        if (hasBin) {
            const binOffset = 20 + jsonChunkLength;
            view.setUint32(binOffset, binChunkLength, true);  // chunk length
            view.setUint32(binOffset + 4, 0x004E4942, true);  // chunk type: "BIN\0"
            bytes.set(new Uint8Array(binary), binOffset + 8);
            // Pad with zeros
            for (let i = 0; i < binPadding; i++) bytes[binOffset + 8 + binary.byteLength + i] = 0;
        }

        return glb;
    }

    /* ---- Helpers ---- */

    private concatBuffers(buffers: ArrayBuffer[]): ArrayBuffer {
        let totalLength = 0;
        for (const b of buffers) totalLength += b.byteLength;

        const result = new ArrayBuffer(totalLength);
        const view = new Uint8Array(result);
        let offset = 0;
        for (const b of buffers) {
            view.set(new Uint8Array(b), offset);
            offset += b.byteLength;
        }
        return result;
    }

    /** FNV-1a 32-bit hash — fast, zero-dependency dedup key. */
    private static fnv1a(data: Uint8Array): number {
        let hash = 0x811c9dc5; // FNV offset basis
        for (let i = 0; i < data.length; i++) {
            hash ^= data[i];
            hash = (hash * 0x01000193) >>> 0; // FNV prime, keep as uint32
        }
        return hash >>> 0;
    }

    /** Byte-wise equality for collision-safe content dedup. */
    private static bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
        if (a.length !== b.length) return false;
        for (let i = 0; i < a.length; i++) {
            if (a[i] !== b[i]) return false;
        }
        return true;
    }

    private typeToComponents(type: string): number {
        switch (type) {
            case 'SCALAR': return 1;
            case 'VEC2': return 2;
            case 'VEC3': return 3;
            case 'VEC4': return 4;
            case 'MAT2': return 4;
            case 'MAT3': return 9;
            case 'MAT4': return 16;
            default: return 1;
        }
    }

    private componentTypeToBytes(componentType: number): number {
        switch (componentType) {
            case 5120: return 1;  // BYTE
            case 5121: return 1;  // UNSIGNED_BYTE
            case 5122: return 2;  // SHORT
            case 5123: return 2;  // UNSIGNED_SHORT
            case 5125: return 4;  // UNSIGNED_INT
            case 5126: return 4;  // FLOAT
            default: return 4;
        }
    }
}
