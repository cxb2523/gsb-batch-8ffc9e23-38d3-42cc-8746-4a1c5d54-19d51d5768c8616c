import { getMaxMipmapCount } from "../../util/getMaxMipmapLevel";
import type { Context } from "../Context"
import type { FrameStageFormat, PropertyFormat } from "../Format";

/**
 * @description Enum representing the current texture usage.
 * TEXTURE USAGE
 */
type CURRENT_TEXTURE_USAGE = 'NONE' | 'STORAGE_BINDING' | 'RENDER_ATTACHMENT' | 'TEXTURE_BINDING';

/**
 * @description
 * @param format 
 * @returns 
 */
const getBytePerTexel = (format: GPUTextureFormat): number => {
    switch (format) {
        case 'r8unorm':
        case 'r8snorm':
        case 'r8uint':
        case 'r8sint':
            {
                return 1;
            }
        case 'r16uint':
        case 'r16sint':
        case 'r16float':
        case 'rg8unorm':
        case 'rg8snorm':
        case 'rg8uint':
        case 'rg8sint':
            {
                return 2;
            }
        case 'r32uint':
        case 'r32sint':
        case 'r32float':
        case 'rg16uint':
        case 'rg16sint':
        case 'rg16float':
        case 'rgba8unorm':
        case 'rgba8unorm-srgb':
        case 'rgba8snorm':
        case 'rgba8uint':
        case 'rgba8sint':
        case 'bgra8unorm':
        case 'bgra8unorm-srgb':
            {
                return 4;
            }
        case 'rg32uint':
        case 'rg32sint':
        case 'rg32float':
        case 'rgba16uint':
        case 'rgba16sint':
        case 'rgba16float':
            {
                return 8;
            }
        case 'rgba32uint':
        case 'rgba32sint':
        case 'rgba32float':
            {
                return 16;
            }
        case 'depth16unorm':
            {
                return 2;
            }
        case 'depth24plus':
            {
                return 4;
            }
        case 'depth32float':
            {
                return 4;
            }
        case 'depth24plus-stencil8':
            {
                return 4;
            }
        case 'depth32float-stencil8':
            {
                return 8;
            }
        case 'bc1-rgba-unorm':
        case 'bc1-rgba-unorm-srgb':
            {
                return 8;
            }
        case 'bc2-rgba-unorm':
        case 'bc2-rgba-unorm-srgb':
        case 'bc3-rgba-unorm':
        case 'bc3-rgba-unorm-srgb':
        case 'bc5-rg-unorm':
        case 'bc5-rg-snorm':
        case 'bc6h-rgb-ufloat':
        case 'bc6h-rgb-float':
        case 'bc7-rgba-unorm':
        case 'bc7-rgba-unorm-srgb':
            {
                return 16;
            }
        default:
            throw new Error(`Unsupported GPUTextureFormat: ${format}`);
    }
};

/**
 * @param {PropertyFormat} propertyFormat 
 * @returns 
 */
const getTextureViewDimension = (propertyFormat: PropertyFormat): GPUTextureViewDimension => {
    switch (propertyFormat) {
        case 'texture1D':
            return '1d';
        case 'texture2D':
            return '2d';
        case 'texture2DArray':
            return '2d-array';
        case 'textureCube':
            return 'cube';
        case 'texutre3D':
            return '3d'
        case 'textureCubeArray':
            return 'cube-array';
        case 'textureStorage2D':
            return "2d";
        default:
            console.warn(`[W][getTextureViewDimension] unspported texture property format: ${propertyFormat}`);
            return '2d';
    }
};

/**
 * @param propertyFormat 
 * @returns 
 */
const getTextureDimension = (propertyFormat: PropertyFormat): GPUTextureDimension => {
    switch (propertyFormat) {
        case 'texture1D':
            return '1d';
        case 'texture2D':
            return '2d';
        case 'texture2DArray':
            return '2d';
        case 'textureCube':
            return '2d';
        case 'texutre3D':
            return '3d'
        case 'textureCubeArray':
            return '2d';
        case 'textureStorage2D':
            return "2d";
        default:
            console.warn(`[W][getTextureDimension] unspported texture property format: ${propertyFormat}`);
            return '2d';
    }
};

/**
 * @param width 
 * @param height 
 * @param textureFormat 
 * @returns 
 */
const getTexelCopyBufferLayout = (width: number, height: number, textureFormat: GPUTextureFormat): GPUTexelCopyBufferLayout => {
    const layout: GPUTexelCopyBufferLayout = {};
    switch (textureFormat) {
        case 'r8uint':
        case 'r8unorm':
        case 'r8snorm':
        case 'r8sint':
        case 'stencil8':
            {
                layout.bytesPerRow = width;
                layout.rowsPerImage = height;
                break;
            }
        case 'rg8unorm':
        case 'rg8sint':
        case 'r16float':
        case 'r16uint':
        case 'depth16unorm':
        case 'r16sint':
        case 'rg8snorm':
        case 'rg8uint':
        case 'r16unorm':
        case 'r16snorm':
            {
                layout.bytesPerRow = width * 2;
                layout.rowsPerImage = height;
                break;
            }
        case 'rgba8unorm':
        case 'rgba8snorm':
        case 'r32uint':
        case 'r32float':
        case 'r32sint':
        case 'rg32float':
        case 'rg32uint':
        case 'rg32sint':
        case 'rgb10a2unorm':
        case 'rg11b10ufloat':
        case 'depth24plus':
        case 'depth24plus-stencil8':
        case 'depth32float':
        case 'rg16uint':
        case 'rg16float':
        case 'rg16sint':
        case 'rgba16float':
        case 'rgba8unorm-srgb':
        case 'rgba8sint':
        case 'bgra8unorm-srgb':
        case 'rgb10a2uint':
        case 'rgb9e5ufloat':
        case 'eac-r11unorm':
        case 'eac-r11snorm':
        case 'rg16snorm':
        case 'rg16unorm':
            {
                layout.bytesPerRow = width * 4;
                layout.rowsPerImage = height;
                break;
            }
        case 'depth32float-stencil8':
            {
                layout.bytesPerRow = width * 5;
                layout.rowsPerImage = height;
                break;
            }
        case 'rgba16uint':
        case 'rgba16sint':
        case 'eac-rg11unorm':
        case 'eac-rg11snorm':
        case 'rgba16unorm':
        case 'rgba16snorm':
            {
                layout.bytesPerRow = width * 8;
                layout.rowsPerImage = height;
                break;
            }
        case 'rgba32float':
        case 'rgba32uint':
        case 'rgba32sint':
            {
                layout.bytesPerRow = width * 16;
                layout.rowsPerImage = height;
                break;
            }
        case 'bc1-rgba-unorm':
        case 'bc1-rgba-unorm-srgb':
        case 'bc2-rgba-unorm':
        case 'bc2-rgba-unorm-srgb':
        case 'bc3-rgba-unorm':
        case 'bc3-rgba-unorm-srgb':
        case 'bc4-r-snorm':
        case 'bc4-r-unorm':
        case 'bc5-rg-snorm':
        case 'bc5-rg-unorm':
        case 'etc2-rgb8a1unorm':
        case 'etc2-rgb8a1unorm-srgb':
        case 'etc2-rgb8unorm':
        case 'etc2-rgb8unorm-srgb':
        case 'etc2-rgba8unorm':
        case 'etc2-rgba8unorm-srgb':
            {
                layout.bytesPerRow = width / 4 * 8;
                layout.rowsPerImage = height / 4;
                break;
            }
        case 'bc6h-rgb-float':
        case 'bc6h-rgb-ufloat':
        case 'bc7-rgba-unorm':
        case 'bc7-rgba-unorm-srgb':
            {
                layout.bytesPerRow = width / 4 * 16;
                layout.rowsPerImage = height / 4;
                break;
            }
        case 'astc-4x4-unorm':
        case 'astc-4x4-unorm-srgb':
        case 'astc-10x10-unorm':
        case 'astc-10x10-unorm-srgb':
        case 'astc-10x5-unorm':
        case 'astc-10x5-unorm-srgb':
        case 'astc-10x6-unorm':
        case 'astc-10x6-unorm-srgb':
        case 'astc-10x8-unorm':
        case 'astc-10x8-unorm-srgb':
        case 'astc-12x10-unorm':
        case 'astc-12x10-unorm-srgb':
        case 'astc-12x12-unorm':
        case 'astc-12x12-unorm-srgb':
            {
                throw new Error("[E][getTexelCopyBufferLayout] unsupport astc format in PC platform.");
            }
        default:
            {
                throw new Error(`[E][getTexelCopyBufferLayout] unsupport texture format: ${textureFormat}`);
            }
    }
    return layout;
};

/**
 * @class BaseTexture
 * @todo 
 * support multi usage:
 * - texture.UsedAsRenderAttachment(); provide texture render view, set base mip = 0, mip count = 1
 * - texture.UsedAsStorage(); provide texture storage read/write view, set base mip = 0 . 1 .. N, and mip count =1 in each mip level
 * - texture.UsedAsBinding(); provide texture bingindg view, set base mip = 0, mip count = maxMipLevel;
 */
abstract class BaseTexture {
    /**
     * 
     */
    private id: number;

    /**
     * 
     */
    protected textureUsageFlags: GPUTextureUsageFlags;

    /**
     * 
     */
    protected context: Context;

    /**
     * 
     */
    protected texture: GPUTexture | undefined;

    /**
     * @description the currently selected mip level used by the storage binding role.
     *  This cursor is owned by the texture instance itself, so alternating
     *  between several textures never crosses wires.
     */
    protected mipCurosr: number = 0;

    /**
     *
     */
    protected mipmapCount: number = 1;

    /**
     *
     */
    protected maxMipmapCount: number = 1;

    /**
     * @description the mip level that was written most recently, either by a render
     *  pass (level 0) or by a storage write through the cursor.
     */
    protected lastWrittenMipLevel: number = 0;

    /**
     * @description the level that sampling currently reads. It advances to the newest
     *  fully-uploaded level only after the upload settles, so a half-written upload is
     *  never sampled.
     */
    protected sampledMipLevel: number = 0;

    /**
     * @description bumped whenever the underlying gpu texture or any of its cached
     *  views change. Lets build-time bind group / render bundle caches detect a
     *  stale view and rebuild on the very first frame after a role switch.
     */
    protected viewVersion: number = 0;

    /**
     * @description set once destroy() runs. All further resource access is rejected.
     */
    protected destroyed: boolean = false;

    /**
     * @description number of asynchronous mip uploads that have not settled yet.
     */
    protected pendingUploadCount: number = 0;

    /**
     * @description waiters resolved when the last pending upload settles.
     */
    private pendingUploadWaiters: Array<() => void> = [];

    /**
     * @description rejects a pending upload wait when the texture is destroyed.
     */
    private pendingUploadRejecters: Array<(e: Error) => void> = [];

    /**
     * @description per-level sampling views created on demand by getMipView().
     */
    protected mipViews: Map<number, GPUTextureView> = new Map();

    /**
     *
     */
    protected extent3d: GPUExtent3D;

    /**
     * 
     */
    protected textureFormat: GPUTextureFormat;

    /**
     * 
     */
    protected width: number;

    /**
     * 
     */
    protected height: number;

    /**
     * 
     */
    protected depthOrArrayLayers: number;

    /**
     * 
     */
    protected propertyFormat: PropertyFormat;

    /**
     * enable if texture flag contain texture_binding
     */
    protected textureBindingView?: GPUTextureView;

    /**
     * enable if texture flag contain storage_binding
     */
    protected storageBindingView?: GPUTextureView[];

    /**
     * enable if texture flag contain render attachemnt
     */
    protected renderAttachmentView?: GPUTextureView;

    /**
     * default is NONE;
     */
    protected selectedUsage: CURRENT_TEXTURE_USAGE = 'NONE';

    /**
     * @param opts 
     */
    constructor(
        opts: {
            id: number,
            context: Context,
            width: number,
            height: number,
            propertyFormat: PropertyFormat,
            textureUsageFlags: number,
            textureFormat?: GPUTextureFormat,
            depthOrArrayLayers?: number,
            mipmapCount?: number
        }
    ) {
        this.id = opts.id;
        this.context = opts.context;
        this.width = opts.width;
        this.height = opts.height;
        if (this.width === 0 || this.height === 0) {
            throw new Error(`[E][Texture] texture parameter error, not support width or height equals 0, please check. texture id:${this.id}`);
        }
        this.depthOrArrayLayers = opts.depthOrArrayLayers || 1;
        this.textureUsageFlags = opts.textureUsageFlags;
        this.extent3d = [opts.width, opts.height, this.depthOrArrayLayers];
        this.textureFormat = opts.textureFormat || this.context.getPreferredTextureFormat();
        this.propertyFormat = opts.propertyFormat;
        this.maxMipmapCount = getMaxMipmapCount(...this.extent3d);
        if (this.isDetphTexture()) {
            this.mipmapCount = 1;
            this.textureUsageFlags |= GPUTextureUsage.RENDER_ATTACHMENT;
        } else {
            this.mipmapCount = opts.mipmapCount || this.maxMipmapCount;
        }
    }

    /**
     * @description the mip level that should be sampled / read next.
     *  It always mirrors the last written level so sampling observes fresh data.
     */
    get CurrentMipLevel(): number {
        return this.lastWrittenMipLevel;
    }

    /**
     * @description number of mip levels actually allocated for this texture.
     */
    get MipLevelCount(): number {
        return this.mipmapCount;
    }

    /**
     * @description version of the current texture/view set, used by build cache.
     */
    get ViewVersion(): number {
        return this.viewVersion;
    }

    /**
     * @description true after destroy() has been invoked.
     */
    get IsDestroyed(): boolean {
        return this.destroyed;
    }

    /**
     * @description true while any asynchronous mip upload is still in flight.
     */
    get HasPendingUpload(): boolean {
        return this.pendingUploadCount > 0;
    }

    /**
     * @description
     *  return texture extends.width
     */
    get Width() {
        return this.width;
    }

    /**
     * @description
     *  return texture extends.height
     */
    get Height() {
        return this.height;
    }

    /**
     * @description
     *  return texture extends.depthOrArrayLayers
     */
    get DepthOrArrayLayers() {
        return this.depthOrArrayLayers;
    }

    /**
     * @description 
     *  return assigned mipmapcount
     */
    get MipmapCount() {
        return this.mipmapCount;
    }

    /**
     * @description
     *  return maximum mipmap level count.
     */
    get MaxMipmapCount() {
        return this.maxMipmapCount;
    }

    /**
     * 
     * @returns 
     */
    getPropertyFormat = () => {
        return this.propertyFormat;
    }

    /**
     * 
     * @returns 
     */
    getID = (): number => {
        return this.id;
    }

    /**
     * 
     * @returns 
     */
    getTextureFormat = (): GPUTextureFormat => {
        return this.textureFormat;
    }

    /**
    * depth texture default 
    */
    isDetphTexture = () => {
        return this.textureFormat === 'depth16unorm' ||
            this.textureFormat === 'depth24plus' ||
            this.textureFormat === 'depth24plus-stencil8' ||
            this.textureFormat == 'depth32float' ||
            this.textureFormat == 'depth32float-stencil8';
    }

    /**
     * 
     * @returns 
     */
    isStencilTexture = () => {
        return this.textureFormat === 'stencil8' ||
            this.textureFormat === 'depth24plus-stencil8' ||
            this.textureFormat == 'depth32float-stencil8';
    }

    /**
     * @description
     * @returns 
     */
    getTextureViewDimension = () => {
        return getTextureViewDimension(this.propertyFormat);
    }

    /**
     * @description
     * @returns 
     */
    getBytePerTexel = () => {
        return getBytePerTexel(this.textureFormat);
    }

    /**
     * @description
     * @returns 
     */
    getTextureDimension = () => {
        return getTextureDimension(this.propertyFormat);
    }

    /**
     * @description
     * @returns 
     */
    getTexelCopyBufferLayout = (w?: number, h?: number) => {
        return getTexelCopyBufferLayout(w || this.width, h || this.height, this.textureFormat);
    }

    /**
     * @description
     *  cursor to next view. Stops at the last level instead of wrapping silently,
     *  so an out-of-range request can never alias another mip level.
     * @returns the mip level the cursor now points at.
     */
    nextCursor = (): number => {
        if (this.mipCurosr + 1 >= this.mipmapCount) {
            throw new RangeError(`[E][BaseTexture][nextCursor] texture id:${this.id} mip ${
                this.mipCurosr + 1} exceeds actual mipmap count ${this.mipmapCount}.`);
        }
        this.mipCurosr += 1;
        return this.mipCurosr;
    }

    /**
     * @description move the storage-binding cursor to an absolute mip level.
     *  Never wraps: an out-of-range level is rejected explicitly.
     * @param absCursor the requested mip level.
     * @returns the mip level the cursor now points at.
     */
    cursor = (absCursor: number): number => {
        this.assertMipLevel(absCursor);
        this.mipCurosr = absCursor;
        // The storage-binding view is cached per level; moving the cursor changes which
        // view the next build binds, so invalidate cached bind groups / bundles now.
        this.viewVersion += 1;
        return this.mipCurosr;
    }

    /**
     * @description current storage-binding cursor.
     */
    getCursor = (): number => {
        return this.mipCurosr;
    }

    /**
     * @description mark `level` as the most recently written mip level. Sampling will
     *  then read this level, and the cursor is aligned to it so a later storage write
     *  continues from the same place.
     * @param level the written mip level.
     */
    markMipLevelWritten = (level: number): void => {
        this.assertMipLevel(level);
        this.lastWrittenMipLevel = level;
        this.mipCurosr = level;
        // A synchronous render/storage write completes before the next sample, so
        // sampling may switch to it immediately.
        this.sampledMipLevel = level;
        this.viewVersion += 1;
    }

    /**
     * @description assert a mip level is inside the texture's actual level range.
     * @param level the level to validate.
     */
    assertMipLevel = (level: number): void => {
        if (!Number.isInteger(level) || level < 0 || level >= this.mipmapCount) {
            throw new RangeError(`[E][BaseTexture] texture id:${this.id} requested mip level ${level} is out of range [0, ${
                this.mipmapCount - 1}].`);
        }
    }

    /**
     * @description create (or reuse) a sampling view for one mip level, so sampling can
     *  read exactly the level that was written last instead of level 0.
     * @param level the mip level to sample.
     * @param aspect the view aspect, defaults to `all`.
     * @param layerCount optional array layer count; defaults to the texture's full layer
     *  count (still one level), so `texture_2d_array` / cube sampling stays compatible.
     */
    /**
     * @description create (or reuse) a sampling view that starts at mip `level`, so a
     *  shader's explicit level 0 reads exactly the level that was written last. The view
     *  spans `level .. mipmapCount - 1` so auto-LOD (`textureSample`) can still traverse
     *  the remaining chain, while explicit `textureSampleLevel(.., 0)` reads the written
     *  level and a sticky LOD keeps returning it.
     * @param level the mip level to expose as the sampling view's level 0.
     * @param aspect the view aspect, defaults to `all`.
     * @param layerCount optional array layer count; defaults to the texture's full layer
     *  count, so `texture_2d_array` / cube sampling stays compatible.
     */
    getMipView = (level: number, aspect: GPUTextureAspect = 'all', layerCount?: number): GPUTextureView => {
        this.assertMipLevel(level);
        if (!this.texture) {
            this.createGpuTexture();
        }
        const layers = layerCount || this.depthOrArrayLayers;
        const key = level * 64 + layers * 8 + (aspect === 'depth-only' ? 1 : aspect === 'stencil-only' ? 2 : 0);
        let view = this.mipViews.get(key);
        if (!view) {
            const desc: GPUTextureViewDescriptor = {
                baseArrayLayer: 0,
                arrayLayerCount: layers,
                baseMipLevel: level,
                mipLevelCount: this.mipmapCount - level,
                aspect: aspect,
                dimension: this.getTextureViewDimension(),
                format: this.textureFormat,
            };
            view = (this.texture as GPUTexture).createView(desc);
            this.mipViews.set(key, view);
        }
        return view;
    }

    /**
     * @description create (or reuse) a strict single-level sampling view. Used where the
     *  sampler must read exactly one known level (e.g. storage-texture style reads).
     * @param level the mip level to read.
     * @param aspect the view aspect, defaults to `all`.
     */
    getSingleMipView = (level: number, aspect: GPUTextureAspect = 'all'): GPUTextureView => {
        this.assertMipLevel(level);
        if (!this.texture) {
            this.createGpuTexture();
        }
        const key = -((level * 8) + (aspect === 'depth-only' ? 1 : aspect === 'stencil-only' ? 2 : 0)) - 1;
        let view = this.mipViews.get(key);
        if (!view) {
            const desc: GPUTextureViewDescriptor = {
                baseArrayLayer: 0,
                arrayLayerCount: this.depthOrArrayLayers,
                baseMipLevel: level,
                mipLevelCount: 1,
                aspect: aspect,
                dimension: this.getTextureViewDimension(),
                format: this.textureFormat,
            };
            view = (this.texture as GPUTexture).createView(desc);
            this.mipViews.set(key, view);
        }
        return view;
    }

    /**
     * @description resolve the aspect used by storage/sampling views for this format.
     */
    protected getDefaultAspect = (): GPUTextureAspect => {
        switch (this.textureFormat) {
            case 'depth16unorm':
            case 'depth24plus':
            case 'depth32float':
                return 'depth-only';
            case 'stencil8':
                return 'stencil-only';
            case 'depth24plus-stencil8':
            case 'depth32float-stencil8':
                return 'depth-only';
            default:
                return 'all';
        }
    }

    /**
     * @description every gpu view cached by this texture, cleared by invalidateViews().
     *  Subclasses extend this with their own caches.
     */
    protected collectCachedViews = (): GPUTextureView[] => {
        const views: GPUTextureView[] = [];
        if (this.textureBindingView) {
            views.push(this.textureBindingView);
        }
        if (this.renderAttachmentView) {
            views.push(this.renderAttachmentView);
        }
        if (this.storageBindingView) {
            views.push(...this.storageBindingView);
        }
        this.mipViews.forEach(v => views.push(v));
        return views;
    }

    /**
     * @description drop all cached views so they can be recreated against the current
     *  gpu texture. Bumps the view version so build-time caches rebuild.
     */
    invalidateViews = (): void => {
        this.textureBindingView = undefined;
        this.renderAttachmentView = undefined;
        this.storageBindingView = undefined;
        this.mipViews.clear();
        this.viewVersion += 1;
    }

    /**
     * @description schedule an asynchronous upload of texel data into one mip level.
     *  While the upload is pending the texture keeps its previous fully-written content;
     *  the copy is enqueued only when the upload settles (next macrotask, before the next
     *  frame), so a sample issued in the same tick can never read a half-written level.
     *  `waitForUploads()` resolves once the copy is enqueued and the level is committed.
     * @param level destination mip level.
     * @param data texel data for that level.
     * @param layout bytes/rows layout of `data`.
     * @param copyExtent size of the region written, in texels.
     * @returns a promise resolved once the upload has committed; rejected on destroy.
     */
    protected enqueueMipUpload = (
        level: number,
        data: GPUAllowSharedBufferSource,
        layout: GPUTexelCopyBufferLayout,
        copyExtent: GPUExtent3DDict
    ): Promise<void> => {
        if (this.destroyed) {
            return Promise.reject(new Error(`[E][BaseTexture][enqueueMipUpload] texture id:${this.id} is destroyed.`));
        }
        this.assertMipLevel(level);
        if (!this.texture) {
            this.createGpuTexture();
        }

        // Do NOT enqueue the gpu copy yet: while the upload is pending the texture must
        // still hold its previous fully-written content, so a concurrent/same-tick sample
        // can never observe a half-written level. The copy is only enqueued when the
        // upload settles (see finish below), which happens before any later frame.
        const destination: GPUTexelCopyTextureInfo = { texture: this.texture!, mipLevel: level, origin: [0, 0, 0] };

        this.pendingUploadCount += 1;
        return new Promise<void>((resolve, reject) => {
            let settled = false;
            const finish = (e?: unknown) => {
                if (settled) {
                    return;
                }
                settled = true;
                if (e || this.destroyed) {
                    // cancelled (destroy) or failed: do not commit a write into a dead
                    // texture, and surface the failure to the caller.
                    this.settleMipUpload();
                    reject(e instanceof Error ? e : new Error(
                        String(e || `[E][BaseTexture] texture id:${this.id} destroyed while uploading.`)));
                    return;
                }
                // commit: enqueue the copy now that the pending window is closing. This
                // runs before the next submitted frame, so the level is fully written by
                // the time sampling can read it.
                this.context.getGpuQueue().writeTexture(destination, data, layout, copyExtent);
                this.lastWrittenMipLevel = level;
                this.mipCurosr = level;
                this.viewVersion += 1;
                this.settleMipUpload();
                resolve();
            };
            this.pendingUploadWaiters.push(() => finish());
            this.pendingUploadRejecters.push((e: Error) => finish(e));
            // stay "pending" until the next macrotask: a same-tick destroy can observe and
            // cancel it, and a same-tick sample keeps reading the previous level.
            setTimeout(() => finish(), 0);
        });
    }

    /**
     * @description resolve an async mip upload. Called by the owner of the upload once
     *  the data is known to be enqueued / complete.
     */
    protected settleMipUpload = (): void => {
        if (this.pendingUploadCount === 0) {
            return;
        }
        this.pendingUploadCount -= 1;
        if (this.pendingUploadCount === 0) {
            const waiters = this.pendingUploadWaiters.splice(0);
            this.pendingUploadRejecters.splice(0);
            waiters.forEach(w => w());
        }
    }

    /**
     * @description wait until every in-flight upload of this texture has settled.
     *  Rejects if the texture gets destroyed while waiting.
     */
    waitForUploads = (): Promise<void> => {
        if (this.destroyed) {
            return Promise.reject(new Error(`[E][BaseTexture][waitForUploads] texture id:${this.id} is destroyed.`));
        }
        if (this.pendingUploadCount === 0) {
            return Promise.resolve();
        }
        return new Promise<void>((resolve, reject) => {
            this.pendingUploadWaiters.push(resolve);
            this.pendingUploadRejecters.push(reject);
        });
    }

    /**
     * @description destroy the gpu texture, release every cached view and reject any
     *  in-flight upload waiters. Idempotent; the registry entry is removed by TextureState.
     */
    destroy = (): void => {
        if (this.destroyed) {
            return;
        }
        this.destroyed = true;
        // reject all pending upload waiters so callers do not hang on a dead texture.
        const rejecters = this.pendingUploadRejecters.splice(0);
        this.pendingUploadWaiters.splice(0);
        rejecters.forEach(r => r(new Error(`[E][BaseTexture][destroy] texture id:${this.id} destroyed while uploading.`)));
        this.pendingUploadCount = 0;

        this.invalidateViews();
        this.mipViews.clear();

        this.texture?.destroy();
        this.texture = undefined;
    }

    /**
     * @description number of gpu objects this texture currently holds, for diagnostics.
     */
    getCachedViewCount = (): number => {
        return this.collectCachedViews().length;
    }

    /**
     * @abstract
     * @function createGpuTexture
     */
    protected abstract createGpuTexture(): void;

    /**
     * @abstract
     * @function isUsageIncludeRenderAttachment
     * @returns bool
     */
    protected isUsageIncludeRenderAttachment = (): boolean => {
        return (this.textureUsageFlags & GPUTextureUsage.RENDER_ATTACHMENT) !== 0;
    }

    /**
     * @abstract
     * @function isUsageIncludeStorageBinding
     * @returns 
     */
    protected isUsageIncludeStorageBinding = (): boolean => {
        return (this.textureUsageFlags & GPUTextureUsage.STORAGE_BINDING) !== 0;
    }

    /**
     * 
     * @returns 
     */
    protected isUsageIncludeTextureBinding = (): boolean => {
        return (this.textureUsageFlags & GPUTextureUsage.TEXTURE_BINDING) !== 0;
    }

    /**
     * @description
     * @param cEncoder 
     * @param frameStage 
     * @returns {boolean} indicate gputexture has changed, bindGroupLayout need rebuild if return 'true'.
     */
    abstract refreshGpuTexture(cEncoder: GPUCommandEncoder, frameStage: FrameStageFormat): boolean;

    /**
     * 
     * @param encoder 
     * @param frameStage 
     */
    abstract getGpuTexture(): GPUTexture;

    /**
     * 
     */
    abstract getGpuTextureView(): GPUTextureView;

    /**
     * 
     */
    abstract useAsStorageBinding(): void;

    /**
     * 
     */
    abstract useAsTextureBinding(): void;

    /**
     * 
     */
    abstract useAsRenderAttachment(): void;
}

export {
    BaseTexture
}