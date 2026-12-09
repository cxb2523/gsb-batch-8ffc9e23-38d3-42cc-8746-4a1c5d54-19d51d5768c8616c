import type { Context } from "../Context";
import type { FrameStageFormat, TypedArray1DFormat } from "../Format";
import type { Texture2DHandle } from "../Handle";
import { BaseTexture } from "./BaseTexture";

/**
 * @description Class representing a 2D texture.
 * @class Texture2D
 */
class Texture2D extends BaseTexture {
    /**
     * @description The options for creating the 2D texture.
     */
    protected textureData_?: TypedArray1DFormat;

    /**
     * @description The typed array containing the texture data.
     */
    protected handler_?: Texture2DHandle;

    /**
    * https://github.com/pipegpu/pipegpu.core/issues/16
    * indicator auto increment mip level in storage binding use
    */
    private autoIncrementMipLevelInStorageBindingUse: boolean = false;

    /**
     * @description Constructor for the Texture2D class.
     * @param opts The options for creating the 2D texture.
     */
    constructor(
        opts: {
            id: number,
            context: Context,
            width: number,
            height: number,
            appendixTextureUsages?: number,
            textureData?: TypedArray1DFormat,
            handler?: Texture2DHandle,
            textureFormat?: GPUTextureFormat,
            mipmapCount?: number,
        }
    ) {
        super({
            id: opts.id,
            context: opts.context,
            width: opts.width,
            height: opts.height,
            depthOrArrayLayers: 1,
            textureUsageFlags: (opts.appendixTextureUsages || 0) | GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
            textureFormat: opts.textureFormat,
            mipmapCount: opts.mipmapCount,
            propertyFormat: 'texture2D'
        });
        this.textureData_ = opts.textureData;
        this.handler_ = opts.handler;
    }

    /**
     * https://github.com/pipegpu/pipegpu.core/issues/16
     * @param enable 
     */
    AutoIncrementMipLevelInStorageBinding = (enable: boolean) => {
        this.autoIncrementMipLevelInStorageBindingUse = enable;
    }

    /**
     * @description Enable or disable auto increment of mip level in storage binding use.
     */
    protected refreshTextureDataSource() {
        // depth texture not allow texture write from cpu.
        if (this.textureData_ && !this.isDetphTexture()) {
            const destination: GPUTexelCopyTextureInfo = {
                texture: this.texture!
            };
            const dataLayout: GPUTexelCopyBufferLayout = this.getTexelCopyBufferLayout();
            this.context.getGpuQueue().writeTexture(
                destination,
                this.textureData_ as GPUAllowSharedBufferSource,
                dataLayout,
                this.extent3d
            );
            this.textureData_ = undefined;
            // level 0 now holds the freshly uploaded texels: sampling must read it.
            this.lastWrittenMipLevel = 0;
            this.sampledMipLevel = 0;
            this.mipCurosr = 0;
            this.viewVersion += 1;
        }
        else if (this.handler_ && this.isDetphTexture()) {
            const handData = this.handler_();
            if (!handData.rewrite || !handData.detail.rawData) {
                return;
            }
            const destination: GPUTexelCopyTextureInfo = {
                texture: this.texture!,
                origin: [0, 0, 0]
            };
            const dataLayout: GPUTexelCopyBufferLayout = this.getTexelCopyBufferLayout();
            const oneLayerExtent3d: GPUExtent3DDict = {
                width: this.width,
                height: this.height,
                depthOrArrayLayers: 1,
            };
            this.context.getGpuQueue().writeTexture(destination, (handData.detail.rawData as Uint8Array).buffer, dataLayout, oneLayerExtent3d);
            handData.detail.rawData = undefined;
        }
    }

    /**
     * @description upload texel data into an explicit mip level asynchronously.
     *  While the upload is pending the level keeps its previous content; `waitForUploads`
     *  resolves once the level has been fully written and sampling has switched to it.
     * @param level destination mip level.
     * @param data texel data for the level.
     * @param layout optional bytes/rows layout, defaults to the level's own layout.
     */
    uploadMipLevel = (
        level: number,
        data: TypedArray1DFormat,
        layout?: GPUTexelCopyBufferLayout,
    ): Promise<void> => {
        if (this.isDetphTexture()) {
            throw new Error(`[E][Texture2D][uploadMipLevel] depth texture does not allow cpu upload, id:${this.getID()}.`);
        }
        const w = Math.max(this.width >> level, 1);
        const h = Math.max(this.height >> level, 1);
        const copyExtent: GPUExtent3DDict = { width: w, height: h, depthOrArrayLayers: 1 };
        const dataLayout: GPUTexelCopyBufferLayout = layout || this.getTexelCopyBufferLayout(w, h);
        return this.enqueueMipUpload(level, data as GPUAllowSharedBufferSource, dataLayout, copyExtent);
    }

    /**
     * @description Create the GPU texture for the 2D texture.
     */
    protected override createGpuTexture(): void {
        const desc: GPUTextureDescriptor = {
            size: this.extent3d,
            dimension: '2d',
            format: this.textureFormat,
            usage: this.textureUsageFlags,
            mipLevelCount: this.mipmapCount,
        };
        // write texture
        this.texture = this.context.getGpuDevice().createTexture(desc);
        this.refreshTextureDataSource();
    }

    /**
     * @description Refresh the GPU texture for the 2D texture.
     * @param _cEncoder The command encoder.
     * @param _frameStage The frame stage format.
     * @returns A boolean indicating whether the GPU texture was refreshed.
     */
    override refreshGpuTexture(_cEncoder: GPUCommandEncoder, _frameStage: FrameStageFormat): boolean {
        if (this.destroyed) {
            return false;
        }
        if (!this.texture) {
            this.createGpuTexture();
        }
        this.refreshTextureDataSource();
        return false;
    }

    /**
     * @description Get the GPU texture for the 2D texture.
     * @param encoder The command encoder.
     * @param frameStage The frame stage format.
     * @returns The GPU texture for the 2D texture.
     */
    override getGpuTexture = (): GPUTexture => {
        if (this.destroyed) {
            throw new Error(`[E][Texture2D][getGpuTexture] texture id:${this.getID()} has been destroyed.`);
        }
        if (!this.texture) {
            this.createGpuTexture();
            this.refreshTextureDataSource();
        }
        return this.texture as GPUTexture;
    }

    /**
     * @override
     * @function getGpuTextureView
     * @description Get the GPU texture view for the 2D texture based on the selected usage.
     * @returns The GPU texture view for the 2D texture.
     */
    override getGpuTextureView = (): GPUTextureView => {
        if (this.destroyed) {
            throw new Error(`[E][Texture2D][getGpuTextureView] texture id:${this.getID()} has been destroyed.`);
        }
        switch (this.selectedUsage) {
            case 'RENDER_ATTACHMENT':
                {
                    this.ensureRenderAttachmentView();
                    return this.renderAttachmentView!;
                }
            case 'TEXTURE_BINDING':
                {
                    this.ensureTextureBindingView();
                    // Sample the level written most recently, never a half-written one:
                    // while an async upload is in flight for the newest level, read the
                    // level that was fully written before it, until the upload settles.
                    if (this.pendingUploadCount === 0) {
                        this.sampledMipLevel = this.lastWrittenMipLevel;
                    }
                    return this.getMipView(this.sampledMipLevel, this.getDefaultAspect());
                }
            case 'STORAGE_BINDING':
                {
                    this.ensureStorageBindingViews();
                    // this view is the level being written now; sampling must follow it.
                    const written = this.mipCurosr;
                    const mipView = this.storageBindingView![written];
                    // a compute pass fully writes this level before the next sample.
                    this.lastWrittenMipLevel = written;
                    this.sampledMipLevel = written;
                    // https://github.com/pipegpu/pipegpu.core/issues/16
                    // internal auto-sequencing: advance to the next level, wrapping back to 0
                    // after the last one so a per-frame full mip chain fill keeps working.
                    // (An explicit out-of-range cursor() request is still rejected.)
                    if (this.autoIncrementMipLevelInStorageBindingUse) {
                        this.mipCurosr = (written + 1) % this.mipmapCount;
                    }
                    this.viewVersion += 1;
                    return mipView;
                }
            case 'NONE':
            default: {
                throw new Error(`[E][Texture2D][getGpuTextureView] error occurs in get gpu texture view. for no 'useAs..' function called before compiler.`);
            }
        }
    }

    /**
     * @description create the render attachment view (level 0, single level) if missing.
     */
    private ensureRenderAttachmentView = (): void => {
        if (!this.texture) {
            this.createGpuTexture();
        }
        if (!this.renderAttachmentView) {
            const desc: GPUTextureViewDescriptor = {
                baseArrayLayer: 0,
                arrayLayerCount: 1,
                baseMipLevel: 0,
                mipLevelCount: 1,
                dimension: this.getTextureViewDimension(),
                format: this.textureFormat,
            };
            this.renderAttachmentView = (this.texture as GPUTexture).createView(desc);
        }
    }

    /**
     * @description create all per-level storage binding views if missing.
     */
    private ensureStorageBindingViews = (): void => {
        if (!this.texture) {
            this.createGpuTexture();
        }
        if (!this.storageBindingView) {
            this.storageBindingView = [];
            for (let k = 0; k < this.mipmapCount; k++) {
                const desc: GPUTextureViewDescriptor = {};
                desc.baseArrayLayer = 0;
                desc.arrayLayerCount = 1;
                desc.baseMipLevel = k;
                desc.mipLevelCount = 1;
                switch (this.textureFormat) {
                    case 'depth16unorm':
                    case 'depth24plus':
                    case 'depth32float':
                        {
                            desc.aspect = 'depth-only';
                            desc.mipLevelCount = 1;
                            break;
                        }
                    case 'stencil8':
                        {
                            desc.aspect = 'stencil-only';
                            desc.mipLevelCount = 1;
                            break;
                        }
                    case 'depth24plus-stencil8':
                    case 'depth32float-stencil8':
                        {
                            desc.aspect = 'depth-only';
                            desc.mipLevelCount = 1;
                            console.warn(`[W][Texture2D][getGpuTextureView] texture depth24plus-stencil8/depth32float-stencil8 are not
                                    recommanded because we cannot guess it's aspect, so we use depth-only force. Therefore, we recommend using
                                    depth16unorm'/'depth24plus'/'depth32float' for depth-only and 'stencil8' for stencil-only.`)
                            break;
                        };
                    default: {
                        desc.aspect = 'all';
                        break;
                    }
                }
                desc.dimension = this.getTextureViewDimension();
                desc.format = this.textureFormat;
                this.storageBindingView[k] = (this.texture as GPUTexture).createView(desc);
            }
        }
    }

    /**
     * @description create the multi-level texture binding view if missing. Kept for
     *  callers that still want a full-mip sampling view; per-level sampling uses getMipView.
     */
    private ensureTextureBindingView = (): void => {
        if (!this.texture) {
            this.createGpuTexture();
        }
        if (!this.textureBindingView) {
            const desc: GPUTextureViewDescriptor = {};
            desc.baseArrayLayer = 0;
            desc.arrayLayerCount = 1;
            desc.baseMipLevel = 0;
            desc.mipLevelCount = this.mipmapCount;
            desc.aspect = this.getDefaultAspect();
            desc.dimension = this.getTextureViewDimension();
            desc.format = this.textureFormat;
            this.textureBindingView = (this.texture as GPUTexture).createView(desc);
        }
    }

    /**
     * @description Use the 2D texture as a storage binding.
     * e.g use texture as storage binding for compute shader
     * @function useAsStorageBinding
     */
    override useAsStorageBinding = () => {
        if (!this.isUsageIncludeStorageBinding()) {
            throw Error(`[E][Texture][useAsStorageBinding] ${typeof (this)} has no usage include 'GPUTextureUsage.STORAGE_BINDING', please check.`);
        }
        if (this.destroyed) {
            throw new Error(`[E][Texture2D][useAsStorageBinding] texture id:${this.getID()} has been destroyed.`);
        }
        this.selectedUsage = 'STORAGE_BINDING';
        this.ensureStorageBindingViews();
        this.viewVersion += 1;
    }

    /**
     * @description Use the 2D texture as a texture binding.
     * @function useAsTextureBinding
     */
    override useAsTextureBinding = () => {
        if (!this.isUsageIncludeTextureBinding()) {
            throw Error(`[E][Texture][useAsTextureBinding] ${typeof (this)} has no usage include 'GPUTextureUsage.TEXTURE_BINDING', please check.`);
        }
        if (this.destroyed) {
            throw new Error(`[E][Texture2D][useAsTextureBinding] texture id:${this.getID()} has been destroyed.`);
        }
        this.selectedUsage = 'TEXTURE_BINDING';
        this.ensureTextureBindingView();
        this.viewVersion += 1;
    }

    /**
     * @description Use the 2D texture as a render attachment.
     * @function useAsRenderAttachment
     */
    override useAsRenderAttachment = () => {
        if (!this.isUsageIncludeTextureBinding()) {
            throw Error(`[E][Texture][useAsRenderAttachment] ${typeof (this)} has no usage include 'GPUTextureUsage.RENDER_ATTACHMENT', please check.`);
        }
        if (this.destroyed) {
            throw new Error(`[E][Texture2D][useAsRenderAttachment] texture id:${this.getID()} has been destroyed.`);
        }
        this.selectedUsage = 'RENDER_ATTACHMENT';
        this.ensureRenderAttachmentView();
        // drawing into a render attachment always targets level 0.
        this.lastWrittenMipLevel = 0;
        this.sampledMipLevel = 0;
        this.mipCurosr = 0;
        this.viewVersion += 1;
    }
}

export {
    Texture2D
}