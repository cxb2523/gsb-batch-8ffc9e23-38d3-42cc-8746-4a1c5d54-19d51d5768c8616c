import type { Context } from "../Context";
import type { FrameStageFormat, TypedArray2DFormat } from "../Format";
import type { TextureArrayHandle } from "../Handle";
import { BaseTexture } from "./BaseTexture";

/**
 * @description
 * support:
 * - use as texture binding.
 * - use as render attachment.
 * @class Texture2DArray
 */
class Texture2DArray extends BaseTexture {
    /**
     * @description The 2D texture array data.
     */
    protected textureData2DArray?: TypedArray2DFormat;

    /**
     * @description The handler for the 2D texture array.
     */
    protected handler?: TextureArrayHandle;

    /**
     * @description
     * @param opts 
     */
    constructor(
        opts: {
            id: number,
            context: Context,
            width: number,
            height: number,
            depthOrArrayLayers: number,
            appendixTextureUsages?: number,
            textureDataArray?: TypedArray2DFormat,
            handler?: TextureArrayHandle,
            textureFormat?: GPUTextureFormat,
            mipmapCount?: number
        }
    ) {
        super({
            id: opts.id,
            context: opts.context,
            width: opts.width,
            height: opts.height,
            depthOrArrayLayers: opts.depthOrArrayLayers,
            textureUsageFlags: (opts.appendixTextureUsages || 0) | GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
            textureFormat: opts.textureFormat,
            mipmapCount: opts.mipmapCount,
            propertyFormat: 'texture2DArray'
        });
        this.textureData2DArray = opts.textureDataArray;
        this.handler = opts.handler;
    }

    /**
     * @description Refresh the texture data source for the 2D texture array.
     */
    protected refreshTextureDataSource() {
        if (this.textureData2DArray && this.textureData2DArray.length > 0 && !this.isDetphTexture()) {
            const destination: GPUTexelCopyTextureInfo = {
                texture: this.texture!
            };
            const dataLayout: GPUTexelCopyBufferLayout = this.getTexelCopyBufferLayout();
            const oneLayerExtent3d: GPUExtent3DDict = {
                width: this.width,
                height: this.height,
                depthOrArrayLayers: 1,
            };
            for (let index: number = 0, len = this.textureData2DArray.length; index < len; index++) {
                destination.origin = [0, 0, index];
                this.context.getGpuQueue().writeTexture(destination, (this.textureData2DArray[index] as Uint8Array).buffer, dataLayout, oneLayerExtent3d);
            }
            // clear
            this.textureData2DArray.length = 0;
            this.textureData2DArray = undefined;
        } else if (this.handler && !this.isDetphTexture()) {
            const handData = this.handler();
            if (!handData.rewrite) {
                return;
            }
            const destination: GPUTexelCopyTextureInfo = {
                texture: this.texture!
            };
            const dataLayout: GPUTexelCopyBufferLayout = this.getTexelCopyBufferLayout();
            const oneLayerExtent3d: GPUExtent3DDict = {
                width: this.width,
                height: this.height,
                depthOrArrayLayers: 1,
            };
            handData.details.forEach(detail => {
                destination.origin = [0, 0, detail.depthOrArrayLayerIndex];
                this.context.getGpuQueue().writeTexture(destination, (detail.rawData as Uint8Array).buffer, dataLayout, oneLayerExtent3d);
            });
            // clear
            handData.details.length = 0
        }
    }

    /**
     * @description Create the GPU texture for the 2D texture array.
     */
    protected override createGpuTexture(): void {
        const desc: GPUTextureDescriptor = {
            label: `[TextureArray]`,
            size: this.extent3d,
            format: this.textureFormat,
            usage: this.textureUsageFlags,
            dimension: this.getTextureDimension(),
            mipLevelCount: this.mipmapCount
        };
        this.texture = this.context.getGpuDevice().createTexture(desc);
        this.refreshTextureDataSource();
    }

    /**
     * @description Refresh the GPU texture for the 2D texture array.
     * @param _cEncoder The command encoder.
     * @param _frameStage The frame stage format.
     * @returns Whether the GPU texture was refreshed.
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
     * @description Get the GPU texture for the 2D texture array.
     * @param _encoder The command encoder.
     * @param frameStage The frame stage format.
     * @returns The GPU texture for the 2D texture array.
     */
    override getGpuTexture(): GPUTexture {
        if (this.destroyed) {
            throw new Error(`[E][Texture2DArray][getGpuTexture] texture id:${this.getID()} has been destroyed.`);
        }
        if (!this.texture) {
            this.createGpuTexture();
            this.refreshTextureDataSource();
        }
        return this.texture!;
    }

    /**
     * @description Get the GPU texture view for the 2D texture array based on the selected usage.
     * @returns The GPU texture view for the 2D texture array.
     */
    override getGpuTextureView(): GPUTextureView {
        if (this.destroyed) {
            throw new Error(`[E][Texture2DArray][getGpuTextureView] texture id:${this.getID()} has been destroyed.`);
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
                    // keep the full layer count (cube views require exactly 6) while reading
                    // the level written last as the view's level 0.
                    return this.getMipView(this.sampledMipLevel, this.getDefaultAspect(), this.depthOrArrayLayers);
                }
            case 'STORAGE_BINDING':
                {
                    this.ensureStorageBindingViews();
                    const written = this.mipCurosr;
                    const mipView = this.storageBindingView![written];
                    this.lastWrittenMipLevel = written;
                    this.sampledMipLevel = written;
                    // never wrap: reject an out-of-range level instead of aliasing another one.
                    if (this.mipCurosr + 1 < this.mipmapCount) {
                        this.mipCurosr += 1;
                    }
                    this.viewVersion += 1;
                    return mipView;
                }
            case 'NONE':
            default: {
                throw new Error(`[E][Texture2DArray][getGpuTextureView] error occurs in get gpu texture array view. for no 'useAs..' function called before compiler.`);
            }
        }
    }

    /**
     * @description create the render attachment view (level 0, one layer) if missing.
     */
    private ensureRenderAttachmentView(index: number = 0): void {
        if (!this.texture) {
            this.createGpuTexture();
        }
        if (!this.renderAttachmentView) {
            const desc: GPUTextureViewDescriptor = {
                baseArrayLayer: index,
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
    private ensureStorageBindingViews(): void {
        if (!this.texture) {
            this.createGpuTexture();
        }
        if (!this.storageBindingView) {
            this.storageBindingView = [];
            const layers = (this.extent3d as GPUExtent3DDict).depthOrArrayLayers;
            for (let k = 0; k < this.mipmapCount; k++) {
                const desc: GPUTextureViewDescriptor = {
                    baseArrayLayer: 0,
                    arrayLayerCount: layers,
                    baseMipLevel: k,
                    mipLevelCount: 1,
                    aspect: this.getDefaultAspect(),
                    dimension: this.getTextureViewDimension(),
                    format: this.textureFormat,
                };
                this.storageBindingView[k] = (this.texture as GPUTexture).createView(desc);
            }
        }
    }

    /**
     * @description create the multi-level texture binding view if missing.
     */
    private ensureTextureBindingView(): void {
        if (!this.texture) {
            this.createGpuTexture();
        }
        if (!this.textureBindingView) {
            const desc: GPUTextureViewDescriptor = {
                baseArrayLayer: 0,
                arrayLayerCount: (this.extent3d as GPUExtent3DDict).depthOrArrayLayers,
                baseMipLevel: 0,
                mipLevelCount: this.mipmapCount,
                aspect: this.getDefaultAspect(),
                dimension: this.getTextureViewDimension(),
                format: this.textureFormat,
            };
            this.textureBindingView = (this.texture as GPUTexture).createView(desc);
        }
    }

    /**
     * @description Use the 2D texture array as a storage binding.
     * @function useAsStorageBinding
     * e.g use texture as storage binding for compute shader
     */
    override useAsStorageBinding = () => {
        if (!this.isUsageIncludeStorageBinding()) {
            throw Error(`[E][Texture][useAsStorageBinding] ${typeof (this)} has no usage include 'GPUTextureUsage.STORAGE_BINDING', please check.`);
        }
        if (this.destroyed) {
            throw new Error(`[E][Texture2DArray][useAsStorageBinding] texture id:${this.getID()} has been destroyed.`);
        }
        this.selectedUsage = 'STORAGE_BINDING';
        this.ensureStorageBindingViews();
        this.viewVersion += 1;
    }

    /**
     * @function useAsTextureBinding
     */
    override useAsTextureBinding = () => {
        if (!this.isUsageIncludeTextureBinding()) {
            throw Error(`[E][Texture][useAsTextureBinding] ${typeof (this)} has no usage include 'GPUTextureUsage.TEXTURE_BINDING', please check.`);
        }
        if (this.destroyed) {
            throw new Error(`[E][Texture2DArray][useAsTextureBinding] texture id:${this.getID()} has been destroyed.`);
        }
        this.selectedUsage = 'TEXTURE_BINDING';
        this.ensureTextureBindingView();
        this.viewVersion += 1;
    }

    /**
     * @description
     *  use as render attachment.
     *  only support 'index' texture2D as render attachment, default is 0
     * @function useAsRenderAttachment
     */
    override useAsRenderAttachment = (index: number = 0) => {
        if (!this.isUsageIncludeTextureBinding()) {
            throw Error(`[E][Texture][useAsRenderAttachment] ${typeof (this)} has no usage include 'GPUTextureUsage.RENDER_ATTACHMENT', please check.`);
        }
        if (this.destroyed) {
            throw new Error(`[E][Texture2DArray][useAsRenderAttachment] texture id:${this.getID()} has been destroyed.`);
        }
        this.selectedUsage = 'RENDER_ATTACHMENT';
        this.ensureRenderAttachmentView(index);
        this.lastWrittenMipLevel = 0;
        this.sampledMipLevel = 0;
        this.mipCurosr = 0;
        this.viewVersion += 1;
    }
}

export {
    Texture2DArray
}