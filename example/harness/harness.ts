/**
 * @description acceptance harness for the multi-role mipmap texture work.
 *
 * Drives the real library on a real WebGPU device and exposes `window.__probe`.
 * A terminal CDP driver (see ../probe/) exercises the acceptance scenarios:
 *  - role switching render -> sample -> storage across >= 200 rounds
 *  - async mip uploads and their sampling gate (A2)
 *  - per-texture mip cursors / view caches without cross-talk (A3)
 *  - out-of-range level rejection (A6)
 *  - destroy during an in-flight upload (A7)
 *  - create/destroy churn for the gpu memory budget (A5)
 */
import {
    type BaseLet,
    Attributes,
    ColorAttachment,
    Compiler,
    ComputeProperty,
    Context,
    RenderProperty,
    Uniforms,
} from '../../index';

const W = 256, H = 256, MIP_LEVELS = 9;

const VS_TRIANGLE = `
@vertex
fn vs_main(@location(0) in_position: vec2f) -> @builtin(position) vec4f {
    return vec4f(in_position, 0.0, 1.0);
}
`;

// render role: constant colour into the render attachment (mip level 0).
const FS_RASTER = `
@group(0) @binding(0) var<uniform> color: vec4f;
@fragment
fn fs_main() -> @location(0) vec4f { return color; }
`;

// sample role: sample the *bound level* of the texture and paint it flat.
const SHADER_UV = `
struct VSOut { @builtin(position) position: vec4f, @location(0) uv: vec2f };
@vertex
fn vs_uv(@builtin(vertex_index) vi: u32) -> VSOut {
    var out: VSOut;
    var positions: array<vec2f, 6> = array<vec2f, 6>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
        vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
    var uvs: array<vec2f, 6> = array<vec2f, 6>(
        vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0),
        vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 0.0));
    out.position = vec4f(positions[vi], 0.0, 1.0);
    out.uv = uvs[vi];
    return out;
}
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment
fn fs_sample(in: VSOut) -> @location(0) vec4f {
    return textureSampleLevel(tex, samp, in.uv, 0.0);
}
`;

const CS_STORAGE_WRITE = `
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> color: vec4f;
@compute @workgroup_size(8, 8, 1)
fn cp_main(@builtin(global_invocation_id) gid: vec3u) {
    let dim = textureDimensions(out_tex);
    if (gid.x >= dim.x || gid.y >= dim.y) { return; }
    textureStore(out_tex, gid.xy, color);
}
`;

type Case = { tex: any; render: BaseLet; sample: BaseLet; storage: BaseLet };

let ctx: Context;
let compiler: Compiler;
let sampleTarget: any;
let sampleTargetAttachment: ColorAttachment;

const S = {
    device: null as any as GPUDevice,
    queue: null as any as GPUQueue,
    readBuf: null as any as GPUBuffer,
    cases: new Map<string, Case>(),
    ts: null as any as GPUQuerySet,
    errors: [] as string[],
};

const nextFrame = () => new Promise<void>(r => requestAnimationFrame(() => r()));

function uniform(v: number[]) {
    return () => ({ rewrite: true, detail: { offset: 0, byteLength: 64, rawData: new Float32Array(v) } });
}

function newTexture() {
    return compiler.createTexture2D({
        width: W, height: H,
        textureFormat: 'rgba8unorm',
        mipmapCount: MIP_LEVELS,
        appendixTextureUsages:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC,
    });
}

function makeRender(tex: any, color: number[]) {
    const vb = compiler.createVertexBuffer({
        totalByteLength: 3 * 2 * 4,
        rawData: new Float32Array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]),
    });
    const ub = compiler.createUniformBuffer({ totalByteLength: 64, handler: uniform(color) });
    const desc: any = {
        label: 'probe render',
        vertexShader: compiler.createVertexShader({ code: VS_TRIANGLE, entryPoint: 'vs_main' }),
        fragmentShader: compiler.createFragmentShader({ code: FS_RASTER, entryPoint: 'fs_main' }),
        attributes: new Attributes(),
        uniforms: new Uniforms(),
        colorAttachments: [compiler.createColorAttachment({ texture: tex, blendFormat: 'opaque', colorLoadStoreFormat: 'clearStore', clearColor: [0, 0, 0, 1] })],
        dispatch: new RenderProperty(3, 1),
    };
    desc.attributes.assign('in_position', vb);
    desc.uniforms.assign('color', ub);
    return compiler.compileRenderLet(desc);
}

function makeSample(tex: any, target: ColorAttachment) {
    const desc: any = {
        label: 'probe sample',
        vertexShader: compiler.createVertexShader({ code: SHADER_UV, entryPoint: 'vs_uv' }),
        fragmentShader: compiler.createFragmentShader({ code: SHADER_UV, entryPoint: 'fs_sample' }),
        attributes: new Attributes(),
        uniforms: new Uniforms(),
        colorAttachments: [target],
        dispatch: new RenderProperty(6),
    };
    desc.uniforms.assign('tex', tex);
    desc.uniforms.assign('samp', compiler.createTextureSampler({
        magFilter: 'nearest', minFilter: 'nearest', mipmapFilter: 'nearest',
        addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
        samplerBindingType: 'non-filtering',
    }));
    return compiler.compileRenderLet(desc);
}

function makeStorage(tex: any, color: number[]) {
    const ub = compiler.createUniformBuffer({ totalByteLength: 64, handler: uniform(color) });
    const desc: any = {
        label: 'probe storage',
        computeShader: compiler.createComputeShader({ code: CS_STORAGE_WRITE, entryPoint: 'cp_main' }),
        uniforms: new Uniforms(),
        dispatch: new ComputeProperty(32, 32, 1),
    };
    desc.uniforms.assign('out_tex', tex);
    desc.uniforms.assign('color', ub);
    return compiler.compileComputeLet(desc);
}

function registerCase(name: string, color: number[]) {
    const tex = newTexture();
    // The sample role paints into a dedicated offscreen target that is *not* one of
    // the case textures, so reading a texture is never combined with rendering into
    // the same texture (which WebGPU forbids as a feedback loop).
    const c: Case = { tex, render: makeRender(tex, color), sample: makeSample(tex, sampleTargetAttachment), storage: makeStorage(tex, color) };
    S.cases.set(name, c);
    return name;
}

function letStat() {
    return { id: 0, name: '', timeStampQuerySet: S.ts, duration: 0, startIndex: 0, endIndex: 1 };
}

/**
 * build one role for one case into the current frame and (optionally) read back
 * a pixel from wherever the role wrote its result.
 */
async function runRole(name: string, role: 'render' | 'sample' | 'storage', read = true) {
    const c = S.cases.get(name)!;
    ctx.refreshFrameResource();
    const enc = ctx.getCommandEncoder();

    if (role === 'render') c.render.build(enc, letStat());
    else if (role === 'storage') c.storage.build(enc, letStat());
    else c.sample.build(enc, letStat());

    let pixel: number[] | null = null;
    if (read) {
        // render/storage write into the case texture (level 0 / cursor level); the
        // sample role paints into the offscreen sampleTarget. read wherever it landed.
        const target = (role === 'sample') ? sampleTarget.getGpuTexture() : c.tex.getGpuTexture();
        const srcMip = role === 'storage' ? c.tex.getCursor() : 0;
        const srcW = Math.max(W >> srcMip, 1), srcH = Math.max(H >> srcMip, 1);
        enc.copyTextureToBuffer(
            { texture: target, mipLevel: srcMip, origin: [srcW >> 2, srcH >> 2, 0] },
            { buffer: S.readBuf, bytesPerRow: 256 },
            { width: 1, height: 1, depthOrArrayLayers: 1 });
    }

    ctx.submitFrameResource();
    await S.queue.onSubmittedWorkDone().catch(() => { });

    if (read) {
        await S.readBuf.mapAsync(GPUMapMode.READ);
        const arr = new Uint8Array(S.readBuf.getMappedRange(0, 4)).slice();
        S.readBuf.unmap();
        pixel = [arr[0], arr[1], arr[2], arr[3]];
    }
    await nextFrame();
    return pixel;
}

/** upload a flat colour into one mip level, returns the upload promise. */
function uploadLevel(name: string, level: number, rgba: number[]) {
    const c = S.cases.get(name)!;
    const w = Math.max(W >> level, 1), h = Math.max(H >> level, 1);
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < data.length; i += 4) {
        data[i] = rgba[0]; data[i + 1] = rgba[1]; data[i + 2] = rgba[2]; data[i + 3] = rgba[3];
    }
    return c.tex.uploadMipLevel(level, data);
}

/** read the mip level directly (bypassing the sample role) at its centre. */
async function readLevel(name: string, level: number) {
    const c = S.cases.get(name)!;
    ctx.refreshFrameResource();
    const enc = S.device.createCommandEncoder();
    const srcW = Math.max(W >> level, 1), srcH = Math.max(H >> level, 1);
    enc.copyTextureToBuffer(
        { texture: c.tex.getGpuTexture(), mipLevel: level, origin: [srcW >> 2, srcH >> 2, 0] },
        { buffer: S.readBuf, bytesPerRow: 256 },
        { width: 1, height: 1, depthOrArrayLayers: 1 });
    S.queue.submit([enc.finish()]);
    await S.queue.onSubmittedWorkDone();
    await S.readBuf.mapAsync(GPUMapMode.READ);
    const arr = new Uint8Array(S.readBuf.getMappedRange(0, 4)).slice();
    S.readBuf.unmap();
    return [arr[0], arr[1], arr[2], arr[3]];
}

async function init() {
    if (ctx) return true;
    ctx = new Context({ selector: 'probe', width: W, height: H, devicePixelRatio: 1, requestFeatures: ['timestamp-query'] });
    await ctx.init();
    compiler = new Compiler(ctx);
    const canvas = document.getElementById('probe') as HTMLCanvasElement;
    canvas.width = W; canvas.height = H;
    S.device = ctx.getGpuDevice();
    S.queue = ctx.getGpuQueue();
    S.ts = S.device.createQuerySet({ type: 'timestamp', count: 2 });
    S.readBuf = S.device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    sampleTarget = compiler.createTexture2D({
        width: W, height: H, textureFormat: 'rgba8unorm', mipmapCount: 1,
        appendixTextureUsages: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    });
    sampleTargetAttachment = compiler.createColorAttachment({
        texture: sampleTarget, blendFormat: 'opaque', colorLoadStoreFormat: 'clearStore', clearColor: [0, 0, 0, 1],
    });

    S.device.addEventListener('uncapturederror', (e: any) => { S.errors.push(String(e.error && e.error.message || e.error)); });
    return true;
}

declare global { interface Window { __probe: any } }

window.__probe = {
    init, nextFrame, registerCase, runRole, uploadLevel, readLevel, S,
    tex: (name: string) => S.cases.get(name)!.tex,
    destroyCase: (name: string) => { const c = S.cases.get(name); if (c) compiler.destroyTexture(c.tex); },
    createTexture: () => newTexture(),
    destroyTexture: (t: any) => compiler.destroyTexture(t),
    destroyAllTextures: () => compiler.destroyTextures(),
    pendingUploads: (name: string) => S.cases.get(name)!.tex.HasPendingUpload,
    waitUploads: (name: string) => S.cases.get(name)!.tex.waitForUploads(),
    cursorOf: (name: string) => S.cases.get(name)!.tex.getCursor(),
    currentMip: (name: string) => S.cases.get(name)!.tex.CurrentMipLevel,
    viewCount: (name: string) => S.cases.get(name)!.tex.getCachedViewCount(),
    setCursor: (name: string, l: number) => S.cases.get(name)!.tex.cursor(l),
    isDestroyed: (name: string) => S.cases.get(name)!.tex.IsDestroyed,
    errors: () => S.errors.slice(),
    clearErrors: () => { S.errors.length = 0; },
    compilerRef: () => compiler,
    ctxRef: () => ctx,
    /**
     * create `count` multi-mip textures, use all three roles on each (which forces the
     * render / storage / sampling / per-level views to be created), then destroy them
     * and drain the queue. Used by the A5 memory-budget probe.
     */
    memRound: async (count: number) => {
        const made: any[] = [];
        for (let i = 0; i < count; i++) {
            const t = newTexture();
            made.push(t);
            t.useAsRenderAttachment(); t.getGpuTextureView();
            t.cursor(2); t.useAsStorageBinding(); t.getGpuTextureView();
            t.useAsTextureBinding(); t.getGpuTextureView();
            await t.uploadMipLevel(2, new Uint8Array((W >> 2) * (H >> 2) * 4));
        }
        ctx.refreshFrameResource();
        // (frame resources refreshed so queued destroys are submitted below)

        for (const t of made) {
            compiler.destroyTexture(t);
        }
        ctx.submitFrameResource();
        await S.queue.onSubmittedWorkDone().catch(() => { });
        return made.length;
    },
    /**
     * validate that the array/cube sampling / storage views the texture hands out are
     * compatible with a `texture_2d_array` bind-group layout (no validation errors).
     * exercises the full-layer sampling view + per-level storage view + destroy path.
     */
    arrayCubeRound: async () => {
        const size = 32, layers = 6, mips = 6;
        const arrTex = compiler.createTexture2DArray({
            width: size, height: size, depthOrArrayLayers: layers, mipmapCount: mips, textureFormat: 'rgba8unorm',
            appendixTextureUsages: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        } as any);
        arrTex.useAsTextureBinding(); arrTex.getGpuTextureView();
        arrTex.cursor(2); arrTex.useAsStorageBinding(); arrTex.getGpuTextureView();
        arrTex.useAsRenderAttachment(0); arrTex.getGpuTextureView();
        ctx.refreshFrameResource();
        compiler.destroyTexture(arrTex);

        const faces = new Map<string, Uint8Array>();
        for (const k of ['posx', 'negx', 'posy', 'negy', 'posz', 'negz']) faces.set(k, new Uint8Array(size * size * 4));
        const cube = compiler.createTextureCube({
            width: size, height: size, faces: Object.fromEntries(faces) as any,
            mipmapCount: 1, textureFormat: 'rgba8unorm',
        } as any);
        cube.useAsTextureBinding(); cube.getGpuTextureView();
        ctx.refreshFrameResource();
        compiler.destroyTexture(cube);
        ctx.submitFrameResource();
        await S.queue.onSubmittedWorkDone().catch(() => { });
        return { arrId: arrTex.getID(), cubeId: cube.getID(), errors: S.errors.length };
    },
};
window.__probe.ready = init();
