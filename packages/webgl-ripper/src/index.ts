/**
 * @platform/webgl-ripper — Public API
 *
 * Client-side WebGL2 interception engine for extracting 3D assets
 * (meshes, textures, shaders, metadata) from WebGL-rendered scenes.
 */

// Types
export type {
    CapturedBuffer,
    CapturedVAO,
    VertexAttribute,
    CapturedTexture,
    CapturedShader,
    CapturedProgram,
    UniformInfo,
    CapturedDrawCall,
    TextureBinding,
    RipMesh,
    RipPrimitive,
    RipMaterial,
    RipTexture,
    RipNode,
    RipScene,
    RipMetadata,
    RipSessionConfig,
    RipSessionState,
    RipStats,
    RipEventMap,
    TextureRole,
} from './types';

export { DEFAULT_RIP_CONFIG } from './types';

// Hook
export { WebGLHook } from './hook/webgl-hook';
export type { HookCallbacks } from './hook/webgl-hook';

// Capture modules
export { DrawCallCapture } from './capture/draw-call-capture';
export { BufferExtractor } from './capture/buffer-extractor';
export { TextureExtractor } from './capture/texture-extractor';
export { ShaderExtractor } from './capture/shader-extractor';

// Scene
export { SceneReconstructor } from './scene/scene-reconstructor';
export {
    resolveTextureRole,
    classifyRoleByName,
    classifyRoleByPixelFormat,
    resolveMaterialTextureRoles,
    formatChannelCount,
    isEncodedImagePayload,
    SLOT_ROLE_BY_INDEX,
    GL,
} from './scene/texture-role-resolver';
export type {
    TextureRoleSignal,
    TextureRoleDecision,
    MaterialTextureEntry,
    MaterialRoleAssignment,
    RoleDecisionSource,
    RoleConfidence,
} from './scene/texture-role-resolver';
export {
    sanitizeIndexFaces,
    hasOutOfRangeIndices,
    DRAW_MODE,
} from './scene/index-utils';
export type { IndexArray, SanitizedIndices } from './scene/index-utils';

// Session
export { RipSession } from './session/rip-session';
