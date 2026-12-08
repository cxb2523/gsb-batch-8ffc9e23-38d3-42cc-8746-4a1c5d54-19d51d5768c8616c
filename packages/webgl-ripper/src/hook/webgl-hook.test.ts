/**
 * Tests for WebGLHook sampler→unit correlation.
 *
 * Uses a minimal fake WebGL context (no browser/DOM required) to drive the
 * Proxy-wrapped calls and verify that draw-call texture bindings carry the
 * real sampler uniform names instead of always an empty string.
 */

import { describe, it, expect, afterEach } from 'vitest';
import { WebGLHook, type HookCallbacks } from '../hook/webgl-hook';

const TEXTURE0 = 0x84c0;
const TEXTURE_2D = 0x0de1;
const VERTEX_SHADER = 0x8b31;
const FRAGMENT_SHADER = 0x8b30;

interface FakeGl {
    [key: string]: unknown;
}

function createFakeGl(): FakeGl {
    const noop = (..._args: unknown[]): unknown => undefined;
    const gl: FakeGl = {
        TEXTURE0,
        TEXTURE_2D,
        VERTEX_SHADER,
        FRAGMENT_SHADER,
        createShader: () => ({}),
        shaderSource: noop,
        createProgram: () => ({}),
        attachShader: noop,
        linkProgram: noop,
        useProgram: noop,
        getUniformLocation: () => ({}),
        uniform1i: noop,
        uniform1iv: noop,
        createTexture: () => ({}),
        activeTexture: noop,
        bindTexture: noop,
    };
    return gl;
}

function installHookWithFakeGl(): { hook: WebGLHook; gl: any; restore: () => void } {
    const fakeGl = createFakeGl();
    const callbacks = new Proxy({} as HookCallbacks, {
        get: (_target, prop) => {
            if (prop === 'then') return undefined;
            return (..._args: unknown[]) => undefined;
        },
    });

    const originalHTMLCanvasElement = (globalThis as Record<string, unknown>).HTMLCanvasElement;
    class FakeCanvas {
        getContext(_contextId: string): FakeGl {
            return fakeGl;
        }
    }
    (globalThis as Record<string, unknown>).HTMLCanvasElement = FakeCanvas;

    const hook = new WebGLHook();
    hook.install(callbacks);

    const canvas = new FakeCanvas();
    const gl = canvas.getContext('webgl2') as any;

    return {
        hook,
        gl,
        restore: () => {
            hook.uninstall();
            if (originalHTMLCanvasElement === undefined) {
                delete (globalThis as Record<string, unknown>).HTMLCanvasElement;
            } else {
                (globalThis as Record<string, unknown>).HTMLCanvasElement = originalHTMLCanvasElement;
            }
        },
    };
}

describe('WebGLHook sampler correlation', () => {
    let restore: (() => void) | null = null;
    afterEach(() => {
        restore?.();
        restore = null;
    });

    it('attaches sampler uniform names to the bound texture units', () => {
        const harness = installHookWithFakeGl();
        restore = harness.restore;
        const { hook, gl } = harness;

        // Build + link a program whose fragment shader declares the samplers.
        const vs = gl.createShader(VERTEX_SHADER);
        const fs = gl.createShader(FRAGMENT_SHADER);
        gl.shaderSource(vs, 'attribute vec3 a_position; void main(){}');
        gl.shaderSource(
            fs,
            'uniform sampler2D u_normalMap; uniform sampler2D u_albedoMap; void main(){}',
        );
        const program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        gl.useProgram(program);

        const normalLoc = gl.getUniformLocation(program, 'u_normalMap');
        const albedoLoc = gl.getUniformLocation(program, 'u_albedoMap');

        // Normal texture on unit 0 with its sampler set to 0.
        const normalTex = gl.createTexture();
        gl.activeTexture(TEXTURE0);
        gl.bindTexture(TEXTURE_2D, normalTex);
        gl.uniform1i(normalLoc, 0);

        // Albedo texture on unit 1 with its sampler set to 1.
        const albedoTex = gl.createTexture();
        gl.activeTexture(TEXTURE0 + 1);
        gl.bindTexture(TEXTURE_2D, albedoTex);
        gl.uniform1i(albedoLoc, 1);

        const bindings = hook.getActiveTextureBindings();
        expect(bindings).toHaveLength(2);

        const unit0 = bindings.find((b) => b.unit === 0);
        const unit1 = bindings.find((b) => b.unit === 1);
        expect(unit0).toBeDefined();
        expect(unit0!.samplerUniform).toBe('u_normalMap');
        expect(unit0!.target).toBe(TEXTURE_2D);
        expect(unit0!.textureId).toBeGreaterThan(0);
        expect(unit1!.samplerUniform).toBe('u_albedoMap');
        expect(unit1!.unit).toBe(1);
        expect(unit1!.textureId).toBeGreaterThan(0);
        expect(unit1!.textureId).not.toBe(unit0!.textureId);
    });

    it('falls back to unnamed unit bindings when no sampler correlation exists', () => {
        const harness = installHookWithFakeGl();
        restore = harness.restore;
        const { hook, gl } = harness;

        const tex = gl.createTexture();
        gl.activeTexture(TEXTURE0);
        gl.bindTexture(TEXTURE_2D, tex);

        const bindings = hook.getActiveTextureBindings();
        expect(bindings).toHaveLength(1);
        expect(bindings[0].unit).toBe(0);
        expect(bindings[0].samplerUniform).toBe('');
        expect(bindings[0].textureId).toBeGreaterThan(0);
    });

    it('ignores uniform1i values for non-sampler uniforms', () => {
        const harness = installHookWithFakeGl();
        restore = harness.restore;
        const { hook, gl } = harness;

        const vs = gl.createShader(VERTEX_SHADER);
        const fs = gl.createShader(FRAGMENT_SHADER);
        gl.shaderSource(fs, 'uniform float u_useNormal; void main(){}');
        const program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        gl.useProgram(program);

        // A plain int/float-ish uniform whose value is 0 must not create a
        // phantom sampler→unit mapping.
        const boolLoc = gl.getUniformLocation(program, 'u_useNormal');
        gl.uniform1i(boolLoc, 0);

        const tex = gl.createTexture();
        gl.activeTexture(TEXTURE0);
        gl.bindTexture(TEXTURE_2D, tex);

        const bindings = hook.getActiveTextureBindings();
        // Legacy enumeration path (no sampler map for this program).
        expect(bindings).toHaveLength(1);
        expect(bindings[0].samplerUniform).toBe('');
    });
});
