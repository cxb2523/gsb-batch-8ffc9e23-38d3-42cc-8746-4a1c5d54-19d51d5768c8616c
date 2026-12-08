/**
 * index-utils — Safe index buffer handling for reconstructed primitives.
 *
 * Index data must always be interpreted against the vertex count of the
 * specific primitive/model it belongs to. Index values outside
 * `[0, vertexCount)` would cause out-of-bounds access in previewers and
 * invalid glTF accessors; instead of clamping (which silently produces wrong
 * geometry) we drop the offending face(s).
 *
 * The sanitizer is topology-aware:
 *   - POINTS            → drop out-of-range points
 *   - LINES             → drop bad line segments (pairs)
 *   - TRIANGLES         → drop bad triangles (triples)
 *   - LINE_STRIP/LOOP   → surviving segments are re-emitted as LINES
 *   - TRIANGLE_STRIP/FAN→ surviving faces are re-emitted as TRIANGLES
 *
 * The input typed array is never mutated; a filtered copy is returned.
 */

export type IndexArray = Uint16Array | Uint32Array;

/* WebGL draw modes (subset used by the ripper). */
export const DRAW_MODE = {
    POINTS: 0x0000,
    LINES: 0x0001,
    LINE_LOOP: 0x0002,
    LINE_STRIP: 0x0003,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    TRIANGLE_FAN: 0x0006,
} as const;

export interface SanitizedIndices {
    /** Filtered index array (same component type as input), or null when no
     *  face survived. */
    indices: IndexArray | null;
    /** Output topology mode — may be rewritten for strip/fan input. */
    mode: number;
    /** Number of faces/groups in the original index stream. */
    totalFaces: number;
    /** Number of faces/groups dropped because they referenced OOB vertices. */
    droppedFaces: number;
    /** Number of individual index values that were out of range. */
    droppedIndices: number;
}

function isValidIndex(value: number, vertexCount: number): boolean {
    return Number.isInteger(value) && value >= 0 && value < vertexCount;
}

/**
 * Filter index faces against a per-primitive vertex count.
 *
 * @param indices     raw decoded indices for THIS primitive only
 * @param vertexCount number of vertices in THIS primitive's position stream
 * @param mode        WebGL draw mode of the draw call
 */
export function sanitizeIndexFaces(
    indices: IndexArray,
    vertexCount: number,
    mode: number,
): SanitizedIndices {
    const originalCtor = indices.constructor as new (length: number) => IndexArray;
    const result: SanitizedIndices = {
        indices: null,
        mode,
        totalFaces: 0,
        droppedFaces: 0,
        droppedIndices: 0,
    };

    if (!indices || indices.length === 0 || vertexCount <= 0) {
        result.totalFaces = indices ? indices.length : 0;
        result.droppedFaces = result.totalFaces;
        result.droppedIndices = indices ? indices.length : 0;
        return result;
    }

    const bad = (v: number): boolean => !isValidIndex(v, vertexCount);
    const countBadValues = (vals: number[]): number => vals.reduce((n, v) => n + (bad(v) ? 1 : 0), 0);

    // Collect surviving output index values and the output mode.
    const outValues: number[] = [];
    let outputMode = mode;

    const keepGroup = (values: number[]): boolean => {
        const badCount = countBadValues(values);
        result.droppedIndices += badCount;
        if (badCount > 0) {
            result.droppedFaces++;
            return false;
        }
        outValues.push(...values);
        return true;
    };

    switch (mode) {
        case DRAW_MODE.POINTS: {
            result.totalFaces = indices.length;
            for (let i = 0; i < indices.length; i++) {
                keepGroup([indices[i]]);
            }
            break;
        }

        case DRAW_MODE.LINES: {
            const groups = Math.floor(indices.length / 2);
            result.totalFaces = groups;
            for (let g = 0; g < groups; g++) {
                keepGroup([indices[g * 2], indices[g * 2 + 1]]);
            }
            // Trailing unpaired index is not a renderable group; count it.
            if (indices.length % 2 === 1) {
                result.totalFaces += 1;
                result.droppedFaces += 1;
                result.droppedIndices += 1;
            }
            break;
        }

        case DRAW_MODE.LINE_STRIP: {
            // Segments are (i, i+1); re-emit survivors as disjoint LINES.
            outputMode = DRAW_MODE.LINES;
            result.totalFaces = Math.max(0, indices.length - 1);
            for (let i = 0; i + 1 < indices.length; i++) {
                keepGroup([indices[i], indices[i + 1]]);
            }
            break;
        }

        case DRAW_MODE.LINE_LOOP: {
            // Segments (i, i+1) plus the closing (last, 0); re-emit as LINES.
            outputMode = DRAW_MODE.LINES;
            result.totalFaces = indices.length;
            for (let i = 0; i < indices.length; i++) {
                const a = indices[i];
                const b = indices[(i + 1) % indices.length];
                keepGroup([a, b]);
            }
            break;
        }

        case DRAW_MODE.TRIANGLE_STRIP: {
            // Triangles are windows (i, i+1, i+2); re-emit as TRIANGLES.
            outputMode = DRAW_MODE.TRIANGLES;
            result.totalFaces = Math.max(0, indices.length - 2);
            for (let i = 0; i + 2 < indices.length; i++) {
                keepGroup([indices[i], indices[i + 1], indices[i + 2]]);
            }
            break;
        }

        case DRAW_MODE.TRIANGLE_FAN: {
            // Triangles are (0, i, i+1); re-emit as TRIANGLES.
            outputMode = DRAW_MODE.TRIANGLES;
            result.totalFaces = Math.max(0, indices.length - 2);
            for (let i = 1; i + 1 < indices.length; i++) {
                keepGroup([indices[0], indices[i], indices[i + 1]]);
            }
            break;
        }

        case DRAW_MODE.TRIANGLES:
        default: {
            // Unknown modes are treated as contiguous triangle groups — the
            // common case for ripped model data.
            outputMode = DRAW_MODE.TRIANGLES;
            const groups = Math.floor(indices.length / 3);
            result.totalFaces = groups;
            for (let g = 0; g < groups; g++) {
                keepGroup([indices[g * 3], indices[g * 3 + 1], indices[g * 3 + 2]]);
            }
            const remainder = indices.length % 3;
            if (remainder > 0) {
                result.totalFaces += 1;
                result.droppedFaces += 1;
                result.droppedIndices += remainder;
            }
            break;
        }
    }

    result.mode = outputMode;

    if (outValues.length > 0) {
        const out = new originalCtor(outValues.length);
        for (let i = 0; i < outValues.length; i++) out[i] = outValues[i];
        result.indices = out;
    }

    return result;
}

/**
 * Quick check whether any index value is outside the vertex range.
 * Useful for fast paths / diagnostics without building a filtered copy.
 */
export function hasOutOfRangeIndices(indices: IndexArray, vertexCount: number): boolean {
    for (let i = 0; i < indices.length; i++) {
        if (!isValidIndex(indices[i], vertexCount)) return true;
    }
    return false;
}
