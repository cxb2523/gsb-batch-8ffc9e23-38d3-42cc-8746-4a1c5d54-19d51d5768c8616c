/**
 * Minimal onnxruntime-web stub for the local deterministic probe.
 * The probe exercises the procedural fallback (no model file exists in-repo),
 * so INIT's session creation is expected to fail and the worker falls back.
 */
export const env = {
  wasm: {
    wasmPaths: ''
  }
};

export class Tensor {
  type: string;
  data: Float32Array;
  dims: number[];
  constructor(type: string, data: Float32Array, dims: number[]) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
  dispose() {}
}

export class InferenceSession {
  static async create(): Promise<InferenceSession> {
    throw new Error('onnx model unavailable in local probe (procedural fallback expected)');
  }
  async run(): Promise<Record<string, Tensor>> {
    throw new Error('session not available');
  }
  dispose() {}
}
