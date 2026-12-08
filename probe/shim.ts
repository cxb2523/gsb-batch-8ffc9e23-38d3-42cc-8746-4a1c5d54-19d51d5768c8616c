/**
 * Provides a browser-like `self` global so the real worker module
 * (src/worker/rigWorker.ts, which assigns `self.onmessage` and calls
 * `self.postMessage`) can be hosted in the Node probe process.
 */
export interface SelfShim {
  onmessage: ((e: MessageEvent) => void) | null;
  postMessage: ((message: any, transfer?: any[]) => void) | null;
  [key: string]: any;
}

export const selfShim: SelfShim = {
  onmessage: null,
  postMessage: null
};

export function installSelfShim(): SelfShim {
  (globalThis as any).self = selfShim;
  return selfShim;
}
