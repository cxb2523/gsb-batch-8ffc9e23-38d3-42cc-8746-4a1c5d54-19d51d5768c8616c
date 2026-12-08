export * from './math/Vec3';
export * from './math/Vertex';
export * from './math/Bone';
export * from './math/Distance';
export * from './math/HeatDiffusion';
export * from './math/WeightSolver';
export * from './core/Skinning';
export * from './core/Rig';
export * from './math/Bounds';

// Primary public API advertised in README / examples.
export { AutoRigger, RiggingEngine } from './core/AutoRigger';
export type { AutoRiggerOptions } from './core/AutoRigger';
export { RigRequestTimeoutError } from './core/AutoRigger';
export { MeshAnalyzer } from './topology/MeshAnalyzer';
export type { BoundBinding } from './topology/MeshAnalyzer';

// Transport-independent deterministic rigging core (shared by the worker and
// available to direct consumers / verification harnesses).
export * from './core/rigPipeline';

// Domain types and the canonical joint enumeration.
export { JointType } from './types';
export type {
  Vector3D,
  Joint,
  SkeletonRig,
  RiggingOptions,
  IKTarget
} from './types';
