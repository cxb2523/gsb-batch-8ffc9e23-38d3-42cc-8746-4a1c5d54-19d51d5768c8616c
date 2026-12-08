import { describe, it, expect } from 'vitest';
import * as api from '../src/index';
import { AutoRigger, RiggingEngine } from '../src/core/AutoRigger';
import { JointType } from '../src/types';

describe('package public entry (README contract)', () => {
  it('exports AutoRigger under both names and the JointType enum', () => {
    expect(api.AutoRigger).toBe(AutoRigger);
    expect(api.RiggingEngine).toBe(RiggingEngine);
    expect(api.JointType.Hips).toBe('Hips');
    expect(JointType.Head).toBe('Head');
    expect(typeof api.computeSkinWeights).toBe('function');
    expect(typeof api.buildProceduralSkeleton).toBe('function');
    expect(typeof api.MeshAnalyzer).toBe('function');
  });
});
