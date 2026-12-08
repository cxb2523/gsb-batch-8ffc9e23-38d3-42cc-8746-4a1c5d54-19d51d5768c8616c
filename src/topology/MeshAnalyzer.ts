import * as THREE from 'three';
import { SkeletonRig, JointType } from '../types';
import { orderedJointTypes } from '../core/rigPipeline';

export interface BoundBinding {
  skinnedMesh: THREE.SkinnedMesh;
  bones: THREE.Bone[];
  root: THREE.Bone;
  skeleton: THREE.Skeleton;
}

export class MeshAnalyzer {
  /**
   * Clones the source geometry (so the original mesh bounds/attributes are
   * untouched), builds the bone hierarchy from the rig, attaches the skin
   * attributes and returns a bound SkinnedMesh.
   *
   * Bone order follows `orderedJointTypes(rig)` — the exact same ordering used
   * by `computeSkinWeights` when writing skin indices — so every skin index
   * addresses the correct `THREE.Skeleton.bones` entry on every transport path.
   */
  public bindSkeletonWithWeights(
    mesh: THREE.Mesh,
    rig: SkeletonRig,
    skinIndicesArr: Uint16Array,
    skinWeightsArr: Float32Array
  ): THREE.SkinnedMesh {
    const geometry = mesh.geometry.clone();
    const { bones, root } = this.createBones(rig);

    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndicesArr, 4));
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeightsArr, 4));

    const skinnedMesh = new THREE.SkinnedMesh(geometry, mesh.material);

    // Attach the root before constructing the Skeleton / binding so that bone
    // world matrices (and therefore bone inverses) are computed from the real
    // rest pose rather than stale identity matrices. This ordering is valid
    // across three.js versions (newer bind() also recalculates inverses).
    skinnedMesh.add(root);
    skinnedMesh.updateMatrixWorld(true);

    const skeleton = new THREE.Skeleton(bones);
    skeleton.calculateInverses();
    skinnedMesh.bind(skeleton);
    skinnedMesh.updateMatrixWorld(true);

    return skinnedMesh;
  }

  /**
   * Builds THREE.Bone instances and parent-child transforms from the rig.
   * Root joints (joints never referenced as a hierarchy child) get their
   * absolute rest position; every other bone is positioned relative to its
   * parent, matching the coordinates emitted by the procedural joint detector.
   */
  public createBones(rig: SkeletonRig): { bones: THREE.Bone[]; root: THREE.Bone } {
    const boneMap = new Map<JointType, THREE.Bone>();
    const ordered = orderedJointTypes(rig);

    for (const type of ordered) {
      const bone = new THREE.Bone();
      bone.name = type;
      boneMap.set(type, bone);
    }

    // Every joint that appears as a child of some hierarchy entry is non-root.
    const childTypes = new Set<JointType>();
    for (const children of Object.values(rig.hierarchy ?? {})) {
      for (const childType of children) childTypes.add(childType);
    }

    let root: THREE.Bone | null = null;

    for (const parentType of ordered) {
      const parentBone = boneMap.get(parentType);
      const parentJoint = rig.joints[parentType];
      if (!parentBone || !parentJoint) continue;

      const isRoot = !childTypes.has(parentType);
      if (isRoot) {
        parentBone.position.set(parentJoint.position.x, parentJoint.position.y, parentJoint.position.z);
        if (!root) root = parentBone;
      }

      const children = rig.hierarchy?.[parentType] || [];
      for (const childType of children) {
        const childBone = boneMap.get(childType);
        const childJoint = rig.joints[childType];
        if (!childBone || !childJoint) continue;

        childBone.position.set(
          childJoint.position.x - parentJoint.position.x,
          childJoint.position.y - parentJoint.position.y,
          childJoint.position.z - parentJoint.position.z
        );

        parentBone.add(childBone);
      }
    }

    // Fallback for rigs without an explicit root marker / empty hierarchy:
    // the first bone in canonical order is the attachment root.
    const bones = ordered.map((t) => boneMap.get(t)).filter((b): b is THREE.Bone => Boolean(b));
    if (!root) root = bones[0];

    return { bones, root: root ?? new THREE.Bone() };
  }
}
