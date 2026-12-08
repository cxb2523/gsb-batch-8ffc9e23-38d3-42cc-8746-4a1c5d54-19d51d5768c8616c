import paper from 'paper';

export type StrokeJoinType = 'miter' | 'bevel' | 'round';
export type StrokeCapType = 'round' | 'butt';
export type OffsetAlgorithm = 'auto' | 'adaptive' | 'legacy' | 'split' | 'robust';
export type PathType = paper.Path | paper.CompoundPath;
const MAX_RECURSION_DEPTH = 12;
const AREA_EPSILON_FACTOR = Number.EPSILON * 1024;
const INTERIOR_CLEARANCE_FACTOR = 0.995;
type HandleType = 'handleIn' | 'handleOut';

interface OffsetStrategy {
  algorithm: Exclude<OffsetAlgorithm, 'auto'>;
  splitSelfIntersectingCurves: boolean;
  guardInsideJoins: boolean;
  simplifySelfIntersectingStroke: boolean;
  adaptiveFallback: boolean;
}

export interface OffsetQuality {
  algorithm?: OffsetAlgorithm;
  score: number;
  warnings: string[];
  selfIntersections: number;
  containmentErrors: number;
  distanceErrors: number;
  segmentCount: number;
  area: number;
}

export interface OffsetQualityOptions {
  stroke?: boolean;
  join?: StrokeJoinType;
  cap?: StrokeCapType;
}

const STRATEGIES: OffsetStrategy[] = [
  {
    algorithm: 'adaptive',
    splitSelfIntersectingCurves: true,
    guardInsideJoins: true,
    simplifySelfIntersectingStroke: true,
    adaptiveFallback: true,
  },
  {
    algorithm: 'robust',
    splitSelfIntersectingCurves: true,
    guardInsideJoins: true,
    simplifySelfIntersectingStroke: true,
    adaptiveFallback: false,
  },
  {
    algorithm: 'split',
    splitSelfIntersectingCurves: true,
    guardInsideJoins: false,
    simplifySelfIntersectingStroke: false,
    adaptiveFallback: false,
  },
  {
    algorithm: 'legacy',
    splitSelfIntersectingCurves: false,
    guardInsideJoins: false,
    simplifySelfIntersectingStroke: false,
    adaptiveFallback: false,
  },
];

// Adaptive already evaluates the strict robust candidate, so running robust again in auto is redundant.
const AUTO_STRATEGIES = STRATEGIES.filter((strategy) => strategy.algorithm !== 'robust');

function getStrategy(algorithm: OffsetAlgorithm): OffsetStrategy {
  if (algorithm === 'auto') {
    return STRATEGIES[0];
  }
  return STRATEGIES.find((strategy) => strategy.algorithm === algorithm) || STRATEGIES[0];
}

/**
 * Offset the start/terminal segment of a bezier curve
 * @param segment segment to offset
 * @param curve curve to offset
 * @param handleNormal the normal of the the line formed of two handles
 * @param offset offset value
 */
function offsetSegment(segment: paper.Segment, curve: paper.Curve, handleNormal: paper.Point, offset: number) {
  const isFirst = segment.curve === curve;
  // get offset vector
  const offsetVector = (curve.getNormalAtTime(isFirst ? 0 : 1)).multiply(offset);
  // get offset point
  const point = segment.point.add(offsetVector);
  const newSegment = new paper.Segment(point);
  // handleOut for start segment & handleIn for terminal segment
  const handle = (isFirst ? 'handleOut' : 'handleIn') as HandleType;
  newSegment[handle] = segment[handle]!.add(handleNormal.subtract(offsetVector).divide(2));
  return newSegment;
}

/**
 * Adaptive offset a curve by repeatly apply the approximation proposed by Tiller and Hanson.
 * @param curve curve to offset
 * @param offset offset value
 */
function adaptiveOffsetCurve(curve: paper.Curve, offset: number, strategy: OffsetStrategy, recursionTime = 0): paper.Segment[] {
  const hNormal = (new paper.Curve(curve.segment1.handleOut!.add(curve.segment1.point), new paper.Point(0, 0),
    new paper.Point(0, 0), curve.segment2.handleIn!.add(curve.segment2.point))).getNormalAtTime(0.5).multiply(offset);
  const segment1 = offsetSegment(curve.segment1, curve, hNormal, offset);
  const segment2 = offsetSegment(curve.segment2, curve, hNormal, offset);
  const threshold = Math.min(Math.abs(offset) / 10, 1);
  const minCurveLength = Math.max(threshold * 0.25, 0.0001);
  if (recursionTime >= MAX_RECURSION_DEPTH || curve.length <= minCurveLength) {
    return [segment1, segment2];
  }
  // divide && re-offset
  const offsetCurve = new paper.Curve(segment1, segment2);
  const offsetCurveIntersections = offsetCurve.getIntersections(offsetCurve);
  const midOffset = offsetCurve.getPointAtTime(0.5).getDistance(curve.getPointAtTime(0.5));
  const needsSplit = strategy.splitSelfIntersectingCurves
    ? offsetCurveIntersections.length > 0 || Math.abs(midOffset - Math.abs(offset)) > threshold
    : offsetCurveIntersections.length === 0 && Math.abs(midOffset - Math.abs(offset)) > threshold;
  if (needsSplit) {
    const subCurve = curve.divideAtTime(0.5);
    if (subCurve != null) {
      return adaptiveOffsetCurve(curve, offset, strategy, recursionTime + 1)
        .concat(adaptiveOffsetCurve(subCurve, offset, strategy, recursionTime + 1));
    }
  }
  return [segment1, segment2];
}

/**
 * Create a round join segment between two adjacent segments.
 */
function makeRoundJoin(segment1: paper.Segment, segment2: paper.Segment, originPoint: paper.Point, radius: number) {
  const through = segment1.point.subtract(originPoint).add(segment2.point.subtract(originPoint))
    .normalize(Math.abs(radius)).add(originPoint);
  const arc = new paper.Path.Arc({ from: segment1.point, to: segment2.point, through, insert: false });
  segment1.handleOut = arc.firstSegment.handleOut;
  segment2.handleIn = arc.lastSegment.handleIn;
  return arc.segments.length === 3 ? arc.segments[1] : null;
}

function det(p1: paper.Point, p2: paper.Point) {
  return p1.x * p2.y - p1.y * p2.x;
}

/**
 * Get the intersection point of point based lines
 */
function getPointLineIntersections(p1: paper.Point, p2: paper.Point, p3: paper.Point, p4: paper.Point) {
  const l1 = p1.subtract(p2);
  const l2 = p3.subtract(p4);
  const dl1 = det(p1, p2);
  const dl2 = det(p3, p4);
  return new paper.Point(dl1 * l2.x - l1.x * dl2, dl1 * l2.y - l1.y * dl2).divide(det(l1, l2));
}

/**
 * Connect two adjacent bezier curve, each curve is represented by two segments,
 * create different types of joins or simply removal redundant segment.
 */
function isOutsideJoin(origin: paper.Segment, offset: number) {
  const previousCurve = origin.previous?.curve;
  const nextCurve = origin.curve;
  if (!previousCurve || !nextCurve) {
    return true;
  }
  const tangentIn = previousCurve.getTangentAtTime(1);
  const tangentOut = nextCurve.getTangentAtTime(0);
  const turn = det(tangentIn, tangentOut);
  return Math.abs(turn) < 1e-9 || turn * offset > 0;
}

function connectAdjacentBezier(segments1: paper.Segment[], segments2: paper.Segment[], origin: paper.Segment, joinType: StrokeJoinType, offset: number, limit: number, closed: boolean, strategy: OffsetStrategy) {
  const curve1 = new paper.Curve(segments1[0], segments1[1]);
  const curve2 = new paper.Curve(segments2[0], segments2[1]);
  const intersection = curve1.getIntersections(curve2);
  const distance = segments1[1].point.getDistance(segments2[0].point);
  const shouldJoin = !closed || !strategy.guardInsideJoins || isOutsideJoin(origin, offset);
  if (origin.isSmooth()) {
    segments2[0].handleOut = segments2[0].handleOut!.project(origin.handleOut!);
    segments2[0].handleIn = segments1[1].handleIn!.project(origin.handleIn!);
    segments2[0].point = segments1[1].point.add(segments2[0].point).divide(2);
    segments1.pop();
  } else {
    if (intersection.length === 0) {
      if (distance > Math.abs(offset) * 0.1) {
        // connect
        switch (joinType) {
          case 'miter':
            if (shouldJoin) {
              const join = getPointLineIntersections(curve1.point2, curve1.point2.add(curve1.getTangentAtTime(1)),
                curve2.point1, curve2.point1.add(curve2.getTangentAtTime(0)));
              // prevent sharp angle
              const joinOffset = Math.max(join.getDistance(curve1.point2), join.getDistance(curve2.point1));
              if (joinOffset < Math.abs(offset) * limit) {
                segments1.push(new paper.Segment(join));
              }
            }
            break;
          case 'round':
            if (shouldJoin) {
              const mid = makeRoundJoin(segments1[1], segments2[0], origin.point, offset);
              if (mid) {
                segments1.push(mid);
              }
            }
            break;
          default: break;
        }
      } else {
        segments2[0].handleIn = segments1[1].handleIn;
        segments1.pop();
      }
    } else {
      const second1 = curve1.divideAt(intersection[0]);
      if (second1) {
        const join = second1.segment1;
        const second2 = curve2.divideAt(curve2.getIntersections(curve1)[0]);
        join.handleOut = second2 ? second2.segment1.handleOut : segments2[0].handleOut;
        segments1.pop();
        segments2[0] = join;
      } else {
        segments2[0].handleIn = segments1[1].handleIn;
        segments1.pop();
      }
    }
  }
}

/**
 * Connect all the segments together.
 */
function connectBeziers(rawSegments: paper.Segment[][], join: StrokeJoinType, source: paper.Path, offset: number, limit: number, strategy: OffsetStrategy) {
  const originSegments = source.segments;
  const first = rawSegments[0].slice();
  for (let i = 0; i < rawSegments.length - 1; ++i) {
    connectAdjacentBezier(rawSegments[i], rawSegments[i + 1], originSegments[i + 1], join, offset, limit, source.closed, strategy);
  }
  if (source.closed) {
    connectAdjacentBezier(rawSegments[rawSegments.length - 1], first, originSegments[0], join, offset, limit, source.closed, strategy);
    rawSegments[0][0] = first[0];
  }
  return rawSegments;
}

function reduceSingleChildCompoundPath(path: PathType) {
  if (path.children.length === 1) {
    path = path.children[0] as paper.Path;
    path.remove(); // remove from parent, this is critical, or the style attributes will be ignored
  }
  return path;
}

function getAreaEpsilon(path: PathType) {
  const scale = Math.max(path.bounds.width, path.bounds.height, 1);
  return Math.max(scale * scale * AREA_EPSILON_FACTOR, Number.EPSILON);
}

/** Normalize a path, always clockwise, non-self-intersection, remove numerical debris, and no one-component compound path. */
function normalize(path: PathType) {
  if (path instanceof paper.CompoundPath) {
    path.children
      .filter((child) => !(child as paper.Path).closed)
      .forEach((child) => child.remove());
    if (path.children.length === 1) {
      path = reduceSingleChildCompoundPath(path);
    }
  }
  if (path.closed) {
    const ignoreArea = getAreaEpsilon(path);
    if (!path.clockwise) {
      path.reverse();
    }
    path = path.unite(path, { insert: false }) as PathType;
    path = (path as any).resolveCrossings() as PathType;
    if (path instanceof paper.CompoundPath) {
      path.children
        .filter((child) => !(child as paper.Path).closed || Math.abs((child as PathType).area) < ignoreArea)
        .forEach((child) => child.remove());
      if (path.children.length === 1) {
        return reduceSingleChildCompoundPath(path);
      }
    }
  }
  return path;
}

function cleanupStrokeOutline(path: PathType, offset: number, strategy: OffsetStrategy) {
  let result = normalize(path);
  if (strategy.simplifySelfIntersectingStroke && countSelfIntersections(result) > 0) {
    const simplified = result.clone({ insert: false }) as PathType;
    (simplified as any).simplify(Math.max(Math.min(Math.abs(offset) * 0.02, 0.5), 0.1));
    result = normalize(simplified);
  }
  return result;
}

function isSameDirection(partialPath: paper.Path, fullPath: PathType) {
  const offset1 = partialPath.segments[0].location.offset;
  const offset2 = partialPath.segments[Math.max(1, Math.floor(partialPath.segments.length / 2))].location.offset;
  const sampleOffset = (offset1 + offset2) / 3;
  const originOffset1 = fullPath.getNearestLocation(partialPath.getPointAt(sampleOffset)).offset;
  const originOffset2 = fullPath.getNearestLocation(partialPath.getPointAt(2 * sampleOffset)).offset;
  return originOffset1 < originOffset2;
}

/** Remove self intersection when offset is negative by point direction dectection. */
function removeIntersection(path: PathType) {
  if (path.closed) {
    const newPath = path.unite(path, { insert: false }) as PathType;
    if (newPath instanceof paper.CompoundPath) {
      (newPath.children as paper.Path[]).filter((c) => {
        if (c.segments.length > 1) {
          return !isSameDirection(c, path);
        } else {
          return true;
        }
      }).forEach((c) => c.remove());
      return reduceSingleChildCompoundPath(newPath);
    }
  }
  return path;
}

function getSegments(path: PathType) {
  if (path instanceof paper.CompoundPath) {
    return path.children.map((c) => (c as paper.Path).segments).flat();
  } else {
    return (path as paper.Path).segments;
  }
}

function hasOffsetCurves(path: paper.Path) {
  return path.curves.some((curve) => Number.isFinite(curve.length) && curve.length > 0);
}

/**
 * Remove impossible segments in negative offset condition.
 */
function removeOutsiders(newPath: PathType, path: PathType) {
  const segments = getSegments(newPath).slice();
  segments.forEach((segment) => {
    if (!path.contains(segment.point)) {
      segment.remove();
    }
  });
}

function preparePath(path: paper.Path, offset: number): [paper.Path, number] {
  const source = path.clone({ insert: false }) as paper.Path;
  source.reduce({});
  if (path.closed && !path.clockwise) {
    source.reverse();
    offset = -offset;
  }
  return [source, offset];
}

function getCircularPathRadius(path: paper.Path) {
  if (!path.closed || !path.applyMatrix || path.segments.length !== 4) {
    return null;
  }
  const bounds = path.bounds;
  const radius = (bounds.width + bounds.height) / 4;
  const scaleTolerance = Math.max(radius * 1e-6, 1e-7);
  if (radius <= scaleTolerance || Math.abs(bounds.width - bounds.height) > scaleTolerance) {
    return null;
  }

  const radialTolerance = Math.max(radius * 5e-4, 1e-6);
  const center = bounds.center;
  const sampleTimes = [0, 0.25, 0.5, 0.75, 1];
  const isCircular = path.curves.every((curve) => {
    return sampleTimes.every((time) => {
      const point = curve.getPointAtTime(time);
      return Math.abs(point.getDistance(center) - radius) <= radialTolerance;
    });
  });
  return isCircular ? radius : null;
}

function offsetCircularPath(path: paper.Path, offset: number) {
  const radius = getCircularPathRadius(path);
  if (radius === null) {
    return null;
  }
  const directedOffset = path.clockwise ? offset : -offset;
  const nextRadius = radius + directedOffset;
  const radiusTolerance = Math.max(radius * 1e-6, 1e-7);
  if (nextRadius <= radiusTolerance) {
    return makeEmptyOffsetResult(path);
  }
  const result = new paper.Path.Circle({
    center: path.bounds.center,
    radius: nextRadius,
    insert: false,
  });
  if (result.clockwise !== path.clockwise) {
    result.reverse();
  }
  return result;
}

function offsetSimpleShape(path: paper.Path, offset: number, join: StrokeJoinType, limit: number, strategy: OffsetStrategy): PathType {
  const circularResult = offsetCircularPath(path, offset);
  if (circularResult) {
    return circularResult;
  }
  let source: paper.Path;
  [source, offset] = preparePath(path, offset);
  const curves = source.curves.slice();
  const offsetCurves = curves.map((curve) => adaptiveOffsetCurve(curve, offset, strategy)).flat();
  const raws: paper.Segment[][] = [];
  for (let i = 0; i < offsetCurves.length; i += 2) {
    raws.push(offsetCurves.slice(i, i + 2));
  }
  const segments = connectBeziers(raws, join, source, offset, limit, strategy).flat();
  const newPath = removeIntersection(new paper.Path({ segments, insert: false, closed: path.closed }));
  newPath.reduce({});
  if (source.closed && ((source.clockwise && offset < 0) || (!source.clockwise && offset > 0))) {
    removeOutsiders(newPath, path);
  }
  // recovery path
  if (source.clockwise !== path.clockwise) {
    newPath.reverse();
  }
  let result = normalize(newPath);
  if (source.closed && offset < 0 && hasContainmentLeak(source, result, offset)) {
    const clipped = result.intersect(source, { insert: false }) as PathType;
    result.remove();
    result = normalize(clipped);
  }
  return result;
}

function makeRoundCap(from: paper.Segment, to: paper.Segment, offset: number) {
  const origin = from.point.add(to.point).divide(2);
  const normal = to.point.subtract(from.point).rotate(-90, new paper.Point(0, 0)).normalize(offset);
  const through = origin.add(normal);
  const arc = new paper.Path.Arc({ from: from.point, to: to.point, through, insert: false });
  return arc.segments;
}

/**
 * The arc-based round cap can fall short of the spine endpoint when the spine
 * curves into the cap, leaving the endpoint outside its own stroke outline.
 * Guarantee the round-cap contract by unioning a radius-|offset| disk centered
 * on each open endpoint; the disk adds area only where the arc missed.
 */
function repairRoundCaps(outline: PathType, source: paper.Path, halfWidth: number): PathType {
  if (source.closed || source.segments.length < 2) {
    return outline;
  }
  const endpoints = [source.firstSegment.point, source.lastSegment.point];
  let repaired = outline;
  endpoints.forEach((center) => {
    const disk = new paper.Path.Circle({ center, radius: halfWidth, insert: false });
    const next = repaired.unite(disk, { insert: false }) as PathType;
    repaired.remove();
    disk.remove();
    repaired = next;
  });
  return repaired;
}

/**
 * Ground-truth stroke outline: the union of radius-halfWidth primitives along
 * the flattened spine. Round caps use full capsules (rectangle plus two
 * half-disks); butt caps use flat-ended rectangles so the outline stops exactly
 * at each open endpoint. Used only when the contour-based outline fails the
 * coverage contract.
 */
function buildCapsuleStroke(source: paper.Path, halfWidth: number, cap: StrokeCapType): PathType {
  if (source.closed) {
    const buffer = makeBoundaryBuffer(source, halfWidth);
    return buffer ? normalize(buffer) : new paper.Path({ insert: false });
  }
  const flatness = Math.max(0.01, Math.min(halfWidth * 0.02, 0.5));
  const flattened = source.clone({ insert: false }) as paper.Path;
  flattened.flatten(flatness);
  const parts = new Array<paper.Path>();
  flattened.segments.forEach((segment) => {
    const next = segment.next;
    if (!next) {
      return;
    }
    const delta = next.point.subtract(segment.point);
    if (delta.length <= 1e-8) {
      return;
    }
    const direction = delta.normalize(halfWidth);
    const normal = direction.rotate(90, new paper.Point(0, 0));
    if (cap === 'round') {
      const capsule = new paper.Path({ segments: [segment.point.add(normal)], insert: false });
      capsule.lineTo(next.point.add(normal));
      capsule.arcTo(next.point.add(direction), next.point.subtract(normal));
      capsule.lineTo(segment.point.subtract(normal));
      capsule.arcTo(segment.point.subtract(direction), segment.point.add(normal));
      capsule.closed = true;
      parts.push(capsule);
    } else {
      const rectangle = new paper.Path({
        segments: [
          segment.point.add(normal),
          next.point.add(normal),
          next.point.subtract(normal),
          segment.point.subtract(normal),
        ],
        closed: true,
        insert: false,
      });
      parts.push(rectangle);
    }
  });
  flattened.remove();
  if (parts.length === 0) {
    return new paper.Path({ insert: false });
  }
  let level = parts as PathType[];
  while (level.length > 1) {
    const nextLevel = new Array<PathType>();
    for (let i = 0; i < level.length; i += 2) {
      if (i + 1 === level.length) {
        nextLevel.push(level[i]);
        continue;
      }
      const united = level[i].unite(level[i + 1], { insert: false }) as PathType;
      level[i].remove();
      level[i + 1].remove();
      nextLevel.push(united);
    }
    level = nextLevel;
  }
  return normalize(level[0]);
}

function connectSide(outer: PathType, inner: paper.Path, offset: number, cap: StrokeCapType): paper.Path {
  if (outer instanceof paper.CompoundPath) {
    let cs = outer.children.map((c) => ({ c, a: Math.abs((c as paper.Path).area) }));
    cs = cs.sort((c1, c2) => c2.a - c1.a);
    outer = cs[0].c as paper.Path;
  }
  const oSegments = (outer as paper.Path).segments.slice();
  const iSegments = inner.segments.slice();
  switch (cap) {
    case 'round':
      const heads = makeRoundCap(iSegments[iSegments.length - 1], oSegments[0], offset);
      const tails = makeRoundCap(oSegments[oSegments.length - 1], iSegments[0], offset);
      const result = new paper.Path({ segments: heads.concat(oSegments, tails, iSegments), closed: true, insert: false });
      result.reduce({});
      return result;
    default: return new paper.Path({ segments: oSegments.concat(iSegments), closed: true, insert: false });
  }
}

function offsetSimpleStroke(path: paper.Path, offset: number, join: StrokeJoinType, cap: StrokeCapType, limit: number, strategy: OffsetStrategy): PathType {
  offset = path.closed && !path.clockwise ? -offset : offset;
  const positiveOffset = offsetSimpleShape(path, offset, join, limit, strategy);
  const negativeOffset = offsetSimpleShape(path, -offset, join, limit, strategy);
  if (path.closed) {
    return cleanupStrokeOutline(positiveOffset.subtract(negativeOffset, { insert: false }) as PathType, offset, strategy);
  } else {
    let inner = negativeOffset;
    let holes = new Array<paper.Path>();
    if (negativeOffset instanceof paper.CompoundPath) {
      holes = negativeOffset.children.filter((c) => (c as paper.Path).closed) as paper.Path[];
      holes.forEach((h) => h.remove());
      inner = negativeOffset.children[0] as paper.Path;
    }
    inner.reverse();
    let final = connectSide(positiveOffset, inner as paper.Path, offset, cap) as PathType;
    if (holes.length > 0) {
      for (const hole of holes) {
        final = final.subtract(hole, { insert: false }) as PathType;
      }
    }
    if (cap === 'round') {
      final = repairRoundCaps(final, path, Math.abs(offset)) as paper.Path;
    }
    let cleaned = cleanupStrokeOutline(final, offset, strategy);
    if (countStrokeCoverageErrors(path, cleaned, Math.abs(offset)) > 0) {
      // Curved tails can leave an offset rail short of the requested width, and
      // a closed spine whose narrow features self-overlap loses its center when
      // the inner contour is subtracted; fall back to the morphological capsule
      // outline, which always covers the spine and both rails.
      const capsule = buildCapsuleStroke(path, Math.abs(offset), cap);
      if (countStrokeCoverageErrors(path, capsule, Math.abs(offset)) === 0) {
        cleaned.remove();
        cleaned = capsule;
      } else {
        capsule.remove();
      }
    }
    return cleaned;
  }
}

function getChildPaths(path: PathType): paper.Path[] {
  if (path instanceof paper.CompoundPath) {
    return path.children as paper.Path[];
  }
  return [path as paper.Path];
}

function finiteNumber(value: number) {
  return Number.isFinite(value);
}

function countSelfIntersections(path: PathType) {
  if (!path.closed) {
    return 0;
  }
  try {
    const children = getChildPaths(path);
    let count = 0;
    children.forEach((child, index) => {
      count += child.getIntersections(child)
        .filter((location) => location.isCrossing() || location.hasOverlap())
        .length;
      for (let i = index + 1; i < children.length; i += 1) {
        count += child.getIntersections(children[i])
          .filter((location) => location.isCrossing() || location.hasOverlap())
          .length;
      }
    });
    return count;
  } catch (error) {
    return 0;
  }
}

function needsAdditionalNormalization(path: PathType) {
  if (!(path instanceof paper.CompoundPath)) {
    return false;
  }
  const children = path.children as paper.Path[];
  return children.some((child) => !child.closed || child.segments.length === 0)
    || countSelfIntersections(path) > 0;
}

function samplePoints(path: PathType, maxPerChild = 16) {
  const points: paper.Point[] = [];
  getChildPaths(path).forEach((child) => {
    if (!child.length || child.segments.length === 0) {
      return;
    }
    const count = Math.min(maxPerChild, Math.max(4, Math.ceil(child.length / 30)));
    for (let i = 0; i < count; i += 1) {
      const ratio = child.closed ? i / count : i / Math.max(count - 1, 1);
      const point = child.getPointAt(child.length * ratio);
      if (point) {
        points.push(point);
      }
    }
  });
  return points;
}

function hasContainmentLeak(source: PathType, result: PathType, offset: number) {
  const tolerance = Math.max(Math.abs(offset) * 0.08, 0.5);
  return samplePoints(result).some((point) => {
    return !containsPoint(source, point) && distanceToPath(source, point) > tolerance;
  });
}

function containsPoint(path: PathType, point: paper.Point) {
  try {
    return path.contains(point);
  } catch (error) {
    return false;
  }
}

function distanceToPath(path: PathType, point: paper.Point) {
  try {
    const nearest = path.getNearestLocation(point);
    return nearest ? nearest.distance : Number.POSITIVE_INFINITY;
  } catch (error) {
    return Number.POSITIVE_INFINITY;
  }
}

function isExpectedJoinOrCapShortcut(location: paper.CurveLocation, options: OffsetQualityOptions) {
  const timeTolerance = 1e-7;
  const atCurveEndpoint = location.time <= timeTolerance || location.time >= 1 - timeTolerance;
  if ((options.join || 'miter') !== 'round' && atCurveEndpoint) {
    return true;
  }
  if (options.stroke && (options.cap || 'butt') !== 'round' && !location.path.closed) {
    const offsetTolerance = Math.max(location.path.length * 1e-8, 1e-7);
    return location.offset <= offsetTolerance || location.path.length - location.offset <= offsetTolerance;
  }
  return false;
}

/**
 * Sample the centerline ("spine") of a stroke source and the points one stroke
 * width to either side. A healthy stroke outline must cover the whole spine and
 * both offset rails; the inner rail of a tight bend may legitimately approach
 * the spine, so boundary-distance heuristics cannot judge stroke quality.
 */
function sampleStrokeCoveragePoints(path: PathType, halfWidth: number) {
  const samples = new Array<{ point: paper.Point }>();
  const perChild = 24;
  getChildPaths(path).forEach((child) => {
    if (!child.length || child.segments.length === 0) {
      return;
    }
    const count = Math.min(perChild, Math.max(6, Math.ceil(child.length / 12)));
    for (let i = 0; i < count; i += 1) {
      const ratio = child.closed ? i / count : i / Math.max(count - 1, 1);
      const offset = child.length * ratio;
      const point = child.getPointAt(offset);
      if (!point) {
        continue;
      }
      samples.push({ point });
      // A butt cap ends at the spine endpoint, so width rails only exist away
      // from open endpoints; sampling them there would report a false collapse.
      const atOpenEndpoint = !child.closed && (i === 0 || i === count - 1);
      if (atOpenEndpoint) {
        continue;
      }
      let tangent: paper.Point | null = null;
      try {
        tangent = child.getTangentAt(offset);
      } catch (error) {
        tangent = null;
      }
      if (tangent && tangent.length > 0) {
        const normal = tangent.normalize(halfWidth).rotate(90, new paper.Point(0, 0));
        samples.push({ point: point.add(normal) });
        samples.push({ point: point.subtract(normal) });
      }
    }
  });
  return samples;
}

/**
 * A stroke outline is collapsed only when it fails to cover the stroke spine or
 * its two offset rails. Short boundary-to-spine distances on the inner side of
 * tight bends (or at caps/joins) are expected geometry, not collapse.
 */
function countStrokeCoverageErrors(source: PathType, result: PathType, halfWidth: number) {
  if (getSegments(result).length === 0) {
    return 0;
  }
  const tolerance = Math.max(halfWidth * 0.12, 0.5);
  let errors = 0;
  sampleStrokeCoveragePoints(source, halfWidth).forEach(({ point }) => {
    if (containsPoint(result, point)) {
      return;
    }
    // Allow numerical grazing at the outline boundary rather than flagging it.
    const gap = distanceToPath(result, point);
    if (!Number.isFinite(gap) || gap > tolerance) {
      errors += 1;
    }
  });
  return errors;
}

function addWarning(warnings: string[], warning: string) {
  if (warnings.indexOf(warning) === -1) {
    warnings.push(warning);
  }
}

export function analyzeOffsetQuality(source: PathType, result: PathType, offset: number, options: OffsetQualityOptions = {}): OffsetQuality {
  const warnings = new Array<string>();
  const expectedClosed = options.stroke ? true : source.closed;
  const segmentCount = getSegments(result).length;
  const area = Math.abs(result.area || 0);
  const absOffset = Math.abs(offset);
  const allowsEmptyResult = source.closed && offset < 0 && !options.stroke;
  let score = segmentCount * 0.01;
  let containmentErrors = 0;
  let distanceErrors = 0;
  const bounds = result.bounds;

  if (segmentCount === 0) {
    score += allowsEmptyResult ? 500 : 100000;
    addWarning(warnings, 'empty-result');
  }

  if (!bounds || !finiteNumber(bounds.x) || !finiteNumber(bounds.y) || !finiteNumber(bounds.width) || !finiteNumber(bounds.height)) {
    score += 100000;
    addWarning(warnings, 'non-finite-bounds');
  }

  if (result.closed !== expectedClosed && !(allowsEmptyResult && segmentCount === 0)) {
    score += 50000;
    addWarning(warnings, 'unexpected-closed-state');
  }

  const selfIntersections = countSelfIntersections(result);
  if (selfIntersections > 0) {
    score += selfIntersections * 10000;
    addWarning(warnings, 'self-intersection');
  }

  if (source.closed && result.closed && !options.stroke) {
    const sourceArea = Math.abs(source.area || 0);
    if (sourceArea > 0 && offset > 0 && area < sourceArea * 0.95) {
      score += ((sourceArea - area) / sourceArea) * 2000;
      addWarning(warnings, 'positive-offset-area-shrank');
    }
    if (sourceArea > 0 && offset < 0 && area > sourceArea * 1.05) {
      score += ((area - sourceArea) / sourceArea) * 2000;
      addWarning(warnings, 'negative-offset-area-grew');
    }
    if (sourceArea > 0 && offset > 0) {
      const sourceBounds = source.bounds;
      const centerShift = result.bounds.center.getDistance(sourceBounds.center);
      const centerTolerance = Math.max(absOffset * 1.15, Math.min(sourceBounds.width, sourceBounds.height) * 0.08);
      if (centerShift > centerTolerance) {
        score += (centerShift - centerTolerance) * 80;
        addWarning(warnings, 'offset-center-shift');
      }
    }

    const containmentTolerance = Math.max(absOffset * 0.08, 0.5);
    const containmentSamples = offset >= 0 ? samplePoints(source) : samplePoints(result);
    containmentSamples.forEach((point) => {
      const container = offset >= 0 ? result : source;
      if (!containsPoint(container, point) && distanceToPath(container, point) > containmentTolerance) {
        containmentErrors += 1;
      }
    });
    if (containmentErrors > 0) {
      score += containmentErrors * 150;
      addWarning(warnings, offset >= 0 ? 'source-outside-positive-offset' : 'negative-offset-outside-source');
    }
  }

  if (absOffset > 0.001) {
    if (options.stroke) {
      // Stroke outlines are rings around a centerline: their inner boundary is
      // legitimately close to the spine at tight bends, caps, and joins, so a
      // boundary-distance check produces false positives. Verify instead that
      // the outline covers the spine and both width rails.
      distanceErrors = countStrokeCoverageErrors(source, result, absOffset);
      if (distanceErrors > 0) {
        score += distanceErrors * 200;
        addWarning(warnings, 'offset-distance-collapse');
      }
    } else {
      const distanceTolerance = Math.max(absOffset * 0.7, 0.75);
      samplePoints(result).forEach((point) => {
        let nearest: paper.CurveLocation | null = null;
        try {
          nearest = source.getNearestLocation(point);
        } catch (error) {
          nearest = null;
        }
        if (nearest && finiteNumber(nearest.distance) && nearest.distance < distanceTolerance
          && !isExpectedJoinOrCapShortcut(nearest, options)) {
          distanceErrors += 1;
        }
      });
      if (distanceErrors > 0) {
        score += distanceErrors * 200;
        addWarning(warnings, 'offset-distance-collapse');
      }
    }
  }

  return {
    score,
    warnings,
    selfIntersections,
    containmentErrors,
    distanceErrors,
    segmentCount,
    area,
  };
}

interface OffsetCandidate {
  result: PathType;
  qualityOptions: OffsetQualityOptions;
  quality?: OffsetQuality;
}

function needsAutoFallback(quality: OffsetQuality, includeDistanceCollapse = false) {
  return quality.warnings.some((warning) => {
    return includeDistanceCollapse || warning !== 'offset-distance-collapse';
  });
}

function isExpectedEmptyInwardResult(source: PathType, offset: number, quality: OffsetQuality) {
  return source.closed
    && offset < 0
    && quality.segmentCount === 0
    && !hasStrictInteriorClearance(source, offset);
}

function pickBestResult(source: PathType, offset: number, makeResult: (strategy: OffsetStrategy) => OffsetCandidate): PathType {
  let bestResult: PathType | null = null;
  let bestQuality: OffsetQuality | null = null;
  let firstError: Error | null = null;

  for (const strategy of AUTO_STRATEGIES) {
    try {
      const candidate = makeResult(strategy);
      const quality = candidate.quality
        || analyzeOffsetQuality(source, candidate.result, offset, candidate.qualityOptions);
      quality.algorithm = strategy.algorithm;
      if (!bestQuality || quality.score < bestQuality.score) {
        bestResult = candidate.result;
        bestQuality = quality;
      }
      if (strategy.algorithm === 'adaptive'
        && (!needsAutoFallback(
          quality,
          offset < 0 && !candidate.qualityOptions.stroke
        ) || isExpectedEmptyInwardResult(source, offset, quality))) {
        return candidate.result;
      }
    } catch (error) {
      if (!firstError && error instanceof Error) {
        firstError = error;
      }
    }
  }

  if (!bestResult) {
    throw firstError || new Error('Unable to offset path with any algorithm');
  }

  return bestResult;
}

function getNonSelfIntersectionPath(path: PathType) {
  if (path.closed && (!path.clockwise || countSelfIntersections(path) > 0)) {
    return path.unite(path, { insert: false }) as PathType;
  }
  return path;
}

function offsetCompoundChild(child: paper.Path, parent: PathType, offset: number, join: StrokeJoinType, limit: number, strategy: OffsetStrategy): PathType | paper.Item[] | null {
  if (child.segments.length <= 1) {
    return null;
  }
  if (!isSameDirection(child, parent)) {
    child.reverse();
  }
  let childOffset = offsetSimpleShape(child, offset, join, limit, strategy);
  if (needsAdditionalNormalization(childOffset)) {
    childOffset = normalize(childOffset);
  }
  if (childOffset.clockwise !== child.clockwise) {
    childOffset.reverse();
  }
  if (childOffset instanceof paper.CompoundPath) {
    childOffset.applyMatrix = true;
    return childOffset.children;
  }
  return childOffset;
}

interface CompoundContourGroup {
  outer: paper.Path;
  holes: paper.Path[];
}

function groupCompoundContours(children: paper.Path[]) {
  const groups = children
    .filter((child) => child.clockwise)
    .map((outer) => ({ outer, holes: [] } as CompoundContourGroup));
  const standalone = new Array<paper.Path>();

  children.filter((child) => !child.clockwise).forEach((hole) => {
    const holeArea = Math.abs(hole.area);
    let parentIndex = -1;
    let parentArea = Number.POSITIVE_INFINITY;
    groups.forEach((group, index) => {
      const outerArea = Math.abs(group.outer.area);
      if (outerArea > holeArea && outerArea < parentArea && group.outer.contains(hole.interiorPoint)) {
        parentIndex = index;
        parentArea = outerArea;
      }
    });
    if (parentIndex >= 0) {
      groups[parentIndex].holes.push(hole);
    } else {
      standalone.push(hole);
    }
  });

  return { groups, standalone };
}

function asCompoundOffsetPath(value: PathType | paper.Item[]) {
  return value instanceof Array
    ? new paper.CompoundPath({ children: value, insert: false })
    : value;
}

function offsetCompoundShape(path: paper.CompoundPath, offset: number, join: StrokeJoinType, limit: number, strategy: OffsetStrategy): PathType {
  const children = (path.children as paper.Path[]).filter(hasOffsetCurves);
  const outers = children.filter((child) => child.clockwise);
  const holes = children.filter((child) => !child.clockwise);

  if (outers.length === 0 || holes.length === 0) {
    const offsetParts = children.map((child) => offsetCompoundChild(child, path, offset, join, limit, strategy));
    return new paper.CompoundPath({ children: offsetParts.flat().filter((child) => !!child) as paper.Item[], insert: false });
  }

  const contours = groupCompoundContours(children);
  const pieces = contours.groups.map((group) => {
    const outerOffset = offsetCompoundChild(group.outer, path, offset, join, limit, strategy);
    let result = asCompoundOffsetPath(outerOffset as PathType | paper.Item[]);
    group.holes.forEach((hole) => {
      const holeOffset = offsetCompoundChild(hole, path, offset, join, limit, strategy);
      if (!holeOffset) {
        return;
      }
      const holePath = asCompoundOffsetPath(holeOffset);
      const next = result.subtract(holePath, { insert: false }) as PathType;
      result.remove();
      holePath.remove();
      result = next;
    });
    return result;
  });

  contours.standalone.forEach((child) => {
    const childOffset = offsetCompoundChild(child, path, offset, join, limit, strategy);
    if (childOffset) {
      pieces.push(asCompoundOffsetPath(childOffset));
    }
  });

  if (pieces.length === 1) {
    return pieces[0];
  }

  return pieces.slice(1).reduce((result, piece) => {
    const next = result.unite(piece, { insert: false }) as PathType;
    result.remove();
    piece.remove();
    return next;
  }, pieces[0]);
}

function hasCompoundHoles(path: PathType) {
  if (!(path instanceof paper.CompoundPath)) {
    return false;
  }
  const children = path.children as paper.Path[];
  return children.some((child) => child.clockwise) && children.some((child) => !child.clockwise);
}

function withoutAdaptiveFallback(strategy: OffsetStrategy): OffsetStrategy {
  return {
    algorithm: 'robust',
    splitSelfIntersectingCurves: strategy.splitSelfIntersectingCurves,
    guardInsideJoins: strategy.guardInsideJoins,
    simplifySelfIntersectingStroke: strategy.simplifySelfIntersectingStroke,
    adaptiveFallback: false,
  };
}

function addAdaptiveCandidate(candidates: OffsetCandidate[], qualityOptions: OffsetQualityOptions, makeResult: () => PathType) {
  try {
    candidates.push({ result: makeResult(), qualityOptions });
  } catch (error) {
    // Keep adaptive mode opportunistic: a failed fallback should not hide valid strict results.
  }
}

function pickBestCandidate(source: PathType, offset: number, candidates: OffsetCandidate[]) {
  let bestCandidate = candidates[0];
  if (candidates.length === 1) {
    return bestCandidate;
  }
  let bestQuality = bestCandidate.quality
    || analyzeOffsetQuality(source, bestCandidate.result, offset, bestCandidate.qualityOptions);
  for (let i = 1; i < candidates.length; i += 1) {
    const quality = candidates[i].quality
      || analyzeOffsetQuality(source, candidates[i].result, offset, candidates[i].qualityOptions);
    if (quality.score < bestQuality.score) {
      bestCandidate = candidates[i];
      bestQuality = quality;
    }
  }
  bestCandidate.quality = bestQuality;
  return bestCandidate;
}

function isSeverelyCollapsedInwardResult(source: PathType, result: PathType, offset: number) {
  if (!source.closed || offset >= 0) {
    return false;
  }
  const distances = samplePoints(result)
    .map((point) => distanceToPath(source, point))
    .filter(finiteNumber)
    .sort((a, b) => a - b);
  if (distances.length === 0) {
    return false;
  }
  const collapsedCount = distances.filter((distance) => distance < Math.abs(offset) * 0.7).length;
  if (collapsedCount * 2 < distances.length) {
    return false;
  }

  return !hasInteriorClearance(source, offset);
}

function hasInteriorClearance(source: PathType, offset: number) {
  return findInteriorPointWithClearance(
    source,
    Math.abs(offset) * INTERIOR_CLEARANCE_FACTOR
  ) !== null;
}

function hasStrictInteriorClearance(source: PathType, offset: number) {
  const distance = Math.abs(offset);
  const tolerance = Math.max(distance * 1e-6, 1e-7);
  return findInteriorPointWithClearance(source, distance + tolerance) !== null;
}

function findInteriorPointWithClearance(source: PathType, requiredClearance: number) {
  const candidates = getChildPaths(source).map((child) => child.interiorPoint);
  const bounds = source.bounds;
  candidates.push(bounds.center);
  const divisions = 11;
  for (let y = 0; y < divisions; y += 1) {
    for (let x = 0; x < divisions; x += 1) {
      candidates.push(new paper.Point(
        bounds.left + bounds.width * (x + 0.5) / divisions,
        bounds.top + bounds.height * (y + 0.5) / divisions
      ));
    }
  }
  let bestPoint: paper.Point | null = null;
  let bestClearance = 0;
  const checkPoint = (point: paper.Point) => {
    if (!containsPoint(source, point)) {
      return false;
    }
    const clearance = distanceToPath(source, point);
    if (clearance > bestClearance) {
      bestPoint = point;
      bestClearance = clearance;
    }
    return clearance >= requiredClearance ? point : null;
  };
  for (const candidate of candidates) {
    const point = checkPoint(candidate);
    if (point) {
      return point;
    }
  }

  let stepX = bounds.width / divisions;
  let stepY = bounds.height / divisions;
  for (let iteration = 0; iteration < 6 && bestPoint; iteration += 1) {
    const center = bestPoint as paper.Point;
    const nearby = new Array<paper.Point>();
    for (let y = -1; y <= 1; y += 1) {
      for (let x = -1; x <= 1; x += 1) {
        nearby.push(center.add(new paper.Point(stepX * x, stepY * y)));
      }
    }
    for (const candidate of nearby) {
      const point = checkPoint(candidate);
      if (point) {
        return point;
      }
    }
    stepX /= 2;
    stepY /= 2;
  }
  return null;
}

function makeEmptyOffsetResult(source: PathType) {
  const result = new paper.Path({ insert: false });
  result.copyAttributes(source, false);
  return result;
}

function makeBoundaryBuffer(source: PathType, radius: number) {
  const parts = new Array<paper.Path>();
  const flatness = Math.max(0.01, Math.min(radius * 0.02, 0.5));

  getChildPaths(source).forEach((child) => {
    const flattened = child.clone({ insert: false }) as paper.Path;
    flattened.flatten(flatness);
    flattened.segments.forEach((segment) => {
      const next = segment.next;
      if (!next) {
        return;
      }
      const delta = next.point.subtract(segment.point);
      if (delta.length <= 1e-8) {
        return;
      }
      const direction = delta.normalize(radius);
      const normal = direction.rotate(90, new paper.Point(0, 0));
      const capsule = new paper.Path({
        segments: [segment.point.add(normal)],
        insert: false,
      });
      capsule.lineTo(next.point.add(normal));
      capsule.arcTo(next.point.add(direction), next.point.subtract(normal));
      capsule.lineTo(segment.point.subtract(normal));
      capsule.arcTo(segment.point.subtract(direction), segment.point.add(normal));
      capsule.closed = true;
      parts.push(capsule);
    });
    flattened.remove();
  });

  if (parts.length === 0) {
    return null;
  }
  // Balanced unions keep intermediate contour complexity bounded on flattened Bezier paths.
  let level = parts as PathType[];
  while (level.length > 1) {
    const nextLevel = new Array<PathType>();
    for (let i = 0; i < level.length; i += 2) {
      if (i + 1 === level.length) {
        nextLevel.push(level[i]);
        continue;
      }
      const united = level[i].unite(level[i + 1], { insert: false }) as PathType;
      level[i].remove();
      level[i + 1].remove();
      nextLevel.push(united);
    }
    level = nextLevel;
  }
  return level[0];
}

function recoverRoundInwardOffsetFromBoundary(
  source: PathType,
  offset: number
) {
  const buffer = makeBoundaryBuffer(source, Math.abs(offset));
  if (!buffer) {
    return makeEmptyOffsetResult(source);
  }
  const recovered = normalize(source.subtract(buffer, { insert: false }) as PathType);
  buffer.remove();
  return recovered;
}

function isMissingInwardInterior(source: PathType, result: PathType, offset: number) {
  const requiredClearance = Math.abs(offset) * 1.02;
  const missesInteriorPoint = getChildPaths(source).some((child) => {
    const point = child.interiorPoint;
    return containsPoint(source, point)
      && distanceToPath(source, point) >= requiredClearance
      && !containsPoint(result, point);
  });
  if (missesInteriorPoint) {
    return true;
  }

  const sourceArea = Math.abs(source.area || 0);
  const resultArea = Math.abs(result.area || 0);
  if (sourceArea === 0 || resultArea >= sourceArea * 0.05) {
    return false;
  }
  const clearancePoint = findInteriorPointWithClearance(source, requiredClearance);
  return clearancePoint !== null && !containsPoint(result, clearancePoint);
}

function needsRoundInwardRecovery(source: PathType, result: PathType, offset: number) {
  const quality = analyzeOffsetQuality(source, result, offset, { join: 'round' });
  if (quality.selfIntersections > 0 || quality.containmentErrors > 0 || quality.distanceErrors > 0) {
    return true;
  }
  if (quality.segmentCount === 0) {
    return hasStrictInteriorClearance(source, offset);
  }
  if (!hasStrictInteriorClearance(source, offset)) {
    return true;
  }
  return isMissingInwardInterior(source, result, offset);
}

function recoverInwardOffsetFromComplement(
  source: PathType,
  offset: number,
  join: StrokeJoinType,
  limit: number,
  strategy: OffsetStrategy
) {
  const padding = Math.abs(offset) * 4 + Math.max(source.bounds.width, source.bounds.height);
  const frame = new paper.Path.Rectangle({
    rectangle: source.bounds.expand(padding),
    insert: false,
  });
  const background = frame.subtract(source, { insert: false }) as PathType;
  const expandedBackground = offsetPathWithStrategy(background, Math.abs(offset), join, limit, strategy);
  const recovered = normalize(frame.subtract(expandedBackground, { insert: false }) as PathType);
  background.remove();
  expandedBackground.remove();
  frame.remove();
  return recovered;
}

function isNearInwardCollapse(source: PathType, result: PathType, offset: number) {
  if (!source.closed || offset >= 0 || getSegments(result).length === 0) {
    return false;
  }
  const sourceArea = Math.abs(source.area || 0);
  return sourceArea > 0 && Math.abs(result.area || 0) <= sourceArea * 0.4;
}

/**
 * Ground truth for inward offsets (erosion): a point belongs to the eroded
 * region only when it is inside the source and at least |offset| away from the
 * source boundary. Cheap structural probes (source child interior points and a
 * global clearance search) plus a bounded grid catch every failure mode:
 * filled holes, swallowed islands, wrong empty results, and resurrected blobs.
 */
function getErosionGridPoints(source: PathType, spacing: number) {
  const bounds = source.bounds;
  const points = new Array<paper.Point>();
  let columns = Math.max(2, Math.ceil(bounds.width / spacing) + 1);
  let rows = Math.max(2, Math.ceil(bounds.height / spacing) + 1);
  // Bound the probe count so validation cost never scales with tiny spacing.
  const maxProbes = 2600;
  while (columns * rows > maxProbes && spacing < 64) {
    columns = Math.max(2, Math.floor(columns * 0.85));
    rows = Math.max(2, Math.floor(rows * 0.85));
  }
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      points.push(new paper.Point(
        bounds.left + bounds.width * (column + 0.5) / Math.max(columns - 1, 1),
        bounds.top + bounds.height * (row + 0.5) / Math.max(rows - 1, 1)
      ));
    }
  }
  return points;
}

/**
 * Cheap structural screen, no grid sampling: source region interiors with the
 * required clearance must stay covered, source hole interiors must stay empty,
 * and the global clearance search decides whether an empty/non-empty result is
 * even possible. Catches filled holes, swallowed islands, and resurrected
 * contours at O(child count); a clean screen still leaves thin corner slivers
 * unverified, so callers pair it with a distance-collapse check for the grid.
 */
function screenErosionStructure(source: PathType, result: PathType, distance: number) {
  const hasResult = getSegments(result).length > 0 && Math.abs(result.area || 0) > 0;
  const clearanceTolerance = Math.max(distance * 0.03, 1e-6);
  const containmentTolerance = Math.max(distance * 0.08, 0.5);
  let falseFill = 0;
  let missing = 0;
  getChildPaths(source).forEach((child) => {
    const point = child.interiorPoint;
    if (!point) {
      return;
    }
    if (!containsPoint(source, point)) {
      if (hasResult && containsPoint(result, point)) {
        falseFill += 1;
      }
      return;
    }
    const clearance = distanceToPath(source, point);
    if (clearance >= distance - clearanceTolerance) {
      if (hasResult && !containsPoint(result, point)
        && distanceToPath(result, point) > containmentTolerance) {
        missing += 1;
      }
    } else if (hasResult && containsPoint(result, point)) {
      falseFill += 1;
    }
  });
  const clearancePoint = findInteriorPointWithClearance(source, distance * (1 + 1e-6));
  const missingClearancePoint = !hasResult && clearancePoint !== null;
  if (hasResult && clearancePoint === null) {
    falseFill += 1;
  }
  return { falseFill, missing, missingClearancePoint, hasResult };
}

/**
 * Grid probe for thin slivers the structural screen cannot see: a corner
 * region can keep clearance while no child interior point lands inside it.
 * Returns falseFill counts plus the share of true erosion cells the result
 * fails to cover.
 */
function gridErosionStats(source: PathType, result: PathType, distance: number, hasResult: boolean) {
  const scale = Math.max(source.bounds.width, source.bounds.height, 1);
  const spacing = Math.max(2, Math.min(6, scale / 45));
  const clearanceTolerance = Math.max(distance * 0.03, 1e-6);
  const containmentTolerance = Math.max(distance * 0.08, 0.5);
  let falseFill = 0;
  let missing = 0;
  let erodedSamples = 0;
  const gridPoints = getErosionGridPoints(source, spacing);
  gridPoints.forEach((point) => {
    if (!containsPoint(source, point)) {
      if (hasResult && containsPoint(result, point)) {
        falseFill += 1;
      }
      return;
    }
    const clearance = distanceToPath(source, point);
    const belongsToErosion = clearance >= distance - clearanceTolerance;
    if (belongsToErosion) {
      erodedSamples += 1;
      if (hasResult && !containsPoint(result, point)
        && distanceToPath(result, point) > containmentTolerance) {
        missing += 1;
      }
    } else if (hasResult && containsPoint(result, point)) {
      falseFill += 1;
    }
  });
  return { falseFill, missing, erodedSamples };
}

/**
 * Distance-based sliver screen: when every sampled boundary point of the
 * candidate already sits at (or beyond) the requested inward distance, no
 * corner region can have been over-eroded and the grid is unnecessary.
 */
function hasInwardDistanceShortfall(source: PathType, result: PathType, distance: number) {
  const samples = samplePoints(result, 12);
  const tolerance = Math.max(distance * 0.12, 0.5);
  return samples.some((point) => distanceToPath(source, point) < distance - tolerance);
}

function validateErodedResult(source: PathType, result: PathType, offset: number) {
  const distance = Math.abs(offset);
  // A self-intersecting erosion candidate cannot represent a valid erosion
  // region; run the full grid probe to confirm and trigger recovery.
  if (countSelfIntersections(result) > 0) {
    const grid = gridErosionStats(
      source,
      result,
      distance,
      getSegments(result).length > 0 && Math.abs(result.area || 0) > 0
    );
    return {
      falseFill: Math.max(grid.falseFill, 1),
      missing: grid.missing,
      erodedSamples: grid.erodedSamples,
      missingClearancePoint: false,
    };
  }
  const structural = screenErosionStructure(source, result, distance);
  if (structural.falseFill > 0 || structural.missingClearancePoint || structural.missing > 0) {
    // Structural failure is conclusive; skip the grid entirely.
    return {
      falseFill: structural.falseFill,
      missing: structural.missing,
      erodedSamples: 0,
      missingClearancePoint: structural.missingClearancePoint,
    };
  }
  // Clean structural screen: only thin corner slivers could still be wrong,
  // and only when the candidate boundary falls short of the requested depth.
  if (!hasInwardDistanceShortfall(source, result, distance)) {
    return { falseFill: 0, missing: 0, erodedSamples: 0, missingClearancePoint: false };
  }
  const grid = gridErosionStats(source, result, distance, structural.hasResult);
  return {
    falseFill: grid.falseFill,
    missing: grid.missing,
    erodedSamples: grid.erodedSamples,
    missingClearancePoint: false,
  };
}

function hasErosionFailure(source: PathType, result: PathType, offset: number) {
  const { falseFill, missing, erodedSamples, missingClearancePoint } = validateErodedResult(source, result, offset);
  if (falseFill > 0) {
    return true;
  }
  if (missingClearancePoint) {
    return true;
  }
  // Grid-confirmed missing region: only credible when the eroded region is
  // actually large enough to be sampled.
  if (missing > 0 && erodedSamples >= 4) {
    const missingRatio = missing / erodedSamples;
    if (missingRatio > 0.1) {
      return true;
    }
  }
  return false;
}

/**
 * Morphological erosion via boundary buffer: subtract the |offset|-neighborhood
 * of the source boundary from the source. This is the ground-truth erosion and
 * is used only when the contour-based inward result fails the erosion contract
 * (filled holes, swallowed islands, resurrected contours after full erosion).
 */
function recoverErosionFromBoundary(source: PathType, offset: number) {
  const distance = Math.abs(offset);
  const buffer = makeBoundaryBuffer(source, distance);
  if (!buffer) {
    return makeEmptyOffsetResult(source);
  }
  const recovered = normalize(source.subtract(buffer, { insert: false }) as PathType);
  buffer.remove();
  if (getSegments(recovered).length === 0) {
    return makeEmptyOffsetResult(source);
  }
  return recovered;
}

function shouldPreferRoundInwardCandidate(
  source: PathType,
  primary: PathType,
  rounded: PathType,
  join: StrokeJoinType
) {
  const sourceArea = Math.abs(source.area || 0);
  const primaryArea = Math.abs(primary.area || 0);
  const roundedArea = Math.abs(rounded.area || 0);
  const areaTolerance = Math.max(sourceArea * 1e-5, 0.5);
  if (getSegments(rounded).length === 0) {
    return getSegments(primary).length > 0;
  }
  if (roundedArea <= areaTolerance) {
    return primaryArea > areaTolerance;
  }
  const areaRatio = primaryArea / roundedArea;
  const maximumStableRatio = join === 'miter' ? 1.25 : 4;
  return areaRatio < 0.9 || areaRatio > maximumStableRatio;
}

function offsetPathAdaptive(
  path: PathType,
  offset: number,
  join: StrokeJoinType,
  limit: number,
  strategy: OffsetStrategy
) {
  const baseStrategy = withoutAdaptiveFallback(strategy);
  const candidates = new Array<OffsetCandidate>();
  let compareInwardStyles = false;
  addAdaptiveCandidate(
    candidates,
    { join },
    () => offsetPathWithStrategy(path, offset, join, limit, baseStrategy)
  );

  if (join !== 'round' && candidates.length > 0) {
    const primary = candidates[0];
    primary.quality = analyzeOffsetQuality(path, primary.result, offset, primary.qualityOptions);
    compareInwardStyles = isNearInwardCollapse(path, primary.result, offset);
    if ((!needsAutoFallback(primary.quality, offset < 0)
      || isExpectedEmptyInwardResult(path, offset, primary.quality))
      && !isSeverelyCollapsedInwardResult(path, primary.result, offset)
      && !compareInwardStyles) {
      return primary;
    }
  }

  const roundCandidateIndex = candidates.length;
  if (join !== 'round') {
    addAdaptiveCandidate(
      candidates,
      { join: 'round' },
      () => offsetPathWithStrategy(path, offset, 'round', limit, baseStrategy)
    );
  }

  if (candidates.length === 0) {
    return {
      result: offsetPathWithStrategy(path, offset, join, limit, baseStrategy),
      qualityOptions: { join },
    };
  }

  const hasRoundCandidate = candidates.length > roundCandidateIndex;
  const preferRoundCandidate = compareInwardStyles && hasRoundCandidate
    && shouldPreferRoundInwardCandidate(
      path,
      candidates[0].result,
      candidates[roundCandidateIndex].result,
      join
    );
  const primaryNeedsFallback = Boolean(candidates[0]?.quality
    && needsAutoFallback(candidates[0].quality, offset < 0));
  const candidate = compareInwardStyles && hasRoundCandidate
    ? preferRoundCandidate
      ? candidates[roundCandidateIndex]
      : primaryNeedsFallback
        ? pickBestCandidate(path, offset, candidates)
        : candidates[0]
    : pickBestCandidate(path, offset, candidates);
  if (isSeverelyCollapsedInwardResult(path, candidate.result, offset)) {
    return {
      result: makeEmptyOffsetResult(path),
      qualityOptions: candidate.qualityOptions,
    };
  }
  return candidate;
}

function offsetPathWithStrategy(path: PathType, offset: number, join: StrokeJoinType, limit: number, strategy: OffsetStrategy): PathType {
  if (strategy.adaptiveFallback) {
    return offsetPathAdaptive(path, offset, join, limit, strategy).result;
  }

  const nonSIPath = getNonSelfIntersectionPath(path);
  const shouldNormalizeResult = !hasCompoundHoles(nonSIPath);
  let result = nonSIPath;
  if (nonSIPath instanceof paper.Path) {
    result = offsetSimpleShape(nonSIPath, offset, join, limit, strategy);
  } else {
    result = offsetCompoundShape(nonSIPath, offset, join, limit, strategy);
  }
  if (shouldNormalizeResult && needsAdditionalNormalization(result)) {
    result = normalize(result);
  }
  if (strategy.guardInsideJoins
    && join === 'round'
    && offset < 0
    && path.closed
    && needsRoundInwardRecovery(nonSIPath, result, offset)) {
    const recovered = recoverRoundInwardOffsetFromBoundary(nonSIPath, offset);
    result.remove();
    result = recovered;
    if (isSeverelyCollapsedInwardResult(nonSIPath, result, offset)) {
      result.remove();
      result = makeEmptyOffsetResult(nonSIPath);
    }
  }
  const shouldRecoverInwardOffset = offset < 0
    && path.closed
    && getSegments(result).length === 0
    && hasStrictInteriorClearance(nonSIPath, offset);
  if (shouldRecoverInwardOffset) {
    result.remove();
    result = recoverInwardOffsetFromComplement(nonSIPath, offset, join, limit, strategy);
  }
  if (offset < 0 && path.closed) {
    result = enforceErosionContract(nonSIPath, result, offset);
  }
  result.copyAttributes(nonSIPath, false);
  result.remove();
  return result;
}

/**
 * Final guarantee for inward offsets of closed geometry: the result must equal
 * the morphological erosion of the source. Contour construction can leave
 * filled holes, swallow islands, or re-emit tiny blobs once a region has fully
 * eroded; replace any such result with boundary-buffer erosion, and return an
 * empty path when no point keeps the requested clearance.
 */
function enforceErosionContract(source: PathType, result: PathType, offset: number): PathType {
  if (!hasErosionFailure(source, result, offset)) {
    return result;
  }
  const recovered = recoverErosionFromBoundary(source, offset);
  // The boundary-buffer erosion is morphological ground truth by construction;
  // only re-check when it unexpectedly kept geometry with no clearance left.
  if (getSegments(recovered).length > 0
      && findInteriorPointWithClearance(source, Math.abs(offset) * (1 + 1e-6)) === null) {
    recovered.remove();
    return makeEmptyOffsetResult(source);
  }
  result.remove();
  return recovered;
}

export function offsetPath(path: PathType, offset: number, join: StrokeJoinType, limit: number, algorithm: OffsetAlgorithm = 'auto'): PathType {
  if (algorithm === 'auto') {
    return pickBestResult(path, offset, (strategy) => {
      if (strategy.adaptiveFallback) {
        return offsetPathAdaptive(path, offset, join, limit, strategy);
      }
      return {
        result: offsetPathWithStrategy(path, offset, join, limit, strategy),
        qualityOptions: { join },
      };
    });
  }
  return offsetPathWithStrategy(path, offset, join, limit, getStrategy(algorithm));
}

function offsetStrokeWithStrategy(path: PathType, offset: number, join: StrokeJoinType, cap: StrokeCapType, limit: number, strategy: OffsetStrategy): PathType {
  if (strategy.adaptiveFallback) {
    return offsetStrokeAdaptive(path, offset, join, cap, limit, strategy).result;
  }

  const nonSIPath = getNonSelfIntersectionPath(path);
  let result = nonSIPath;
  if (nonSIPath instanceof paper.Path) {
    result = offsetSimpleStroke(nonSIPath, offset, join, cap, limit, strategy);
  } else {
    const children = (nonSIPath.children as paper.Path[]).filter(hasOffsetCurves).flatMap((c) => {
      return offsetSimpleStroke(c, offset, join, cap, limit, strategy);
    });
    result = children.reduce((c1, c2) => c1.unite(c2, { insert: false }) as PathType);
  }
  result.strokeWidth = 0;
  result.fillColor = nonSIPath.strokeColor;
  result.shadowBlur = nonSIPath.shadowBlur;
  result.shadowColor = nonSIPath.shadowColor;
  result.shadowOffset = nonSIPath.shadowOffset;
  return result;
}

function offsetStrokeAdaptive(path: PathType, offset: number, join: StrokeJoinType, cap: StrokeCapType, limit: number, strategy: OffsetStrategy) {
  const baseStrategy = withoutAdaptiveFallback(strategy);
  const candidates = new Array<OffsetCandidate>();
  addAdaptiveCandidate(
    candidates,
    { stroke: true, join, cap },
    () => offsetStrokeWithStrategy(path, offset, join, cap, limit, baseStrategy)
  );

  if ((join !== 'round' || cap !== 'round') && candidates.length > 0) {
    const primary = candidates[0];
    primary.quality = analyzeOffsetQuality(path, primary.result, offset, primary.qualityOptions);
    if (!needsAutoFallback(primary.quality)) {
      return primary;
    }
  }

  if (join !== 'round') {
    addAdaptiveCandidate(
      candidates,
      { stroke: true, join: 'round', cap },
      () => offsetStrokeWithStrategy(path, offset, 'round', cap, limit, baseStrategy)
    );
  }

  if (cap !== 'round') {
    addAdaptiveCandidate(
      candidates,
      { stroke: true, join, cap: 'round' },
      () => offsetStrokeWithStrategy(path, offset, join, 'round', limit, baseStrategy)
    );
  }

  if (join !== 'round' && cap !== 'round') {
    addAdaptiveCandidate(
      candidates,
      { stroke: true, join: 'round', cap: 'round' },
      () => offsetStrokeWithStrategy(path, offset, 'round', 'round', limit, baseStrategy)
    );
  }

  if (candidates.length === 0) {
    return {
      result: offsetStrokeWithStrategy(path, offset, join, cap, limit, baseStrategy),
      qualityOptions: { stroke: true, join, cap },
    };
  }

  return pickBestCandidate(path, offset, candidates);
}

export function offsetStroke(path: PathType, offset: number, join: StrokeJoinType, cap: StrokeCapType, limit: number, algorithm: OffsetAlgorithm = 'auto'): PathType {
  if (algorithm === 'auto') {
    return pickBestResult(path, offset, (strategy) => {
      if (strategy.adaptiveFallback) {
        return offsetStrokeAdaptive(path, offset, join, cap, limit, strategy);
      }
      return {
        result: offsetStrokeWithStrategy(path, offset, join, cap, limit, strategy),
        qualityOptions: { stroke: true, join, cap },
      };
    });
  }
  return offsetStrokeWithStrategy(path, offset, join, cap, limit, getStrategy(algorithm));
}
