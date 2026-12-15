/** From BlazeFace's anchors to an eye-aligned crop, and from the crop to
 *  image pixels and the next frame's crop. State stays on the GPU. */
import tgpu, { d, std, type TgpuRoot } from 'typegpu';
import { cachedBindGroup, type createRegionToChw, type F32Buffer } from '../../core/internal.ts';
import { DETECTOR_SIZE, LANDMARKS, MESH_SIZE } from './model.ts';

/** Indices around the face, starting at the forehead. Close the loop for drawing. */
export const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
  176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
] as const;

/** MediaPipe's 52 expression scores in model order. */
export const FACE_BLENDSHAPES = [
  '_neutral',
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawOpen',
  'jawRight',
  'mouthClose',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthLeft',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthPucker',
  'mouthRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'noseSneerLeft',
  'noseSneerRight',
] as const;

/** The blendshape network's input order, from MediaPipe's face_blendshapes_graph.cc. */
const SUBSET = [
  0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66,
  67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145,
  146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176,
  178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285,
  288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
  336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387,
  388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474,
  475, 476, 477,
];
const indices = tgpu.const(d.arrayOf(d.u32, SUBSET.length), SUBSET);

const Point = d.struct({ x: d.f32, y: d.f32, z: d.f32 });
/** Packed f32 output. A presence of zero means no face. */
export const faceData = d.struct({
  presence: d.f32,
  landmarks: d.arrayOf(Point, LANDMARKS),
  blendshapes: d.arrayOf(d.f32, FACE_BLENDSHAPES.length),
});
const output = tgpu.bindGroupLayout({ face: { storage: faceData, access: 'mutable' } });

const Thresholds = d.struct({ detectionThreshold: d.f32, presenceThreshold: d.f32 });
export type FaceThresholds = d.Infer<typeof Thresholds>;
const limits = tgpu.bindGroupLayout({ thresholds: { uniform: Thresholds } });

/** BlazeFace's fine head predicts two boxes per cell on a 16×16 grid. */
const FINE_ANCHORS = 16 * 16 * 2;
/** The coarse head adds six boxes per cell on an 8×8 grid. */
const ANCHORS = FINE_ANCHORS + 8 * 8 * 6;
/** MediaPipe expands the longer side of the face box to leave room around the mesh. */
const CROP_SCALE = 1.5;
/** Merge boxes whose intersection over union with the best detection exceeds this. */
const OVERLAP = 0.3;
/** Outer eye corners in MediaPipe mesh order, from the subject's perspective. */
const RIGHT_EYE_CORNER = 33;
const LEFT_EYE_CORNER = 263;

type Crop = ReturnType<typeof createRegionToChw>;

/** Creates the three passes between and after the networks. */
export function createFacePipeline(
  root: TgpuRoot,
  args: {
    detector: F32Buffer[];
    size: Crop['size'];
    crop: Crop;
    points: F32Buffer;
    presence: F32Buffer;
    input: F32Buffer;
    scores: F32Buffer;
  },
) {
  const fine = args.detector[0]!.as('readonly');
  const coarse = args.detector[1]!.as('readonly');
  const fineBoxes = args.detector[2]!.as('readonly');
  const coarseBoxes = args.detector[3]!.as('readonly');
  const size = args.size.as('readonly');
  const region = args.crop.params.as('mutable');
  const previous = root.createMutable(d.vec2u);
  // A queue write to a shared uniform would give every frame in one
  // command encoder the last frame's thresholds.
  const uniforms = new Map<string, ReturnType<typeof createLimits>>();
  function createLimits(values: FaceThresholds) {
    const buffer = root.createBuffer(Thresholds, values).$usage('uniform');
    return { buffer, group: root.createBindGroup(limits, { thresholds: buffer }) };
  }
  function thresholds(values: FaceThresholds) {
    const key = `${values.detectionThreshold},${values.presenceThreshold}`;
    let entry = uniforms.get(key);
    if (!entry) {
      entry = createLimits(values);
      uniforms.set(key, entry);
    }
    return entry.group;
  }

  // Iterate the channel-first outputs directly. Each anchor type has one
  // score plane and sixteen box planes, on a 16×16 or 8×8 grid.
  const score = (i: number) => {
    'use gpu';
    if (i < FINE_ANCHORS) return 1 / (1 + std.exp(-fine.$[i]!));
    return 1 / (1 + std.exp(-coarse.$[i - FINE_ANCHORS]!));
  };
  const pair = (i: number, offset: number): d.v2f => {
    'use gpu';
    if (i < FINE_ANCHORS) {
      const at = std.intdiv(i, 256) * 16 * 256 + (i % 256) + offset * 256;
      return d.vec2f(fineBoxes.$[at]!, fineBoxes.$[at + 256]!);
    }
    const local = i - FINE_ANCHORS;
    const at = std.intdiv(local, 64) * 16 * 64 + (local % 64) + offset * 64;
    return d.vec2f(coarseBoxes.$[at]!, coarseBoxes.$[at + 64]!);
  };
  const center = (i: number): d.v2f => {
    'use gpu';
    const grid = i < FINE_ANCHORS ? d.u32(16) : d.u32(8);
    const cell = i % (grid * grid);
    const xy = d.vec2u(cell % grid, std.intdiv(cell, grid));
    return (d.vec2f(xy) + 0.5) * (DETECTOR_SIZE / d.f32(grid)) + pair(i, d.u32(0));
  };
  const setCrop = (mid: d.v2f, side: number, eyes: d.v2f) => {
    'use gpu';
    const direction = std.length(eyes) > 0 ? std.normalize(eyes) : d.vec2f(1, 0);
    const step = direction * ((side * CROP_SCALE) / MESH_SIZE);
    region.$.wholeImage = 0;
    region.$.center = d.vec2f(mid);
    region.$.across = d.vec2f(step);
    region.$.down = d.vec2f(-step.y, step.x);
  };

  const locate = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const dims = d.vec2u(size.$[0]!, size.$[1]!);
      if (previous.$.x === dims.x && previous.$.y === dims.y && std.length(region.$.across) > 0)
        return;
      previous.$ = d.vec2u(dims);
      region.$.across = d.vec2f();
      let best = d.u32(0);
      let confidence = d.f32(0);
      for (let i = d.u32(0); i < ANCHORS; i++) {
        const s = score(i);
        if (s > confidence) {
          confidence = s;
          best = i;
        }
      }
      const detectionThreshold = limits.$.thresholds.detectionThreshold;
      if (confidence < detectionThreshold) return;
      // Weighted suppression for the best face only.
      const mid = center(best);
      const box = pair(best, d.u32(2));
      let total = d.f32(0);
      let sum = d.vec2f();
      let extent = d.vec2f();
      let eyes = d.vec2f();
      for (let i = d.u32(0); i < ANCHORS; i++) {
        const s = score(i);
        if (s < detectionThreshold) continue;
        const p = center(i);
        const wh = pair(i, d.u32(2));
        const overlap = std.max(
          d.vec2f(),
          std.min(mid + box * 0.5, p + wh * 0.5) - std.max(mid - box * 0.5, p - wh * 0.5),
        );
        const area = overlap.x * overlap.y;
        if (area > OVERLAP * (box.x * box.y + wh.x * wh.y - area)) {
          total += s;
          sum += p * s;
          extent += wh * s;
          eyes += (pair(i, d.u32(6)) - pair(i, d.u32(4))) * s;
        }
      }
      if (total > 0) {
        const image = d.vec2f(dims);
        const scale = std.max(image.x, image.y) / DETECTOR_SIZE;
        setCrop(
          image * 0.5 + (sum / total - DETECTOR_SIZE / 2) * scale,
          (std.max(extent.x, extent.y) * scale) / total,
          eyes,
        );
      }
    }),
  });

  const points = args.points.as('readonly');
  const presence = args.presence.as('readonly');
  const input = args.input.as('mutable');
  const xy = (i: number): d.v2f => {
    'use gpu';
    const p = output.$.face.landmarks[i]!;
    return d.vec2f(p.x, p.y);
  };
  const project = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const step = std.length(region.$.across);
      const found = step > 0 && presence.$[0]! > limits.$.thresholds.presenceThreshold;
      output.$.face.presence = found ? presence.$[0]! : 0;
      let low = d.vec2f(1e10);
      let high = d.vec2f(-1e10);
      for (let i = d.u32(0); i < LANDMARKS; i++) {
        const x = points.$[3 * i]! - MESH_SIZE / 2;
        const y = points.$[3 * i + 1]! - MESH_SIZE / 2;
        const p = region.$.center + region.$.across * x + region.$.down * y;
        output.$.face.landmarks[i] = Point({
          x: found ? p.x : 0,
          y: found ? p.y : 0,
          z: found ? points.$[3 * i + 2]! * step : 0,
        });
        low = std.min(low, p);
        high = std.max(high, p);
      }
      if (!found) {
        region.$.across = d.vec2f();
        return;
      }
      setCrop(
        (low + high) * 0.5,
        std.max(high.x - low.x, high.y - low.y),
        xy(d.u32(LEFT_EYE_CORNER)) - xy(d.u32(RIGHT_EYE_CORNER)),
      );

      // The mixer expects a mean radius of 0.5. Both axes are in image pixels.
      let mean = d.vec2f();
      for (let i = d.u32(0); i < SUBSET.length; i++) mean += xy(indices.$[i]!);
      mean /= SUBSET.length;
      let radius = d.f32(0);
      for (let i = d.u32(0); i < SUBSET.length; i++) radius += std.length(xy(indices.$[i]!) - mean);
      const norm = (0.5 * SUBSET.length) / std.max(radius, 1e-6);
      for (let i = d.u32(0); i < SUBSET.length; i++) {
        const point = (xy(indices.$[i]!) - mean) * norm;
        input.$[2 * i] = point.x;
        input.$[2 * i + 1] = point.y;
      }
    }),
  });
  const scores = args.scores.as('readonly');
  const expressions = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { i: d.builtin.localInvocationIndex } })(
      ({ i }) => {
        'use gpu';
        if (i < FACE_BLENDSHAPES.length)
          output.$.face.blendshapes[i] = output.$.face.presence > 0 ? scores.$[i]! : 0;
      },
    ),
  });
  return {
    locate,
    project,
    expressions,
    thresholds,
    bind: (target: GPUBuffer) => cachedBindGroup(root, output, { face: target }),
    reset: () => previous.buffer.clear(),
    dispose() {
      previous.buffer.destroy();
      for (const { buffer } of uniforms.values()) buffer.destroy();
      uniforms.clear();
    },
  };
}
