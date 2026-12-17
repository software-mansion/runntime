/** From BlazeFace's anchors to an eye-aligned crop, and from the crop to
 *  image pixels and the next frame's crop. State stays on the GPU. */
import tgpu, { d, std, type TgpuRoot } from 'typegpu';
import {
  cachedBindGroup,
  WORKGROUP_SIZE,
  type createRegionToChw,
  type F32Buffer,
} from '../../core/internal.ts';
import { BLENDSHAPE_LANDMARKS, FACE_BLENDSHAPES, LANDMARKS } from './landmarks.ts';
import { BOX_COORDS, COARSE_PER_CELL, DETECTOR_SIZE, FINE_PER_CELL, MESH_SIZE } from './model.ts';

const MIXER_POINTS = BLENDSHAPE_LANDMARKS.length;
const indices = tgpu.const(d.arrayOf(d.u32, MIXER_POINTS), BLENDSHAPE_LANDMARKS);

const Point = d.struct({ x: d.f32, y: d.f32, z: d.f32 });
/** Packed f32 output. A presence of zero means no face. */
export const faceData = d.struct({
  presence: d.f32,
  landmarks: d.arrayOf(Point, LANDMARKS),
  blendshapes: d.arrayOf(d.f32, FACE_BLENDSHAPES.length),
});
const output = tgpu.bindGroupLayout({ face: { storage: faceData, access: 'mutable' } });

/** Validated confidence cutoffs for one frame. */
export interface FaceThresholds {
  readonly detectionThreshold: number;
  readonly presenceThreshold: number;
}

const Thresholds = d.struct({ detection: d.vec4u, presence: d.vec4u });

function unpackThreshold(bytes: d.v4u): number {
  'use gpu';
  return std.bitcastU32toF32(bytes.x | (bytes.y << 8) | (bytes.z << 16) | (bytes.w << 24));
}

/** BlazeFace predicts at strides 8 and 16 of the detector input. */
const FINE_GRID = DETECTOR_SIZE / 8;
const COARSE_GRID = DETECTOR_SIZE / 16;
const FINE_CELLS = FINE_GRID * FINE_GRID;
const COARSE_CELLS = COARSE_GRID * COARSE_GRID;
/** All fine anchors precede the coarse ones in the detector output. */
const FINE_ANCHORS = FINE_CELLS * FINE_PER_CELL;
const ANCHORS = FINE_ANCHORS + COARSE_CELLS * COARSE_PER_CELL;
/** MediaPipe expands the longer side of the face box to leave room around the mesh. */
const CROP_SCALE = 1.5;
/** Merge boxes whose intersection over union with the best detection exceeds this. */
const OVERLAP = 0.3;
/** Outer eye corners in MediaPipe mesh order, from the subject's perspective. */
const RIGHT_EYE_CORNER = 33;
const LEFT_EYE_CORNER = 263;
/** Start the mesh bounds beyond any projected point, in image pixels. */
const BOUNDS_SENTINEL = 1e10;
/** Floor the sum of radii in pixels when all mixer landmarks coincide. */
const MIN_RADIUS_SUM = 1e-6;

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

  // Queue writes would give all frames in a submission the last thresholds.
  // Record the bytes as copy offsets instead. WebGPU copies whole words, so
  // each possible byte has its own u32 in this 1 KiB table. The shader
  // reassembles the two f32 values without rounding the cutoffs.
  const table = root.createBuffer(
    d.arrayOf(d.u32, 256),
    Uint32Array.from({ length: 256 }, (_, i) => i),
  );
  const limits = root.createUniform(Thresholds);
  const bytes = new DataView(new ArrayBuffer(8));
  function encodeThresholds(encoder: GPUCommandEncoder, values: FaceThresholds) {
    bytes.setFloat32(0, values.detectionThreshold, true);
    bytes.setFloat32(4, values.presenceThreshold, true);
    const src = root.unwrap(table);
    const dst = root.unwrap(limits.buffer);
    for (let i = 0; i < bytes.byteLength; i++)
      encoder.copyBufferToBuffer(src, bytes.getUint8(i) * 4, dst, i * 4, 4);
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
    const isFine = i < FINE_ANCHORS;
    const cells = isFine ? d.u32(FINE_CELLS) : d.u32(COARSE_CELLS);
    const local = isFine ? i : i - FINE_ANCHORS;
    const plane = std.intdiv(local, cells) * BOX_COORDS + offset;
    const at = plane * cells + (local % cells);
    if (isFine) return d.vec2f(fineBoxes.$[at]!, fineBoxes.$[at + cells]!);
    return d.vec2f(coarseBoxes.$[at]!, coarseBoxes.$[at + cells]!);
  };
  const center = (i: number): d.v2f => {
    'use gpu';
    const isFine = i < FINE_ANCHORS;
    const grid = isFine ? d.u32(FINE_GRID) : d.u32(COARSE_GRID);
    const local = isFine ? i : i - FINE_ANCHORS;
    const cell = local % (grid * grid);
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
      const detectionThreshold = unpackThreshold(limits.$.detection);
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
      const found = step > 0 && presence.$[0]! > unpackThreshold(limits.$.presence);
      output.$.face.presence = found ? presence.$[0]! : 0;
      let low = d.vec2f(BOUNDS_SENTINEL);
      let high = d.vec2f(-BOUNDS_SENTINEL);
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
      for (let i = d.u32(0); i < MIXER_POINTS; i++) mean += xy(indices.$[i]!);
      mean /= MIXER_POINTS;
      let radius = d.f32(0);
      for (let i = d.u32(0); i < MIXER_POINTS; i++) radius += std.length(xy(indices.$[i]!) - mean);
      const norm = (0.5 * MIXER_POINTS) / std.max(radius, MIN_RADIUS_SUM);
      for (let i = d.u32(0); i < MIXER_POINTS; i++) {
        const point = (xy(indices.$[i]!) - mean) * norm;
        input.$[2 * i] = point.x;
        input.$[2 * i + 1] = point.y;
      }
    }),
  });
  const scores = args.scores.as('readonly');
  const expressions = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [WORKGROUP_SIZE],
      in: { i: d.builtin.localInvocationIndex },
    })(({ i }) => {
      'use gpu';
      if (i < FACE_BLENDSHAPES.length)
        output.$.face.blendshapes[i] = output.$.face.presence > 0 ? scores.$[i]! : 0;
    }),
  });
  return {
    locate,
    project,
    expressions,
    encodeThresholds,
    bind: (target: GPUBuffer) => cachedBindGroup(root, output, { face: target }),
    reset: () => previous.buffer.clear(),
    dispose() {
      previous.buffer.destroy();
      table.destroy();
      limits.buffer.destroy();
    },
  };
}
