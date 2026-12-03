/** YOLO26 segment n, s and m against ultralytics on the same images: the
 *  head's outputs and the masks they give, and the boxes and masks
 *  createInstanceSegmenter finds. runntime gives a mask at the prototypes'
 *  size, ultralytics at the image's: a runner's mask is compared with the
 *  mask the reference's coefficients, prototypes and box give through
 *  runntime's steps, both at the image's size. */
import { createInstanceSegmenter, type ImageBuffer } from '../../../src/zoo/index.ts';
import { gpu } from '../../gpu.ts';
import { maskIou, type Box } from '../../parity/metrics.ts';
import {
  YOLO26_SEG_M_PARITY,
  YOLO26_SEG_N_PARITY,
  YOLO26_SEG_S_PARITY,
} from '../yolo26/parity.manifest.ts';
import {
  CONFIDENCE,
  IOU,
  leastCell,
  runYolo26,
  under,
  underCell,
  type Placed,
} from '../yolo26/parity.ts';

await gpu();

/** A side of a prototype cell, in pixels of the model input. */
const CELL = 4;

/** A `width` × `height` mask from its run lengths, row by row, zeros first. */
function fromRuns(runs: readonly number[], width: number, height: number): Uint8Array {
  const mask = new Uint8Array(width * height);
  let at = 0;
  runs.forEach((length, i) => {
    if (i % 2 === 1) mask.fill(1, at, at + length);
    at += length;
  });
  return mask;
}

/** A mask over a box, `width` shares of 255 a row. */
interface BoxMask {
  readonly data: ArrayLike<number>;
  readonly width: number;
  readonly height: number;
}

/** The value of `mask` at column `u` and row `v`, counted from the centre
 *  of its first cell, read linearly. Past an edge it is the edge's. */
function between({ data, width, height }: BoxMask, u: number, v: number): number {
  const at = (column: number, row: number) =>
    data[
      Math.min(height - 1, Math.max(0, row)) * width + Math.min(width - 1, Math.max(0, column))
    ]!;
  const [column, row] = [Math.floor(u), Math.floor(v)];
  const along = (r: number) => at(column, r) * (column + 1 - u) + at(column + 1, r) * (u - column);
  return along(row) * (row + 1 - v) + along(row + 1) * (v - row);
}

/** A mask over `box` at the image's size: read at the centre of each image
 *  pixel in the box, a pixel is set from half of 255 up. A pixel is in the
 *  box from its index, as in ultralytics' crop_mask. */
function atImageSize(box: Box, mask: BoxMask, image: ImageBuffer): Uint8Array {
  const out = new Uint8Array(image.width * image.height);
  const from = (edge: number) => Math.max(0, Math.ceil(edge));
  for (let y = from(box.ymin); y < image.height && y < box.ymax; y++) {
    const v = ((y + 0.5 - box.ymin) / (box.ymax - box.ymin)) * mask.height - 0.5;
    for (let x = from(box.xmin); x < image.width && x < box.xmax; x++) {
      const u = ((x + 0.5 - box.xmin) / (box.xmax - box.xmin)) * mask.width - 0.5;
      if (between(mask, u, v) >= 255 / 2) out[y * image.width + x] = 1;
    }
  }
  return out;
}

/** The mask over `box` that `coefficients` and the prototypes of the image
 *  give, by runntime's steps: the mask's shares of 255 on the prototype
 *  cells around the box, read linearly into as many cells as the box
 *  spans. The reference places the image at `placed` in the model input. */
function fromPrototypes(
  box: Box,
  coefficients: readonly number[],
  protos: Float32Array,
  image: ImageBuffer,
  [top, left, height, width]: Placed,
): BoxMask {
  const side = Math.sqrt(protos.length / coefficients.length);
  // The box's edges in prototype cells.
  const u0 = ((box.xmin / image.width) * width + left) / CELL;
  const u1 = ((box.xmax / image.width) * width + left) / CELL;
  const v0 = ((box.ymin / image.height) * height + top) / CELL;
  const v1 = ((box.ymax / image.height) * height + top) / CELL;
  const within = (from: number, to: number) => {
    const first = Math.min(side, Math.max(0, Math.floor(from)));
    return [first, Math.min(side, Math.max(first, Math.ceil(to)))] as const;
  };
  const [x1, x2] = within(u0, u1);
  const [y1, y2] = within(v0, v1);
  const soft = { data: new Uint8Array((x2 - x1) * (y2 - y1)), width: x2 - x1, height: y2 - y1 };
  for (let y = y1; y < y2; y++) {
    for (let x = x1; x < x2; x++) {
      const sum = coefficients.reduce(
        (total, coefficient, c) => total + coefficient * protos[(c * side + y) * side + x]!,
        0,
      );
      soft.data[(y - y1) * soft.width + (x - x1)] = Math.round(255 / (1 + Math.exp(-sum)));
    }
  }
  const cells = {
    width: Math.max(1, Math.round(u1 - u0)),
    height: Math.max(1, Math.round(v1 - v0)),
  };
  const data = Uint8Array.from({ length: cells.width * cells.height }, (_, i) =>
    Math.round(
      between(
        soft,
        u0 - x1 + (((i % cells.width) + 0.5) * (u1 - u0)) / cells.width - 0.5,
        v0 - y1 + ((Math.floor(i / cells.width) + 0.5) * (v1 - v0)) / cells.height - 0.5,
      ),
    ),
  );
  return { data, ...cells };
}

await runYolo26({
  manifests: [YOLO26_SEG_N_PARITY, YOLO26_SEG_S_PARITY, YOLO26_SEG_M_PARITY],
  create: (config, modelPath) => createInstanceSegmenter({ ...config, modelPath }),
  find: async (runner, image) =>
    (await runner.segmentInstances(image, { confidenceThreshold: CONFIDENCE })).map(
      ({ box, confidence, classId, mask }) => ({ ...box, score: confidence, classId, mask }),
    ),
  compare(pairs) {
    const overlaps: number[] = [];
    const upstream: number[] = [];
    for (const { got, want, image, placed, protos } of pairs) {
      const [xmin, ymin, xmax, ymax] = want.box;
      const box = { xmin, ymin, xmax, ymax };
      const mask = atImageSize(got, got.mask, image);
      const wanted = fromPrototypes(box, want.coefficients!, protos!, image, placed!);
      overlaps.push(maskIou(mask, atImageSize(box, wanted, image)));
      upstream.push(maskIou(mask, fromRuns(want.mask!, image.width, image.height)));
    }
    return {
      cells: {
        'mask IoU of a pair (mean / min)': leastCell(overlaps),
        [`masks under IoU ${IOU}`]: underCell(overlaps, IOU),
        "not gated: mask IoU with ultralytics' mask at the image's size (mean / min)":
          leastCell(upstream),
      },
      metrics: { masksMissed: under(overlaps, IOU) },
    };
  },
  // The scale of the last norm of the finest features, which the boxes and
  // the prototypes both come from. A weight of the prototypes or of the
  // coefficients alone leaves the boxes as they are.
  broken: 'model.16.cv2.bn.weight',
});
