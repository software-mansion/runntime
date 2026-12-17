import { describe, expect, it } from 'vitest';
import { PALM_INPUT_SIZE, PALM_LEVELS, PALM_VALUES } from '../../../src/zoo/hands/pipeline.ts';
import {
  decodeDetections,
  detectionToImage,
  mergeDetections,
  ssdAnchors,
  ssdOutputsByAnchor,
  ssdOutputSizes,
  type SsdDetection,
} from '../../../src/zoo/shared/ssd.ts';

/** The palm detector: 24×24 cells with 2 anchors each, then 12×12 cells
 *  with 6. */
const ANCHORS = 24 * 24 * 2 + 12 * 12 * 6;

const palmAnchors = () => ssdAnchors(PALM_INPUT_SIZE, PALM_LEVELS);

const logit = (p: number) => Math.log(p / (1 - p));

/** A logit no threshold keeps: sigmoid(−20) ≈ 2e-9. */
const NEVER = -20;

/** A detection with a square box and 7 keypoints, each on its centre. */
const detection = (
  score: number,
  xCenter: number,
  yCenter: number,
  size: number,
): SsdDetection => ({
  score,
  xCenter,
  yCenter,
  width: size,
  height: size,
  keypoints: Array.from({ length: 7 }, () => ({ x: xCenter, y: yCenter })),
});

describe('ssdAnchors', () => {
  it.each([
    // The first cell of the stride 8 level is centred on (4, 4), twice
    [0, 4, 4],
    [1, 4, 4],
    [2, 12, 4],
    // The second row starts after 24 cells of 2 anchors
    [48, 4, 12],
    // The stride 16 level starts after 1152 anchors, centred on (8, 8)
    [1152, 8, 8],
    [1158, 24, 8],
    [ANCHORS - 1, 184, 184],
  ])('centres anchor %i of the palm detector on (%i, %i)', (anchor, x, y) => {
    const anchors = palmAnchors();
    expect(anchors.length).toBe(ANCHORS * 2);
    expect([anchors[anchor * 2], anchors[anchor * 2 + 1]]).toEqual([x, y]);
  });
});

describe('ssdOutputSizes', () => {
  it.each([
    {
      name: 'the palm detector',
      sizes: ssdOutputSizes(PALM_INPUT_SIZE, PALM_LEVELS, PALM_VALUES),
      want: [2 * 576, 2 * 18 * 576, 6 * 144, 6 * 18 * 144],
    },
  ])('counts the scores and the box values of each level of $name', ({ sizes, want }) => {
    expect(sizes).toEqual(want);
  });
});

describe('ssdOutputsByAnchor', () => {
  // One level of 2×2 cells with 2 anchors, then one cell with 1, and 3
  // values per anchor. A plane holds one value of one anchor for every
  // cell, so the model writes value v of anchor a in cell c of level l at
  // plane a · 3 + v. Each number below says where it belongs: level, cell,
  // anchor, value.
  const levels = [
    { stride: 2, anchorsPerCell: 2 },
    { stride: 4, anchorsPerCell: 1 },
  ];
  const score = (level: number, cell: number, anchor: number) => 100 * level + 10 * cell + anchor;
  const box = (level: number, cell: number, anchor: number, value: number) =>
    1000 + 100 * level + 10 * cell + anchor + value / 10;
  const outputs = Float32Array.from([
    // Level 0 scores: the plane of anchor 0, then of anchor 1
    ...[0, 1].flatMap((anchor) => [0, 1, 2, 3].map((cell) => score(0, cell, anchor))),
    // Level 0 boxes: 6 planes
    ...[0, 1].flatMap((anchor) =>
      [0, 1, 2].flatMap((value) => [0, 1, 2, 3].map((cell) => box(0, cell, anchor, value))),
    ),
    score(1, 0, 0),
    ...[0, 1, 2].map((value) => box(1, 0, 0, value)),
  ]);

  it("lists the anchors cell by cell, a cell's anchors together", () => {
    const { scores, boxes } = ssdOutputsByAnchor(outputs, 4, levels, 3);
    const order = [
      ...[0, 1, 2, 3].flatMap((cell) => [0, 1].map((anchor) => [0, cell, anchor] as const)),
      [1, 0, 0] as const,
    ];
    expect([...scores]).toEqual(order.map(([level, cell, anchor]) => score(level, cell, anchor)));
    expect([...boxes]).toEqual(
      order.flatMap(([level, cell, anchor]) =>
        [0, 1, 2].map((value) => Math.fround(box(level, cell, anchor, value))),
      ),
    );
  });
});

describe('decodeDetections', () => {
  it('adds the anchor centre to the box centre and to every keypoint', () => {
    const boxes = new Float32Array(ANCHORS * PALM_VALUES);
    const scores = new Float32Array(ANCHORS).fill(NEVER);
    // Anchor 2 is centred on (12, 4)
    boxes.set([3, -2, 40, 50, 1, 2, 0, 0, -5, 6], 2 * PALM_VALUES);
    scores[2] = logit(0.9);
    const [found, ...rest] = decodeDetections(boxes, scores, palmAnchors(), 0.5);
    expect(rest).toEqual([]);
    expect(found!.score).toBeCloseTo(0.9, 6);
    // One detection merges with itself: value · score / score, a rounding away
    const values = [found!.xCenter, found!.yCenter, found!.width, found!.height];
    [15, 2, 40, 50].forEach((want, i) => expect(values[i]).toBeCloseTo(want, 10));
    expect(found!.keypoints.length).toBe(7);
    [
      [13, 6],
      [12, 4],
      [7, 10],
    ].forEach(([x, y], keypoint) => {
      expect(found!.keypoints[keypoint]!.x).toBeCloseTo(x!, 10);
      expect(found!.keypoints[keypoint]!.y).toBeCloseTo(y!, 10);
    });
  });

  it.each([
    ['keeps a score at the threshold', logit(0.5), 0.5, 1],
    ['drops a score under the threshold', logit(0.49), 0.5, 0],
    // exp(1000) overflows; cut to 100 the score is 1
    ['cuts a huge raw score before the sigmoid', 1000, 0.5, 1],
  ])('%s', (_, raw, threshold, count) => {
    const scores = new Float32Array(ANCHORS).fill(NEVER);
    scores[0] = raw;
    const found = decodeDetections(
      new Float32Array(ANCHORS * PALM_VALUES).fill(10),
      scores,
      palmAnchors(),
      threshold,
    );
    expect(found.length).toBe(count);
    for (const { score } of found) expect(Number.isFinite(score)).toBe(true);
  });

  it.each([
    ['score', (scores: Float32Array) => (scores[0] = NaN)],
    ['box width', (_: Float32Array, boxes: Float32Array) => (boxes[2] = NaN)],
    ['keypoint', (_: Float32Array, boxes: Float32Array) => (boxes[PALM_VALUES - 1] = Infinity)],
  ])('finds nothing on an anchor whose %s is not a finite number', (_, spoil) => {
    const scores = new Float32Array(ANCHORS).fill(NEVER);
    const boxes = new Float32Array(ANCHORS * PALM_VALUES).fill(10);
    scores[0] = logit(0.9);
    scores[2] = logit(0.8);
    spoil(scores, boxes);
    // Anchor 2, centred on (12, 4), is the only detection left
    const found = decodeDetections(boxes, scores, palmAnchors(), 0.5);
    expect(found.map(({ xCenter, yCenter }) => [xCenter, yCenter])).toEqual([[22, 14]]);
  });
});

describe('mergeDetections', () => {
  // MediaPipe's WeightedNonMaxSuppression: a box that overlaps nothing, not
  // even itself, is kept unmerged, and since nothing was removed the loop
  // ends, with the detections after it left out.
  it.each([
    ['without a width', { ...detection(0.9, 100, 100, 40), width: 0 }],
    ['with a width that is not a number', { ...detection(0.9, 100, 100, 40), width: NaN }],
  ])('ends on a box %s, which it keeps as it is', (_, empty) => {
    const merged = mergeDetections([
      detection(0.95, 20, 20, 40),
      detection(0.6, 100, 100, 40),
      empty,
    ]);
    expect(merged).toEqual([detection(0.95, 20, 20, 40), empty]);
  });

  it('averages overlapping detections by score and keeps the best score', () => {
    // Two 40×40 boxes 10 apart share 30×40 of 2·1600 − 1200: an overlap of 0.6
    const merged = mergeDetections([detection(0.6, 110, 100, 40), detection(0.9, 100, 100, 40)]);
    expect(merged.length).toBe(1);
    expect(merged[0]!.score).toBe(0.9);
    // (100·0.9 + 110·0.6) / 1.5
    expect(merged[0]!.xCenter).toBeCloseTo(104, 10);
    expect(merged[0]!.keypoints[0]!.x).toBeCloseTo(104, 10);
    expect(merged[0]!.yCenter).toBeCloseTo(100, 10);
  });

  // MediaPipe merges detections that overlap by more than 0.3, the
  // min_suppression_threshold of its hand and face detector graphs. Two
  // 40×40 boxes `apart` share (40 − apart) of (40 + apart) columns.
  it.each([
    // 20 / 60 = 0.33
    { apart: 20, count: 1 },
    // 18 / 62 = 0.29
    { apart: 22, count: 2 },
  ])('merges boxes $apart apart into $count', ({ apart, count }) => {
    const merged = mergeDetections([
      detection(0.9, 100, 100, 40),
      detection(0.6, 100 + apart, 100, 40),
    ]);
    expect(merged.length).toBe(count);
  });

  it('keeps detections that overlap less than the limit apart, best first', () => {
    // 30 apart the boxes share 10×40 of 2800: an overlap of 0.14
    const merged = mergeDetections([detection(0.6, 130, 100, 40), detection(0.9, 100, 100, 40)]);
    expect(merged.map((found) => [found.score, found.xCenter])).toEqual([
      [0.9, 100],
      [0.6, 130],
    ]);
  });
});

describe('detectionToImage', () => {
  // The input is the smallest upright square around the image: 4 image
  // pixels per input pixel for an image 512 on its longer side, and bars of
  // (128 − 64) / 2 = 32 input pixels on each side of the shorter one.
  it.each([
    { name: 'a wide image', size: [512, 256] as const, center: [240, 0], keypoint: [-16, 128] },
    { name: 'a tall image', size: [256, 512] as const, center: [112, 128], keypoint: [-144, 256] },
  ])('undoes the fit of $name into the square input', ({ size, center, keypoint }) => {
    const found = detectionToImage(
      { ...detection(0.9, 60, 32, 10), keypoints: [{ x: -4, y: 64 }] },
      128,
      size,
    );
    expect(found).toEqual({
      score: 0.9,
      xCenter: center[0],
      yCenter: center[1],
      width: 40,
      height: 40,
      keypoints: [{ x: keypoint[0], y: keypoint[1] }],
    });
  });
});
