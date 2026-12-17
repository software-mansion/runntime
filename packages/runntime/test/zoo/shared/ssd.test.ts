import { describe, expect, it } from 'vitest';
import { FACE_INPUT_SIZE, FACE_LEVELS, FACE_VALUES } from '../../../src/zoo/blazeface/pipeline.ts';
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

/** BlazeFace: 16×16 cells with 2 anchors each, then 8×8 cells with 6. */
const FACE_ANCHORS = 16 * 16 * 2 + 8 * 8 * 6;

const palmAnchors = () => ssdAnchors(PALM_INPUT_SIZE, PALM_LEVELS);
const faceAnchors = () => ssdAnchors(FACE_INPUT_SIZE, FACE_LEVELS);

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

  // MediaPipe's SsdAnchorsCalculator for the short-range face detector:
  // strides 8, 16, 16, 16 with 2 anchors each on a 128 pixel input, centres
  // at (cell + 0.5) / cells of the input.
  it.each([
    [0, 4, 4],
    [1, 4, 4],
    [2, 12, 4],
    // The second row starts after 16 cells of 2 anchors
    [32, 4, 12],
    // The stride 16 level starts after 512 anchors, centred on (8, 8)
    [512, 8, 8],
    [517, 8, 8],
    [518, 24, 8],
    [FACE_ANCHORS - 1, 120, 120],
  ])('centres anchor %i of BlazeFace on (%i, %i)', (anchor, x, y) => {
    const anchors = faceAnchors();
    expect(anchors.length).toBe(FACE_ANCHORS * 2);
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
    {
      name: 'BlazeFace',
      sizes: ssdOutputSizes(FACE_INPUT_SIZE, FACE_LEVELS, FACE_VALUES),
      want: [2 * 256, 2 * 16 * 256, 6 * 64, 6 * 16 * 64],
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

  it('reads as many keypoints as the values of an anchor hold', () => {
    const boxes = new Float32Array(FACE_ANCHORS * FACE_VALUES);
    const scores = new Float32Array(FACE_ANCHORS).fill(NEVER);
    // Anchor 518 is centred on (24, 8). Its last keypoint is 1 right and 2 down.
    boxes.set([0, 0, 20, 20], 518 * FACE_VALUES);
    boxes.set([1, 2], 519 * FACE_VALUES - 2);
    scores[518] = logit(0.9);
    const [found] = decodeDetections(boxes, scores, faceAnchors(), 0.5);
    expect(found!.keypoints.length).toBe(6);
    expect(found!.keypoints[5]!.x).toBeCloseTo(25, 10);
    expect(found!.keypoints[5]!.y).toBeCloseTo(10, 10);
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

describe("MediaPipe's test photo of a face", () => {
  /** What LiteRT gives for the anchors of portrait.jpg that score 0.5 or
   *  more, by anchor: the raw score, then the FACE_VALUES box values. The
   *  820×1024 photo is fitted into the input as the CPU path of MediaPipe's
   *  ImageToTensorCalculator fits it, by tools/parity's blazeface.py. */
  const FOUND: Record<number, number[]> = {
    110: [
      1.6706080436706543, 2.770664691925049, 1.1948617696762085, 29.605998992919922,
      29.606191635131836, -2.2053709030151367, -5.06078577041626, 9.988469123840332,
      -5.307473659515381, 4.915182590484619, 2.1478819847106934, 4.879446506500244,
      7.6969404220581055, -10.3818359375, -2.8146121501922607, 16.11638641357422,
      -3.6989641189575195,
    ],
    111: [
      2.4682493209838867, 2.835155725479126, 1.0261107683181763, 29.76898765563965,
      29.768949508666992, -2.1734960079193115, -5.326521396636963, 9.992969512939453,
      -5.281208038330078, 4.877431869506836, 1.9346401691436768, 4.777881145477295,
      7.545089244842529, -10.310866355895996, -3.044907808303833, 16.102048873901367,
      -3.597378730773926,
    ],
    112: [
      1.2062793970108032, -4.806892395019531, 1.08395254611969, 28.86933708190918,
      28.869361877441406, -9.23383617401123, -5.026009559631348, 2.735180139541626,
      -4.861690998077393, -2.1565980911254883, 2.058720588684082, -2.7699103355407715,
      7.479640483856201, -18.03866195678711, -3.2166202068328857, 7.406260013580322,
      -2.983614683151245,
    ],
    113: [
      2.2406702041625977, -5.044999122619629, 0.9393044114112854, 29.451200485229492,
      29.451066970825195, -9.28317642211914, -5.095778942108154, 2.712557077407837,
      -4.812284469604492, -1.9985078573226929, 2.0738637447357178, -2.624633312225342,
      7.460470676422119, -18.204336166381836, -3.2996575832366943, 7.3003973960876465,
      -2.9648306369781494,
    ],
    143: [
      0.8319935202598572, 2.5724704265594482, -6.717718124389648, 28.734838485717773,
      28.73480987548828, -2.2433245182037354, -12.660550117492676, 9.745221138000488,
      -12.345417976379395, 5.028754234313965, -5.43326473236084, 4.597460746765137,
      0.04658053442835808, -10.582878112792969, -10.611188888549805, 14.99413776397705,
      -10.3262300491333,
    ],
  };
  const IMAGE = [820, 1024] as const;

  // MediaPipe's portrait_expected_detection.pbtxt, which its face detector's
  // test compares with: the box in whole pixels, the keypoints as shares of
  // the image, within the test's 1e-2.
  const BOX = { xmin: 283, ymin: 115, width: 234, height: 234 };
  const KEYPOINTS = [
    [0.44416338, 0.17643969],
    [0.55514044, 0.17731678],
    [0.5046702, 0.2265771],
    [0.50227845, 0.2719954],
    [0.36063305, 0.20143759],
    [0.6084143, 0.20409837],
  ];
  const KEYPOINT_ERROR = 1e-2;

  it('decodes to the detection MediaPipe expects', () => {
    const scores = new Float32Array(FACE_ANCHORS).fill(NEVER);
    const boxes = new Float32Array(FACE_ANCHORS * FACE_VALUES);
    for (const [anchor, [score, ...values]] of Object.entries(FOUND)) {
      scores[Number(anchor)] = score!;
      boxes.set(values, Number(anchor) * FACE_VALUES);
    }
    const faces = decodeDetections(boxes, scores, faceAnchors(), 0.5).map((face) =>
      detectionToImage(face, FACE_INPUT_SIZE, IMAGE),
    );
    expect(faces.length).toBe(1);
    const [face] = faces;
    // The expected box is cut to whole pixels.
    expect(Math.floor(face!.xCenter - face!.width / 2)).toBe(BOX.xmin);
    expect(Math.floor(face!.yCenter - face!.height / 2)).toBe(BOX.ymin);
    expect(Math.floor(face!.width)).toBe(BOX.width);
    expect(Math.floor(face!.height)).toBe(BOX.height);
    KEYPOINTS.forEach(([x, y], keypoint) => {
      expect(Math.abs(face!.keypoints[keypoint]!.x / IMAGE[0] - x!)).toBeLessThan(KEYPOINT_ERROR);
      expect(Math.abs(face!.keypoints[keypoint]!.y / IMAGE[1] - y!)).toBeLessThan(KEYPOINT_ERROR);
    });
  });
});
