import { describe, expect, it } from 'vitest';
import {
  decodePalms,
  duplicateHands,
  HAND_LANDMARKS,
  HAND_SKELETON,
  mergePalms,
  PALM_VALUES,
  palmAnchors,
  regionFromLandmarks,
  regionFromPalm,
  regionToImage,
  withNewHands,
  worldToImageAxes,
  type HandRegion,
  type Palm,
} from '../../../src/zoo/hands/pipeline.ts';

/** 24×24 cells with 2 anchors each, then 12×12 cells with 6. */
const ANCHORS = 24 * 24 * 2 + 12 * 12 * 6;

const logit = (p: number) => Math.log(p / (1 - p));

/** A logit no threshold keeps: sigmoid(−20) ≈ 2e-9. */
const NEVER = -20;

/** A palm with a square box and every keypoint on its centre. */
const palm = (score: number, xCenter: number, yCenter: number, size: number): Palm => ({
  score,
  xCenter,
  yCenter,
  width: size,
  height: size,
  keypoints: Array.from({ length: 7 }, () => ({ x: xCenter, y: yCenter })),
});

describe('palmAnchors', () => {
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
  ])('centres anchor %i on (%i, %i)', (anchor, x, y) => {
    const anchors = palmAnchors();
    expect(anchors.length).toBe(ANCHORS * 2);
    expect([anchors[anchor * 2], anchors[anchor * 2 + 1]]).toEqual([x, y]);
  });
});

describe('decodePalms', () => {
  it('adds the anchor centre to the box centre and to every keypoint', () => {
    const boxes = new Float32Array(ANCHORS * PALM_VALUES);
    const scores = new Float32Array(ANCHORS).fill(NEVER);
    // Anchor 2 is centred on (12, 4)
    boxes.set([3, -2, 40, 50, 1, 2, 0, 0, -5, 6], 2 * PALM_VALUES);
    scores[2] = logit(0.9);
    const [found, ...rest] = decodePalms(boxes, scores, palmAnchors(), 0.5);
    expect(rest).toEqual([]);
    expect(found!.score).toBeCloseTo(0.9, 6);
    // One palm merges with itself: value · score / score, a rounding away
    const values = [found!.xCenter, found!.yCenter, found!.width, found!.height];
    [15, 2, 40, 50].forEach((want, i) => expect(values[i]).toBeCloseTo(want, 10));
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
    const found = decodePalms(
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
  ])('finds no palm on an anchor whose %s is not a finite number', (_, spoil) => {
    const scores = new Float32Array(ANCHORS).fill(NEVER);
    const boxes = new Float32Array(ANCHORS * PALM_VALUES).fill(10);
    scores[0] = logit(0.9);
    scores[2] = logit(0.8);
    spoil(scores, boxes);
    // Anchor 2, centred on (12, 4), is the only palm left
    const found = decodePalms(boxes, scores, palmAnchors(), 0.5);
    expect(found.map(({ xCenter, yCenter }) => [xCenter, yCenter])).toEqual([[22, 14]]);
  });
});

describe('mergePalms', () => {
  // MediaPipe's WeightedNonMaxSuppression: a box that overlaps nothing, not
  // even itself, is kept unmerged, and since nothing was removed the loop
  // ends, with the palms after it left out.
  it.each([
    ['without a width', { ...palm(0.9, 100, 100, 40), width: 0 }],
    ['with a width that is not a number', { ...palm(0.9, 100, 100, 40), width: NaN }],
  ])('ends on a box %s, which it keeps as it is', (_, empty) => {
    const merged = mergePalms([palm(0.95, 20, 20, 40), palm(0.6, 100, 100, 40), empty]);
    expect(merged).toEqual([palm(0.95, 20, 20, 40), empty]);
  });

  it('averages overlapping palms by score and keeps the best score', () => {
    // Two 40×40 boxes 10 apart share 30×40 of 2·1600 − 1200: an overlap of 0.6
    const merged = mergePalms([palm(0.6, 110, 100, 40), palm(0.9, 100, 100, 40)]);
    expect(merged.length).toBe(1);
    expect(merged[0]!.score).toBe(0.9);
    // (100·0.9 + 110·0.6) / 1.5
    expect(merged[0]!.xCenter).toBeCloseTo(104, 10);
    expect(merged[0]!.keypoints[0]!.x).toBeCloseTo(104, 10);
    expect(merged[0]!.yCenter).toBeCloseTo(100, 10);
  });

  // MediaPipe merges palms that overlap by more than 0.3. Two 40×40 boxes
  // `apart` share (40 − apart) of (40 + apart) columns.
  it.each([
    // 20 / 60 = 0.33
    { apart: 20, count: 1 },
    // 18 / 62 = 0.29
    { apart: 22, count: 2 },
  ])('merges boxes $apart apart into $count', ({ apart, count }) => {
    const merged = mergePalms([palm(0.9, 100, 100, 40), palm(0.6, 100 + apart, 100, 40)]);
    expect(merged.length).toBe(count);
  });

  it('keeps palms that overlap less than the limit apart, best first', () => {
    // 30 apart the boxes share 10×40 of 2800: an overlap of 0.14
    const merged = mergePalms([palm(0.6, 130, 100, 40), palm(0.9, 100, 100, 40)]);
    expect(merged.map((found) => [found.score, found.xCenter])).toEqual([
      [0.9, 100],
      [0.6, 130],
    ]);
  });
});

describe('regionFromPalm', () => {
  const box = { score: 1, xCenter: 100, yCenter: 100, width: 40, height: 60 };
  const from = (wrist: [number, number], middle: [number, number]): Palm => ({
    ...box,
    keypoints: [wrist, wrist, middle, wrist, wrist, wrist, wrist].map(([x, y]) => ({ x, y })),
  });

  it.each([
    // The square is the longer side × 2.6, moved half the height to the fingers
    ['up', from([100, 130], [100, 90]), { xCenter: 100, yCenter: 70, rotation: 0 }],
    ['right', from([100, 100], [140, 100]), { xCenter: 130, yCenter: 100, rotation: Math.PI / 2 }],
    ['left', from([100, 100], [60, 100]), { xCenter: 70, yCenter: 100, rotation: -Math.PI / 2 }],
    ['down', from([100, 100], [100, 140]), { xCenter: 100, yCenter: 130, rotation: -Math.PI }],
  ])('follows fingers that point %s', (_, found, want) => {
    const region = regionFromPalm(found);
    expect(region.size).toBeCloseTo(156, 10);
    expect(region.xCenter).toBeCloseTo(want.xCenter, 10);
    expect(region.yCenter).toBeCloseTo(want.yCenter, 10);
    expect(region.rotation).toBeCloseTo(want.rotation, 10);
  });
});

describe('regionFromLandmarks', () => {
  it('fits the joints that stay put, and not the fingertips', () => {
    const landmarks = HAND_LANDMARKS.map(() => ({ x: 100, y: 150 }));
    landmarks[0] = { x: 100, y: 200 }; // wrist
    landmarks[1] = { x: 60, y: 180 };
    landmarks[5] = { x: 80, y: 120 };
    landmarks[6] = { x: 80, y: 100 };
    landmarks[9] = { x: 100, y: 110 };
    landmarks[13] = { x: 120, y: 120 };
    landmarks[17] = { x: 140, y: 130 };
    landmarks[8] = { x: 0, y: 0 }; // a fingertip far out
    // The stable joints span x 60..140 and y 100..200: 80 × 100 around
    // (100, 150). The square is 100 × 2, moved a tenth of 100 to the fingers.
    const region = regionFromLandmarks(landmarks);
    expect(region.rotation).toBeCloseTo(0, 10);
    expect(region.xCenter).toBeCloseTo(100, 10);
    expect(region.yCenter).toBeCloseTo(140, 10);
    expect(region.size).toBeCloseTo(200, 10);
  });
});

describe('regionFromLandmarks on a turned hand', () => {
  /** A hand by its own axes: `across` to its right and `along` from its
   *  fingers to its wrist, from `middle`, with the fingers pointing along
   *  `fingers`, a unit vector on screen. The wrist is 50 along, the bases
   *  of the index, middle and ring fingers 50 the other way and 20 apart,
   *  the rest on `middle`: a box 40 wide and 100 high. */
  const hand = (middle: [number, number], fingers: [number, number]) => {
    const at = (across: number, along: number) => ({
      x: middle[0] - across * fingers[1] - along * fingers[0],
      y: middle[1] + across * fingers[0] - along * fingers[1],
    });
    const landmarks = HAND_LANDMARKS.map(() => at(0, 0));
    landmarks[0] = at(0, 50);
    landmarks[5] = at(-20, -50);
    landmarks[9] = at(0, -50);
    landmarks[13] = at(20, -50);
    return landmarks;
  };

  // The square is 100 × 2, moved a tenth of 100 towards the fingers, and
  // turned as the fingers are from straight up.
  it.each<{ name: string; fingers: [number, number]; rotation: number }>([
    { name: 'right', fingers: [1, 0], rotation: Math.PI / 2 },
    { name: 'up and right, 3 across for 4 up', fingers: [0.6, -0.8], rotation: Math.atan2(3, 4) },
    { name: 'down and left', fingers: [-0.6, 0.8], rotation: Math.atan2(3, 4) - Math.PI },
  ])('fits the box of a hand that points $name', ({ fingers, rotation }) => {
    const region = regionFromLandmarks(hand([200, 300], fingers));
    expect(region.rotation).toBeCloseTo(rotation, 10);
    expect(region.xCenter).toBeCloseTo(200 + 10 * fingers[0], 10);
    expect(region.yCenter).toBeCloseTo(300 + 10 * fingers[1], 10);
    expect(region.size).toBeCloseTo(200, 10);
  });
});

describe('withNewHands', () => {
  const square = (xCenter: number, size = 100, rotation = 0): HandRegion => ({
    xCenter,
    yCenter: 0,
    size,
    rotation,
  });

  it.each([
    // 30 apart, squares of 100 share 70·100 of 20000 − 7000: 0.54
    { name: 'drops a palm that overlaps a followed hand by 0.54', found: [square(30)], kept: [] },
    // 40 apart they share 60·100 of 14000: 0.43
    { name: 'keeps a palm that overlaps a followed hand by 0.43', found: [square(40)], kept: [0] },
    // 100² of 140²: 0.51
    { name: 'drops a larger square around the hand', found: [square(0, 140)], kept: [] },
    // 100² of 150²: 0.44
    { name: 'keeps a much larger square', found: [square(0, 150)], kept: [0] },
    // Upright the two are one square
    { name: 'leaves the turn out', found: [square(0, 100, Math.PI / 4)], kept: [] },
    {
      name: 'drops a palm that overlaps a palm kept before it',
      found: [square(200), square(230), square(400)],
      kept: [0, 2],
    },
  ])('$name', ({ found, kept }) => {
    const followed = [square(0)];
    expect(withNewHands(followed, found, 5)).toEqual([...followed, ...kept.map((i) => found[i]!)]);
  });

  it.each([
    [1, [0]],
    [2, [0, 200]],
    [3, [0, 200, 400]],
  ])('reads at most %i hands, the followed ones first', (maxHands, centers) => {
    const regions = withNewHands([square(0)], [square(200), square(400)], maxHands);
    expect(regions.map((region) => region.xCenter)).toEqual(centers);
  });

  // MediaPipe cuts the palms to the first `num_hands` before it compares
  // them: the first two are the followed hand, the one at 400 is not seen.
  it('looks at no more palms than hands it reads', () => {
    const found = [square(10), square(20), square(400)];
    expect(withNewHands([square(0)], found, 2)).toEqual([square(0)]);
  });
});

describe('duplicateHands', () => {
  /** A hand whose wrist and the bases of its index and little fingers make
   *  a 60, 80, 100 triangle, so its palm is 100 and landmarks closer than 20
   *  are near. The other landmarks sit in the middle of the 60×80 box. */
  const hand = (move: (landmark: number) => number = () => 0, scale = 1) =>
    HAND_LANDMARKS.map((_, landmark) => {
      const corners: Record<number, [number, number]> = { 0: [60, 80], 5: [0, 0], 17: [60, 0] };
      const [x, y] = corners[landmark] ?? [30, 40];
      return { x: 30 + (x - 30) * scale + move(landmark), y: 40 + (y - 40) * scale };
    });

  it.each([
    // Boxes 19 apart share 41·80 of 9600 − 3280: 0.52
    { name: 'finds a hand 19 away', hands: [hand(), hand(() => 19)], want: [1] },
    { name: 'keeps a hand 21 away', hands: [hand(), hand(() => 21)], want: [] },
    {
      name: 'finds a hand with 10 landmarks near',
      hands: [hand(), hand((landmark) => (landmark < 10 ? 19 : 21))],
      want: [1],
    },
    {
      name: 'keeps a hand with 9 landmarks near',
      hands: [hand(), hand((landmark) => (landmark < 9 ? 19 : 21))],
      want: [],
    },
    {
      // The index fingertip 1000 away makes the box 1000 wide: the boxes
      // share 60·80 of 1000·80, 0.06
      name: 'keeps a hand whose box overlaps by 0.06',
      hands: [hand(), hand((landmark) => (landmark === 8 ? 970 : 0))],
      want: [],
    },
    {
      // Twice the size its palm is 200, so 40 is near, and the 18 landmarks
      // in the middle are 30 away. The boxes share 60·80 of 120·160: 0.25
      name: 'measures near by the larger palm',
      hands: [hand(), hand(() => 30, 2)],
      want: [1],
    },
    {
      // The third is 19 from the second, a duplicate, and 38 from the first
      name: 'compares with the hands it keeps only',
      hands: [hand(), hand(() => 19), hand(() => 38)],
      want: [1],
    },
    { name: 'takes no hands', hands: [], want: [] },
  ])('$name', ({ hands, want }) => {
    expect(duplicateHands(hands)).toEqual(want);
  });
});

describe('regionToImage', () => {
  it.each([
    ['the middle', 0, 0.5, 0.5, 100, 70],
    ['the top left corner', 0, 0, 0, 22, -8],
    // Turned a quarter clockwise, the crop's right edge is down the image
    ['the right edge of a turned crop', Math.PI / 2, 1, 0.5, 100, 148],
    ['the top edge of a turned crop', Math.PI / 2, 0.5, 0, 178, 70],
  ])('places %s', (_, rotation, x, y, wantX, wantY) => {
    const point = regionToImage({ xCenter: 100, yCenter: 70, size: 156, rotation }, x, y);
    expect(point.x).toBeCloseTo(wantX, 10);
    expect(point.y).toBeCloseTo(wantY, 10);
  });
});

describe('worldToImageAxes', () => {
  // MediaPipe's world landmark projection: (x cos − y sin, x sin + y cos)
  it.each([
    ['an upright crop', 0, 3, 4],
    // The crop's x axis runs down the image, its y axis to the image's left
    ['a crop turned a quarter clockwise', Math.PI / 2, -4, 3],
    ['a crop turned half way', Math.PI, -3, -4],
    // cos 0.8, sin 0.6: (3 · 0.8 − 4 · 0.6, 3 · 0.6 + 4 · 0.8)
    ['a crop turned by atan(3 / 4)', Math.atan2(3, 4), 0, 5],
  ])('turns (3, 4) from %s', (_, rotation, wantX, wantY) => {
    const point = worldToImageAxes(3, 4, rotation);
    expect(point.x).toBeCloseTo(wantX, 10);
    expect(point.y).toBeCloseTo(wantY, 10);
  });
});

describe('HAND_SKELETON', () => {
  it('joins every landmark into one hand', () => {
    const joined = new Set(HAND_SKELETON.flat());
    expect(joined.size).toBe(HAND_LANDMARKS.length);
  });
});
