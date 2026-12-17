import { describe, expect, it } from 'vitest';
import {
  duplicateHands,
  HAND_LANDMARKS,
  HAND_SKELETON,
  regionFromLandmarks,
  regionFromPalm,
  regionToImage,
  withNewHands,
  worldToImageAxes,
  type HandRegion,
  type Palm,
} from '../../../src/zoo/hands/pipeline.ts';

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
