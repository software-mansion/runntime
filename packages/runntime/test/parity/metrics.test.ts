/** The parity metrics on numbers worked out by hand. */
import { describe, expect, it } from 'vitest';
import {
  chrf,
  cosine,
  editDistance,
  iou,
  maskIou,
  matchBoxes,
  maxAbsError,
  missing,
  oks,
  rankingDifferences,
  rankMismatches,
  spanF1,
  summarize,
  topK,
  wer,
  words,
} from './metrics.ts';

describe('cosine', () => {
  it.each([
    { name: 'the same direction', a: [1, 2, 3], b: [2, 4, 6], want: 1 },
    { name: 'a right angle', a: [1, 0], b: [0, 5], want: 0 },
    { name: 'opposite directions', a: [1, 1], b: [-3, -3], want: -1 },
    // 3·4 + 4·3 = 24 over lengths 5 and 5.
    { name: 'an angle in between', a: [3, 4], b: [4, 3], want: 24 / 25 },
  ])('is $want for $name', ({ a, b, want }) => {
    expect(cosine(a, b)).toBeCloseTo(want, 12);
  });

  it('is NaN for a zero vector', () => {
    expect(cosine([0, 0], [1, 2])).toBeNaN();
  });
});

describe('maxAbsError', () => {
  it('is the largest difference of either sign', () => {
    expect(maxAbsError([1, 2, 3], [1.5, 2, 1])).toBe(2);
  });
});

describe('summarize', () => {
  const NAN = { mean: NaN, p99: NaN, max: NaN };
  it.each([
    {
      // 1..200: the 99th percentile is the 198th value.
      name: 'the mean, the 99th percentile and the max',
      values: Array.from({ length: 200 }, (_, i) => 200 - i),
      want: { mean: 100.5, p99: 198, max: 200 },
    },
    {
      name: 'the max as the 99th percentile of a short list',
      values: [3, 1, 2],
      want: { mean: 2, p99: 3, max: 3 },
    },
    { name: 'NaN for a NaN in the middle', values: [1e-4, NaN, 2e-4], want: NAN },
    { name: 'NaN for a NaN first', values: [NaN, 1e-4, 2e-4], want: NAN },
  ])('gives $name', ({ values, want }) => {
    expect(summarize(values)).toEqual(want);
  });
});

describe('topK', () => {
  it('ranks the largest scores first', () => {
    expect(topK([0.1, 0.9, 0.5, 0.7], 3)).toEqual([1, 3, 2]);
  });

  it('keeps equal scores in index order', () => {
    expect(topK([0.5, 0.9, 0.5], 3)).toEqual([1, 0, 2]);
  });
});

describe('ranking differences', () => {
  // Reference scores by item: 0 and 1 are 0.25 apart, 2 and 3 are 0.125 apart.
  const scores = [1, 0.75, 0.5, 0.375];
  const want = [0, 1, 2];
  const none = { count: 0, nearTies: 0 };

  it.each([
    { name: 'the same ranking', got: [0, 1, 2], margin: 0, mismatches: none, missed: none },
    {
      name: 'two items swapped, further apart than the margin',
      got: [1, 0, 2],
      margin: 0.125,
      mismatches: { count: 2, nearTies: 0 },
      missed: none,
    },
    {
      name: 'two items swapped, as far apart as the margin',
      got: [1, 0, 2],
      margin: 0.25,
      mismatches: { count: 0, nearTies: 2 },
      missed: none,
    },
    {
      name: 'one item replaced, further apart than the margin',
      got: [0, 1, 3],
      margin: 0.0625,
      mismatches: { count: 1, nearTies: 0 },
      missed: { count: 1, nearTies: 0 },
    },
    {
      name: 'one item replaced, as far apart as the margin',
      got: [0, 1, 3],
      margin: 0.125,
      mismatches: { count: 0, nearTies: 1 },
      missed: { count: 0, nearTies: 1 },
    },
    {
      name: 'a NaN margin',
      got: [0, 1, 3],
      margin: NaN,
      mismatches: { count: 1, nearTies: 0 },
      missed: { count: 1, nearTies: 0 },
    },
  ])('$name', ({ got, margin, mismatches, missed }) => {
    expect(rankMismatches(got, want, scores, margin)).toEqual(mismatches);
    expect(missing(got, want, scores, margin)).toEqual(missed);
  });

  it('counts a NaN reference score as a difference', () => {
    const broken = [1, 0.75, 0.5, NaN];
    expect(rankMismatches([0, 1, 3], want, broken, 1)).toEqual({ count: 1, nearTies: 0 });
    expect(missing([0, 1, 3], want, broken, 1)).toEqual({ count: 1, nearTies: 0 });
  });
});

describe('rankingDifferences', () => {
  // Two asking vectors, each along one axis, so an item's score is its
  // value on that axis. Reference scores: 1, 0.75, 0.5, 0.375 for the first,
  // 0.375, 0.5, 0.75, 1 for the second.
  const want = {
    asking: [
      [1, 0],
      [0, 1],
    ],
    ranked: [
      [1, 0.375],
      [0.75, 0.5],
      [0.5, 0.75],
      [0.375, 1],
    ],
  };
  const ranking = [0, 1, 2, 3, 2, 1];
  const none = { count: 0, nearTies: 0 };

  it('finds none between the same vectors', () => {
    expect(rankingDifferences(want, want, ranking, 3, 0)).toEqual({ positions: none, items: none });
  });

  // The first asking vector now ranks 0, 1, 3: item 3 replaces item 2, which
  // the reference scores 0.125 higher. The second ranks 3, 1, 2: items 1 and
  // 2, 0.25 apart, swap places.
  const got = {
    asking: want.asking,
    ranked: [
      [1, 0.375],
      [0.75, 0.75],
      [0.25, 0.5],
      [0.375, 1],
    ],
  };

  it.each([
    {
      name: 'a margin below every gap',
      margin: 0.0625,
      positions: { count: 3, nearTies: 0 },
      items: { count: 1, nearTies: 0 },
    },
    {
      name: 'a margin at the smaller gap',
      margin: 0.125,
      positions: { count: 2, nearTies: 1 },
      items: { count: 0, nearTies: 1 },
    },
    {
      name: 'a margin at the larger gap',
      margin: 0.25,
      positions: { count: 0, nearTies: 3 },
      items: { count: 0, nearTies: 1 },
    },
  ])('sums the differences of every asking vector with $name', ({ margin, positions, items }) => {
    expect(rankingDifferences(got, want, ranking, 3, margin)).toEqual({ positions, items });
  });

  it('takes the gaps from the reference asking vectors', () => {
    // Each asking vector reads the other axis, so its top 3 is the
    // reference's reversed and misses the reference's best item. That item
    // is 0.625 above the one in its place by the reference scores, and
    // 0.625 below it by the scores of `got`.
    const swapped = { asking: [want.asking[1]!, want.asking[0]!], ranked: want.ranked };
    expect(rankingDifferences(swapped, want, ranking, 3, 0.5)).toEqual({
      positions: { count: 2, nearTies: 4 },
      items: { count: 2, nearTies: 0 },
    });
  });
});

describe('words', () => {
  it('lowers the case, drops punctuation and keeps apostrophes', () => {
    expect(words("Eleven o'clock had struck. It was fine, clear!")).toEqual([
      'eleven',
      "o'clock",
      'had',
      'struck',
      'it',
      'was',
      'fine',
      'clear',
    ]);
  });

  it('splits a hyphenated word', () => {
    expect(words('thirty-six  members')).toEqual(['thirty', 'six', 'members']);
  });
});

describe('editDistance', () => {
  it.each([
    { name: 'equal lists', a: ['a', 'b', 'c'], b: ['a', 'b', 'c'], want: 0 },
    { name: 'one substitution', a: ['a', 'x', 'c'], b: ['a', 'b', 'c'], want: 1 },
    { name: 'one insertion', a: ['a', 'b', 'x', 'c'], b: ['a', 'b', 'c'], want: 1 },
    { name: 'one deletion', a: ['a', 'c'], b: ['a', 'b', 'c'], want: 1 },
    { name: 'an empty list', a: [], b: ['a', 'b', 'c'], want: 3 },
    // kitten to sitting: two substitutions and one insertion.
    { name: 'a mix', a: [...'kitten'], b: [...'sitting'], want: 3 },
  ])('is $want for $name', ({ a, b, want }) => {
    expect(editDistance(a, b)).toBe(want);
  });
});

describe('wer', () => {
  it('is 0 for the same words in another case and punctuation', () => {
    expect(wer(['The cat sat.'], ['THE CAT SAT'])).toBe(0);
  });

  it('sums the edits and the reference words over the texts', () => {
    // One substitution in four words, one deletion in six: 2 / 10.
    expect(
      wer(['the cat sat here', 'a dog ran to the'], ['the cat sat there', 'a dog ran to the park']),
    ).toBe(0.2);
  });

  it('counts every reference word for an empty hypothesis', () => {
    expect(wer([''], ['one two three'])).toBe(1);
  });

  it('throws for another number of hypotheses than references', () => {
    expect(() => wer(['one'], ['one', 'two'])).toThrow('1 hypotheses for 2 references');
  });

  it('is NaN when neither side holds a word', () => {
    expect(wer([''], [''])).toBeNaN();
  });

  it('is Infinity for words against references that hold none', () => {
    expect(wer(['one'], [''])).toBe(Infinity);
  });
});

describe('spanF1', () => {
  const jane = { label: 'private_person', start: 8, end: 16 };
  const mail = { label: 'private_email', start: 20, end: 40 };

  it('is 1 for the same spans in another order', () => {
    expect(spanF1([[mail, jane], []], [[jane, mail], []])).toBe(1);
  });

  it('misses a span with another label, start or end', () => {
    const got = [
      { ...jane, label: 'private_url' },
      { ...jane, start: 7 },
      { ...jane, end: 17 },
    ];
    expect(spanF1([got], [[jane]])).toBe(0);
  });

  it('sums the matches and the spans over the texts', () => {
    // Text 1: both of two match. Text 2: neither of one and two does.
    // 2 matches, 3 spans against 4: 2·2 / 7.
    expect(
      spanF1(
        [[jane, mail], [jane]],
        [
          [jane, mail],
          [mail, { ...mail, end: 41 }],
        ],
      ),
    ).toBe(4 / 7);
  });

  it('matches a span as often as the reference holds it', () => {
    // Two of the three found match the reference's two: 2·2 / 5.
    expect(spanF1([[jane, jane, jane]], [[jane, jane]])).toBe(4 / 5);
    // One of the reference's two is found: 2·1 / 3.
    expect(spanF1([[jane]], [[jane, jane]])).toBe(2 / 3);
  });

  it('matches a span to a span of its own text only', () => {
    expect(spanF1([[jane], []], [[], [jane]])).toBe(0);
  });

  it('is 0 for no span against a reference that holds one', () => {
    expect(spanF1([[]], [[jane]])).toBe(0);
  });

  it('is NaN when neither side holds a span', () => {
    expect(spanF1([[]], [[]])).toBeNaN();
  });

  it('throws for another number of texts than references', () => {
    expect(() => spanF1([[jane]], [[jane], []])).toThrow('spans of 1 texts for 2 references');
  });
});

describe('chrf', () => {
  // Expected values: sacrebleu 2.5.1, CHRF().corpus_score(hypotheses, [references]).score.
  it.each([
    [['Gdzie jest stacja kolejowa?'], ['Gdzie jest dworzec kolejowy?'], 49.77873718430332],
    [['the cat sat on the mat', 'a b'], ['the cat is on the mat', 'a b c'], 63.03398355655819],
    [['Das Wetter ist heute schön.'], ['Das Wetter ist heute schön.'], 100],
    [['xyz'], ['abc'], 0],
  ])('%j against %j is %d', (hypotheses, references, want) => {
    expect(chrf(hypotheses, references)).toBeCloseTo(want, 10);
  });

  it('throws when the lists differ in length', () => {
    expect(() => chrf(['one'], ['one', 'two'])).toThrow('1 hypotheses for 2 references');
  });
});

const box = (xmin: number, ymin: number, xmax: number, ymax: number, classId = 0) => ({
  xmin,
  ymin,
  xmax,
  ymax,
  classId,
});

describe('iou', () => {
  it('is 1 for the same box', () => {
    expect(iou(box(1, 2, 5, 8), box(1, 2, 5, 8))).toBe(1);
  });

  it('is the shared area over the area of both', () => {
    // 2x2 and 2x2 sharing 1x2: 2 / (4 + 4 - 2).
    expect(iou(box(0, 0, 2, 2), box(1, 0, 3, 2))).toBe(2 / 6);
  });

  it('is 0 for boxes apart, and for boxes that only touch', () => {
    expect(iou(box(0, 0, 1, 1), box(5, 5, 6, 6))).toBe(0);
    expect(iou(box(0, 0, 1, 1), box(1, 0, 2, 1))).toBe(0);
  });

  it('is 0 for a box with no area, even against itself', () => {
    expect(iou(box(1, 1, 1, 4), box(0, 0, 4, 4))).toBe(0);
    expect(iou(box(1, 1, 1, 1), box(1, 1, 1, 1))).toBe(0);
  });
});

describe('matchBoxes', () => {
  it('pairs each box with the one that overlaps it most', () => {
    const got = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(0, 0, 10, 9)];
    const want = [box(0, 0, 10, 10), box(20, 0, 30, 10)];
    expect(matchBoxes(got, want, 0.5)).toEqual({
      pairs: [
        [0, 0],
        [1, 1],
      ],
      unmatchedGot: [2],
      unmatchedWant: [],
    });
  });

  it('leaves a box under the IoU, or of another class, without a pair', () => {
    // 10x10 against 10x8 inside it: IoU 0.8.
    const want = [box(0, 0, 10, 10, 1)];
    expect(matchBoxes([box(0, 0, 10, 8, 1)], want, 0.9).pairs).toEqual([]);
    expect(matchBoxes([box(0, 0, 10, 8, 1)], want, 0.8).pairs).toEqual([[0, 0]]);
    expect(matchBoxes([box(0, 0, 10, 10, 2)], want, 0.5)).toEqual({
      pairs: [],
      unmatchedGot: [0],
      unmatchedWant: [0],
    });
  });

  it('pairs a box once: the first of `want` takes it', () => {
    const got = [box(0, 0, 10, 10)];
    const want = [box(0, 0, 10, 9), box(0, 0, 10, 10)];
    expect(matchBoxes(got, want, 0.5)).toEqual({
      pairs: [[0, 0]],
      unmatchedGot: [],
      unmatchedWant: [1],
    });
  });

  it('takes the first of two boxes that overlap the same', () => {
    const got = [box(0, 0, 10, 9), box(0, 1, 10, 10)];
    expect(matchBoxes(got, [box(0, 0, 10, 10)], 0.5).pairs).toEqual([[0, 0]]);
  });

  it('pairs nothing when either list is empty', () => {
    expect(matchBoxes([], [box(0, 0, 1, 1)], 0.5)).toEqual({
      pairs: [],
      unmatchedGot: [],
      unmatchedWant: [0],
    });
    expect(matchBoxes([box(0, 0, 1, 1)], [], 0.5)).toEqual({
      pairs: [],
      unmatchedGot: [0],
      unmatchedWant: [],
    });
    expect(matchBoxes([], [], 0.5)).toEqual({ pairs: [], unmatchedGot: [], unmatchedWant: [] });
  });
});

describe('maskIou', () => {
  it('is the pixels set in both over the pixels set in either', () => {
    // Two shared of four set; any value but 0 sets a pixel.
    expect(maskIou([1, 1, 255, 0, 0], [0, 1, 1, 7, 0])).toBe(2 / 4);
  });

  it('is 1 for the same mask, 0 for masks apart or against an empty one', () => {
    expect(maskIou([0, 1, 1], [0, 1, 1])).toBe(1);
    expect(maskIou([1, 0, 0], [0, 0, 1])).toBe(0);
    expect(maskIou([0, 0, 0], [0, 0, 1])).toBe(0);
  });

  it('is NaN when neither mask has a pixel set', () => {
    expect(maskIou([0, 0], [0, 0])).toBeNaN();
    expect(maskIou([], [])).toBeNaN();
  });

  it('throws for masks of two sizes', () => {
    expect(() => maskIou([1], [1, 0])).toThrow('masks of 1 and 2 pixels');
  });
});

describe('oks', () => {
  const points = Array.from({ length: 17 }, (_, k) => ({ x: 10 * k, y: 5 * k }));
  const all = points.map(() => true);
  const only = (k: number) => points.map((_, i) => i === k);

  it('is 1 for the same keypoints', () => {
    expect(oks(points, points, all, 100)).toBe(1);
  });

  it('falls with the distance, by the keypoint and the area', () => {
    const moved = points.map((point, k) => (k === 0 ? { x: point.x + 3, y: point.y + 4 } : point));
    // The nose, sigma 0.026, 5 pixels off in 10000 square pixels:
    // exp(-25 / (2 * 10000 * 0.052^2)).
    expect(oks(moved, points, only(0), 10000)).toBeCloseTo(Math.exp(-25 / 54.08), 12);
    // Averaged with the 16 keypoints in place.
    expect(oks(moved, points, all, 10000)).toBeCloseTo((16 + Math.exp(-25 / 54.08)) / 17, 12);
    // A hip, sigma 0.107, the same 5 pixels off.
    const hip = points.map((point, k) => (k === 11 ? { x: point.x + 5, y: point.y } : point));
    expect(oks(hip, points, only(11), 10000)).toBeCloseTo(Math.exp(-25 / 915.92), 12);
  });

  it('leaves out the keypoints that are not visible', () => {
    const moved = points.map((point, k) => (k === 3 ? { x: point.x + 50, y: point.y } : point));
    expect(
      oks(
        moved,
        points,
        all.map((_, k) => k !== 3),
        100,
      ),
    ).toBe(1);
  });

  it('is NaN when no keypoint is visible', () => {
    expect(
      oks(
        points,
        points,
        points.map(() => false),
        100,
      ),
    ).toBeNaN();
  });
});
