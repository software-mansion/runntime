/** The numbers a parity test compares: how far an output is from its
 *  reference, how a ranking differs from the reference ranking, and how
 *  texts, the spans found in them, and the boxes, masks and keypoints found
 *  in images differ from the reference's. */

/** Cosine similarity of two vectors of the same length. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
    aa += a[i]! ** 2;
    bb += b[i]! ** 2;
  }
  return dot / Math.sqrt(aa * bb);
}

/** The largest `|got - want|` over two arrays of the same length. */
export function maxAbsError(got: ArrayLike<number>, want: ArrayLike<number>): number {
  let max = 0;
  for (let i = 0; i < want.length; i++) max = Math.max(max, Math.abs(got[i]! - want[i]!));
  return max;
}

export interface Summary {
  readonly mean: number;
  /** The smallest value that at least 99% of the values do not exceed. */
  readonly p99: number;
  readonly max: number;
}

/** Mean, 99th percentile and max of a non-empty list. Any NaN in the list
 *  makes all three NaN, which no gate passes. */
export function summarize(values: readonly number[]): Summary {
  if (values.some(Number.isNaN)) return { mean: NaN, p99: NaN, max: NaN };
  const sorted = [...values].sort((a, b) => a - b);
  return {
    mean: sorted.reduce((sum, v) => sum + v, 0) / sorted.length,
    p99: sorted[Math.ceil(0.99 * sorted.length) - 1]!,
    max: sorted[sorted.length - 1]!,
  };
}

/** Indices of the `k` largest scores, best first. Equal scores keep their
 *  index order. */
export function topK(scores: ArrayLike<number>, k: number): number[] {
  return Array.from({ length: scores.length }, (_, i) => i)
    .sort((a, b) => scores[b]! - scores[a]! || a - b)
    .slice(0, k);
}

/** Differences from a reference ranking, split by how far apart the
 *  reference itself scores the items involved. */
export interface Differences {
  /** Differences where the reference scores are more than the margin apart. */
  readonly count: number;
  /** Differences inside the margin: the reference barely tells the items
   *  apart. */
  readonly nearTies: number;
}

/** Splits differences by their reference score gap. A NaN gap or margin
 *  counts as a difference. */
function split(gaps: readonly number[], margin: number): Differences {
  const nearTies = gaps.filter((gap) => gap <= margin).length;
  return { count: gaps.length - nearTies, nearTies };
}

/** The positions of two rankings of the same length that hold different
 *  items. `scores` are the reference scores by item: the gap of a position
 *  is between its two items. */
export function rankMismatches(
  got: ArrayLike<number>,
  want: ArrayLike<number>,
  scores: ArrayLike<number>,
  margin: number,
): Differences {
  const gaps: number[] = [];
  for (let i = 0; i < want.length; i++) {
    if (got[i] !== want[i]) gaps.push(Math.abs(scores[want[i]!]! - scores[got[i]!]!));
  }
  return split(gaps, margin);
}

/** The items of `want` missing from `got`, in any order. `scores` are the
 *  reference scores by item: the gap of a missing item is to the best item
 *  `got` holds in its place. */
export function missing(
  got: ArrayLike<number>,
  want: ArrayLike<number>,
  scores: ArrayLike<number>,
  margin: number,
): Differences {
  const have = new Set(Array.from(got));
  const wanted = new Set(Array.from(want));
  let best = -Infinity;
  for (const item of have) if (!wanted.has(item)) best = Math.max(best, scores[item]!);
  const gaps: number[] = [];
  for (const item of wanted) if (!have.has(item)) gaps.push(scores[item]! - best);
  return split(gaps, margin);
}

/** Vectors on the two sides of a ranking: each asking vector ranks the
 *  ranked ones by dot product. */
export interface RankingVectors {
  readonly asking: readonly ArrayLike<number>[];
  readonly ranked: readonly ArrayLike<number>[];
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i]! * b[i]!;
  return sum;
};

/** How the top-k rankings `got` gives differ from the reference's, summed
 *  over the asking vectors: the positions that hold another item, and the
 *  items missing from the top k. `ranking` is the reference top k of each
 *  asking vector, [asking · k]. The gaps come from the scores of `want`. */
export function rankingDifferences(
  got: RankingVectors,
  want: RankingVectors,
  ranking: ArrayLike<number>,
  k: number,
  margin: number,
): { positions: Differences; items: Differences } {
  const total = { positions: { count: 0, nearTies: 0 }, items: { count: 0, nearTies: 0 } };
  got.asking.forEach((asking, q) => {
    const gotTopK = topK(
      got.ranked.map((item) => dot(asking, item)),
      k,
    );
    const wantTopK = Array.from({ length: k }, (_, i) => ranking[q * k + i]!);
    const wantScores = want.ranked.map((item) => dot(want.asking[q]!, item));
    const positions = rankMismatches(gotTopK, wantTopK, wantScores, margin);
    const items = missing(gotTopK, wantTopK, wantScores, margin);
    total.positions.count += positions.count;
    total.positions.nearTies += positions.nearTies;
    total.items.count += items.count;
    total.items.nearTies += items.nearTies;
  });
  return total;
}

/** The words of `text` as WER counts them: lower case, with punctuation
 *  dropped and apostrophes kept. */
export function words(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}' ]+/gu, ' ')
    .split(' ')
    .filter((word) => word !== '');
}

/** The fewest insertions, deletions and substitutions that turn `a` into `b`. */
export function editDistance<T>(a: readonly T[], b: readonly T[]): number {
  let row = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) {
      next.push(
        Math.min(row[j]! + 1, next[j - 1]! + 1, row[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1)),
      );
    }
    row = next;
  }
  return row[b.length]!;
}

/** Word error rate of `hypotheses` against `references`, text by text: the
 *  word edits over the reference words, both summed over the texts. When
 *  the references hold no word it is NaN, or Infinity if a hypothesis holds
 *  one. */
export function wer(hypotheses: readonly string[], references: readonly string[]): number {
  if (hypotheses.length !== references.length) {
    throw new Error(`wer: ${hypotheses.length} hypotheses for ${references.length} references`);
  }
  let edits = 0;
  let total = 0;
  references.forEach((reference, i) => {
    const want = words(reference);
    edits += editDistance(words(hypotheses[i]!), want);
    total += want.length;
  });
  return edits / total;
}

/** A labeled stretch of a text, from `start` up to `end`, both UTF-16
 *  string indices. */
export interface Span {
  readonly label: string;
  readonly start: number;
  readonly end: number;
}

/** F1 of the spans in `got` against those in `want`, text by text: a span
 *  matches one with the same label, start and end, and each span matches
 *  once. The matches and the spans of both sides are summed over the texts.
 *  NaN when neither side holds a span. */
export function spanF1(
  got: readonly (readonly Span[])[],
  want: readonly (readonly Span[])[],
): number {
  if (got.length !== want.length) {
    throw new Error(`spanF1: spans of ${got.length} texts for ${want.length} references`);
  }
  const key = ({ label, start, end }: Span) => `${start}:${end}:${label}`;
  let matches = 0;
  let total = 0;
  want.forEach((spans, i) => {
    const left = new Map<string, number>();
    for (const span of spans) left.set(key(span), (left.get(key(span)) ?? 0) + 1);
    for (const span of got[i]!) {
      const count = left.get(key(span)) ?? 0;
      if (count > 0) matches++;
      left.set(key(span), count - 1);
    }
    total += got[i]!.length + spans.length;
  });
  return (2 * matches) / total;
}

/** Character n-grams of chrF, up to this length. */
const CHRF_ORDER = 6;
/** chrF's β: recall weighs β² times as much as precision. */
const CHRF_BETA = 2;

/** chrF of `hypotheses` against `references`, in points from 0 to 100, as
 *  sacrebleu's corpus `CHRF()` with its defaults computes it: character
 *  n-grams of 1 to 6 code points with whitespace removed, the counts summed
 *  over the texts, precision and recall averaged over the orders both sides
 *  have n-grams of, then the F-score with β = 2. */
export function chrf(hypotheses: readonly string[], references: readonly string[]): number {
  if (hypotheses.length !== references.length) {
    throw new Error(`chrf: ${hypotheses.length} hypotheses for ${references.length} references`);
  }
  const ngrams = (text: string, n: number) => {
    const chars = Array.from(text.replace(/\s+/gu, ''));
    const counts = new Map<string, number>();
    for (let i = 0; i + n <= chars.length; i++) {
      const gram = chars.slice(i, i + n).join('');
      counts.set(gram, (counts.get(gram) ?? 0) + 1);
    }
    return counts;
  };
  let precision = 0;
  let recall = 0;
  let orders = 0;
  for (let n = 1; n <= CHRF_ORDER; n++) {
    let hyp = 0;
    let ref = 0;
    let match = 0;
    references.forEach((reference, i) => {
      const h = ngrams(hypotheses[i]!, n);
      const r = ngrams(reference, n);
      for (const [gram, count] of h) {
        hyp += count;
        match += Math.min(count, r.get(gram) ?? 0);
      }
      for (const count of r.values()) ref += count;
    });
    if (hyp > 0 && ref > 0) {
      precision += match / hyp;
      recall += match / ref;
      orders++;
    }
  }
  if (orders === 0) return 0;
  precision /= orders;
  recall /= orders;
  const factor = CHRF_BETA ** 2;
  if (precision + recall === 0) return 0;
  return (100 * (1 + factor) * precision * recall) / (factor * precision + recall);
}

/** A box with sides along the axes, corner to corner. */
export interface Box {
  readonly xmin: number;
  readonly ymin: number;
  readonly xmax: number;
  readonly ymax: number;
}

/** Intersection over union of two boxes. 0 when they share no area, as
 *  when one of them has none. */
export function iou(a: Box, b: Box): number {
  const width = Math.min(a.xmax, b.xmax) - Math.max(a.xmin, b.xmin);
  const height = Math.min(a.ymax, b.ymax) - Math.max(a.ymin, b.ymin);
  if (!(width > 0 && height > 0)) return 0;
  const area = (box: Box) => (box.xmax - box.xmin) * (box.ymax - box.ymin);
  const shared = width * height;
  return shared / (area(a) + area(b) - shared);
}

/** Boxes of two lists paired up, by their indices, and the indices left
 *  without a pair. */
export interface BoxMatches {
  readonly pairs: readonly (readonly [got: number, want: number])[];
  readonly unmatchedGot: readonly number[];
  readonly unmatchedWant: readonly number[];
}

/** Pairs each box of `want`, in the order given, with the box of `got` of
 *  the same class that overlaps it most, when their IoU is at least
 *  `minIou`. Each box pairs once; of equal overlaps the first in `got`
 *  wins. */
export function matchBoxes(
  got: readonly (Box & { readonly classId: number })[],
  want: readonly (Box & { readonly classId: number })[],
  minIou: number,
): BoxMatches {
  const free = new Set(got.keys());
  const pairs: [number, number][] = [];
  const unmatchedWant: number[] = [];
  want.forEach((box, w) => {
    let best = -1;
    let overlap = -Infinity;
    for (const g of free) {
      if (got[g]!.classId !== box.classId) continue;
      const value = iou(got[g]!, box);
      if (value >= minIou && value > overlap) [best, overlap] = [g, value];
    }
    if (best < 0) {
      unmatchedWant.push(w);
      return;
    }
    free.delete(best);
    pairs.push([best, w]);
  });
  return { pairs, unmatchedGot: [...free], unmatchedWant };
}

/** Intersection over union of two masks of the same size, a pixel set
 *  where its value is not 0. NaN when neither has a pixel set. */
export function maskIou(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length)
    throw new Error(`maskIou: masks of ${a.length} and ${b.length} pixels`);
  let shared = 0;
  let either = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] && b[i]) shared++;
    if (a[i] || b[i]) either++;
  }
  return shared / either;
}

/** The spread COCO gives each of its 17 body keypoints, nose to ankles. */
const COCO_SIGMAS = [
  0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087,
  0.087, 0.089, 0.089,
];

/** COCO's object keypoint similarity of the 17 keypoints `got` to `want`,
 *  for an object of `area` square pixels: the mean of
 *  exp(−d² / (2 · area · (2σ)²)) over the keypoints set in `visible`, d the
 *  distance between the two. NaN when none is visible. */
export function oks(
  got: readonly { readonly x: number; readonly y: number }[],
  want: readonly { readonly x: number; readonly y: number }[],
  visible: readonly boolean[],
  area: number,
): number {
  let sum = 0;
  let count = 0;
  COCO_SIGMAS.forEach((sigma, k) => {
    if (!visible[k]) return;
    const squared = (got[k]!.x - want[k]!.x) ** 2 + (got[k]!.y - want[k]!.y) ** 2;
    sum += Math.exp(-squared / (2 * area * (2 * sigma) ** 2));
    count++;
  });
  return sum / count;
}
