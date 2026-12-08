import { describe, expect, it } from 'vitest';
import {
  BeamSearch,
  topFromBlocks,
  topFromLogits,
  type Candidate,
} from '../../../src/zoo/versormt/beam.ts';
import type { VersorMTConfig } from '../../../src/zoo/versormt/config.ts';

const UNK = 0;
const BOS = 1;
const EOS = 2;

/** Two beams and a 3-gram ban; only the decoding fields matter here. */
function config(lengthPenaltyAlpha: number): VersorMTConfig {
  return {
    languages: ['de', 'en'],
    vocabSize: 16,
    embeddingDim: 4,
    dModel: 8,
    heads: 2,
    encoderLayers: 1,
    encoderLoops: 1,
    encoderFf: 8,
    decoderLayers: 1,
    moe: { shared: 8, expert: 8, experts: 2 },
    emptyRows: [],
    maxLength: 16,
    bos: BOS,
    eos: EOS,
    unk: UNK,
    beam: 2,
    noRepeatNgram: 3,
    lengthPenaltyAlpha,
  };
}

/** A `top` callback from fixed candidates per beam, recording which beams
 *  it was asked for. */
function tops(byBeam: Record<number, Candidate[]>, asked: number[] = []) {
  return (r: number) => {
    asked.push(r);
    return byBeam[r]!;
  };
}

/** Four steps of two beams. After them every beam has ended:
 *  [<s> 5 </s> </s> </s>] scores −1.0 at length 2 (<s> 5), and
 *  [<s> 5 6 7 </s>] scores −1.25 at length 4. */
function search(alpha: number) {
  const s = new BeamSearch(config(alpha));
  const picks: number[][] = [];
  const asked: number[] = [];
  // Step 1: the beams start identical, so only beam 0's candidates count.
  picks.push(
    s.advance(
      tops({
        0: [
          { token: 5, logp: -0.5 },
          { token: 9, logp: -0.75 },
        ],
        1: [
          { token: 10, logp: -0.25 },
          { token: 11, logp: -0.25 },
        ],
      }),
    ),
  );
  // Step 2: rows [<s> 5] at −0.5 and [<s> 9] at −0.75. Best: 5 6 (−0.75),
  // then 5 </s> (−1.0); beam 1's candidates score −2.75 and −3.75.
  picks.push(
    s.advance(
      tops({
        0: [
          { token: 6, logp: -0.25 },
          { token: EOS, logp: -0.5 },
        ],
        1: [
          { token: 3, logp: -2 },
          { token: 4, logp: -3 },
        ],
      }),
    ),
  );
  // Step 3: beam 1 has ended and continues with </s> at −1.0, free. Beam 0
  // gives 5 6 7 at −1.25 and 5 6 8 at −2.75: the ended beam ranks first.
  picks.push(
    s.advance(
      tops(
        {
          0: [
            { token: 7, logp: -0.5 },
            { token: 8, logp: -2 },
          ],
        },
        asked,
      ),
    ),
  );
  // Step 4: beam 0 has ended (−1.0); beam 1 ends at −1.25 + 0.
  picks.push(
    s.advance(
      tops(
        {
          1: [
            { token: EOS, logp: 0 },
            { token: 9, logp: -5 },
          ],
        },
        asked,
      ),
    ),
  );
  return { s, picks, asked };
}

describe('BeamSearch', () => {
  it('starts every beam at <s>', () => {
    const s = new BeamSearch(config(1));
    expect(s.tokens).toEqual([BOS, BOS]);
    expect(s.finished).toBe(false);
  });

  it('keeps the best continuations of all beams, and asks only live beams', () => {
    const { s, picks, asked } = search(1);
    expect(picks).toEqual([
      [0, 0],
      [0, 0],
      [1, 0],
      [0, 1],
    ]);
    expect(s.rows).toEqual([
      [BOS, 5, EOS, EOS, EOS],
      [BOS, 5, 6, 7, EOS],
    ]);
    expect(asked).toEqual([0, 1]);
    expect(s.finished).toBe(true);
  });

  // The length penalty divides a score by ((5 + length) / 6) ** alpha.
  it.each([
    // −1.0 / (7/6) = −0.857 against −1.25 / (9/6) = −0.833: the longer wins.
    { alpha: 1, want: [5, 6, 7] },
    // No penalty: −1.0 beats −1.25.
    { alpha: 0, want: [5] },
  ])('picks the best ended beam under alpha $alpha', ({ alpha, want }) => {
    expect(search(alpha).s.result()).toEqual(want);
  });

  it.each([
    { name: 'shorter than the n-gram', row: [BOS, 5], want: [UNK] },
    { name: 'no repeat', row: [BOS, 5, 6, 7], want: [UNK] },
    // The last 2 tokens, 5 6, came before followed by 7.
    { name: 'one repeat', row: [BOS, 5, 6, 7, 5, 6], want: [UNK, 7] },
    // 5 5 came before followed by 5 and by 8.
    { name: 'two repeats', row: [BOS, 5, 5, 5, 8, 5, 5], want: [UNK, 5, 8] },
  ])('bans <unk> and repeated 3-grams: $name', ({ row, want }) => {
    const s = new BeamSearch(config(1));
    s.rows = [row, [BOS]];
    expect([...s.bannedAt(0)].sort((a, b) => a - b)).toEqual(want);
  });
});

/** log(Σ exp(x)) of a row, straight from the formula. */
const lse = (row: number[]) => Math.log(row.reduce((sum, x) => sum + Math.exp(x), 0));

describe('topFromLogits', () => {
  const row = [1, 3, 2, 3];
  it.each([
    // A tie goes to the lower index.
    { banned: [], want: [1, 3] },
    { banned: [1], want: [3, 2] },
  ])('ranks the row outside $banned', ({ banned, want }) => {
    const got = topFromLogits(Float32Array.from(row), 2, new Set(banned));
    expect(got.map((c) => c.token)).toEqual(want);
    for (const c of got) expect(c.logp).toBeCloseTo(row[c.token]! - lse(row), 6);
  });
});

describe('topFromBlocks', () => {
  // Two blocks of 4 and k = 2. Block 0's top 2 are 1 (5) and 3 (4), block
  // 1's are 7 (6) and 4 (3).
  const row = [0, 5, 1, 4, 3, 0, 2, 6];
  const ids = [1, 3, 7, 4];
  const values = [5, 4, 6, 3];
  const bestLogp = 6 - lse(row);

  it.each([
    { name: 'nothing banned', banned: [], want: [7, 1] },
    // Block 1 lost 7, but its second (3) ranks below the result's last (4).
    { name: 'a banned token that cannot matter', banned: [7], want: [1, 3] },
    // Block 0 lost 1 and its second ties the result's last: a token it
    // dropped could belong, so the caller ranks the whole row.
    { name: 'a banned token that could matter', banned: [1], want: undefined },
  ])('$name', ({ banned, want }) => {
    for (const rowStart of [0, 8]) {
      const got = topFromBlocks(
        Float32Array.from(ids, (id) => id + rowStart),
        Float32Array.from(values),
        bestLogp,
        rowStart,
        2,
        new Set(banned),
      );
      expect(got?.map((c) => c.token)).toEqual(want);
      for (const c of got ?? []) expect(c.logp).toBeCloseTo(row[c.token]! - lse(row), 5);
    }
  });
});
