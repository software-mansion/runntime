import { describe, expect, it } from 'vitest';
import {
  searchTransducer,
  TransducerBeamSearch,
  type Context,
  type TokenScores,
} from '../../../src/zoo/tinyasr/beam.ts';

/** Scores from the probability of each token, best first. */
function scores(probabilities: Record<number, number>): TokenScores {
  const best = Object.entries(probabilities).sort(([, a], [, b]) => b - a);
  return {
    tokens: best.map(([token]) => Number(token)),
    logps: best.map(([, p]) => Math.log(p)),
  };
}

describe('TransducerBeamSearch', () => {
  it('starts from blanks and gives the last two tokens as context', () => {
    const beam = new TransducerBeamSearch(1);
    expect(beam.contexts).toEqual([[0, 0]]);
    beam.advance([scores({ 0: 0.1, 10: 0.8, 11: 0.1 })]);
    expect(beam.contexts).toEqual([[0, 10]]);
    beam.advance([scores({ 0: 0.1, 10: 0.1, 11: 0.8 })]);
    beam.advance([scores({ 0: 0.8, 10: 0.1, 11: 0.1 })]);
    beam.advance([scores({ 0: 0.1, 10: 0.8, 11: 0.1 })]);
    expect(beam.contexts).toEqual([[11, 10]]);
    expect(beam.result().ids).toEqual([10, 11, 10]);
  });

  it('adds the probabilities of two ways to the same tokens', () => {
    const beam = new TransducerBeamSearch(3);
    beam.advance([scores({ 0: 0.6, 1: 0.4 })]);
    // Kept, best first: nothing 0.6, [1] 0.4.
    expect(beam.contexts).toEqual([
      [0, 0],
      [0, 1],
    ]);
    // [1] by a blank after it 0.4 · 0.5 and by a late token 0.6 · 0.45,
    // 0.47 together, passes nothing at 0.6 · 0.55 = 0.33.
    beam.advance([scores({ 0: 0.55, 1: 0.45 }), scores({ 0: 0.5, 1: 0.5 })]);
    expect(beam.result().ids).toEqual([1]);
    expect(beam.result().logp).toBeCloseTo(Math.log(0.47), 5);
  });

  it('finds tokens that greedy search misses', () => {
    const run = (width: number) => {
      const beam = new TransducerBeamSearch(width);
      beam.advance([scores({ 0: 0.02, 1: 0.5, 2: 0.48 })]);
      // After [1] everything is as likely, after [2] one token is certain.
      beam.advance(
        beam.contexts.map(([, last]) =>
          last === 1
            ? scores({ 0: 0.34, 1: 0.33, 2: 0.33 })
            : scores({ 0: 0.01, 1: 0.98, 2: 0.01 }),
        ),
      );
      return beam.result().ids;
    };
    expect(run(1)).toEqual([1]);
    expect(run(2)).toEqual([2, 1]);
  });
});

describe('searchTransducer', () => {
  /** Four tokens with probabilities that differ by frame and context. */
  const model = (frame: number, [before, last]: Context) => {
    const weights = [0, 1, 2, 3].map(
      (token) => 1 + Math.sin(1 + 7 * frame + 5 * before + 3 * last + 11 * token),
    );
    const sum = weights.reduce((a, b) => a + b);
    return scores(Object.fromEntries(weights.map((w, token) => [token, w / sum])));
  };

  it.each([
    { frames: 0, width: 4 },
    { frames: 1, width: 4 },
    { frames: 60, width: 1 },
    { frames: 60, width: 4 },
  ])(
    'finds what a search frame by frame finds: $frames frames, $width wide',
    async ({ frames, width }) => {
      const plain = new TransducerBeamSearch(width);
      for (let frame = 0; frame < frames; frame++) {
        plain.advance(plain.contexts.map((context) => model(frame, context)));
      }
      const { ids, logp } = await searchTransducer(frames, width, (requests) =>
        Promise.resolve(requests.map(({ frame, context }) => model(frame, context))),
      );
      expect({ ids, logp }).toEqual(plain.result());
    },
  );

  it('asks for a context at a frame once', async () => {
    const asked: string[] = [];
    const { batches } = await searchTransducer(60, 4, (requests) => {
      asked.push(...requests.map(({ frame, context }) => `${frame}:${context.join()}`));
      return Promise.resolve(requests.map(({ frame, context }) => model(frame, context)));
    });
    expect(new Set(asked).size).toBe(asked.length);
    expect(batches).toBeLessThanOrEqual(60);
  });
});
