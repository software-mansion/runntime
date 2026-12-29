import { describe, expect, it } from 'vitest';
import { TransducerBeamSearch } from '../../../src/zoo/tinyasr/beam.ts';

/** Logits from probabilities. The search normalizes them, so any offset
 *  added to a row must not change it. */
const logits = (...p: number[]) => Float32Array.from(p, (v) => Math.log(v) + 7);

describe('TransducerBeamSearch', () => {
  it('starts from blanks and gives the last two tokens as context', () => {
    const beam = new TransducerBeamSearch(1, [0, 10, 11]);
    expect(beam.contexts).toEqual([[0, 0]]);
    beam.advance([logits(0.1, 0.8, 0.1)]);
    expect(beam.contexts).toEqual([[0, 10]]);
    beam.advance([logits(0.1, 0.1, 0.8)]);
    beam.advance([logits(0.8, 0.1, 0.1)]);
    beam.advance([logits(0.1, 0.8, 0.1)]);
    expect(beam.contexts).toEqual([[11, 10]]);
    expect(beam.result().ids).toEqual([10, 11, 10]);
  });

  it('adds the probabilities of two ways to the same tokens', () => {
    const beam = new TransducerBeamSearch(3, [0, 1]);
    beam.advance([logits(0.6, 0.4)]);
    // Kept, best first: nothing 0.6, [1] 0.4.
    expect(beam.contexts).toEqual([
      [0, 0],
      [0, 1],
    ]);
    // [1] by a blank after it 0.4 · 0.5 and by a late token 0.6 · 0.45,
    // 0.47 together, passes nothing at 0.6 · 0.55 = 0.33.
    beam.advance([logits(0.55, 0.45), logits(0.5, 0.5)]);
    expect(beam.result().ids).toEqual([1]);
    expect(beam.result().logp).toBeCloseTo(Math.log(0.47), 5);
  });

  it('finds tokens that greedy search misses', () => {
    const run = (width: number) => {
      const beam = new TransducerBeamSearch(width, [0, 1, 2]);
      beam.advance([logits(0.02, 0.5, 0.48)]);
      // After [1] everything is as likely, after [2] one token is certain.
      beam.advance(
        beam.contexts.map(([, last]) =>
          last === 1 ? logits(0.34, 0.33, 0.33) : logits(0.01, 0.98, 0.01),
        ),
      );
      return beam.result().ids;
    };
    expect(run(1)).toEqual([1]);
    expect(run(2)).toEqual([2, 1]);
  });
});
