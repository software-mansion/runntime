/** Gemma 4 on the GPU, a tiny model with random weights: a prompt forwarded
 *  whole gives the hidden state of the same tokens added a row at a time. */
import { expect, it } from 'vitest';
import { tensor, toArray } from '../../../src/core/internal.ts';
import { Gemma4Model } from '../../../src/zoo/gemma4/model.ts';
import { expectClose, gpu, randomF32 } from '../../gpu.ts';
import { loadRandomWeights } from '../randomWeights.ts';
import { TINY } from './tiny.ts';

// Longer than the sliding window.
const TOKENS = 12;

it('gives a prompt the hidden state of its tokens added one at a time', async () => {
  const { root } = await gpu();
  const model = new Gemma4Model(TINY);
  loadRandomWeights(model, root);
  const { hidden, layers, pleDim } = TINY;
  const embed = randomF32(TOKENS * hidden, 1);
  const ple = randomF32(TOKENS * layers * pleDim, 2);
  /** The hidden state after the rows [from, to) are added to `context`. */
  const add = async (
    context: ReturnType<Gemma4Model['createContext']>,
    from: number,
    to: number,
  ) => {
    const rows = (data: Float32Array, cols: number) =>
      tensor(root, data.subarray(from * cols, to * cols), {
        elems: (to - from) * cols,
        dtype: 'f32',
        dims: [to - from, cols],
      });
    const inp = { embed: rows(embed, hidden), ple: rows(ple, layers * pleDim) };
    try {
      return await toArray(model.forward(inp, context));
    } finally {
      inp.embed.buffer.destroy();
      inp.ple.buffer.destroy();
    }
  };
  const whole = model.createContext(root, TOKENS);
  const stepped = model.createContext(root, TOKENS);
  try {
    const want = await add(whole, 0, TOKENS);
    // The first forward of a context takes two rows.
    let got = await add(stepped, 0, 2);
    for (let at = 2; at < TOKENS; at++) got = await add(stepped, at, at + 1);
    expect(got).toHaveLength(hidden);
    expectClose(got, want, { atol: 1e-4, rtol: 1e-4 });
  } finally {
    whole.dispose();
    stepped.dispose();
    model.dispose();
  }
});
