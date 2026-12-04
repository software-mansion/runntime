import { describe, expect, it } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import { EagerAttnBlock, HEAD } from '../../../src/zoo/privacy-filter/attnBlock.ts';
import { input } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { ropeLayouts } from '../ropeLayouts.ts';

describe('EagerAttnBlock', () => {
  // The reference model's sdpa scales by 1/√headDim = 1/8.
  it('scales the scores by 1/√headDim', () => {
    const block = standInWeights(new EagerAttnBlock());
    const t = 5;
    const out = block.forward(input([t, 640]), input([t, 640]), input([t, HEAD]), input([t, HEAD]));
    expect(attentionScales(out)).toEqual([1 / Math.sqrt(HEAD)]);
  });

  // HF's OpenAIPrivacyFilter rope takes x[..., ::2] and x[..., 1::2]: pairs
  // (2p, 2p + 1), unlike gpt-oss, which splits a head in half.
  it('ropes q and k in the interleaved layout', () => {
    const block = standInWeights(new EagerAttnBlock());
    const t = 5;
    const out = block.forward(input([t, 640]), input([t, 640]), input([t, HEAD]), input([t, HEAD]));
    expect(ropeLayouts(out)).toEqual(Array(2).fill({ layout: 'interleaved', ropesPerHead: 1 }));
  });

  // HF's OpenAIPrivacyFilter adds the sinks to the scores as they are, in
  // nats. The sdpa kernels multiply a sink by ln 2.
  it('loads the sinks of the checkpoint, in nats, as the bits sdpa reads', async () => {
    const block = new EagerAttnBlock();
    const zeros = (shape: number[]) => ({
      data: new Float32Array(shape.reduce((a, b) => a * b, 1)),
      shape,
    });
    const bits = Float32Array.from({ length: 14 }, (_, head) => head - 6.5);
    let sinks: number[] = [];
    await block.loadStateDict(
      {
        'q_proj.weight': zeros([896, 640]),
        'q_proj.bias': zeros([896]),
        'k_proj.weight': zeros([128, 640]),
        'k_proj.bias': zeros([128]),
        'v_proj.weight': zeros([128, 640]),
        'v_proj.bias': zeros([128]),
        'o_proj.weight': zeros([640, 896]),
        'o_proj.bias': zeros([640]),
        sinks: { data: bits.map((x) => x * Math.LN2), shape: [14] },
      },
      {
        upload: (data, shape) => {
          if (shape.elems === 14) sinks = [...data];
          return pending(shape, 'reshape', []);
        },
      },
    );
    expect(sinks).toHaveLength(14);
    sinks.forEach((sink, head) => expect(sink).toBeCloseTo(bits[head]!, 6));
  });
});
