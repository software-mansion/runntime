import { afterEach, describe, expect, it, vi } from 'vitest';
import { memoryStateDict } from '../../../src/core/weights/safetensors.ts';
import { relativePositions } from '../../../src/zoo/tinyasr/encoder.ts';
import { ContextDecoder, TinyAsrModel } from '../../../src/zoo/tinyasr/model.ts';
import { randomF32 } from '../../gpu.ts';
import { chunksFetched, onceInFileOrder, zeroCheckpoint } from '../chunkedLoad.ts';
import { TINY_TINYASR } from './tinyConfig.ts';

const model = () => new TinyAsrModel(TINY_TINYASR);

/** The tensors torch lays out another way than the model, as the file holds
 *  them, and the ones the model leaves unread. */
function torchShapes(): Record<string, number[]> {
  const shapes: Record<string, number[]> = {
    'simple_am_proj.weight': [20, 16],
    'simple_lm_proj.bias': [20],
  };
  for (const [i, { layers, dim, convKernel }] of TINY_TINYASR.stacks.entries()) {
    const stack = i === 0 ? 'encoder.encoders.0' : `encoder.encoders.${i}.encoder`;
    for (let n = 0; n < layers; n++) {
      shapes[`${stack}.layers.${n}.bypass_scale`] = [dim];
      for (const conv of ['conv_module1', 'conv_module2']) {
        const prefix = `${stack}.layers.${n}.${conv}.depthwise_conv`;
        shapes[`${prefix}.causal_conv.weight`] = [dim, 1, (convKernel + 1) / 2];
        shapes[`${prefix}.chunkwise_conv.weight`] = [dim, 1, convKernel];
        shapes[`${prefix}.chunkwise_conv_scale`] = [2, dim, convKernel];
      }
    }
  }
  return shapes;
}

describe('TinyAsrModel', () => {
  afterEach(() => vi.restoreAllMocks());

  it('loads the checkpoint without a warning, each chunk once', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const shapes = torchShapes();
    const file = zeroCheckpoint(model(), Object.keys(shapes), shapes);
    const chunks = await chunksFetched(model(), file, 2048);
    expect(warn).not.toHaveBeenCalled();
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });
});

describe('relativePositions', () => {
  it('gives distance 0 cosines of 1 and sines of 0, and a constant last column', () => {
    const [frames, dim] = [3, 8];
    const rows = relativePositions(frames, dim);
    expect(rows).toHaveLength((2 * frames - 1) * dim);
    const row = (r: number) => [...rows.subarray(r * dim, (r + 1) * dim)];
    expect(row(frames - 1)).toEqual([1, 0, 1, 0, 1, 0, 1, 1]);
    for (let r = 0; r < 2 * frames - 1; r++) expect(row(r).at(-1)).toBe(1);
    // Opposite distances: the same cosines, negated sines.
    const sign = [1, -1, 1, -1, 1, -1, 1, 1];
    expect(row(0)).toEqual(row(4).map((v, i) => v * sign[i]!));
  });
});

describe('ContextDecoder', () => {
  it("runs torch's grouped conv and ReLU over the embeddings of each context", async () => {
    const [vocab, dim] = [6, 8];
    const embedding = randomF32(vocab * dim, 1);
    const weight = randomF32(dim * 4 * 2, 2);
    const decoder = new ContextDecoder(vocab, dim);
    await decoder.loadStateDict(
      memoryStateDict({
        'embedding.weight': { data: embedding, shape: [vocab, dim] },
        'conv.weight': { data: weight, shape: [dim, 4, 2] },
      }),
      // Both parameters stay on the CPU.
      { upload: () => expect.unreachable() },
    );
    const contexts = [
      [0, 0],
      [3, 5],
    ];
    const want = contexts.flatMap((context) =>
      Array.from({ length: dim }, (_, out) => {
        let sum = 0;
        for (let i = 0; i < 4; i++) {
          for (const [tap, token] of context.entries()) {
            const channel = Math.floor(out / 4) * 4 + i;
            sum += weight[(out * 4 + i) * 2 + tap]! * embedding[token * dim + channel]!;
          }
        }
        return Math.max(sum, 0);
      }),
    );
    const got = decoder.rows(contexts);
    expect(got).toHaveLength(want.length);
    for (const [i, v] of want.entries()) expect(got[i]).toBeCloseTo(v, 5);
  });
});
