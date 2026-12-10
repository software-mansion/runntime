import { describe, expect, it, vi } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import { bufferSource, fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import { EagerModel } from '../../../src/zoo/privacy-filter/model.ts';
import { quantFile, quantizeWeight, type QuantEntry } from '../../core/weights/checkpoint.ts';
import { chunksFetched, onceInFileOrder } from '../chunkedLoad.ts';
import { stackedParts } from '../stackedParts.ts';
import { hfShapes, zeroFile } from './checkpoints.ts';

describe('EagerModel', () => {
  // The attention block ropes columns [0, 896) as q and [896, 1024) as k, and
  // reads the last 128 as v.
  it('stacks q, k and v in that order', async () => {
    const dims = { blocks: 2, experts: 2, vocab: 8, logits: 4 };
    const sd = await fromSafetensors(bufferSource(zeroFile(hfShapes(dims))));
    expect(await stackedParts(new EagerModel(dims), sd)).toEqual({
      'model.layers.0.self_attn.qkv': ['q_proj', 'k_proj', 'v_proj'],
      'model.layers.1.self_attn.qkv': ['q_proj', 'k_proj', 'v_proj'],
    });
  });

  // The head has no bias: the checkpoint's score.bias is all zero.
  it('loads the official checkpoint strict, without a warning about score.bias', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const dims = { blocks: 1, experts: 2, vocab: 8, logits: 4 };
    const sd = await fromSafetensors(bufferSource(zeroFile(hfShapes(dims))));
    await new EagerModel(dims).loadStateDict(sd, {
      upload: (_data, shape) => pending(shape, 'reshape', []),
      strict: true,
    });
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  // `runntime quantize` on the official checkpoint quantizes each of q, k and
  // v under its own name.
  it.each([8, 4] as const)('runs q, k and v quantized from an int%i checkpoint', async (bits) => {
    const dims = { blocks: 1, experts: 2, vocab: 8, logits: 4 };
    const quant: Record<string, QuantEntry> = {};
    const floats: Record<string, { data: Float32Array; shape: number[] }> = {};
    for (const [name, shape] of Object.entries(hfShapes(dims))) {
      const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
      const [rows, cols] = shape;
      if (/[qkv]_proj\.weight$/.test(name) && rows !== undefined && cols !== undefined) {
        quant[name] = quantizeWeight(data, [rows, cols], bits, 32);
      } else floats[name] = { data, shape };
    }
    const sd = await fromSafetensors(bufferSource(quantFile(bits, 32, quant, floats)));
    const model = new EagerModel(dims);
    await model.loadStateDict(sd, { upload: (_data, shape) => pending(shape, 'reshape', []) });
    const scales = [...model.storageParameters()]
      .map(([name]) => name)
      .filter((name) => name.endsWith('weightScale'));
    expect(scales).toEqual(['model.layers.0.self_attn.qkv.weightScale']);
  });

  // The experts split gate_up_proj and its bias into halves before the load.
  // Each must still bind where the file holds it, or the loader fetches an
  // evicted chunk again.
  it('fetches each chunk of the official checkpoint once', async () => {
    const dims = { blocks: 2, experts: 2, vocab: 8, logits: 4 };
    // A block is about 15 MB, so the file spans far more chunks than the 4
    // the source keeps. A chunk holds o_proj.weight, which sits between the
    // k and q biases that one tensor reads.
    const chunks = await chunksFetched(new EagerModel(dims), zeroFile(hfShapes(dims)), 2 ** 21);
    expect(chunks.length).toBeGreaterThan(12);
    // Once each, but not in order: the stacked q, k and v bias reads the v
    // bias, a chunk past the q weight that binds next.
    expect([...chunks].sort((a, b) => a - b)).toEqual(onceInFileOrder(chunks));
  });
});
