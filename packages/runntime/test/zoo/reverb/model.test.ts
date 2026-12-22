import { afterEach, describe, expect, it, vi } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import { bufferSource, fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import { REVERB, type ReverbConfig } from '../../../src/zoo/reverb/config.ts';
import { ReverbModel } from '../../../src/zoo/reverb/model.ts';
import { input, materializedInput } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { chunksFetched, onceInFileOrder, zeroCheckpoint } from '../chunkedLoad.ts';
import { nodeReading } from '../graphNodes.ts';
import { ropeLayouts } from '../ropeLayouts.ts';
import { stackedParts } from '../stackedParts.ts';

const cfg: ReverbConfig = {
  ...REVERB,
  layers: 4,
  hidden: 32,
  ffn: 64,
  heads: 2,
  kvHeads: 1,
  headDim: 16,
  vocab: 40,
  embeddingRank: 8,
  codebooks: 3,
  codes: 5,
};
const { hidden, kvHeads, headDim: d, codebooks } = cfg;
const layers = Array.from({ length: cfg.layers }, (_, i) => `llm.layers.${i}`);

/** A zero checkpoint with the tensor names of a Reverb release file,
 *  `codebook_layer_offsets` included, and `extra` on top. */
const hostedFile = (extra: Record<string, number[]> = {}) =>
  zeroCheckpoint(new ReverbModel(cfg), [], { codebook_layer_offsets: [codebooks], ...extra });

describe('ReverbModel', () => {
  afterEach(() => vi.restoreAllMocks());

  // Every layer stacks q with k and up with gate, and the hook centers the
  // audio heads. Each must bind where the file holds its sources, or the
  // loader fetches an evicted chunk again.
  it('fetches each chunk of its checkpoint once, in file order', async () => {
    // A [32, 32] projection is 4 KB: two to a chunk, and the file spans far
    // more chunks than the 4 the source keeps.
    const chunks = await chunksFetched(new ReverbModel(cfg), hostedFile(), 8192);
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });

  it('loads the release file without a warning: it lists the tensor it never reads in ignoredTensors', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    await chunksFetched(new ReverbModel(cfg), hostedFile(), 8192);
    expect(warn).not.toHaveBeenCalled();
  });

  // The rope and sdpa read q's columns first, and swigluChunk reads the
  // hidden (up) half first, as HF's act(gate) · up needs.
  it('stacks q then k, and up then gate', async () => {
    expect(await stackedParts(new ReverbModel(cfg), hostedFile())).toEqual(
      Object.fromEntries(
        layers.flatMap((L) => [
          [`${L}.self_attn.qk`, ['q_proj', 'k_proj']],
          [`${L}.mlp.up_gate`, ['up_proj', 'gate_proj']],
        ]),
      ),
    );
  });

  it('warns about a tensor it does not know', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    await chunksFetched(new ReverbModel(cfg), hostedFile({ 'llm.extra': [2] }), 8192);
    expect(warn).toHaveBeenCalledExactlyOnceWith(
      'loadStateDict: state dict has tensors the model does not read: llm.extra.',
    );
  });

  it('throws CHECKPOINT_MISMATCH for a tensor it does not know when strict', async () => {
    const sd = await fromSafetensors(bufferSource(hostedFile({ 'llm.extra': [2] })));
    await expect(
      new ReverbModel(cfg).loadStateDict(sd, {
        strict: true,
        upload: (_data, shape) => pending(shape, 'reshape', []),
      }),
    ).rejects.toMatchObject({ code: 'CHECKPOINT_MISMATCH', message: /unexpected: llm\.extra\./ });
  });
});

describe('ReverbModel attention', () => {
  /** The output of every layer for 6 rows. */
  const forward = (model = standInWeights(new ReverbModel(cfg))) => {
    const t = 6;
    return model.forward(input([t, hidden]), {
      cos: input([t, d]),
      sin: input([t, d]),
      cache: layers.map(() => ({
        k: materializedInput([t, kvHeads * d]),
        v: materializedInput([t, kvHeads * d]),
      })),
      start: 0,
    });
  };

  // HF's Qwen3 attention scales by 1/√headDim after the per-head q and k norms.
  it("scales every layer's scores by 1/√headDim", () => {
    expect(attentionScales(forward())).toEqual(Array(cfg.layers).fill(1 / Math.sqrt(d)));
  });

  // HF's Qwen3 ropes q and k with rotate_half.
  it('ropes q and k of every layer in the half layout', () => {
    expect(ropeLayouts(forward())).toEqual(
      Array(2 * cfg.layers).fill({ layout: 'half', ropesPerHead: 1 }),
    );
  });

  // HF's Qwen3 norms each q head by q_norm and each k head by k_norm.
  it('norms q heads by q_norm and k heads by k_norm', () => {
    const model = standInWeights(new ReverbModel(cfg));
    const out = forward(model);
    for (const { self_attn } of model.llm.layers.items) {
      const node = nodeReading('rmsNorm', self_attn.q_norm.weight.value, 1, out);
      expect(node.inputs.at(-1)).toBe(self_attn.k_norm.weight.value);
      // attrs: group, scale, normScale, qHeads, kvHeads.
      expect(node.attrs).toEqual([d, 1, 1, cfg.heads, kvHeads]);
      expect(node.scalar).toBe(cfg.eps);
    }
  });
});
