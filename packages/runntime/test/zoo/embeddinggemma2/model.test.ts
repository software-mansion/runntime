import { describe, expect, it } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import {
  bufferSource,
  fromSafetensors,
  memoryStateDict,
} from '../../../src/core/weights/safetensors.ts';
import {
  EMBEDDINGGEMMA2_TEXT,
  type EmbeddingGemma2Config,
} from '../../../src/zoo/embeddinggemma2/config.ts';
import { EmbeddingGemma2Model } from '../../../src/zoo/embeddinggemma2/model.ts';
import { chunksFetched, onceInFileOrder, zeroCheckpoint } from '../chunkedLoad.ts';
import { input } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { nodeReading } from '../graphNodes.ts';
import { ropeLayouts } from '../ropeLayouts.ts';
import { stackedParts } from '../stackedParts.ts';

const cfg: EmbeddingGemma2Config = {
  ...EMBEDDINGGEMMA2_TEXT,
  vocab: 64,
  hidden: 32,
  ffn: 64,
  layers: 6,
  heads: 2,
  pleDim: 16,
  layerTypes: ['sliding', 'sliding', 'sliding', 'sliding', 'sliding', 'full'],
  attention: {
    sliding: { headDim: 8, kvHeads: 1, theta: 10000 },
    full: { headDim: 16, kvHeads: 1, theta: 1000000 },
  },
};
const layer = (i: number) => `language_model.layers.${i}.self_attn`;
/** A zero checkpoint the model loads. */
const file = () => zeroCheckpoint(new EmbeddingGemma2Model(cfg), [], {});

describe('EmbeddingGemma2Model', () => {
  // Each layer stacks q_proj, k_proj and v_proj, which must bind where the
  // file holds them, or the loader fetches an evicted chunk again.
  it('fetches each chunk of its checkpoint once, in file order', async () => {
    // A layer is about 30 KB: a few chunks each, and the file spans far more
    // chunks than the 4 the source keeps.
    const chunks = await chunksFetched(new EmbeddingGemma2Model(cfg), file(), 8192);
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });

  it('stacks q, k and v in that order', async () => {
    expect(await stackedParts(new EmbeddingGemma2Model(cfg), file())).toEqual(
      Object.fromEntries(
        cfg.layerTypes.map((_, i) => [`${layer(i)}.qkv`, ['q_proj', 'k_proj', 'v_proj']]),
      ),
    );
  });
});

/** A sliding layer and a full one. */
const twoLayers: EmbeddingGemma2Config = {
  ...EMBEDDINGGEMMA2_TEXT,
  vocab: 64,
  hidden: 32,
  ffn: 64,
  layers: 2,
  heads: 2,
  pleDim: 16,
  layerTypes: ['sliding', 'full'],
  attention: {
    sliding: { headDim: 8, kvHeads: 1, theta: 10000 },
    full: { headDim: 16, kvHeads: 1, theta: 1000000 },
  },
};

/** The output of `model`, built on twoLayers, for 6 tokens. */
const forwardOf = (model: EmbeddingGemma2Model) => {
  const t = 6;
  const rope = (headDim: number) => ({ cos: input([t, headDim]), sin: input([t, headDim]) });
  return model.forward({
    x0: input([t, twoLayers.hidden]),
    rope: { sliding: rope(8), full: rope(16) },
    selector: input([1, t]),
    segments: input([t, 2]),
    maxSegment: t,
  });
};

describe('EmbeddingGemma2Model attention', () => {
  const forward = () => forwardOf(standInWeights(new EmbeddingGemma2Model(twoLayers)));

  // HF's Gemma attention scales by 1: q and k are RMS-normed per head.
  it('runs every layer at scale 1', () => {
    expect(attentionScales(forward())).toEqual([1, 1]);
  });

  // HF's rotate_half splits a head in half: pairs (p, p + headDim/2). q and
  // k of each layer.
  it('ropes q and k in the half layout', () => {
    expect(ropeLayouts(forward())).toEqual(Array(4).fill({ layout: 'half', ropesPerHead: 1 }));
  });

  // HF norms each q head by q_norm, each k head by k_norm and each v head
  // with no weight.
  it('norms q heads by q_norm and k heads by k_norm', () => {
    const model = standInWeights(new EmbeddingGemma2Model(twoLayers));
    const out = forwardOf(model);
    for (const [i, layer] of model.language_model.layers.items.entries()) {
      const { q_norm, k_norm } = layer.self_attn;
      const { headDim, kvHeads } = twoLayers.attention[twoLayers.layerTypes[i]!];
      const node = nodeReading('rmsNorm', q_norm.weight.value, 1, out);
      expect(node.inputs.at(-1)).toBe(k_norm.weight.value);
      // attrs: group, scale, normScale, qHeads, kvHeads.
      expect(node.attrs).toEqual([headDim, 1, 1, twoLayers.heads, kvHeads]);
      expect(node.scalar).toBe(twoLayers.eps);
    }
  });

  // HF scales the PLE projection by hidden^-½ before its RMSNorm:
  // norm(x · s, eps) = norm(x, eps / s²), so eps · hidden stands in for it.
  it('norms the PLE projection with eps times hidden', () => {
    const model = standInWeights(new EmbeddingGemma2Model(twoLayers));
    const norm = model.language_model.ple.per_layer_projection_norm;
    const node = nodeReading('rmsNorm', norm.weight.value, 1, forwardOf(model));
    expect(node.scalar).toBeCloseTo(twoLayers.eps * twoLayers.hidden, 12);
    expect(node.attrs![0]).toBe(twoLayers.pleDim);
  });
});

describe('EmbeddingGemma2Model layer_scalar', () => {
  /** bf16 bits: the top half of the f32 pattern. */
  const bf16 = (value: number) =>
    new Uint16Array([new Uint32Array(Float32Array.of(value).buffer)[0]! >>> 16]);

  // A CPU parameter holds a BF16 file tensor as raw bits: 0.75 would read
  // as 16192.
  it('scales each layer by a BF16 layer_scalar as its value', async () => {
    const model = new EmbeddingGemma2Model(twoLayers);
    const sd = await fromSafetensors(
      bufferSource(zeroCheckpoint(new EmbeddingGemma2Model(twoLayers), [], {})),
    );
    const scalars = [0.75, 0.375];
    const tensors = memoryStateDict(
      Object.fromEntries(
        scalars.map((v, i) => [
          `language_model.layers.${i}.layer_scalar`,
          { data: bf16(v), shape: [1] },
        ]),
      ),
    ).tensors;
    for (const [name, tensor] of tensors) sd.tensors.set(name, tensor);
    await model.loadStateDict(sd, { upload: (_data, shape) => pending(shape, 'reshape', []) });
    const out = forwardOf(model);
    for (const [i, layer] of model.language_model.layers.items.entries()) {
      const norm = layer.ple_block.post_per_layer_input_norm;
      // attrs: group, then scale.
      expect(nodeReading('rmsNorm', norm.weight.value, 1, out).attrs![1]).toBe(scalars[i]);
    }
  });
});
