import { describe, expect, it } from 'vitest';
import { EMBEDDINGGEMMA2_VISION } from '../../../src/zoo/embeddinggemma2/config.ts';
import { EmbeddingGemma2VisionModel } from '../../../src/zoo/embeddinggemma2/visionModel.ts';
import { input } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { nodeReading } from '../graphNodes.ts';
import { ropeLayouts } from '../ropeLayouts.ts';
import { stackedParts } from '../stackedParts.ts';
import { VISION, visionFile } from './towerCheckpoints.ts';

describe('EmbeddingGemma2VisionModel', () => {
  it('stacks q, k and v in that order', async () => {
    expect(await stackedParts(new EmbeddingGemma2VisionModel(VISION), visionFile())).toEqual(
      Object.fromEntries(
        Array.from({ length: VISION.layers }, (_, i) => [
          `vision_tower.encoder.layers.${i}.self_attn.qkv`,
          ['q_proj.linear', 'k_proj.linear', 'v_proj.linear'],
        ]),
      ),
    );
  });
});

describe('EmbeddingGemma2VisionModel attention', () => {
  const cfg = { ...EMBEDDINGGEMMA2_VISION, hidden: 32, ffn: 64, layers: 2, heads: 2, headDim: 8 };
  const p = 9;
  const inputs = () => ({
    patches: input([p, 3 * cfg.patch * cfg.patch]),
    xs: input([p, 1]),
    ys: input([p, 1]),
    cos: input([p, cfg.headDim]),
    sin: input([p, cfg.headDim]),
    pool: input([1, p]),
  });
  /** The output for 9 patches, which pool into one image token. */
  const forward = () => standInWeights(new EmbeddingGemma2VisionModel(cfg)).forward(inputs());

  // HF's Gemma attention scales by 1: q and k are RMS-normed per head.
  it('runs every layer at scale 1', () => {
    expect(attentionScales(forward())).toEqual([1, 1]);
  });

  // HF's rotate_half splits in half, and the 2D rope applies it to the x
  // half and the y half of a head on their own. One rope a layer covers q
  // and k.
  it('ropes q and k in the half layout, two ropes a head', () => {
    expect(ropeLayouts(forward())).toEqual(Array(2).fill({ layout: 'half', ropesPerHead: 2 }));
  });

  // HF norms each q head by q_norm, each k head by k_norm and each v head
  // with no weight.
  it('norms q heads by q_norm and k heads by k_norm', () => {
    const model = standInWeights(new EmbeddingGemma2VisionModel(cfg));
    const out = model.forward(inputs());
    for (const layer of model.vision_tower.encoder.layers.items) {
      const { q_norm, k_norm } = layer.self_attn;
      const node = nodeReading('rmsNorm', q_norm.weight.value, 1, out);
      expect(node.inputs.at(-1)).toBe(k_norm.weight.value);
      // attrs: group, scale, normScale, qHeads, kvHeads.
      expect(node.attrs).toEqual([cfg.headDim, 1, 1, cfg.heads, cfg.heads]);
    }
  });

  // HF's position_embedding_table is [2, positions, hidden]: one table read
  // as 2 · positions rows, x at each patch's xs row and y at its ys row.
  it('reads x and y rows from the one position table', () => {
    const model = standInWeights(new EmbeddingGemma2VisionModel(cfg));
    const inp = inputs();
    const table = model.vision_tower.patch_embedder.position_embedding_table.value;
    const out = model.forward(inp);
    for (const rows of [inp.xs, inp.ys]) {
      expect(nodeReading('gatherRowsFrom', rows, 1, out).inputs[0]).toBe(table);
    }
  });
});
