import { describe, it, onTestFinished } from 'vitest';
import { evalValues, toArray } from '../../../src/core/internal.ts';
import { VersorMT } from '../../../src/zoo/versormt/model.ts';
import { expectClose, gpu, randomF32, upload } from '../../gpu.ts';
import { loadRandomWeights } from '../randomWeights.ts';
import { TINY_CONFIG } from './tinyConfig.ts';

const { root, ex } = await gpu();

const { vocabSize: v, embeddingDim: e, dModel: d, heads, emptyRows } = TINY_CONFIG;

describe('VersorMT output table', () => {
  // head_proj's weight is zero, so it gives its bias h for any input, and the
  // logit of token i is h · row i + head_bias[i], row i being head_extra's
  // where i is in emptyRows.
  it('scores the rows emptyRows with head_extra and the rest with the embeddings', async () => {
    const model = new VersorMT(TINY_CONFIG);
    onTestFinished(() => model.dispose());
    loadRandomWeights(model, root);
    const { weight, bias } = model.head_proj;
    root.device.queue.writeBuffer(root.unwrap(weight.value.buffer), 0, new Float32Array(d * e));
    await model.buildOutputTable(root);

    const headDim = d / heads;
    const zeros = (rows: number, cols: number) =>
      upload(root, new Float32Array(rows * cols), [rows, cols]);
    const logits = model.stepLogits(
      upload(root, randomF32(e), [1, e]),
      undefined,
      upload(root, new Float32Array(headDim).fill(1), [1, headDim]),
      zeros(1, headDim),
      [{ k: zeros(1, d), v: zeros(1, d) }],
      [{ k: zeros(1, d), v: zeros(1, d) }],
      0,
    );
    evalValues([logits], ex);
    onTestFinished(() => ex.releaseValues([logits]));

    const h = await toArray(bias!.value, ex);
    const headBias = await toArray(model.head_bias.value, ex);
    const extra = await toArray(model.head_extra.value, ex);
    const want = Array.from({ length: v }, (_, i) => {
      const at = emptyRows.indexOf(i);
      const row = at < 0 ? model.embed([i]) : extra.subarray(at * e, (at + 1) * e);
      return row.reduce((sum, x, j) => sum + x * h[j]!, headBias[i]!);
    });
    expectClose(await toArray(logits, ex), want);
  });
});
