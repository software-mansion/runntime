import { describe, expect, it } from 'vitest';
import { loadPrivacyFilterModel } from '../../../src/zoo/privacy-filter/detector.ts';
import { checkpoint } from '../../core/weights/checkpoint.ts';

describe('loadPrivacyFilterModel', () => {
  // base/int8g640 names its tensors like opf: block.N.attn.qkv.weight.
  it("refuses runntime's old export by name, with what to load in its place", async () => {
    const sd = await checkpoint('F32', {
      'embedding.weight': { values: [0, 0], shape: [1, 2] },
      'block.0.mlp.gluBias': { values: [0, 0], shape: [1, 2] },
    });
    await expect(loadPrivacyFilterModel(sd)).rejects.toMatchObject({
      code: 'CHECKPOINT_MISMATCH',
      message:
        "privacy-filter weights: the file has `block.N` tensor names: it is runntime's old " +
        'export (base/int8g640), which this version does not load. Use base/int8g128, the ' +
        "default, or OpenAI's checkpoint",
    });
  });
});
