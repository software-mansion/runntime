import { describe, expect, it } from 'vitest';
import { EmbeddingGemma2AudioModel } from '../../../src/zoo/embeddinggemma2/audioModel.ts';
import { stackedParts } from '../stackedParts.ts';
import { AUDIO, audioFile } from './towerCheckpoints.ts';

describe('EmbeddingGemma2AudioModel', () => {
  it('stacks q, k and v in that order', async () => {
    expect(await stackedParts(new EmbeddingGemma2AudioModel(AUDIO), audioFile())).toEqual(
      Object.fromEntries(
        Array.from({ length: AUDIO.layers }, (_, i) => [
          `audio_tower.layers.${i}.self_attn.qkv`,
          ['q_proj.linear', 'k_proj.linear', 'v_proj.linear'],
        ]),
      ),
    );
  });

  it('keeps the subsample convs and their norms f32 after half()', () => {
    const model = new EmbeddingGemma2AudioModel(AUDIO).half();
    const dtypes = Object.fromEntries(
      [...model.namedParameters()].map(([name, p]) => [name, p.shape.dtype]),
    );
    const sub = 'audio_tower.subsample_conv_projection';
    expect(dtypes).toMatchObject({
      [`${sub}.layer0.conv.weight`]: 'f32',
      [`${sub}.layer0.norm.weight`]: 'f32',
      [`${sub}.layer1.conv.weight`]: 'f32',
      [`${sub}.layer1.norm.weight`]: 'f32',
      [`${sub}.input_proj_linear.weight`]: 'f16',
      'audio_tower.layers.0.lconv1d.depthwise_conv1d.weight': 'f16',
      'audio_tower.output_proj.weight': 'f16',
    });
  });
});
