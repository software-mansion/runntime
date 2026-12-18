import { describe, expect, it } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import {
  bufferSource,
  fromSafetensors,
  memoryStateDict,
} from '../../../src/core/weights/safetensors.ts';
import { EmbeddingGemma2AudioModel } from '../../../src/zoo/embeddinggemma2/audioModel.ts';
import { input } from '../../core/graph/values.ts';
import { standInWeights } from '../attentionScales.ts';
import { nodeReading } from '../graphNodes.ts';
import { stackedParts } from '../stackedParts.ts';
import { AUDIO, audioFile } from './towerCheckpoints.ts';

/** bf16 bits: the top half of the f32 pattern. */
const bf16 = (value: number) =>
  new Uint16Array([new Uint32Array(Float32Array.of(value).buffer)[0]! >>> 16]);

/** The audio tower loaded from a zero file with `tensors` in place, on no
 *  GPU. */
async function loadAudio(tensors: Parameters<typeof memoryStateDict>[0]) {
  const model = new EmbeddingGemma2AudioModel(AUDIO);
  const sd = await fromSafetensors(bufferSource(audioFile()));
  for (const [name, tensor] of memoryStateDict(tensors).tensors) sd.tensors.set(name, tensor);
  await model.loadStateDict(sd, { upload: (_data, shape) => pending(shape, 'reshape', []) });
  return model;
}

const ATTN = 'audio_tower.layers.0.self_attn';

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

  // The model clamps the one q|k|v matmul with q's bounds.
  it.for(['q_proj', 'k_proj', 'v_proj'])(
    'refuses a %s bound that differs from the other two, at the load',
    async (part) => {
      await expect(
        loadAudio({ [`${ATTN}.${part}.output_max`]: Float32Array.of(5) }),
      ).rejects.toMatchObject({
        code: 'CHECKPOINT_MISMATCH',
        message: expect.stringContaining('q, k and v have different output_max'),
      });
    },
  );

  // The bounds bind to CPU parameters, which hold a BF16 file tensor as raw
  // bits: 2 would read as 16384.
  it('reads the bounds of a BF16 checkpoint as their values', async () => {
    const bounds = { input_min: -1, input_max: 1, output_min: -2, output_max: 2 };
    const model = await loadAudio(
      Object.fromEntries(
        ['q_proj', 'k_proj', 'v_proj'].flatMap((part) =>
          Object.entries(bounds).map(([name, value]) => [
            `${ATTN}.${part}.${name}`,
            { data: bf16(value), shape: [] },
          ]),
        ),
      ),
    );
    expect(model.audio_tower.layers.items[0]!.self_attn.q_proj.outBounds).toEqual({
      lo: -2,
      hi: 2,
    });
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
      // The attention kernel reads the distance bias and q's scale as f32.
      'audio_tower.layers.0.self_attn.relative_k_proj.weight': 'f32',
      'audio_tower.layers.0.self_attn.per_dim_scale': 'f32',
    });
    const positions = model.audio_tower.relative_positions.table;
    expect(positions.shape.dtype).toBe('f32');
  });
});

describe('EmbeddingGemma2AudioModel layers', () => {
  /** The model on stand-in weights and the output of all its layers for 4
   *  tokens, each on stand-in distance bias rows. */
  const forward = () => {
    const model = standInWeights(new EmbeddingGemma2AudioModel(AUDIO));
    const { hidden, window } = AUDIO;
    let out = input([4, hidden]);
    for (const layer of model.audio_tower.layers.items) {
      out = layer.forward(out, input([window, hidden]));
    }
    return { model, out };
  };

  // HF adds each feed-forward half to the residual times residual_weight,
  // after its post norm.
  it('scales both feed-forward outputs by the residual weight', () => {
    expect(AUDIO.residualWeight).not.toBe(1);
    const { model, out } = forward();
    for (const layer of model.audio_tower.layers.items) {
      for (const ff of [layer.feed_forward1, layer.feed_forward2]) {
        // attrs: group, scale, normScale.
        const node = nodeReading('rmsNorm', ff.post_layer_norm.weight.value, 1, out);
        expect(node.attrs![2]).toBe(AUDIO.residualWeight);
      }
    }
  });

  // HF scales q by headDim^-½ / softplus(0) · softplus(per_dim_scale), and
  // softplus(0) = ln 2.
  it('scales q by headDim^-½ / ln 2 before the per-column softplus', () => {
    const { model, out } = forward();
    for (const layer of model.audio_tower.layers.items) {
      const node = nodeReading('localAttention', layer.self_attn.per_dim_scale.value, 2, out);
      // attrs: heads, headDim, window, kScale, softcap, qScaleSoftplus.
      expect(node.attrs![5]! * Math.LN2).toBeCloseTo(AUDIO.headDim ** -0.5, 12);
    }
  });
});
