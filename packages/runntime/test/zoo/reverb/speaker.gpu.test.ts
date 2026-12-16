/** Reverb's speaker decodes with a quantized f16 codec as with the same codec
 *  loaded with the dequantized floats, and a fine pass returns the fine
 *  codebooks' codes. */
import { describe, expect, it, onTestFinished } from 'vitest';
import { Linear } from '../../../src/core/nn/layers.ts';
import {
  bufferSource,
  fromSafetensors,
  type LazyStateDict,
} from '../../../src/core/weights/safetensors.ts';
import {
  COARSE_CODEBOOKS,
  MASK,
  REVERB,
  type ReverbConfig,
} from '../../../src/zoo/reverb/config.ts';
import { ReverbModel } from '../../../src/zoo/reverb/model.ts';
import { createReverbSpeaker } from '../../../src/zoo/reverb/speaker.ts';
import { HiggsDecoder } from '../../../src/zoo/higgs/decoder.ts';
import { expectClose, gpu, requireFeature } from '../../gpu.ts';
import { checkpoint, QUANT_CFG, quantize, type Sd } from '../higgs/decoderCheckpoint.ts';

const { root } = await gpu();

/** Weights in ±0.3 keep every layer's output below 1, so f16 rounding stays
 *  small. */
const SPREAD = 0.3;

describe('createReverbSpeaker', () => {
  it('decodes in f16 with an int8 codec', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const { file, dequantized } = quantize(checkpoint(QUANT_CFG, SPREAD).sd, 8);
    const frames = 16;
    const codes = Int32Array.from(
      { length: QUANT_CFG.codebooks * frames },
      (_, i) => (i * 3) % QUANT_CFG.codebookSize,
    );
    const decode = async (sd: LazyStateDict | Sd) => {
      const codec = new HiggsDecoder(QUANT_CFG).half(root);
      onTestFinished(() => codec.dispose());
      await codec.loadStateDict(sd, { root });
      // Made after the load, so the speaker sees the quantized weight's dtype.
      const speaker = createReverbSpeaker(root, new ReverbModel(), codec, { encode: () => [] });
      onTestFinished(() => speaker.dispose());
      return speaker.decode(codes, frames);
    };
    const got = await decode(await fromSafetensors(bufferSource(file), { chunkBytes: 0 }));
    const want = await decode(dequantized);
    const peak = want.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    expectClose(got, want, { atol: 2e-3 * peak, rtol: 2e-3 });
  });

  // The head scores all eight codebooks on a fine pass, so the readback has
  // to skip the coarse codebooks' rows.
  it("returns the fine codebooks' best codes from a fine pass", async () => {
    const cfg: ReverbConfig = {
      ...REVERB,
      layers: 1,
      hidden: 8,
      ffn: 16,
      heads: 2,
      kvHeads: 1,
      headDim: 4,
      vocab: 8,
      embeddingRank: 4,
    };
    const { hidden, codebooks, codes } = cfg;
    // Each codebook's best code, a different one per codebook.
    const bestCode = Array.from({ length: codebooks }, (_, c) => 100 * c + 7);
    const model = new ReverbModel(cfg);
    const linears = new Set(
      [...model.namedModules()].filter(([, m]) => m instanceof Linear).map(([n]) => n),
    );
    const sd: Sd = {};
    for (const [name, p] of model.namedParameters()) {
      if (name.endsWith('.qk_norm')) continue;
      const dims = [...(p.shape.dims ?? [p.shape.elems])];
      const shape = linears.has(name.slice(0, -'.weight'.length)) ? dims.reverse() : dims;
      sd[name] = { data: new Float32Array(p.shape.elems), shape };
    }
    for (const n of ['q_norm', 'k_norm']) {
      sd[`llm.layers.0.self_attn.${n}.weight`] = { data: new Float32Array(4), shape: [4] };
    }
    // Every layer weight is zero, so each layer passes its input through,
    // and every audio embedding row is e0: a frame's row is codebooks·e0.
    // After the final norm it is √hidden·e0, so codebook c's logits are
    // √hidden at bestCode[c] and 0 elsewhere.
    sd['llm.norm.weight']!.data.fill(1);
    const embed = sd['audio_embeddings.weight']!.data;
    for (let r = 0; r < codebooks * codes; r++) embed[r * hidden] = 1;
    const head = sd['audio_heads.weight']!.data;
    bestCode.forEach((code, c) => (head[(c * codes + code) * hidden] = 1));
    await model.loadStateDict(sd, { root });

    const speaker = createReverbSpeaker(root, model, new HiggsDecoder(QUANT_CFG), {
      encode: () => [1, 2, 3],
    });
    onTestFinished(() => speaker.dispose());
    const refFrames = 4;
    const session = speaker.open('a'.repeat(8), {
      codes: new Int32Array(codebooks * refFrames),
      frames: refFrames,
      transcript: 'a'.repeat(refFrames),
      language: 'en',
    });
    onTestFinished(() => session.dispose());
    const T = session.frames;
    const tokens = new Int32Array(codebooks * T).fill(MASK);
    const { best } = await session.pass(tokens, { fine: true });
    // [fine codebooks, frames]: codebooks 2–7.
    const want = bestCode.slice(COARSE_CODEBOOKS).flatMap((code) => Array<number>(T).fill(code));
    expect([...best]).toEqual(want);
  });
});
