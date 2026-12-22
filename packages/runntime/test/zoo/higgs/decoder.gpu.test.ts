/** The codec decoder against its codebook sums worked out in f64, and loaded
 *  from a quantized checkpoint against the same decoder loaded with the
 *  dequantized floats in torch's layout. */
import { describe, it, onTestFinished } from 'vitest';
import { toArray } from '../../../src/core/gpu/eval.ts';
import {
  bufferSource,
  fromSafetensors,
  type LazyStateDict,
} from '../../../src/core/weights/safetensors.ts';
import type { HiggsDecoderConfig } from '../../../src/zoo/higgs/config.ts';
import { HiggsDecoder } from '../../../src/zoo/higgs/decoder.ts';
import { expectClose, gpu, requireFeature, upload } from '../../gpu.ts';
import { CFG, checkpoint, QUANT_CFG, quantize, type Sd } from './decoderCheckpoint.ts';

const { root, ex } = await gpu();

/** Weights in ±0.3 keep every layer's output below 1, so f16 rounding stays
 *  small. */
const SPREAD = 0.3;
const FRAMES = 16;

const codesFor = (cfg: HiggsDecoderConfig) =>
  Int32Array.from({ length: cfg.codebooks * FRAMES }, (_, i) => (i * 3) % cfg.codebookSize);

async function loaded(sd: LazyStateDict | Sd, cfg: HiggsDecoderConfig, dtype: 'f32' | 'f16') {
  const dec = new HiggsDecoder(cfg);
  if (dtype === 'f16') dec.half(root);
  onTestFinished(() => dec.dispose());
  await dec.loadStateDict(sd, { root });
  return dec;
}

/** The decoder's samples for `codes`, each codebook's indices uploaded. */
function decode(dec: HiggsDecoder, codes: Int32Array): Promise<Float32Array> {
  const ids = dec.ids(codes, FRAMES).map((rows) => upload(root, rows, matrix(FRAMES, 1)));
  return toArray(dec.forward(ids), ex);
}

const peakOf = (v: Float32Array) => v.reduce((m, x) => Math.max(m, Math.abs(x)), 0);

describe('HiggsDecoder', () => {
  it.for(['f32', 'f16'] as const)(
    '%s sums each codebook row through its project_out, then fc2',
    async (dtype, ctx) => {
      if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
      const { sd, latents } = checkpoint(CFG, SPREAD);
      const dec = await loaded(sd, CFG, dtype);
      const codes = codesFor(CFG);
      const got = await decode(dec, codes);
      const x = upload(root, Float32Array.from(latents(codes, FRAMES)), {
        ...matrix(FRAMES, CFG.latent),
        dtype,
      });
      const want = await toArray(dec.acoustic_decoder.forward(x), ex);
      // f16 rounds the codebook rows, project_out's sum and fc2's output.
      const tol = dtype === 'f16' ? 4e-3 : 1e-5;
      expectClose(got, want, { atol: tol * peakOf(want), rtol: tol });
    },
  );
});

describe('HiggsDecoder from a quantized checkpoint', () => {
  it.for(
    (['f32', 'f16'] as const).flatMap((dtype) =>
      ([8, 4] as const).map((bits) => ({ dtype, bits })),
    ),
  )('$dtype int$bits matches the decoder loaded with the dequantized floats', async (c, ctx) => {
    if (c.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const { file, dequantized } = quantize(checkpoint(QUANT_CFG, SPREAD).sd, c.bits);
    const run = async (sd: LazyStateDict | Sd) => {
      const dec = new HiggsDecoder(QUANT_CFG);
      if (c.dtype === 'f16') dec.half(root);
      onTestFinished(() => dec.dispose());
      await dec.loadStateDict(sd, { root });
      const frames = 16;
      const codes = Int32Array.from(
        { length: QUANT_CFG.codebooks * frames },
        (_, i) => (i * 3) % QUANT_CFG.codebookSize,
      );
      const x = upload(root, dec.latents(codes, frames), [frames, QUANT_CFG.latent], c.dtype);
      return toArray(dec.forward(x), ex);
    };
    const got = await run(await fromSafetensors(bufferSource(file), { chunkBytes: 0 }));
    const want = await run(dequantized);
    // Both sum in f32 in another order; f16 rounds every layer's output.
    const tol = c.dtype === 'f16' ? 2e-3 : 1e-5;
    expectClose(got, want, { atol: tol * peakOf(want), rtol: tol });
  });
});
