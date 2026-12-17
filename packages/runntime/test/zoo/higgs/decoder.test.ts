import { afterEach, describe, expect, it, vi } from 'vitest';
import { pending, type ValueMeta } from '../../../src/core/graph/value.ts';
import {
  bufferSource,
  fromSafetensors,
  memoryStateDict,
  type LazyStateDict,
} from '../../../src/core/weights/safetensors.ts';
import type { HiggsDecoderConfig } from '../../../src/zoo/higgs/config.ts';
import { HiggsDecoder } from '../../../src/zoo/higgs/decoder.ts';
import { CFG, checkpoint, QUANT_CFG, quantize, type Sd } from './decoderCheckpoint.ts';

/** Loads with stand-ins for the GPU uploads, strict: a tensor the decoder
 *  neither reads nor ignores fails the load. */
async function load(sd: LazyStateDict | Sd, cfg: HiggsDecoderConfig = CFG): Promise<HiggsDecoder> {
  const dec = new HiggsDecoder(cfg);
  await dec.loadStateDict(sd, {
    upload: (_data, shape: ValueMeta) => pending(shape, 'reshape', []),
    strict: true,
  });
  return dec;
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('HiggsDecoder', () => {
  it('loads the codec checkpoint as stored, its encoder half and training state ignored', async () => {
    const warn = vi.spyOn(console, 'warn');
    const dec = await load(checkpoint().sd);
    expect(warn).not.toHaveBeenCalled();
    const names = [...dec.namedParameters()].map(([name]) => name);
    expect(names).toContain('quantizer.quantizers.2.codebook.embed');
    expect(names).toContain('quantizer.quantizers.2.project_out.weight');
    expect(names).toContain('fc2.weight');
  });

  it('loads a conv_t1 stored as its equivalent conv as its dequantized floats', async () => {
    const { file, dequantized } = quantize(checkpoint(QUANT_CFG).sd, 8, { equivalentConvT: true });
    const quantSd = await fromSafetensors(bufferSource(file), { chunkBytes: 0 });
    const floatSd = memoryStateDict(dequantized);
    const dec = await load(quantSd, QUANT_CFG);
    await load(floatSd, QUANT_CFG);
    const name = 'acoustic_decoder.block.0.conv_t1.weight';
    expect(dec.acoustic_decoder.block.items[0]!.conv_t1.weightScale).toBeUndefined();
    expect(await quantSd.tensors.get(name)!.f32()).toEqual(await floatSd.tensors.get(name)!.f32());
  });

  it.for([8, 4] as const)(
    'loads an int%i project_out, fc2 and every conv quantized',
    async (bits) => {
      const { file, dequantized } = quantize(checkpoint(QUANT_CFG).sd, bits);
      const sd = await fromSafetensors(bufferSource(file), { chunkBytes: 0 });
      const dec = await load(sd, QUANT_CFG);
      const scales = [...dec.namedParameters()]
        .map(([name]) => name)
        .filter((name) => name.endsWith('weightScale'));
      const quantized = Object.keys(dequantized)
        .filter(
          (name) =>
            (name.startsWith('acoustic_decoder.') && name.endsWith('.weight')) ||
            name === 'fc2.weight' ||
            name.endsWith('.project_out.weight'),
        )
        .map((name) => name.replace(/weight$/, 'weightScale'));
      expect(scales.sort()).toEqual(quantized.sort());
    },
  );

  it('refuses a codebook of another size', async () => {
    const raw = checkpoint().sd;
    raw['quantizer.quantizers.0.codebook.embed'] = {
      data: new Float32Array(6 * CFG.codebookDim),
      shape: [6, CFG.codebookDim],
    };
    await expect(load(raw)).rejects.toMatchObject({
      code: 'CHECKPOINT_MISMATCH',
      message: expect.stringMatching(/quantizer\.quantizers\.0\.codebook\.embed/),
    });
  });

  it('refuses a checkpoint without a project_out', async () => {
    const raw = checkpoint().sd;
    delete raw['quantizer.quantizers.1.project_out.bias'];
    await expect(load(raw)).rejects.toMatchObject({
      code: 'CHECKPOINT_MISMATCH',
      message: expect.stringMatching(/missing: .*quantizer\.quantizers\.1\.project_out\.bias/),
    });
  });

  it('splits the codes into each codebook’s row indices', () => {
    const dec = new HiggsDecoder(CFG);
    const codes = Int32Array.from([0, 1, 2, 3, 4, 0]);
    expect(dec.ids(codes, 2)).toEqual([
      Float32Array.from([0, 1]),
      Float32Array.from([2, 3]),
      Float32Array.from([4, 0]),
    ]);
  });

  it('rejects codes out of range and a wrong code count', () => {
    const dec = new HiggsDecoder(CFG);
    const codes = new Int32Array(CFG.codebooks * 2);
    expect(() => dec.ids(codes, 3)).toThrow(/6 codes for 3 codebooks × 3 frames/);
    codes[1] = CFG.codebookSize;
    expect(() => dec.ids(codes, 2)).toThrow(/code 5 out of range \[0, 5\)/);
    codes[1] = -1;
    expect(() => dec.ids(codes, 2)).toThrow(/code -1 out of range/);
  });
});
