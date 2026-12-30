import { describe, expect, it } from 'vitest';
import { toArray } from '../../../src/core/internal.ts';
import { TransducerBeamSearch } from '../../../src/zoo/tinyasr/beam.ts';
import { relativePositions } from '../../../src/zoo/tinyasr/encoder.ts';
import { createFbank, MEL_BINS } from '../../../src/zoo/tinyasr/fbank.ts';
import { TinyAsrModel } from '../../../src/zoo/tinyasr/model.ts';
import { transcriberOf } from '../../../src/zoo/tinyasr/transcriber.ts';
import { gpu, randomF32, requireFeature, upload } from '../../gpu.ts';
import { loadRandomWeights } from '../randomWeights.ts';
import { TINY_TINYASR } from './tinyConfig.ts';

const { root } = await gpu();
const tokenizer = { decode: (ids: readonly number[]) => ids.join(' ') };

function transcriber({ half = false }: { half?: boolean } = {}) {
  const model = new TinyAsrModel(TINY_TINYASR);
  if (half) model.half(root);
  loadRandomWeights(model, root);
  return transcriberOf(model, root, tokenizer);
}

const clip = (seconds: number, seed: number) => randomF32(seconds * 16_000, seed);

/** The English result with the joiner and the search on the CPU, one frame
 *  after another. The encoder runs as it does in the transcriber. */
async function searchPlainly(audio: Float32Array) {
  const model = new TinyAsrModel(TINY_TINYASR);
  loadRandomWeights(model, root);
  const { decoderDim: dim, positionFeatures, sharedTokens, languageTokens } = TINY_TINYASR;
  // 0.8 s of silence follow every clip.
  const padded = new Float32Array(audio.length + 12_800);
  padded.set(audio);
  const mel = createFbank()(padded);
  const put = (data: Float32Array, dims: number[]) =>
    upload(root, data, { elems: data.length, dtype: 'f32', dims });
  const encoded = await toArray(
    model.encode(put(mel, [1, mel.length / MEL_BINS, MEL_BINS]), 0, {
      positions: (frames) =>
        put(relativePositions(frames, positionFeatures), [2 * frames - 1, positionFeatures]),
      rowIds: (ids) => put(Float32Array.from(ids), [ids.length]),
    }),
  );
  const { decoder_proj, output_linear } = model.joiner;
  const [projWeight, projBias, outWeight, outBias] = await Promise.all(
    [decoder_proj, output_linear].flatMap(({ weight, bias }) => [
      toArray(weight.value),
      toArray(bias!.value),
    ]),
  );
  /** Weights are stored [in, out]. */
  const linear = (x: Float32Array, weight: Float32Array, bias: Float32Array) =>
    bias.map((b, o) => x.reduce((sum, v, i) => sum + v * weight[i * bias.length + o]!, b));
  const beam = new TransducerBeamSearch(4);
  for (let frame = 0; frame < encoded.length / dim; frame++) {
    beam.advance(
      beam.contexts.map((context) => {
        const decoded = linear(model.decoder.rows([context]), projWeight!, projBias!);
        const joined = decoded.map((v, i) => Math.tanh(v + encoded[frame * dim + i]!));
        const all = linear(joined, outWeight!, outBias!);
        // English has the first block after the shared tokens.
        const logits = [...all.subarray(0, sharedTokens + languageTokens)];
        const total = Math.log(logits.reduce((sum, v) => sum + Math.exp(v), 0));
        const tokens = [...logits.keys()].sort((a, b) => logits[b]! - logits[a]!).slice(0, 4);
        return { tokens, logps: tokens.map((token) => logits[token]! - total) };
      }),
    );
  }
  model.dispose();
  return beam.result();
}

describe('TinyASR transcriber', () => {
  it('gives the tokens of a search over the logits, frame by frame', async () => {
    const audio = clip(2, 1);
    const t = transcriber();
    const got = await t.transcribe(audio, 'en');
    t.dispose();
    const want = await searchPlainly(audio);
    expect(want.ids.length).toBeGreaterThan(0);
    expect(got.ids).toEqual(want.ids);
    expect(got.logp).toBeCloseTo(want.logp, 2);
  });

  it.each([
    { language: 'en', own: [4, 12] },
    { language: 'es', own: [12, 20] },
  ] as const)('writes shared tokens and those of $language only', async ({ language, own }) => {
    const t = transcriber();
    const { ids } = await t.transcribe(clip(2, 1), language);
    t.dispose();
    const ownIds = ids.filter((id) => id >= TINY_TINYASR.sharedTokens);
    expect(ownIds.length).toBeGreaterThan(0);
    expect(ownIds.filter((id) => id < own[0] || id >= own[1])).toEqual([]);
    expect(ids).not.toContain(0);
  });

  it('runs calls made together one at a time', async () => {
    const t = transcriber();
    const clips = [clip(1, 1), clip(3, 2), clip(2, 3)];
    const alone: number[][] = [];
    for (const c of clips) alone.push((await t.transcribe(c, 'es')).ids);
    const together = await Promise.all(clips.map((c) => t.transcribe(c, 'es')));
    t.dispose();
    expect(together.map((r) => r.ids)).toEqual(alone);
  });

  it('takes an empty clip, which is the silence put after every clip', async () => {
    const t = transcriber();
    const empty = await t.transcribe(new Float32Array(0), 'en');
    t.dispose();
    expect(empty.text).toBe(tokenizer.decode(empty.ids));
  });

  it('runs in f16', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const t = transcriber({ half: true });
    const { ids } = await t.transcribe(clip(1, 1), 'en');
    t.dispose();
    expect(ids.length).toBeGreaterThan(0);
  });

  it('rejects a call after dispose', async () => {
    const t = transcriber();
    t.dispose();
    await expect(t.transcribe(clip(1, 1), 'en')).rejects.toMatchObject({
      code: 'RESOURCE_DISPOSED',
    });
  });
});
