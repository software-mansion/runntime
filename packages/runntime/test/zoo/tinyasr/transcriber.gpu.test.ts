import { describe, expect, it } from 'vitest';
import { TinyAsrModel } from '../../../src/zoo/tinyasr/model.ts';
import { transcriberOf, type TinyAsrPerf } from '../../../src/zoo/tinyasr/transcriber.ts';
import { gpu, randomF32, requireFeature } from '../../gpu.ts';
import { loadRandomWeights } from '../randomWeights.ts';
import { TINY_TINYASR } from './tinyConfig.ts';

const { root } = await gpu();
const tokenizer = { decode: (ids: readonly number[]) => ids.join(' ') };

function transcriber({ perf, half = false }: { perf?: TinyAsrPerf; half?: boolean } = {}) {
  const model = new TinyAsrModel(TINY_TINYASR);
  if (half) model.half(root);
  loadRandomWeights(model, root);
  return transcriberOf(model, root, tokenizer, perf);
}

const clip = (seconds: number, seed: number) => randomF32(seconds * 16_000, seed);

describe('TinyASR transcriber', () => {
  it('gives the same tokens for any number of frames per submit', async () => {
    const run = async (window: number) => {
      const t = transcriber({ perf: { window } });
      const { ids } = await t.transcribe(clip(2, 1), 'en');
      t.dispose();
      return ids;
    };
    // One frame per submit is the plain search.
    const plain = await run(1);
    expect(plain.length).toBeGreaterThan(0);
    expect(await run(3)).toEqual(plain);
    expect(await run(16)).toEqual(plain);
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
