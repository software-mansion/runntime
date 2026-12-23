/** The text generation runner on a tiny Gemma 4 with random weights, loaded
 *  from a checkpoint laid out like the released one. The answers mean
 *  nothing: the tests check what the runner does around the model, its
 *  argument checks, streaming, overlapping calls and dispose. */
import { describe, expect, it, onTestFinished } from 'vitest';
import { bufferSource } from '../../../../src/core/internal.ts';
import { DEFAULT_CHUNK_BYTES } from '../../../../src/core/weights/safetensors.ts';
import { Gemma4Model } from '../../../../src/zoo/gemma4/model.ts';
import {
  loadTextGenerator,
  type ChatMessage,
  type GenerateOptions,
  type TextGeneratorModel,
} from '../../../../src/zoo/tasks/nlp/textGeneration.ts';
import type { LoadOptions } from '../../../../src/zoo/load.ts';
import { gpu, requireFeature } from '../../../gpu.ts';
import { TINY, tinyCheckpoint, tinyInt4Checkpoint } from '../../gemma4/tiny.ts';
import { tinyTokenizerJson } from '../../gemma4/tinyTokenizer.ts';

await gpu();

/** `json` served at a blob URL for the test's length. */
function jsonUrl(json: unknown): string {
  const url = URL.createObjectURL(new Blob([JSON.stringify(json)]));
  onTestFinished(() => URL.revokeObjectURL(url));
  return url;
}

async function generator(model: TextGeneratorModel = {}, opts: LoadOptions = {}) {
  const runner = await loadTextGenerator(
    TINY,
    {
      modelPath: tinyCheckpoint(TINY),
      // No byte tokens: every token past the special ones is a piece.
      tokenizerPath: jsonUrl(tinyTokenizerJson(TINY.vocab, false)),
      dtype: 'f32',
      ...model,
    },
    // Random weights can pick the token 0 twice, which the warm-up takes
    // for a broken device.
    { warmUp: false, ...opts },
  );
  onTestFinished(() => runner.dispose());
  return runner;
}

const user = (content: string): ChatMessage => ({ role: 'user', content });

describe('loadTextGenerator', () => {
  it('gives a text the answer it gives it as one user message', async () => {
    const runner = await generator();
    const options = { maxNewTokens: 6 };
    expect(await runner.generate('Hi there', options)).toBe(
      await runner.generate([user('Hi there')], options),
    );
  });

  it('streams the pieces of the answer it returns', async () => {
    const runner = await generator();
    const pieces: string[] = [];
    const text = await runner.generate('Hi', {
      maxNewTokens: 8,
      onToken: (piece) => pieces.push(piece),
    });
    expect(pieces.join('')).toBe(text);
    expect(pieces).not.toContain('');
    expect(text).not.toBe('');
  });

  // The released file: int4 weights and tables, the head on its own kernel.
  it('answers from an int4 checkpoint as from the values it stands for', async () => {
    const { int4, f32 } = tinyInt4Checkpoint(TINY);
    const options = { maxNewTokens: 8 };
    const answer = await (await generator({ modelPath: int4 })).generate('Hi', options);
    expect(answer).not.toBe('');
    expect(answer).toBe(await (await generator({ modelPath: f32 })).generate('Hi', options));
  });

  it('answers from an int4 checkpoint in f16', async (ctx) => {
    const { root } = await gpu();
    requireFeature(ctx, root, 'shader-f16');
    const runner = await generator({ modelPath: tinyInt4Checkpoint(TINY).int4, dtype: 'f16' });
    const pieces: string[] = [];
    const text = await runner.generate('Hi', {
      maxNewTokens: 8,
      onToken: (piece) => pieces.push(piece),
    });
    expect(text).not.toBe('');
    expect(pieces.join('')).toBe(text);
  });

  // The prompt alone is longer than the sliding window of 8.
  it('gives the first tokens of a longer answer', async () => {
    const runner = await generator();
    const long = await runner.generate('Hi', { maxNewTokens: 8 });
    expect(long.startsWith(await runner.generate('Hi', { maxNewTokens: 3 }))).toBe(true);
  });

  it('gives overlapping calls what it gives them one at a time', async () => {
    const runner = await generator();
    const texts = ['Hi', 'How are you?', 'Good, thanks.'];
    const options = { maxNewTokens: 4 };
    const alone: string[] = [];
    for (const text of texts) alone.push(await runner.generate(text, options));
    const together = await Promise.all(texts.map((text) => runner.generate(text, options)));
    expect(together).toEqual(alone);
  });

  it('stops after the token being generated when the signal aborts', async () => {
    const runner = await generator();
    const whole = await runner.generate('Hi', { maxNewTokens: 8 });
    const controller = new AbortController();
    const pieces: string[] = [];
    const text = await runner.generate('Hi', {
      maxNewTokens: 8,
      signal: controller.signal,
      onToken: (piece) => {
        pieces.push(piece);
        controller.abort();
      },
    });
    // The tiny model answers with eight pieces.
    expect(pieces).toHaveLength(1);
    expect(text).toBe(pieces[0]);
    expect(whole.startsWith(text)).toBe(true);
    expect(text.length).toBeLessThan(whole.length);
  });

  it('rejects with the error onToken throws, and answers the next call', async () => {
    const runner = await generator();
    const whole = await runner.generate('Hi', { maxNewTokens: 8 });
    const thrown = new Error('from the app');
    let calls = 0;
    const call = runner.generate('Hi', {
      maxNewTokens: 8,
      onToken: () => {
        calls++;
        throw thrown;
      },
    });
    await expect(call).rejects.toBe(thrown);
    expect(calls).toBe(1);
    expect(await runner.generate('Hi', { maxNewTokens: 8 })).toBe(whole);
  });

  it('gives no text when the signal is aborted before the call', async () => {
    const runner = await generator();
    const options = { maxNewTokens: 4, signal: AbortSignal.abort() };
    expect(await runner.generate('Hi', options)).toBe('');
  });

  it.each([
    { name: 'empty text', input: '' },
    { name: 'whitespace only', input: ' \n ' },
    { name: 'no messages', input: [] },
    { name: 'an unknown role', input: [{ role: 'tool', content: 'Hi' }] },
    { name: 'a content that is no text', input: [{ role: 'user', content: 1 }] },
    { name: 'a message with no text', input: [{ role: 'user', content: ' ' }] },
    {
      name: 'a system message after a turn',
      input: [user('Hi'), { role: 'system', content: 'S' }],
    },
    {
      name: 'two assistant messages in a row',
      input: [user('Hi'), { role: 'assistant', content: 'A' }, { role: 'assistant', content: 'B' }],
    },
  ])('rejects $name with INVALID_ARGUMENT', async ({ input }) => {
    const runner = await generator();
    // The bad inputs are what is tested: a JavaScript caller can pass them.
    await expect(runner.generate(input as ChatMessage[])).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    });
  });

  it.each([0, 1.5, -1])('rejects maxNewTokens %d with INVALID_ARGUMENT', async (maxNewTokens) => {
    const runner = await generator();
    await expect(runner.generate('Hi', { maxNewTokens })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    });
  });

  it('rejects an onToken that is no function with INVALID_ARGUMENT', async () => {
    const runner = await generator();
    // A JavaScript caller can pass it.
    const options = { onToken: 5 } as unknown as GenerateOptions;
    await expect(runner.generate('Hi', options)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    });
  });

  // The chat of 'Hi' is 18 tokens and the tiny context holds 64. The last
  // token of an answer takes no position.
  it.each([
    { maxNewTokens: 47, fits: true },
    { maxNewTokens: 48, fits: false },
  ])('takes $maxNewTokens new tokens in a context of 64: $fits', async ({ maxNewTokens, fits }) => {
    const runner = await generator();
    const call = runner.generate('Hi', { maxNewTokens });
    if (fits) await expect(call).resolves.toBeTypeOf('string');
    else await expect(call).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' });
  });

  // The per-layer rows of a prompt are one buffer of 640 bytes a token.
  it('rejects a prompt past one buffer of the device with INVALID_ARGUMENT', async () => {
    const { root } = await gpu();
    const tokens = Math.floor(root.device.limits.maxStorageBufferBindingSize / 640) + 1;
    const runner = await generator();
    await expect(runner.generate('a'.repeat(tokens))).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
      message: expect.stringContaining('this device takes'),
    });
  });

  it('rejects the answer a dispose interrupts with RESOURCE_DISPOSED', async () => {
    const runner = await generator();
    const pieces: string[] = [];
    const call = runner.generate('Hi', {
      maxNewTokens: 8,
      onToken: (piece) => {
        pieces.push(piece);
        runner.dispose();
      },
    });
    await expect(call).rejects.toMatchObject({ code: 'RESOURCE_DISPOSED' });
    expect(pieces).toHaveLength(1);
  });

  it('rejects calls after dispose with RESOURCE_DISPOSED', async () => {
    const runner = await generator();
    runner.dispose();
    await expect(runner.generate('Hi')).rejects.toMatchObject({ code: 'RESOURCE_DISPOSED' });
  });

  it('counts the per-layer table in the load progress', async () => {
    const totals = new Set<number>();
    let last = 0;
    await generator(
      {},
      {
        onProgress: (_, done, total) => {
          totals.add(total);
          last = done;
        },
      },
    );
    // An f32 file: 4 bytes a value, the table next to every parameter.
    const template = new Gemma4Model(TINY);
    const values = [...template.namedParameters()].reduce((sum, [, p]) => sum + p.shape.elems, 0);
    template.dispose();
    const table = TINY.vocab * TINY.layers * TINY.pleDim;
    expect([...totals]).toEqual([4 * (values + table)]);
    expect(last).toBe(4 * (values + table));
  });

  it('reads no per-layer table after an abort during the read of the other', async () => {
    // The per-layer table is the file's first 20 MiB and a read fetches a
    // window of 8 MiB: the embedding table's read begins past the first
    // window, and only the per-layer table needs that one.
    const cfg = { ...TINY, pleDim: 1024 };
    const source = tinyCheckpoint(cfg);
    const controller = new AbortController();
    let firstWindowReads = 0;
    const modelPath = {
      read(begin: number, end: number) {
        if (begin < DEFAULT_CHUNK_BYTES) firstWindowReads++;
        else controller.abort();
        return source.read(begin, end);
      },
    };
    const load = loadTextGenerator(
      cfg,
      { modelPath, tokenizerPath: jsonUrl(tinyTokenizerJson(TINY.vocab, false)), dtype: 'f32' },
      { warmUp: false, signal: controller.signal },
    );
    await expect(load).rejects.toMatchObject({ code: 'LOAD_ABORTED' });
    // The two reads of the header.
    expect(firstWindowReads).toBe(2);
  });

  // A file that is only a header: the check comes before any tensor is read.
  it('fails the load with UNSUPPORTED_DEVICE when the head is past a binding', async () => {
    const { root } = await gpu();
    const limit = root.device.limits.maxStorageBufferBindingSize;
    const cfg = { ...TINY, vocab: Math.floor(limit / (4 * TINY.hidden)) + 1 };
    const tensors = {
      'model.language_model.embed_tokens.weight': [cfg.vocab, cfg.hidden],
      'model.language_model.embed_tokens_per_layer.weight': [cfg.vocab, cfg.layers * cfg.pleDim],
    };
    let offset = 0;
    const header = Object.fromEntries(
      Object.entries(tensors).map(([name, shape]) => {
        const begin = offset;
        offset += 4 * shape[0]! * shape[1]!;
        return [name, { dtype: 'F32', shape, data_offsets: [begin, offset] }];
      }),
    );
    const json = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(8 + json.length);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
    bytes.set(json, 8);
    const load = loadTextGenerator(
      cfg,
      {
        modelPath: bufferSource(bytes),
        tokenizerPath: jsonUrl(tinyTokenizerJson(TINY.vocab, false)),
        dtype: 'f32',
      },
      { warmUp: false },
    );
    await expect(load).rejects.toMatchObject({ code: 'UNSUPPORTED_DEVICE' });
  });

  it('fails the load with CHECKPOINT_MISMATCH on a checkpoint of another size', async () => {
    const wider = tinyCheckpoint({ ...TINY, pleDim: 32 });
    await expect(generator({ modelPath: wider })).rejects.toMatchObject({
      code: 'CHECKPOINT_MISMATCH',
    });
  });

  it('fails the load with CHECKPOINT_MISMATCH on a tokenizer.json of another kind', async () => {
    const unigram = { ...tinyTokenizerJson(TINY.vocab, false), model: { type: 'Unigram' } };
    await expect(generator({ tokenizerPath: jsonUrl(unigram) })).rejects.toMatchObject({
      code: 'CHECKPOINT_MISMATCH',
    });
  });
});
