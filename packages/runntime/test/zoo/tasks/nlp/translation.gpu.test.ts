/** createTranslation on a tiny versorMT with random weights, loaded from a
 *  checkpoint laid out like the released one. The translations mean
 *  nothing: the tests check what the runner does around the model, its
 *  argument checks, paragraphs, overlapping calls and dispose. */
import { describe, expect, it, onTestFinished } from 'vitest';
import { nn } from '../../../../src/core/internal.ts';
import { parseConfig } from '../../../../src/zoo/versormt/config.ts';
import { VersorMT } from '../../../../src/zoo/versormt/model.ts';
import {
  createTranslation,
  type TranslateOptions,
  type TranslationModel,
} from '../../../../src/zoo/tasks/nlp/translation.ts';
import { gpu } from '../../../gpu.ts';
import { randomTensorsFile, type RandomTensor } from '../../randomWeights.ts';
import { tinyTokenizerJson } from '../../versormt/tinyTokenizer.ts';

await gpu();

/** config.json of a versorMT with one layer each side and width 16, its
 *  vocabulary the tiny tokenizer's 64 pieces. */
const CONFIG = {
  languages: ['de', 'en'],
  vocab_size: 64,
  embedding_dim: 8,
  d_model: 16,
  heads: 2,
  encoder_layers: 1,
  encoder_loops: 2,
  encoder_ff: 16,
  decoder_layers: 1,
  decoder_moe: { shared: 16, expert: 16, experts: 3 },
  cross_attention_query_cap: 500,
  max_length: 16,
  empty_rows: [1],
  special_tokens: { unk: 0, bos: 1, eos: 2 },
  decoding: { beam: 4, no_repeat_ngram: 3, length_penalty_alpha: 0.6 },
};

/** A random checkpoint with the released file's names and shapes: Linear
 *  weights [out, in], the language matrices stacked in 3D, head_extra in
 *  place of the output table the model derives from it. */
function checkpoint() {
  const cfg = parseConfig(CONFIG);
  const { languages, embeddingDim: e, dModel: d, vocabSize: v, emptyRows } = cfg;
  const template = new VersorMT(cfg);
  const linears = new Set(
    [...template.namedModules()].filter(([, m]) => m instanceof nn.Linear).map(([name]) => name),
  );
  const stored: Record<string, number[]> = {
    maps: [languages.length, e, e],
    hidden_rotations: [languages.length, d, d],
    bos: [d],
    head_bias: [v],
  };
  const list: RandomTensor[] = [{ name: 'head_extra', shape: [emptyRows.length, e] }];
  for (const [name, p] of template.namedParameters()) {
    if (name === 'out_table') continue;
    const dims = [...p.shape.dims!];
    const isLinearWeight =
      name.endsWith('.weight') && linears.has(name.slice(0, -'.weight'.length));
    list.push({ name, shape: stored[name] ?? (isLinearWeight ? dims.reverse() : dims) });
  }
  template.dispose();
  return randomTensorsFile(list, 0.1);
}

/** `json` served at a blob URL for the test's length. */
function jsonUrl(json: unknown): string {
  const url = URL.createObjectURL(new Blob([JSON.stringify(json)]));
  onTestFinished(() => URL.revokeObjectURL(url));
  return url;
}

async function translation(model: TranslationModel = {}) {
  const runner = await createTranslation(
    {
      modelPath: checkpoint(),
      configPath: jsonUrl(CONFIG),
      tokenizerPath: jsonUrl(tinyTokenizerJson()),
      dtype: 'f32',
      ...model,
    },
    // Random weights can end the warm-up's translation at once, and the
    // warm-up takes an empty translation for a broken device.
    { warmUp: false },
  );
  onTestFinished(() => runner.dispose());
  return runner;
}

const DE_EN = { from: 'de', to: 'en' } as const;

describe('createTranslation', () => {
  it('keeps the line breaks between paragraphs', async () => {
    const runner = await translation();
    const out = await runner.translate('Hallo.\n\nTschau.', DE_EN);
    expect(out.split('\n\n')).toHaveLength(2);
  });

  it('gives overlapping calls what it gives them one at a time', async () => {
    const runner = await translation();
    const texts = ['Hallo.', 'Wie geht es?', 'Gut, danke.'];
    const alone: string[] = [];
    for (const text of texts) alone.push(await runner.translate(text, DE_EN));
    const together = await Promise.all(texts.map((text) => runner.translate(text, DE_EN)));
    expect(together).toEqual(alone);
  });

  it.each([
    { name: 'empty text', text: '', options: DE_EN },
    { name: 'whitespace only', text: ' \n ', options: DE_EN },
    { name: 'an unknown source language', text: 'Hallo.', options: { from: 'xx', to: 'en' } },
    { name: 'an unknown target language', text: 'Hallo.', options: { from: 'de', to: 'xx' } },
    { name: 'the same language twice', text: 'Hallo.', options: { from: 'de', to: 'de' } },
  ])('rejects $name with INVALID_ARGUMENT', async ({ text, options }) => {
    const runner = await translation();
    // The bad codes are what is tested: a JavaScript caller can pass them.
    await expect(runner.translate(text, options as TranslateOptions)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    });
  });

  it('rejects calls after dispose with RESOURCE_DISPOSED', async () => {
    const runner = await translation();
    runner.dispose();
    await expect(runner.translate('Hallo.', DE_EN)).rejects.toMatchObject({
      code: 'RESOURCE_DISPOSED',
    });
  });

  it('fails the load with CHECKPOINT_MISMATCH on a tokenizer.json of another kind', async () => {
    const bpe = { ...tinyTokenizerJson(), model: { type: 'BPE' } };
    await expect(translation({ tokenizerPath: jsonUrl(bpe) })).rejects.toMatchObject({
      code: 'CHECKPOINT_MISMATCH',
    });
  });
});
