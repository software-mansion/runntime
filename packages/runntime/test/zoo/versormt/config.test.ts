import { describe, expect, it } from 'vitest';
import { parseConfig } from '../../../src/zoo/versormt/config.ts';

/** config.json of software-mansion/versorMT-EU10, revision 40dde5e. */
const CONFIG = {
  languages: ['de', 'el', 'en', 'es', 'fr', 'it', 'nl', 'pl', 'pt', 'ro'],
  vocab_size: 100000,
  embedding_dim: 128,
  d_model: 512,
  heads: 8,
  encoder_layers: 5,
  encoder_loops: 2,
  encoder_ff: 1024,
  decoder_layers: 3,
  decoder_moe: { shared: 512, expert: 512, experts: 3 },
  cross_attention_query_cap: 500.0,
  max_length: 512,
  empty_rows: [1, 2, 1546, 4227, 4228, 6378, 20198],
  special_tokens: { unk: 0, bos: 1, eos: 2 },
  decoding: { beam: 4, no_repeat_ngram: 3, length_penalty_alpha: 0.6 },
};

describe('parseConfig', () => {
  it('reads the released config.json', () => {
    expect(parseConfig(CONFIG)).toEqual({
      languages: CONFIG.languages,
      vocabSize: 100000,
      embeddingDim: 128,
      dModel: 512,
      heads: 8,
      encoderLayers: 5,
      encoderLoops: 2,
      encoderFf: 1024,
      decoderLayers: 3,
      moe: { shared: 512, expert: 512, experts: 3 },
      emptyRows: [1, 2, 1546, 4227, 4228, 6378, 20198],
      maxLength: 512,
      bos: 1,
      eos: 2,
      unk: 0,
      beam: 4,
      noRepeatNgram: 3,
      lengthPenaltyAlpha: 0.6,
    });
  });

  it.each([
    { name: 'not an object', json: null, message: "'root' missing" },
    { name: 'a missing section', json: { ...CONFIG, decoding: undefined }, message: "'decoding'" },
    { name: 'a string number', json: { ...CONFIG, heads: '8' }, message: "'heads'" },
    {
      name: 'a missing nested number',
      json: { ...CONFIG, special_tokens: { unk: 0, bos: 1 } },
      message: "'eos'",
    },
    { name: 'languages not codes', json: { ...CONFIG, languages: [1, 2] }, message: 'languages' },
    {
      name: 'fractional empty rows',
      json: { ...CONFIG, empty_rows: [1.5] },
      message: 'empty_rows',
    },
  ])('throws CHECKPOINT_MISMATCH on $name', ({ json, message }) => {
    expect(() => parseConfig(json)).toThrow(
      expect.objectContaining({
        code: 'CHECKPOINT_MISMATCH',
        message: expect.stringContaining(message),
      }),
    );
  });
});
