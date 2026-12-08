import { describe, expect, it } from 'vitest';
import type { VersorMTConfig } from '../../../src/zoo/versormt/config.ts';
import { createVersorMTTokenizer } from '../../../src/zoo/versormt/tokenizer.ts';
import { pieceId, tinyTokenizerJson } from './tinyTokenizer.ts';

/** Only the special ids matter to the tokenizer. */
const CFG = { unk: 0, bos: 1, eos: 2 } as VersorMTConfig;

/** SentencePiece's ids for `text`: ▁ before each word, then a piece per
 *  character, the only pieces the tiny tokenizer has. */
const idsOf = (text: string) =>
  text.split(' ').flatMap((word) => [pieceId('▁'), ...[...word].map(pieceId)]);

describe('createVersorMTTokenizer', () => {
  const tokenizer = createVersorMTTokenizer(tinyTokenizerJson(), CFG);

  it.each(['Hi there.', 'a', 'Where is it?'])('encodes %j without <s> or </s>', (text) => {
    expect(tokenizer.encode(text)).toEqual(idsOf(text));
  });

  it.each([
    { name: 'a sentence', text: 'Hi there.' },
    // SentencePiece keeps the space before French punctuation.
    { name: 'a space before ?', text: 'sel ?' },
  ])('decodes $name back to its text', ({ text }) => {
    expect(tokenizer.decode(idsOf(text))).toBe(text);
  });

  // A translation the model ends at once has no ids.
  it('decodes no ids to an empty text', () => {
    expect(tokenizer.decode([])).toBe('');
  });

  it('drops <s> and </s> when decoding', () => {
    expect(tokenizer.decode([CFG.bos, ...idsOf('Hi.'), CFG.eos])).toBe('Hi.');
  });

  it.each([
    { name: 'not an object', json: null },
    { name: 'a BPE tokenizer.json', json: { ...tinyTokenizerJson(), model: { type: 'BPE' } } },
    { name: 'special ids unlike config.json', json: tinyTokenizerJson(), cfg: { ...CFG, eos: 3 } },
  ])('throws CHECKPOINT_MISMATCH for $name', ({ json, cfg = CFG }) => {
    expect(() => createVersorMTTokenizer(json, cfg)).toThrow(
      expect.objectContaining({ code: 'CHECKPOINT_MISMATCH' }),
    );
  });
});
