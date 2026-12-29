import { describe, expect, it } from 'vitest';
import { createTinyAsrTokenizer } from '../../../src/zoo/tinyasr/tokenizer.ts';

/** Ids 0 to 14, with the end of an utterance at its real id, 12. */
const PIECES = [
  ...['<blk>', '.', ',', '▁the', '▁c', 'at', '▁'],
  ...['é', 'a', 'b', 'c', 'd', '<eou>', '▁▁x', 's'],
];

describe('createTinyAsrTokenizer', () => {
  const { decode } = createTinyAsrTokenizer(PIECES, PIECES.length);

  it.each([
    { name: 'joins pieces into words', ids: [3, 4, 5, 1], text: 'the cat.' },
    { name: 'starts mid-word', ids: [5, 14, 3], text: 'ats the' },
    { name: 'leaves out empty words', ids: [6, 6, 8, 13], text: 'a x' },
    { name: 'leaves out the end of an utterance', ids: [4, 12, 5, 12], text: 'cat' },
    { name: 'gives no text for no ids', ids: [], text: '' },
  ])('$name', ({ ids, text }) => {
    expect(decode(ids)).toBe(text);
  });

  it.each([
    { name: 'a Hugging Face tokenizer.json', json: { model: { vocab: {} } } },
    { name: 'the pieces of another pack', json: PIECES.slice(1) },
    { name: 'a list with something else in it', json: [...PIECES.slice(1), 3] },
  ])('rejects $name', ({ json }) => {
    expect(() => createTinyAsrTokenizer(json, PIECES.length)).toThrow(
      expect.objectContaining({ code: 'CHECKPOINT_MISMATCH' }),
    );
  });
});
