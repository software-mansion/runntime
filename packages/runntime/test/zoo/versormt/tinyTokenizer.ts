/** A small versorMT-style tokenizer.json: a SentencePiece Unigram model
 *  with <unk>, <s> and </s> at 0, 1 and 2, then ▁ and one piece per
 *  character of CHARACTERS, nothing longer. Each character is its own
 *  piece, so a text's ids follow from the table by hand. */

/** The pieces after ▁, in id order from 4. */
export const CHARACTERS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,?!';

/** The id of each piece. */
export function pieceId(piece: string): number {
  if (piece === '▁') return 3;
  const at = CHARACTERS.indexOf(piece);
  if (at < 0) throw new Error(`no piece ${piece}`);
  return 4 + at;
}

/** The tokenizer.json, with `vocab` pieces: the specials, ▁, CHARACTERS and
 *  filler pieces up to `vocab`, so every id a model of that vocabulary
 *  writes decodes. */
export function tinyTokenizerJson(vocab = 64): object {
  const special = ['<unk>', '<s>', '</s>'];
  const pieces = [...special, '▁', ...CHARACTERS];
  for (let i = pieces.length; i < vocab; i++) pieces.push(`<filler${i}>`);
  const metaspace = { type: 'Metaspace', replacement: '▁', prepend_scheme: 'always', split: true };
  return {
    version: '1.0',
    truncation: null,
    padding: null,
    added_tokens: special.map((content, id) => ({
      id,
      content,
      single_word: false,
      lstrip: false,
      rstrip: false,
      normalized: false,
      special: true,
    })),
    normalizer: null,
    pre_tokenizer: metaspace,
    post_processor: null,
    decoder: metaspace,
    model: {
      type: 'Unigram',
      unk_id: 0,
      vocab: pieces.map((piece, id) => [piece, id < special.length ? 0 : -1]),
      byte_fallback: false,
    },
  };
}
