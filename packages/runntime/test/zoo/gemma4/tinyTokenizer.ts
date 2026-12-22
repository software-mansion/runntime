/** A small Gemma-style tokenizer.json: a BPE model with no merges and byte
 *  fallback, so a character of CHARACTERS is one token and any other
 *  character is one token per UTF-8 byte. Ids follow from the lists by
 *  hand. */

/** The special tokens, in id order from 0. */
export const SPECIAL = [
  '<pad>',
  '<eos>',
  '<bos>',
  '<unk>',
  '<|tool_response>',
  '<|turn>',
  '<turn|>',
];

/** The pieces after the special tokens: the line break, ▁ for a space, then
 *  one per character. */
export const CHARACTERS = '\n▁abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,?!';

/** The id of the first byte token, `<0x00>`. */
export const FIRST_BYTE = SPECIAL.length + CHARACTERS.length;

/** The ids of `text`: a special token or a character of CHARACTERS each. */
export function idsOf(text: string): number[] {
  const ids: number[] = [];
  for (let rest = text.replaceAll(' ', '▁'); rest !== '';) {
    const special = SPECIAL.findIndex((token) => rest.startsWith(token));
    const piece = special < 0 ? rest[0]! : SPECIAL[special]!;
    const character = CHARACTERS.indexOf(piece);
    if (special < 0 && character < 0) throw new Error(`no piece ${piece}`);
    ids.push(special < 0 ? SPECIAL.length + character : special);
    rest = rest.slice(piece.length);
  }
  return ids;
}

/** The tokenizer.json, with `vocab` pieces: the listed ones, the 256 byte
 *  tokens with `bytes`, and filler pieces up to `vocab`, so every id a
 *  model of that vocabulary writes decodes. Without `bytes` every piece
 *  past the special ones is a text of its own. */
export function tinyTokenizerJson(vocab: number, bytes: boolean): object {
  const byteTokens = Array.from(
    { length: bytes ? 256 : 0 },
    (_, b) => `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`,
  );
  const pieces = [...SPECIAL, ...CHARACTERS, ...byteTokens];
  for (let i = pieces.length; i < vocab; i++) pieces.push(`<filler${i}>`);
  return {
    version: '1.0',
    truncation: null,
    padding: null,
    added_tokens: SPECIAL.map((content, id) => ({
      id,
      content,
      single_word: false,
      lstrip: false,
      rstrip: false,
      normalized: false,
      special: true,
    })),
    normalizer: { type: 'Replace', pattern: { String: ' ' }, content: '▁' },
    pre_tokenizer: {
      type: 'Split',
      pattern: { String: ' ' },
      behavior: 'MergedWithPrevious',
      invert: false,
    },
    post_processor: null,
    decoder: {
      type: 'Sequence',
      decoders: [
        { type: 'Replace', pattern: { String: '▁' }, content: ' ' },
        { type: 'ByteFallback' },
        { type: 'Fuse' },
      ],
    },
    model: {
      type: 'BPE',
      dropout: null,
      unk_token: '<unk>',
      continuing_subword_prefix: null,
      end_of_word_suffix: null,
      fuse_unk: true,
      byte_fallback: true,
      ignore_merges: false,
      vocab: Object.fromEntries(pieces.map((piece, id) => [piece, id])),
      merges: [],
    },
  };
}
