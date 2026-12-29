/** Token ids to text, from a pack's tokens.json: a list of pieces, where "▁"
 *  starts a word and any other piece continues the one before it. */

import { RunntimeError } from '../../core/internal.ts';

const WORD_START = '▁';
/** The id later packs use for the end of an utterance, which the reference
 *  never writes in any pack. */
const END_OF_UTTERANCE = 12;

export interface TinyAsrTokenizer {
  decode(ids: readonly number[]): string;
}

/** Throws CHECKPOINT_MISMATCH unless `json` is a list of `vocab` pieces. */
export function createTinyAsrTokenizer(json: unknown, vocab: number): TinyAsrTokenizer {
  const isPieces = (value: unknown): value is string[] =>
    Array.isArray(value) && value.length === vocab && value.every((p) => typeof p === 'string');
  if (!isPieces(json)) {
    throw new RunntimeError(
      'CHECKPOINT_MISMATCH',
      `tinyasr tokenizer: expected a tokens.json with a list of ${vocab} pieces`,
    );
  }
  return {
    decode: (ids) =>
      ids
        .filter((id) => id !== END_OF_UTTERANCE)
        .map((id) => json[id]!)
        .join('')
        .split(WORD_START)
        .filter((word) => word.length > 0)
        .join(' '),
  };
}
