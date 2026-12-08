/** versorMT tokenizer: the SentencePiece unigram model shared by all ten
 *  languages, as a Hugging Face tokenizer.json run by tokenizers.js. */

import { Tokenizer } from '@huggingface/tokenizers';
import { checkpointMismatch } from '../errors.ts';
import type { VersorMTConfig } from './config.ts';

export interface VersorMTTokenizer {
  /** Ids of the text, without <s> or </s>. */
  encode(text: string): number[];
  /** Text of the ids. */
  decode(ids: number[]): string;
}

const isUnigramTokenizerJson = (json: unknown): json is object =>
  typeof json === 'object' &&
  json !== null &&
  'model' in json &&
  typeof json.model === 'object' &&
  json.model !== null &&
  'type' in json.model &&
  json.model.type === 'Unigram';

/** Builds the tokenizer from versorMT's tokenizer.json. Throws
 *  CHECKPOINT_MISMATCH for any other file. */
export function createVersorMTTokenizer(json: unknown, cfg: VersorMTConfig): VersorMTTokenizer {
  const bad = (why: string) => checkpointMismatch('versorMT tokenizer', why);
  if (!isUnigramTokenizerJson(json)) throw bad('expected a Unigram tokenizer.json');
  const tokenizer = new Tokenizer(json, {});
  if (
    tokenizer.token_to_id('<unk>') !== cfg.unk ||
    tokenizer.token_to_id('<s>') !== cfg.bos ||
    tokenizer.token_to_id('</s>') !== cfg.eos
  ) {
    throw bad("special token ids do not match the model's config.json");
  }
  return {
    encode: (text) => tokenizer.encode(text, { add_special_tokens: false }).ids,
    // SentencePiece keeps the text as written, French "sel ?" included.
    // tokenizers.js throws on no ids; a translation can be empty.
    decode: (ids) =>
      ids.length === 0
        ? ''
        : tokenizer.decode(ids, { skip_special_tokens: true, clean_up_tokenization_spaces: false }),
  };
}
