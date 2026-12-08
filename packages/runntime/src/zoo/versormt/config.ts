/** versorMT's config.json: the languages, sizes and decoding settings. */

import { checkpointMismatch } from '../errors.ts';

export interface VersorMTConfig {
  /** Language codes; a language is its index here, not a token. */
  languages: string[];
  vocabSize: number;
  /** Width of the token embeddings, before src_proj. */
  embeddingDim: number;
  dModel: number;
  heads: number;
  encoderLayers: number;
  /** How many times the encoder layers run, in order, as one stack. */
  encoderLoops: number;
  encoderFf: number;
  decoderLayers: number;
  moe: { shared: number; expert: number; experts: number };
  /** Rows of the output table that come from head_extra, not the embeddings. */
  emptyRows: number[];
  /** Source and output length cap, in tokens. */
  maxLength: number;
  bos: number;
  eos: number;
  unk: number;
  beam: number;
  noRepeatNgram: number;
  lengthPenaltyAlpha: number;
}

/** Reads config.json. Throws CHECKPOINT_MISMATCH on a missing or non-numeric
 *  field. */
export function parseConfig(json: unknown): VersorMTConfig {
  const where = 'versorMT config.json';
  const obj = (v: unknown, name: string): Record<string, unknown> => {
    if (typeof v !== 'object' || v === null) throw checkpointMismatch(where, `'${name}' missing`);
    return v as Record<string, unknown>;
  };
  const num = (o: Record<string, unknown>, key: string): number => {
    const v = o[key];
    if (typeof v !== 'number') throw checkpointMismatch(where, `'${key}' is not a number`);
    return v;
  };
  const c = obj(json, 'root');
  const moe = obj(c['decoder_moe'], 'decoder_moe');
  const special = obj(c['special_tokens'], 'special_tokens');
  const decoding = obj(c['decoding'], 'decoding');
  const languages = c['languages'];
  const emptyRows = c['empty_rows'];
  if (!Array.isArray(languages) || !languages.every((l) => typeof l === 'string')) {
    throw checkpointMismatch(where, "'languages' is not a list of codes");
  }
  if (!Array.isArray(emptyRows) || !emptyRows.every((r) => Number.isInteger(r))) {
    throw checkpointMismatch(where, "'empty_rows' is not a list of rows");
  }
  return {
    languages,
    vocabSize: num(c, 'vocab_size'),
    embeddingDim: num(c, 'embedding_dim'),
    dModel: num(c, 'd_model'),
    heads: num(c, 'heads'),
    encoderLayers: num(c, 'encoder_layers'),
    encoderLoops: num(c, 'encoder_loops'),
    encoderFf: num(c, 'encoder_ff'),
    decoderLayers: num(c, 'decoder_layers'),
    moe: { shared: num(moe, 'shared'), expert: num(moe, 'expert'), experts: num(moe, 'experts') },
    emptyRows,
    maxLength: num(c, 'max_length'),
    bos: num(special, 'bos'),
    eos: num(special, 'eos'),
    unk: num(special, 'unk'),
    beam: num(decoding, 'beam'),
    noRepeatNgram: num(decoding, 'no_repeat_ngram'),
    lengthPenaltyAlpha: num(decoding, 'length_penalty_alpha'),
  };
}
