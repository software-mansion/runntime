/** A versorMT small enough for tests: one layer each side, width 16 and an
 *  8-token vocabulary. */
import type { VersorMTConfig } from '../../../src/zoo/versormt/config.ts';

export const TINY_CONFIG: VersorMTConfig = {
  languages: ['de', 'en'],
  vocabSize: 8,
  embeddingDim: 4,
  dModel: 16,
  heads: 2,
  encoderLayers: 1,
  encoderLoops: 1,
  encoderFf: 16,
  decoderLayers: 1,
  moe: { shared: 16, expert: 16, experts: 3 },
  // Out of order, so a test sees which row of head_extra goes where.
  emptyRows: [5, 2],
  maxLength: 4,
  bos: 1,
  eos: 2,
  unk: 0,
  beam: 1,
  noRepeatNgram: 3,
  lengthPenaltyAlpha: 0.6,
};
