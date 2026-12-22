/** A small Gemma 4 for the tests: two rounds of four sliding layers and a
 *  full one, the second round on shared keys and values. */
import type { Gemma4Config } from '../../../src/zoo/gemma4/config.ts';

/** Its vocabulary is the tiny tokenizer's 512 pieces, and its sliding
 *  window of 8 is shorter than a chat prompt. */
export const TINY: Gemma4Config = {
  vocab: 512,
  hidden: 64,
  ffn: 128,
  layers: 10,
  heads: 4,
  pleDim: 16,
  eps: 1e-6,
  slidingWindow: 8,
  layerTypes: Array.from({ length: 10 }, (_, i) => (i % 5 === 4 ? 'full' : 'sliding')),
  attention: {
    sliding: { headDim: 16, theta: 10000, rotary: 1 },
    full: { headDim: 32, theta: 1000000, rotary: 0.25 },
  },
  kvSharedLayers: 5,
  maxPositions: 64,
};
