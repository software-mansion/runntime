/** TinyASR cut to three small stacks, two languages and 20 tokens. */
import type { TinyAsrConfig } from '../../../src/zoo/tinyasr/config.ts';

export const TINY_TINYASR = {
  stacks: [
    { layers: 1, dim: 8, downsampling: 1, feedForward: 16, heads: 2, convKernel: 5 },
    { layers: 2, dim: 16, downsampling: 4, feedForward: 8, heads: 4, convKernel: 3 },
    { layers: 1, dim: 12, downsampling: 2, feedForward: 8, heads: 2, convKernel: 3 },
  ],
  melBins: 80,
  embedChannels: [4, 4, 8],
  queryDim: 4,
  positionDim: 4,
  valueDim: 4,
  positionFeatures: 8,
  decoderDim: 16,
  languageRows: 4,
  languages: ['en', 'es'],
  sharedTokens: 4,
  languageTokens: 8,
} as const satisfies TinyAsrConfig;
