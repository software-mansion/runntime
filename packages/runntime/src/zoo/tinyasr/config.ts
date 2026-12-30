/** TinyASR's architecture config: the runtime_config of a pack's config.json
 *  in TelegramMessenger/TinyASR. One pack is one checkpoint, for a few
 *  languages that share an encoder and have output tokens of their own. */

/** One stack of encoder layers, which share a width and a frame rate. */
export interface ZipformerStackConfig {
  readonly layers: number;
  readonly dim: number;
  /** Frames of the stack's input per frame its layers see. */
  readonly downsampling: number;
  /** Width of the second feed-forward. The first is 3/4 of it, the third 5/4. */
  readonly feedForward: number;
  readonly heads: number;
  /** Taps of the centred depthwise convs. */
  readonly convKernel: number;
}

/** The sizes of one TinyASR checkpoint. */
export interface TinyAsrConfig {
  readonly stacks: readonly ZipformerStackConfig[];
  /** Mel bands per frame. */
  readonly melBins: number;
  /** Channels of the four convs in front of the encoder. */
  readonly embedChannels: readonly [number, number, number];
  /** Per attention head. */
  readonly queryDim: number;
  readonly positionDim: number;
  readonly valueDim: number;
  /** Width of the sinusoidal rows a layer makes its distance scores from. */
  readonly positionFeatures: number;
  /** Width of the decoder and of the joiner. */
  readonly decoderDim: number;
  /** Rows of the language table in the checkpoint, one per language and the
   *  rest unused. */
  readonly languageRows: number;
  /** The languages, in the order of their token blocks and their rows. */
  readonly languages: readonly string[];
  /** Tokens every language uses, ids 0 up: blank and punctuation. */
  readonly sharedTokens: number;
  /** Tokens of each language, one block after another past the shared ones. */
  readonly languageTokens: number;
}

const stack = (
  layers: number,
  dim: number,
  downsampling: number,
  feedForward: number,
  heads: number,
  convKernel: number,
): ZipformerStackConfig => ({ layers, dim, downsampling, feedForward, heads, convKernel });

/** The `en-es-it-pt` pack: English, Spanish, Italian and Portuguese. */
export const TINYASR_EN_ES_IT_PT = {
  stacks: [
    stack(2, 192, 1, 512, 4, 31),
    stack(2, 256, 2, 768, 4, 31),
    stack(3, 384, 4, 1024, 4, 15),
    stack(3, 512, 8, 1536, 8, 15),
    stack(3, 384, 4, 1024, 4, 15),
    stack(2, 256, 2, 768, 4, 31),
  ],
  melBins: 80,
  embedChannels: [8, 32, 128],
  queryDim: 32,
  positionDim: 4,
  valueDim: 12,
  positionFeatures: 48,
  decoderDim: 512,
  languageRows: 16,
  languages: ['en', 'es', 'it', 'pt'],
  sharedTokens: 32,
  languageTokens: 1024,
} as const satisfies TinyAsrConfig;

/** A language the `en-es-it-pt` pack transcribes. */
export type TinyAsrLanguage = (typeof TINYASR_EN_ES_IT_PT.languages)[number];

/** The token that writes nothing and moves one frame on. */
export const BLANK = 0;

/** All tokens of the checkpoint. */
export const vocabOf = (cfg: TinyAsrConfig): number =>
  cfg.sharedTokens + cfg.languages.length * cfg.languageTokens;
