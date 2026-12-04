/** Whisper architecture config and the special token ids the decoder prompt
 *  and the suppression lists use, as in the config.json and
 *  generation_config.json of openai/whisper-tiny, -base and -small. */

import type { LazyStateDict } from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';

/** The sizes of one Whisper checkpoint. */
export interface WhisperConfig {
  readonly dModel: number;
  readonly ffn: number;
  readonly encLayers: number;
  readonly decLayers: number;
  readonly heads: number;
  readonly headDim: number;
  readonly melBins: number;
  /** Encoder frames per 30 s window. */
  readonly encPositions: number;
  /** Decoder positions, prompt included. */
  readonly decPositions: number;
  readonly vocab: number;
}

/** The fields openai/whisper-tiny, -base and -small agree on. */
const SHARED = { headDim: 64, melBins: 80, encPositions: 1500, decPositions: 448, vocab: 51865 };

/** openai/whisper-tiny. */
export const WHISPER_TINY: WhisperConfig = Object.freeze({
  ...SHARED,
  dModel: 384,
  ffn: 1536,
  encLayers: 4,
  decLayers: 4,
  heads: 6,
});

/** openai/whisper-base. */
export const WHISPER_BASE: WhisperConfig = Object.freeze({
  ...SHARED,
  dModel: 512,
  ffn: 2048,
  encLayers: 6,
  decLayers: 6,
  heads: 8,
});

/** openai/whisper-small. */
export const WHISPER_SMALL: WhisperConfig = Object.freeze({
  ...SHARED,
  dModel: 768,
  ffn: 3072,
  encLayers: 12,
  decLayers: 12,
  heads: 12,
});

/** <|startoftranscript|>, the first token of the decoder prompt. */
export const START_OF_TRANSCRIPT = 50258;
/** <|endoftext|>, which ends a transcript. */
export const END_OF_TEXT = 50257;
/** <|transcribe|>, the task token. */
export const TRANSCRIBE = 50359;
/** <|notimestamps|>: the decoder emits text tokens only. */
export const NO_TIMESTAMPS = 50363;

/** The language token of each language the model transcribes, by the code in
 *  the token, <|en|> for `en`. */
export const LANGUAGE_TOKENS = {
  en: 50259,
  zh: 50260,
  de: 50261,
  es: 50262,
  ru: 50263,
  ko: 50264,
  fr: 50265,
  ja: 50266,
  pt: 50267,
  tr: 50268,
  pl: 50269,
  ca: 50270,
  nl: 50271,
  ar: 50272,
  sv: 50273,
  it: 50274,
  id: 50275,
  hi: 50276,
  fi: 50277,
  vi: 50278,
  he: 50279,
  uk: 50280,
  el: 50281,
  ms: 50282,
  cs: 50283,
  ro: 50284,
  da: 50285,
  hu: 50286,
  ta: 50287,
  no: 50288,
  th: 50289,
  ur: 50290,
  hr: 50291,
  bg: 50292,
  lt: 50293,
  la: 50294,
  mi: 50295,
  ml: 50296,
  cy: 50297,
  sk: 50298,
  te: 50299,
  fa: 50300,
  lv: 50301,
  bn: 50302,
  sr: 50303,
  az: 50304,
  sl: 50305,
  kn: 50306,
  et: 50307,
  mk: 50308,
  br: 50309,
  eu: 50310,
  is: 50311,
  hy: 50312,
  ne: 50313,
  mn: 50314,
  bs: 50315,
  kk: 50316,
  sq: 50317,
  sw: 50318,
  gl: 50319,
  mr: 50320,
  pa: 50321,
  si: 50322,
  km: 50323,
  sn: 50324,
  yo: 50325,
  so: 50326,
  af: 50327,
  oc: 50328,
  ka: 50329,
  be: 50330,
  tg: 50331,
  sd: 50332,
  gu: 50333,
  am: 50334,
  yi: 50335,
  lo: 50336,
  uz: 50337,
  fo: 50338,
  ht: 50339,
  ps: 50340,
  tk: 50341,
  nn: 50342,
  mt: 50343,
  sa: 50344,
  lb: 50345,
  my: 50346,
  bo: 50347,
  tl: 50348,
  mg: 50349,
  as: 50350,
  tt: 50351,
  haw: 50352,
  ln: 50353,
  ha: 50354,
  ba: 50355,
  jw: 50356,
  su: 50357,
} as const;

/** A language the model transcribes, as the code in its token. */
export type WhisperLanguage = keyof typeof LANGUAGE_TOKENS;

/** Ids the model never emits, generation_config's suppress_tokens. */
export const SUPPRESS_TOKENS: readonly number[] = [
  1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359, 503,
  522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536,
  3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331, 12562,
  13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075, 21675, 22520, 26130, 26161,
  26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425, 49870, 50254, 50258, 50358, 50359,
  50360, 50361, 50362,
];

/** Ids suppressed only as the first generated token, begin_suppress_tokens:
 *  a bare space and an empty transcript. */
export const BEGIN_SUPPRESS_TOKENS: readonly number[] = [220, END_OF_TEXT];

/** The preset whose width matches the checkpoint's token embedding. */
export function presetFromStateDict(sd: LazyStateDict): WhisperConfig {
  const embedding = sd.tensors.get('model.decoder.embed_tokens.weight');
  if (embedding === undefined) {
    throw checkpointMismatch('whisper weights', 'no token embedding, not a Whisper checkpoint');
  }
  const [vocab, width] = embedding.shape;
  for (const cfg of [WHISPER_TINY, WHISPER_BASE, WHISPER_SMALL]) {
    if (cfg.dModel === width && cfg.vocab === vocab) return cfg;
  }
  throw checkpointMismatch(
    'whisper weights',
    `embedding [${embedding.shape.join(', ')}] matches no known size`,
  );
}
