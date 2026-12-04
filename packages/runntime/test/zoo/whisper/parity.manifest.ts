/** Parity manifests of Whisper tiny, base and small, one per weight file:
 *  transformers in f32 as the reference, English speech from LibriSpeech, a
 *  silent clip and German, Spanish, French, Portuguese, Polish and Italian
 *  speech from Multilingual LibriSpeech as inputs. The two clips longer than
 *  30 s are held to the text of the reference's long-form generation only.
 *  The f16 file is held to the released weights. The int8 file is held to
 *  transformers on its own weights for level A and the tokens, and to the
 *  released model's text for the word error rate. */
import { models } from '../../../src/zoo/models.ts';
import type { SpeechToTextModel } from '../../../src/zoo/tasks/audio/speechToText.ts';
import {
  COSINE_WITHIN_F16_NOISE,
  type ModelConfig,
  type ParityManifest,
  type ParityVariant,
  type Threshold,
} from '../../parity/manifest.ts';

type Config = ModelConfig & SpeechToTextModel;

/** A variant in f16 math, with a word error rate at most `werDelta` above
 *  the released model's. */
const half = (name: string, config: Config, werDelta: Threshold) =>
  ({
    name,
    config,
    thresholds: {
      // Level A: within three times the f16 noise in error, at most the
      // methodology's 1e-3.
      encoderCosineDistance: COSINE_WITHIN_F16_NOISE,
      logitsCosineDistance: COSINE_WITHIN_F16_NOISE,
      // Level B: the same token on >= 99% of the steps, teacher forced, and
      // the word error rate.
      tokenMismatches: { value: 0.01, source: 'methodology default for top-1 agreement' },
      werDelta,
    },
    // A step where the reference scores two tokens closer than this is a
    // near-tie.
    margins: {
      logitGap: {
        value: 3,
        timesNoise: 'f16',
        source: 'three times the f16 logit gap noise in meta.json',
      },
    },
  }) as const satisfies ParityVariant<Config>;

const { TINY, BASE, SMALL } = models.speechToText.WHISPER;

/** The files of each size, and the revision of openai/whisper-<size>. */
const SIZES = {
  tiny: { files: TINY, revision: '169d4a4341b33bc18d8881c4b69c2e104e1cc0af' },
  base: { files: BASE, revision: 'e37978b90ca9030d5170a5c07aadb050351a65bb' },
  small: { files: SMALL, revision: '973afd24965f72e36ca33b3055d56a652f456b4d' },
} as const;
type Size = keyof typeof SIZES;

const manifest = <S extends Readonly<Record<string, string | number>>>(
  family: string,
  size: Size,
  settings: S,
  variant: ParityVariant<Config>,
) =>
  ({
    family,
    reference: { repo: `openai/whisper-${size}`, revision: SIZES[size].revision, dtype: 'f32' },
    inputs: {
      source:
        'LibriSpeech test-clean (Panayotov et al., 2015), openslr/librispeech_asr at 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1: for each of the first 12 speakers, the first clip of at most 30 s; the longest clip of at most 30 s; the longest clip; the first clips of the first chapter joined until they are 60 s long. Multilingual LibriSpeech test (Pratap et al., 2020), facebook/multilingual_librispeech at 2e83e61823b4c47dcbcb1980bb88601274127609: for each of the first 4 speakers of German, Spanish, French, Portuguese, Polish and Italian, the first clip of at most 30 s. And 1 s of silence',
      license: 'CC BY 4.0',
      count: 40,
    },
    // The longest clip runntime transcribes in one piece, and the languages
    // of the clips.
    settings: { maxSeconds: 30, languages: 'en de es fr pt pl it', ...settings },
    variants: [variant],
  }) as const satisfies ParityManifest<Config>;

/** The manifest of the f16 file of `size`. */
const f16 = (size: Size) =>
  manifest(
    `whisper-${size}`,
    size,
    {},
    half('F16', SIZES[size].files.F16, { value: 0.005, source: 'methodology default' }),
  );

/** The manifest of the int8 file of `size`, which DEFAULT loads too.
 *  `hosted` is the revision of software-mansion/runntime-whisper the
 *  reference read its weights from. */
const int8 = (size: Size, hosted: string) =>
  manifest(
    `whisper-${size}-int8`,
    size,
    { hosted },
    half('INT8', SIZES[size].files.INT8, {
      value: 0.015,
      source: 'methodology default for int8',
    }),
  );

export const WHISPER_TINY_PARITY = f16('tiny');
export const WHISPER_TINY_INT8_PARITY = int8('tiny', '50c213cf94fa6587aabdb8b32c725f45aa1a5c7c');
export const WHISPER_BASE_PARITY = f16('base');
export const WHISPER_BASE_INT8_PARITY = int8('base', '50c213cf94fa6587aabdb8b32c725f45aa1a5c7c');
export const WHISPER_SMALL_PARITY = f16('small');
export const WHISPER_SMALL_INT8_PARITY = int8('small', '3cf0eabd47ba01423f771119f768a68f20578b19');
