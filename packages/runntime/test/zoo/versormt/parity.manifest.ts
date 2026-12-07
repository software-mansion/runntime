/** Parity manifest of versorMT-EU10: the reference repository's PyTorch
 *  model in f32, 30 sentences written for the test as inputs. F32 and F16
 *  load the hosted file of `models`; INT8 loads the file its tools/parity
 *  script writes into the references folder, as no int8 file is hosted. */
import { models } from '../../../src/zoo/models.ts';
import {
  COSINE_WITHIN_F16_NOISE,
  COSINE_WITHIN_NOISE,
  WITHIN_NOISE,
  type ParityManifest,
} from '../../parity/manifest.ts';

const DEFAULTS = 'methodology default';
const { F16, F32 } = models.translation.VERSORMT.EU10;
/** The files under the references folder. */
const WEIGHTS = 'versormt-eu10/weights';

/** Level A for an f16 model: within three times the f16 noise in error, at
 *  most cos >= 0.999. Level B: the translations within 5 chrF points of the
 *  reference's own. */
const HALF_THRESHOLDS = {
  encoderCosineDistance: COSINE_WITHIN_F16_NOISE,
  logitsCosineDistance: COSINE_WITHIN_F16_NOISE,
  chrfDistance: {
    value: 5,
    source:
      'about one sentence in ten taking the other side of a near-tie: one different word costs a 30-sentence set about 0.5 chrF points',
  },
} as const;

/** Why the int8 file misses the f16 thresholds. */
const INT8_ISSUE =
  'int8 rounding of the encoder and attention weights moves the encoder output (1 − cos 6e-3) and the logits (1 − cos 5e-5), and flips a third of the translations; on the 6 bench sentences, PyTorch with the same int8 weights translates exactly as runntime does';

export const VERSORMT_PARITY = {
  family: 'versormt-eu10',
  reference: {
    repo: 'software-mansion/versorMT-EU10',
    revision: '40dde5e34698a3fc7637216a125aab4369c95775',
    dtype: 'f32',
  },
  inputs: {
    source:
      'written for this test, runntime_parity.versormt SENTENCES: three statements per language, each into another language',
    license: 'MIT',
    count: 30,
  },
  // Sentences with saved encoder output and step logits, and how the int8
  // file was quantized.
  settings: {
    teacherForced: 8,
    int8: '--bits 8 --f16 --exclude *.ff.experts.* --exclude *.router.*',
  },
  variants: [
    {
      name: 'F32',
      config: F32,
      thresholds: {
        // Level A: within three times the reference noise in error.
        encoderCosineDistance: COSINE_WITHIN_NOISE,
        encoderError: WITHIN_NOISE,
        logitsCosineDistance: COSINE_WITHIN_NOISE,
        logitsError: WITHIN_NOISE,
        // Level B: the same token at every teacher-forced step, and the same
        // beam-search translation of every sentence.
        tokenMismatches: { value: 0, source: DEFAULTS },
        translationMismatches: { value: 0, source: DEFAULTS },
      },
      // A step where the reference scores two tokens closer than this is a
      // near-tie.
      margins: {
        logitGap: {
          value: 3,
          timesNoise: true,
          source: 'three times the logit gap noise in meta.json',
        },
      },
    },
    {
      name: 'F16',
      config: F16,
      thresholds: HALF_THRESHOLDS,
    },
    {
      // Every Linear in int8 but the experts and the router, f16 math.
      name: 'INT8',
      config: { modelPath: `${WEIGHTS}/model.int8.safetensors`, dtype: 'f16' },
      thresholds: {
        ...HALF_THRESHOLDS,
        encoderCosineDistance: { ...HALF_THRESHOLDS.encoderCosineDistance, knownIssue: INT8_ISSUE },
        logitsCosineDistance: { ...HALF_THRESHOLDS.logitsCosineDistance, knownIssue: INT8_ISSUE },
        chrfDistance: { ...HALF_THRESHOLDS.chrfDistance, knownIssue: INT8_ISSUE },
      },
    },
  ],
} as const satisfies ParityManifest;
