/** Parity manifest of Gemma 4 E2B: Google's quantization-aware trained
 *  checkpoint in PyTorch, its layers in f32, on ten chats written for the
 *  test. The hosted int4 file is that checkpoint on its own int4 grid. */
import { models } from '../../../src/zoo/models.ts';
import type { ParityManifest } from '../../parity/manifest.ts';

const { INT4 } = models.textGeneration.GEMMA_4.E2B;

/** The reference in f64 does not fit in memory, so no gate counts in its
 *  noise. */
const COSINE = {
  value: 1e-3,
  source: "the methodology's 1e-3: the reference has no f64 run to take a noise from",
} as const;
const EVERY_ONE = {
  value: 0,
  source: 'no miss: stricter than the methodology default of 0.01 for top-1 agreement',
} as const;

const THRESHOLDS = {
  // Level A: the hidden state the first token comes from, and the one of
  // every step fed the reference's own answer.
  hiddenCosineDistance: COSINE,
  stepHiddenCosineDistance: COSINE,
  // Level B: the token after the prompt, the token of every such step, and
  // the answer createTextGenerator gives.
  firstTokenMismatches: EVERY_ONE,
  tokenMismatches: EVERY_ONE,
  textMismatches: EVERY_ONE,
} as const;

/** A step where the reference scores two tokens closer than this is a
 *  near-tie. */
const MARGINS = {
  logitGap: {
    value: 0.15,
    source:
      'half a percent of 30, the size the model caps its logits at, on the scores before the cap',
  },
} as const;

export const GEMMA4_E2B_PARITY = {
  family: 'gemma4-e2b',
  reference: {
    repo: 'google/gemma-4-E2B-it-qat-q4_0-unquantized',
    revision: '6befbaca7398925921802abd1f277b495b78b738',
    dtype: 'f32',
  },
  inputs: {
    source:
      'written for this test, runntime_parity.gemma4 CHATS: single questions, one past the sliding window, one with a system message and one of three turns',
    license: 'MIT',
    count: 10,
  },
  // Most tokens of each greedy answer, and the scores saved of each step.
  settings: { newTokens: 16, topK: 20 },
  variants: [
    // DEFAULT loads the same file, in f16 where the device has it.
    { name: 'INT4', config: { ...INT4, dtype: 'f16' }, thresholds: THRESHOLDS, margins: MARGINS },
    {
      name: 'INT4 in f32',
      config: { ...INT4, dtype: 'f32' },
      thresholds: THRESHOLDS,
      margins: MARGINS,
    },
  ],
} as const satisfies ParityManifest;
