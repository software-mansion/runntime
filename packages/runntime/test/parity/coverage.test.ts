/** Every entry in `models` has a parity manifest, with inputs and
 *  thresholds. Runs without a GPU, so CI holds a new model to it. */
import { describe, expect, it } from 'vitest';
import { BLAZEFACE_PARITY } from '../zoo/blazeface/parity.manifest.ts';
import { DEPTHART_B_PARITY, DEPTHART_S_PARITY } from '../zoo/depthart/parity.manifest.ts';
import { EMBEDDINGGEMMA2_PARITY } from '../zoo/embeddinggemma2/parity.manifest.ts';
import { FACE_LANDMARKER_PARITY } from '../zoo/face-landmarker/parity.manifest.ts';
import { HANDS_LANDMARKS_PARITY, HANDS_PALM_PARITY } from '../zoo/hands/parity.manifest.ts';
import { MINILM_PARITY } from '../zoo/minilm/parity.manifest.ts';
import { MOBILENETV4_PARITY } from '../zoo/mobilenetv4/parity.manifest.ts';
import { MOONSHINE_STREAMING_TINY_PARITY } from '../zoo/moonshine-streaming/parity.manifest.ts';
import { MOONSHINE_BASE_PARITY, MOONSHINE_TINY_PARITY } from '../zoo/moonshine/parity.manifest.ts';
import { PRIVACY_FILTER_PARITY } from '../zoo/privacy-filter/parity.manifest.ts';
import {
  REVERB_FP16_PARITY,
  REVERB_FP32_PARITY,
  REVERB_INT4_PARITY,
  REVERB_INT8_PARITY,
} from '../zoo/reverb/parity.manifest.ts';
import { VERSORMT_PARITY } from '../zoo/versormt/parity.manifest.ts';
import {
  WHISPER_BASE_INT8_PARITY,
  WHISPER_BASE_PARITY,
  WHISPER_SMALL_INT8_PARITY,
  WHISPER_SMALL_PARITY,
  WHISPER_TINY_INT8_PARITY,
  WHISPER_TINY_PARITY,
} from '../zoo/whisper/parity.manifest.ts';
import {
  YOLO26_POSE_M_PARITY,
  YOLO26_POSE_N_PARITY,
  YOLO26_POSE_S_PARITY,
} from '../zoo/yolo26-pose/parity.manifest.ts';
import {
  YOLO26_SEG_M_PARITY,
  YOLO26_SEG_N_PARITY,
  YOLO26_SEG_S_PARITY,
} from '../zoo/yolo26-seg/parity.manifest.ts';
import {
  YOLO26_M_PARITY,
  YOLO26_N_PARITY,
  YOLO26_S_PARITY,
} from '../zoo/yolo26/parity.manifest.ts';
import { covers, modelEntries, type ParityManifest } from './manifest.ts';

const MANIFESTS: readonly ParityManifest[] = [
  BLAZEFACE_PARITY,
  DEPTHART_S_PARITY,
  DEPTHART_B_PARITY,
  EMBEDDINGGEMMA2_PARITY,
  FACE_LANDMARKER_PARITY,
  HANDS_PALM_PARITY,
  HANDS_LANDMARKS_PARITY,
  MINILM_PARITY,
  MOBILENETV4_PARITY,
  MOONSHINE_TINY_PARITY,
  MOONSHINE_BASE_PARITY,
  MOONSHINE_STREAMING_TINY_PARITY,
  PRIVACY_FILTER_PARITY,
  REVERB_FP32_PARITY,
  REVERB_FP16_PARITY,
  REVERB_INT8_PARITY,
  REVERB_INT4_PARITY,
  VERSORMT_PARITY,
  WHISPER_TINY_PARITY,
  WHISPER_TINY_INT8_PARITY,
  WHISPER_BASE_PARITY,
  WHISPER_BASE_INT8_PARITY,
  WHISPER_SMALL_PARITY,
  WHISPER_SMALL_INT8_PARITY,
  YOLO26_N_PARITY,
  YOLO26_S_PARITY,
  YOLO26_M_PARITY,
  YOLO26_SEG_N_PARITY,
  YOLO26_SEG_S_PARITY,
  YOLO26_SEG_M_PARITY,
  YOLO26_POSE_N_PARITY,
  YOLO26_POSE_S_PARITY,
  YOLO26_POSE_M_PARITY,
];

const variants = MANIFESTS.flatMap((manifest) => manifest.variants);

describe('parity coverage', () => {
  it.each(modelEntries())('%s has a parity variant', (_name, entry) => {
    expect(variants.some((variant) => covers(variant.config, entry))).toBe(true);
  });

  it.each(MANIFESTS)(
    '$family has a pinned reference, 10 to 50 inputs and thresholds',
    (manifest) => {
      expect(manifest.reference.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(manifest.inputs.count).toBeGreaterThanOrEqual(10);
      expect(manifest.inputs.count).toBeLessThanOrEqual(50);
      expect(manifest.inputs.license).not.toBe('');
      for (const { thresholds, margins = {} } of manifest.variants) {
        expect(Object.keys(thresholds)).not.toHaveLength(0);
        for (const { source } of Object.values(thresholds)) expect(source).not.toBe('');
        for (const { source } of Object.values(margins)) expect(source).not.toBe('');
      }
    },
  );
});
