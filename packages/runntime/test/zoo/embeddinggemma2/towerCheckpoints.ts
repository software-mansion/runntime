/** Small vision and audio tower configs and zero checkpoints with the
 *  tensor names of the hosted file, for the tower load tests. */
import {
  EMBEDDINGGEMMA2_AUDIO,
  EMBEDDINGGEMMA2_VISION,
  type EmbeddingGemma2AudioConfig,
  type EmbeddingGemma2VisionConfig,
} from '../../../src/zoo/embeddinggemma2/config.ts';
import { EmbeddingGemma2AudioModel } from '../../../src/zoo/embeddinggemma2/audioModel.ts';
import { EmbeddingGemma2VisionModel } from '../../../src/zoo/embeddinggemma2/visionModel.ts';
import { zeroCheckpoint } from '../chunkedLoad.ts';

export const VISION: EmbeddingGemma2VisionConfig = {
  ...EMBEDDINGGEMMA2_VISION,
  hidden: 16,
  ffn: 32,
  layers: 2,
  heads: 2,
  headDim: 8,
  patch: 2,
  positions: 8,
};

export const AUDIO: EmbeddingGemma2AudioConfig = {
  ...EMBEDDINGGEMMA2_AUDIO,
  hidden: 16,
  ffn: 32,
  layers: 2,
  heads: 2,
  headDim: 8,
  mels: 16,
  convChannels: [4, 4],
  window: 4,
  convKernel: 3,
  outputDim: 16,
};

/** A zero checkpoint the vision tower of `cfg` loads, its position table
 *  [2, positions, hidden] as the file stores it. */
export function visionFile(cfg: EmbeddingGemma2VisionConfig = VISION): Uint8Array {
  const table = 'vision_tower.patch_embedder.position_embedding_table';
  return zeroCheckpoint(new EmbeddingGemma2VisionModel(cfg), [table], {
    [table]: [2, cfg.positions, cfg.hidden],
  });
}

/** A zero checkpoint the audio tower of `cfg` loads. */
export function audioFile(cfg: EmbeddingGemma2AudioConfig = AUDIO): Uint8Array {
  return zeroCheckpoint(new EmbeddingGemma2AudioModel(cfg), [], {});
}
