/** Ready-made model configs: the Hugging Face URLs of the weights and the
 *  tokenizer, plus the options each variant needs. Pass one to a
 *  create<Task>() call, or spread it and change a field.
 *
 *  Every family has a DEFAULT, the smallest download that runs everywhere,
 *  and one entry per hosted precision or size. The files live in the
 *  software-mansion `runntime-*` repos, one per model, laid out as
 *  `<size>/<precision>/model.safetensors` with `tokenizer.json` at the
 *  root where the model has one. Reverb and versorMT load from their own
 *  repos. Whisper small's DEFAULT needs shader-f16, or a device created
 *  with a higher maxStorageBufferBindingSize. Gemma 4 needs such a device
 *  always. */

import type { SpeechToTextModel } from './tasks/audio/speechToText.ts';
import type { TextToSpeechModel } from './tasks/audio/textToSpeech.ts';
import type { ImageClassifierModel } from './tasks/cv/imageClassification.ts';
import type { DepthEstimatorModel } from './tasks/cv/depthEstimation.ts';
import type { InstanceSegmenterModel } from './tasks/cv/instanceSegmentation.ts';
import type { ObjectDetectorModel } from './tasks/cv/objectDetection.ts';
import type { KeypointDetectorModel } from './tasks/cv/keypointDetection.ts';
import type { EmbedderModel } from './tasks/multimodal/embedding.ts';
import type { PrivacyFilterModel } from './tasks/nlp/privacyFilter.ts';
import type { TextGeneratorModel } from './tasks/nlp/textGeneration.ts';
import type { TranslationModel } from './tasks/nlp/translation.ts';

const HUB = 'https://huggingface.co/software-mansion';

/** A hosted model file. `revision` is a branch of the Hub repo: a model whose
 *  file changed layout reads it from the branch of the version that changed
 *  it, so older versions keep loading theirs from main. */
const weights = (repo: string, size: string, precision: string, revision = 'main') =>
  `${HUB}/runntime-${repo}/resolve/${revision}/${size}/${precision}/model.safetensors`;
const tokenizer = (repo: string) => `${HUB}/runntime-${repo}/resolve/main/tokenizer.json`;

/** DEFAULT, F16 and F32 entries of one size of a model that ships both
 *  precisions. DEFAULT is the f16 file with no dtype set: half the download,
 *  and the task runs it in f16 where the device has shader-f16 and in f32
 *  elsewhere. F16 forces f16 math, F32 is the f32 file in f32. */
const precisions = <T extends object>(repo: string, size: string, common: T) => {
  const f16 = { ...common, modelPath: weights(repo, size, 'f16') };
  return {
    DEFAULT: f16,
    F16: { ...f16, dtype: 'f16' as const },
    F32: { ...common, modelPath: weights(repo, size, 'f32'), dtype: 'f32' as const },
  };
};

const MINILM = precisions('all-MiniLM-L6-v2', 'base', {
  tokenizerPath: tokenizer('all-MiniLM-L6-v2'),
} satisfies EmbedderModel);

/** EmbeddingGemma 2 ships the text model and the vision tower as two files
 *  of each precision. */
const embeddingGemma2 = (precision: string) => ({
  modelPath: weights('embeddinggemma-2', 'text', precision),
  visionPath: weights('embeddinggemma-2', 'vision', precision),
  audioPath: weights('embeddinggemma-2', 'audio', precision),
  tokenizerPath: tokenizer('embeddinggemma-2'),
});
const EMBEDDINGGEMMA_2 = {
  DEFAULT: embeddingGemma2('f16'),
  F16: { ...embeddingGemma2('f16'), dtype: 'f16' as const },
  F32: { ...embeddingGemma2('f32'), dtype: 'f32' as const },
} satisfies Record<string, EmbedderModel>;

const MOONSHINE_TINY = precisions('moonshine', 'tiny', {
  arch: 'moonshine',
  tokenizerPath: tokenizer('moonshine'),
} satisfies SpeechToTextModel);
const MOONSHINE_BASE = precisions('moonshine', 'base', {
  arch: 'moonshine',
  tokenizerPath: tokenizer('moonshine'),
} satisfies SpeechToTextModel);
const MOONSHINE_STREAMING_TINY = precisions('moonshine-streaming', 'tiny', {
  arch: 'moonshine-streaming',
  tokenizerPath: tokenizer('moonshine-streaming'),
} satisfies SpeechToTextModel);

/** DEFAULT, INT8 and F16 entries of one size of Whisper, which ships int8
 *  and f16 files. */
const whisper = (size: string) => {
  const file = (precision: string) => ({
    arch: 'whisper' as const,
    modelPath: weights('whisper', size, precision),
    tokenizerPath: tokenizer('whisper'),
  });
  return {
    DEFAULT: file('int8'),
    INT8: file('int8'),
    F16: { ...file('f16'), dtype: 'f16' as const },
  } satisfies Record<string, SpeechToTextModel>;
};
const WHISPER_TINY = whisper('tiny');
const WHISPER_BASE = whisper('base');
const WHISPER_SMALL = whisper('small');

const PRIVACY_FILTER_INT8 = {
  modelPath: weights('privacy-filter', 'base', 'int8g128', 'v0.5.0'),
} satisfies PrivacyFilterModel;

const GEMMA_4_E2B_INT4 = {
  modelPath: weights('gemma-4', 'e2b', 'int4'),
  tokenizerPath: tokenizer('gemma-4'),
} satisfies TextGeneratorModel;

const YOLO26_N = { modelPath: weights('yolo26', 'n', 'f16') } satisfies ObjectDetectorModel;
const YOLO26_S = { modelPath: weights('yolo26', 's', 'f16') } satisfies ObjectDetectorModel;
const YOLO26_M = { modelPath: weights('yolo26', 'm', 'f16') } satisfies ObjectDetectorModel;

const MOBILENETV4_SMALL = {
  modelPath: weights('mobilenetv4', 'small', 'f16'),
} satisfies ImageClassifierModel;

const YOLO26_SEG_N = {
  modelPath: weights('yolo26-seg', 'n', 'f16'),
} satisfies InstanceSegmenterModel;
const YOLO26_SEG_S = {
  modelPath: weights('yolo26-seg', 's', 'f16'),
} satisfies InstanceSegmenterModel;
const YOLO26_SEG_M = {
  modelPath: weights('yolo26-seg', 'm', 'f16'),
} satisfies InstanceSegmenterModel;

const YOLO26_POSE_N = {
  modelPath: weights('yolo26-pose', 'n', 'f16'),
} satisfies KeypointDetectorModel;
const YOLO26_POSE_S = {
  modelPath: weights('yolo26-pose', 's', 'f16'),
} satisfies KeypointDetectorModel;
const YOLO26_POSE_M = {
  modelPath: weights('yolo26-pose', 'm', 'f16'),
} satisfies KeypointDetectorModel;

const REVERB_REPO = `${HUB}/Reverb-TTS/resolve/main/model`;
/** The Higgs Audio v2 tokenizer, Reverb's codec: its int8 encoder and int8
 *  decoder in one file. */
const REVERB_CODEC = `${HUB}/higgs-audio-v2-tokenizer-Reverb/resolve/e0d9ccd2935d7f953764a83b09444dc0677a44a0/combined/safetensors/d8e8/model.safetensors`;
/** Reverb weights in int4 or int8 under runntime/, or f16 or f32 under
 *  safetensors/. */
/** versorMT ships one f32 file; DEFAULT runs it in f16 where the device
 *  has shader-f16. */
const VERSORMT_REPO = `${HUB}/versorMT-EU10/resolve/main`;
const versormt = (dir: 'runntime/int8' | 'safetensors/fp16' | 'safetensors/fp32') =>
  ({
    modelPath: `${VERSORMT_REPO}/model/${dir}/model.safetensors`,
    configPath: `${VERSORMT_REPO}/config.json`,
    tokenizerPath: `${VERSORMT_REPO}/model/tokenizer.json`,
  }) satisfies TranslationModel;
const VERSORMT_EU10_FP16 = versormt('safetensors/fp16');

const reverb = (dir: 'runntime/int4' | 'runntime/int8' | 'safetensors/fp16' | 'safetensors/fp32') =>
  ({
    modelPath: `${REVERB_REPO}/${dir}/model.safetensors`,
    codecPath: REVERB_CODEC,
    tokenizerPath: `${REVERB_REPO}/tokenizer.json`,
  }) satisfies TextToSpeechModel;
const REVERB_INT4 = reverb('runntime/int4');

const DEPTHART_S = { modelPath: weights('depthart', 's', 'f16') } satisfies DepthEstimatorModel;
const DEPTHART_B = { modelPath: weights('depthart', 'b', 'f16') } satisfies DepthEstimatorModel;

export const models = {
  embedding: {
    /** Google's EmbeddingGemma 2: text in 100+ languages and code, images
     *  and video in one 768-dim space, inputs up to 2048 tokens. 270M
     *  parameters in the text model, 170M in the vision tower. */
    EMBEDDINGGEMMA_2: EMBEDDINGGEMMA_2,
    /** all-MiniLM-L6-v2: English text in 384-dim vectors, 22M parameters. */
    ALL_MINILM_L6_V2: MINILM,
  },
  privacyFilter: {
    /** OpenAI's privacy-filter: 1.5B parameters, 50M active per token,
     *  the expert weights in int8, in groups of 128. The one hosted format. */
    PRIVACY_FILTER: { DEFAULT: PRIVACY_FILTER_INT8 },
  },
  textGeneration: {
    /** Google's Gemma 4, a chat model. */
    GEMMA_4: {
      /** The text model of Gemma 4 E2B. The one hosted format is int4 from
       *  Google's quantization-aware trained checkpoint, 2.6 GB. Needs a
       *  device created with a maxStorageBufferBindingSize of 192 MiB or
       *  more. */
      E2B: { DEFAULT: GEMMA_4_E2B_INT4, INT4: GEMMA_4_E2B_INT4 },
    },
  },
  translation: {
    /** versorMT-EU10: German, Greek, English, Spanish, French, Italian,
     *  Dutch, Polish, Portuguese and Romanian, any one into any other. */
    VERSORMT: {
      /** 45M parameters. */
      EU10: {
        /** f16 weights, f16 math where the device has shader-f16. */
        DEFAULT: VERSORMT_EU10_FP16,
        /** f16 weights and f16 math, on a device with shader-f16. 89 MB. */
        F16: { ...VERSORMT_EU10_FP16, dtype: 'f16' as const },
        /** f32 weights and f32 math. 179 MB. */
        F32: { ...versormt('safetensors/fp32'), dtype: 'f32' as const },
        /** int8 weights. 69 MB. */
        INT8: versormt('runntime/int8'),
      },
    },
  },
  speechToText: {
    /** English. */
    MOONSHINE: {
      /** 27M parameters. */
      TINY: MOONSHINE_TINY,
      /** 61M parameters. More accurate, slower. */
      BASE: MOONSHINE_BASE,
    },
    /** English, the streaming family. */
    MOONSHINE_STREAMING: {
      /** 34M parameters. */
      TINY: MOONSHINE_STREAMING_TINY,
    },
    /** OpenAI's Whisper: 99 languages. */
    WHISPER: {
      /** 39M parameters. DEFAULT is the int8 file, 60 MB; F16 is 76 MB. */
      TINY: WHISPER_TINY,
      /** 74M parameters. DEFAULT is the int8 file, 103 MB; F16 is 145 MB. */
      BASE: WHISPER_BASE,
      /** 244M parameters. DEFAULT is the int8 file, 296 MB; F16 is 484 MB. */
      SMALL: WHISPER_SMALL,
    },
  },
  textToSpeech: {
    /** Reverb: voice cloning from a reference clip in 7 languages, 297M
     *  parameters. */
    REVERB: {
      DEFAULT: REVERB_INT4,
      /** int4 weights. */
      INT4: REVERB_INT4,
      /** int8 weights. */
      INT8: reverb('runntime/int8'),
      /** f16 weights and f16 math, on a device with shader-f16. */
      F16: { ...reverb('safetensors/fp16'), dtype: 'f16' as const },
      /** f32 weights and f32 math. */
      F32: { ...reverb('safetensors/fp32'), dtype: 'f32' as const },
    },
  },
  objectDetection: {
    /** YOLO26 detect, COCO-80 classes, f16 weights. */
    YOLO26: {
      DEFAULT: YOLO26_N,
      /** The nano size, 5 MB. */
      N: YOLO26_N,
      /** The small size, 18 MB. */
      S: YOLO26_S,
      /** The medium size, 39 MB. More accurate, slower. */
      M: YOLO26_M,
    },
  },
  instanceSegmentation: {
    /** YOLO26 segment, COCO-80 classes with a mask per object, f16 weights. */
    YOLO26_SEG: {
      DEFAULT: YOLO26_SEG_N,
      /** The nano size, 5 MB. */
      N: YOLO26_SEG_N,
      /** The small size, 20 MB. */
      S: YOLO26_SEG_S,
      /** The medium size, 45 MB. More accurate, slower. */
      M: YOLO26_SEG_M,
    },
  },
  keypointDetection: {
    /** YOLO26 pose, people with 17 COCO landmarks, f16 weights. */
    YOLO26_POSE: {
      DEFAULT: YOLO26_POSE_N,
      /** The nano size, 6 MB. */
      N: YOLO26_POSE_N,
      /** The small size, 20 MB. */
      S: YOLO26_POSE_S,
      /** The medium size, 42 MB. More accurate, slower. */
      M: YOLO26_POSE_M,
    },
  },
  depthEstimation: {
    /** DepthART relative depth at 448×448, f16 weights. */
    DEPTHART: {
      DEFAULT: DEPTHART_S,
      /** The small size, 13 MB. */
      S: DEPTHART_S,
      /** The base size, 24 MB. More detail, slower. */
      B: DEPTHART_B,
    },
  },
  imageClassification: {
    /** MobileNetV4 conv, ImageNet-1k, f16 weights. The model runs in f16
     *  only, so each size has one entry. */
    MOBILENETV4: {
      DEFAULT: MOBILENETV4_SMALL,
      /** The small size, 3.8M parameters, 10 MB. */
      SMALL: MOBILENETV4_SMALL,
    },
  },
} as const;
