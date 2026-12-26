/** runntime/zoo root: what a zoo user calls. Setup, load options, errors
 *  and the input and result types every task shares. Each task runner
 *  (create<Task>) adds its export here. Building blocks under tasks/ stay
 *  internal; the package imports them by path. */

export {
  bufferSource,
  createOpfsCache,
  initRunntime,
  isRunntimeError,
  RUNNTIME_ERROR_CODES,
  RunntimeError,
  type RangeSource,
  type RunntimeErrorCode,
  type WeightCache,
} from '../core/internal.ts';

export type { LoadOptions, ModelPath } from './load.ts';
export type {
  EncodeOptions,
  GpuEncoder,
  GpuImage,
  GpuImageTarget,
  GpuTensor,
} from './tasks/gpu.ts';
export { models } from './models.ts';

export {
  createEmbedder,
  similarity,
  type EmbedInput,
  type EmbedOptions,
  type EmbedPart,
  type Embedder,
  type EmbedderModel,
  type EmbeddingTask,
  type ImageTokenBudget,
} from './tasks/multimodal/embedding.ts';

export {
  createPrivacyFilter,
  type PrivacyFilter,
  type PrivacyFilterModel,
  type PrivacySpan,
} from './tasks/nlp/privacyFilter.ts';

export {
  createTranslation,
  type TranslateOptions,
  type Translation,
  type TranslationLanguage,
  type TranslationModel,
} from './tasks/nlp/translation.ts';

export {
  createSpeechToText,
  type SpeechLanguage,
  type SpeechLanguagesByArch,
  type SpeechOptions,
  type SpeechStreamUpdate,
  type SpeechToText,
  type SpeechToTextArch,
  type SpeechToTextModel,
} from './tasks/audio/speechToText.ts';
export { decodeAudio, resampleAudio, SPEECH_SAMPLE_RATE } from './tasks/audio/audioInput.ts';
export {
  createTextToSpeech,
  createVoiceMaker,
  type FromRecordingOptions,
  type ReverbLanguage,
  type SynthesizeOptions,
  type TextToSpeech,
  type TextToSpeechModel,
  type Voice,
  type VoiceMaker,
} from './tasks/audio/textToSpeech.ts';

export {
  createObjectDetector,
  type DetectObjectsOptions,
  type EncodeDetectObjectsOptions,
  type ObjectDetection,
  type ObjectDetectionData,
  type ObjectDetectionList,
  type ObjectDetector,
  type ObjectDetectorModel,
} from './tasks/cv/objectDetection.ts';
export type { Yolo26Variant } from './yolo26/config.ts';
export type { Yolo26Input } from './yolo26/detector.ts';

export {
  createInstanceSegmenter,
  type EncodeSegmentInstancesOptions,
  GPU_MASK_SIZE,
  type InstanceSegmentation,
  type InstanceSegmentationData,
  type InstanceSegmentationList,
  type InstanceSegmenter,
  type InstanceSegmenterModel,
  type SegmentInstancesOptions,
} from './tasks/cv/instanceSegmentation.ts';

export {
  createKeypointDetector,
  type DetectKeypointsOptions,
  type EncodeDetectKeypointsOptions,
  type KeypointDetection,
  type KeypointDetectionData,
  type KeypointDetectionList,
  type KeypointDetector,
  type KeypointDetectorModel,
  type Landmark,
} from './tasks/cv/keypointDetection.ts';
export { COCO_LANDMARKS, type CocoLandmark } from './yolo26/pipeline.ts';

export {
  createFaceTracker,
  type FaceTracker,
  type FaceTrackerModel,
  type TrackFaceOptions,
  type EncodeTrackFaceOptions,
  type Face,
  type FacePoint,
  type FaceData,
  type FaceBlendshape,
} from './tasks/cv/faceTracking.ts';
export { FACE_OVAL, FACE_BLENDSHAPES } from './face/landmarks.ts';

export {
  createHandTracker,
  type Hand,
  type HandPoint,
  type HandTracker,
  type HandTrackerModel,
  type TrackHandsOptions,
} from './tasks/cv/handTracking.ts';
export { HAND_LANDMARKS, type HandLandmark } from './hands/pipeline.ts';

export {
  createDepthEstimator,
  type DepthEstimator,
  type DepthEstimatorModel,
  type DepthInput,
  type DepthMap,
  type DepthMapData,
  type EncodeEstimateDepthOptions,
} from './tasks/cv/depthEstimation.ts';
export type { DepthartVariant } from './depthart/estimator.ts';

export {
  createImageClassifier,
  type ClassificationList,
  type ClassifyInput,
  type ClassifyOptions,
  type EncodeClassifyOptions,
  type ImageClassifier,
  type ImageClassifierModel,
} from './tasks/cv/imageClassification.ts';
export { type Classification } from './mobilenetv4/pipeline.ts';

export {
  imageBuffer,
  imageBufferFromImageData,
  type ImageBuffer,
  type ImageFormat,
  type ResizeMode,
} from './tasks/cv/image.ts';
export type { Point, Size } from './tasks/cv/ops/point.ts';
export type { BoundingBox, BoxFormat, BoxMap } from './tasks/cv/ops/box.ts';
