/** Face detection task: an image in, the faces in it out, each with a box
 *  and 6 landmarks. Runs BlazeFace, MediaPipe's short-range face detector,
 *  on the initRunntime() device. */

import { createResourceScope, RunntimeError } from '../../../core/internal.ts';
import { createFaceModel } from '../../blazeface/detector.ts';
import { FACE_LANDMARKS, type FaceLandmark } from '../../blazeface/pipeline.ts';
import { asLoadError, rethrowRunError } from '../../errors.ts';
import { openWeights, throwIfAborted, type LoadOptions, type ModelPath } from '../../load.ts';
import { models } from '../../models.ts';
import { unwrapSource, type GpuImage } from '../gpu.ts';
import type { BoundingBox } from './ops/box.ts';
import type { Point } from './ops/point.ts';

/** What to load. A missing `modelPath` comes from
 *  models.faceDetection.BLAZEFACE.DEFAULT. */
export interface FaceDetectorModel {
  /** The weights: a safetensors file with MediaPipe's short-range face
   *  detector. */
  readonly modelPath?: ModelPath;
}

/** What detectFaces() takes besides the image. */
export interface DetectFacesOptions {
  /** Drops faces scored below this, 0 to 1. Default 0.5. */
  readonly confidenceThreshold?: number;
}

/** One face found in the image. */
export interface FaceDetection {
  /** Where the face sits, in pixels of the image. A face at the image's
   *  edge has a box that reaches past it. */
  readonly box: BoundingBox<'xyxy'>;
  /** The score, 0 to 1. */
  readonly confidence: number;
  /** The 6 landmarks by name, in pixels of the image. Right and left are
   *  the person's own. A landmark outside the image keeps its position. */
  readonly landmarks: Readonly<Record<FaceLandmark, Point>>;
}

/** The runner createFaceDetector() returns. */
export interface FaceDetector {
  /** The landmark names, in the model's order. */
  readonly landmarkNames: readonly FaceLandmark[];
  /** The faces in `image`, best first. One submit and one readback per
   *  call, made before the call returns, so calls can overlap.
   *  @throws RunntimeError `INVALID_ARGUMENT` for an image of the wrong
   *  format or usage, or a threshold out of range. `RESOURCE_DISPOSED`
   *  after dispose(), or when dispose() runs during the call. Both reject
   *  the promise. */
  detectFaces(image: GpuImage, options?: DetectFacesOptions): Promise<FaceDetection[]>;
  /** Frees the weights and every GPU buffer the runner holds. */
  dispose(): void;
}

/** Loads the checkpoint, warms the GPU path once, and returns the runner.
 *  Needs a device with `shader-f16`. */
export async function createFaceDetector(
  config: FaceDetectorModel = {},
  opts: LoadOptions = {},
): Promise<FaceDetector> {
  const scope = createResourceScope();
  try {
    const { modelPath = models.faceDetection.BLAZEFACE.DEFAULT.modelPath } = config;
    // Cache key. The whole path, so same-named files stay apart.
    const path = typeof modelPath === 'string' ? modelPath.replace(/^https?:\/\//, '') : undefined;
    const weights = await openWeights(modelPath, {
      ...opts,
      cacheId: opts.cacheId ?? (path && `blazeface-v1/${path}`),
    });
    throwIfAborted(opts.signal);
    const model = scope.track(await createFaceModel(weights, opts));

    let disposed = false;
    return {
      landmarkNames: FACE_LANDMARKS,
      async detectFaces(image, options = {}) {
        if (disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'face detector is disposed');
        const { confidenceThreshold = 0.5 } = options;
        if (
          typeof confidenceThreshold !== 'number' ||
          !(confidenceThreshold >= 0 && confidenceThreshold <= 1)
        ) {
          throw new RunntimeError(
            'INVALID_ARGUMENT',
            `confidenceThreshold: expected a number from 0 to 1, got ${confidenceThreshold}`,
          );
        }
        const source = unwrapSource(image, 0, 'image');
        if ('tensor' in source) {
          throw new RunntimeError('INVALID_ARGUMENT', 'image: expected a texture, got a buffer');
        }
        // No queue: the model submits in this call, before anything is
        // awaited, and every call reads back through a buffer of its own.
        const faces = await model.run(source.image, confidenceThreshold).catch((err: unknown) => {
          // dispose() destroyed the buffer this call was reading back.
          if (disposed) {
            throw new RunntimeError(
              'RESOURCE_DISPOSED',
              'face detector was disposed during the call',
            );
          }
          return rethrowRunError(err);
        });
        return faces.map((face) => {
          const at = (landmark: number) => face.keypoints[landmark]!;
          return {
            box: {
              format: 'xyxy',
              xmin: face.xCenter - face.width / 2,
              ymin: face.yCenter - face.height / 2,
              xmax: face.xCenter + face.width / 2,
              ymax: face.yCenter + face.height / 2,
            },
            confidence: face.score,
            landmarks: {
              rightEye: at(0),
              leftEye: at(1),
              noseTip: at(2),
              mouthCenter: at(3),
              rightEarTragion: at(4),
              leftEarTragion: at(5),
            },
          };
        });
      },
      dispose() {
        disposed = true;
        scope.dispose();
      },
    };
  } catch (err) {
    scope.dispose();
    throw asLoadError(err, opts.signal);
  }
}
