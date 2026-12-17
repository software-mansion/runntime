/** Single-face tracking on full video frames, with CPU or GPU results. */
import { d, readFromArrayBuffer } from 'typegpu';
import {
  createResourceScope,
  defaultRoot,
  leaseStaging,
  RunntimeError,
} from '../../../core/internal.ts';
import { asLoadError, rethrowRunError } from '../../errors.ts';
import { FACE_BLENDSHAPES, FACE_OVAL } from '../../face/landmarks.ts';
import { faceData } from '../../face/pipeline.ts';
import { createFaceModels } from '../../face/tracker.ts';
import { openWeights, throwIfAborted, type LoadOptions, type ModelPath } from '../../load.ts';
import {
  encodeWith,
  unwrapSource,
  unwrapStorageTarget,
  type EncodeOptions,
  type GpuImage,
  type GpuTensor,
} from '../gpu.ts';
import { checkImageBuffer, FORMAT_CHANNELS, type ImageBuffer } from './image.ts';
import { RGB_INDEX } from './utils/imagePreprocessor.ts';

/** A converted MediaPipe Face Landmarker v1 checkpoint. */
export interface FaceTrackerModel {
  /** Safetensors file with detector, landmarks and blendshapes weights. */
  readonly modelPath: ModelPath;
}

/** Confidence cutoffs for one frame. */
export interface TrackFaceOptions {
  /** Minimum score to start following a face, 0 to 1. Default 0.5. */
  readonly detectionThreshold?: number;
  /** Keep following while presence exceeds this, 0 to 1. Default 0.5. */
  readonly presenceThreshold?: number;
}

/** One of the 52 MediaPipe expression names. */
export type FaceBlendshape = (typeof FACE_BLENDSHAPES)[number];

/** One point in frame pixels. Relative depth z gets smaller towards the camera. */
export interface FacePoint {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/** A face in the input frame. */
export interface Face {
  /** Face presence probability, 0 to 1. */
  readonly presence: number;
  /** The 478 mesh points in MediaPipe order. Index 1 is the nose tip. */
  readonly landmarks: readonly FacePoint[];
  /** Expression scores from 0 to 1. */
  readonly blendshapes: Readonly<Record<FaceBlendshape, number>>;
}

/** GPU output schema. Presence is zero without a face. Landmarks are in
 *  image pixels and blendshapes follow FACE_BLENDSHAPES. */
export type FaceData = typeof faceData;

/** GPU frame and caller-owned STORAGE result, optionally on the caller's encoder. */
export type EncodeTrackFaceOptions = EncodeOptions<GpuImage, GpuTensor<FaceData>> &
  TrackFaceOptions;

/** Follows one face in submission order. Both methods share the same video state. */
export interface FaceTracker {
  /** Landmark indices along the outline of the face. */
  readonly oval: typeof FACE_OVAL;
  /** Score names in GPU output order. */
  readonly blendshapeNames: typeof FACE_BLENDSHAPES;
  /** Pass output to root.createBuffer and give it storage usage. */
  readonly schemas: { readonly output: FaceData };
  /** Returns the face in this frame, or null when absent. Submits before
   *  returning so a video texture can expire at the end of the task.
   *  @throws RunntimeError `INVALID_ARGUMENT` for an invalid frame or options,
   *  or `RESOURCE_DISPOSED` after disposal. */
  trackFace(frame: ImageBuffer | GpuImage, options?: TrackFaceOptions): Promise<Face | null>;
  /** Records the full tracker without a CPU copy. Submit before reset or dispose.
   *  @throws RunntimeError `INVALID_ARGUMENT` for invalid options, including the source and target,
   *  or `RESOURCE_DISPOSED` after disposal. */
  encodeTrackFace(options: EncodeTrackFaceOptions): void;
  /** Forgets the crop before the next submission.
   *  @throws RunntimeError `RESOURCE_DISPOSED` after disposal. */
  reset(): void;
  /** Frees the model and its buffers. Caller resources remain valid. */
  dispose(): void;
}

const BYTES = d.sizeOf(faceData);

function checkFrame(frame: unknown): void {
  if (typeof frame !== 'object' || frame === null)
    throw new RunntimeError('INVALID_ARGUMENT', 'frame: expected an image buffer or texture');
}

function thresholds(options: TrackFaceOptions) {
  if (typeof options !== 'object' || options === null)
    throw new RunntimeError('INVALID_ARGUMENT', 'options: expected an object');
  const { detectionThreshold = 0.5, presenceThreshold = 0.5 } = options;
  for (const [name, value] of Object.entries({ detectionThreshold, presenceThreshold })) {
    if (typeof value !== 'number' || !(value >= 0 && value <= 1))
      throw new RunntimeError(
        'INVALID_ARGUMENT',
        `${name}: expected a number from 0 to 1, got ${value}`,
      );
  }
  return { detectionThreshold, presenceThreshold };
}

function hasAllScores(scores: Partial<Face['blendshapes']>): scores is Face['blendshapes'] {
  return FACE_BLENDSHAPES.every((name) => scores[name] !== undefined);
}

function readFace(bytes: ArrayBuffer): Face | null {
  const { presence, landmarks, blendshapes: scores } = readFromArrayBuffer(bytes, faceData);
  if (!presence) return null;
  const blendshapes: Partial<Record<FaceBlendshape, number>> = {};
  FACE_BLENDSHAPES.forEach((name, i) => {
    blendshapes[name] = scores[i];
  });
  if (!hasAllScores(blendshapes))
    throw new RunntimeError('EXECUTION_FAILED', 'missing face blendshape scores');
  return { presence, landmarks, blendshapes };
}

/** Loads all three networks on the initRunntime device. Requires shader-f16. */
export async function createFaceTracker(
  config: FaceTrackerModel,
  opts: LoadOptions = {},
): Promise<FaceTracker> {
  const scope = createResourceScope();
  try {
    const { modelPath } = config;
    const path = typeof modelPath === 'string' ? modelPath.replace(/^https?:\/\//, '') : undefined;
    const weights = await openWeights(modelPath, {
      ...opts,
      cacheId: opts.cacheId ?? (path && `face-v1/${path}`),
    });
    throwIfAborted(opts.signal);
    const root = defaultRoot();
    const { device } = root;
    const models = scope.track(await createFaceModels(weights, opts));
    throwIfAborted(opts.signal);
    let texture: GPUTexture | undefined;
    let rgba = new Uint8Array();
    const target = root.createBuffer(faceData).$usage('storage');
    scope.track({
      dispose: () => {
        texture?.destroy();
        rgba = new Uint8Array();
        target.destroy();
      },
    });
    const live = () => {
      if (scope.disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'face tracker is disposed');
    };
    const sourceImage = (frame: GpuImage) => {
      const source = unwrapSource(frame, 0, 'frame');
      if ('tensor' in source)
        throw new RunntimeError('INVALID_ARGUMENT', 'frame: expected a texture, got a buffer');
      return source.image;
    };
    function upload(frame: ImageBuffer) {
      checkImageBuffer(frame);
      const { width, height, format, data } = frame;
      if (
        width > device.limits.maxTextureDimension2D ||
        height > device.limits.maxTextureDimension2D
      ) {
        throw new RunntimeError(
          'INVALID_ARGUMENT',
          `frame: ${width}x${height} exceeds maxTextureDimension2D`,
        );
      }
      if (!texture || texture.width !== width || texture.height !== height) {
        texture?.destroy();
        texture = device.createTexture({
          size: [width, height],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
        });
      }
      if (format !== 'rgba') {
        const [r, g, b] = RGB_INDEX[format];
        if (rgba.length !== width * height * 4) rgba = new Uint8Array(width * height * 4);
        for (let i = 0, j = 0; i < data.length; i += FORMAT_CHANNELS[format], j += 4) {
          rgba[j] = data[i + r]!;
          rgba[j + 1] = data[i + g]!;
          rgba[j + 2] = data[i + b]!;
          rgba[j + 3] = 255;
        }
      }
      const pixels = format === 'rgba' ? data : rgba;
      device.queue.writeTexture(
        { texture },
        pixels.buffer,
        { offset: pixels.byteOffset, bytesPerRow: width * 4 },
        [width, height],
      );
      return texture;
    }
    let queue: Promise<unknown> = Promise.resolve();
    return {
      oval: FACE_OVAL,
      blendshapeNames: FACE_BLENDSHAPES,
      schemas: { output: faceData },
      async trackFace(frame, options = {}) {
        live();
        try {
          checkFrame(frame);
          const cutoffs = thresholds(options);
          const source = 'data' in frame ? upload(frame) : sourceImage(frame);
          const encoder = device.createCommandEncoder();
          models.encode(encoder, source, root.unwrap(target), cutoffs);
          const lease = leaseStaging(root, BYTES);
          try {
            encoder.copyBufferToBuffer(root.unwrap(target), 0, lease.staging, 0, BYTES);
            device.queue.submit([encoder.finish()]);
          } catch (err) {
            // Release the staging slot even if the device rejected the submit.
            void lease.finish(() => undefined).catch(() => undefined);
            throw err;
          }
          const read = lease.finish(readFace);
          const job = Promise.all([queue, read]).then(([, face]) => {
            live();
            return face;
          });
          queue = job.catch(() => undefined);
          return await job;
        } catch (err) {
          return rethrowRunError(err);
        }
      },
      encodeTrackFace(options) {
        live();
        try {
          const cutoffs = thresholds(options);
          const { source, target, encoder } = options;
          checkFrame(source);
          const image = sourceImage(source);
          const out = unwrapStorageTarget(target, BYTES);
          encodeWith(encoder, (enc) => models.encode(enc, image, out, cutoffs));
        } catch (err) {
          rethrowRunError(err);
        }
      },
      reset() {
        live();
        models.reset();
      },
      dispose: scope.dispose,
    };
  } catch (err) {
    scope.dispose();
    throw asLoadError(err, opts.signal);
  }
}
