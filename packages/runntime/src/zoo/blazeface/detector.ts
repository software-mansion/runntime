/** The GPU side of BlazeFace: the network loaded, and one submit that fits
 *  the image into its input, runs it and reads the outputs back. Every call
 *  submits before it returns, so calls can overlap. */

import {
  createRegionToChw,
  defaultRoot,
  evalValues,
  gpuExecutor,
  materialized,
  tensor3d,
  uploadF32,
  warmUp,
  withAsyncCompile,
  type F32Buffer,
  type LazyStateDict,
} from '../../core/internal.ts';
import type { ModelLoadOptions } from '../load.ts';
import { createReadbacks } from '../shared/readbacks.ts';
import {
  decodeDetections,
  detectionToImage,
  ssdAnchors,
  ssdOutputsByAnchor,
  ssdOutputSizes,
  type SsdDetection,
} from '../shared/ssd.ts';
import { BlazeFaceModel } from './model.ts';
import { FACE_INPUT_SIZE, FACE_LEVELS, FACE_VALUES } from './pipeline.ts';

/** The loaded network, as createFaceModel() returns it. */
export interface FaceModel {
  /** The faces scored `scoreThreshold` or more in the whole image, in image
   *  pixels, best first, each with its 6 landmarks as keypoints.
   *  One submit, made before the call returns, and one readback. */
  run(source: GPUTexture | GPUExternalTexture, scoreThreshold: number): Promise<SsdDetection[]>;
  /** Frees the weights and every GPU buffer the network holds. A call in
   *  flight rejects. */
  dispose(): void;
}

const BYTES = Float32Array.BYTES_PER_ELEMENT;

/** f32 values the detector gives: per level its scores, then its boxes. */
const FACE_SIZES = ssdOutputSizes(FACE_INPUT_SIZE, FACE_LEVELS, FACE_VALUES);
const FACE_TOTAL = FACE_SIZES.reduce((sum, size) => sum + size, 0);

/** Loads the network. Needs `shader-f16`. */
export async function createFaceModel(
  weights: LazyStateDict,
  opts: ModelLoadOptions,
): Promise<FaceModel> {
  const root = defaultRoot();
  const model = new BlazeFaceModel();
  const executor = gpuExecutor(root);
  const input = uploadF32(root, new Float32Array(3 * FACE_INPUT_SIZE * FACE_INPUT_SIZE));
  // As MediaPipe fits the image: whole, with black around it, −1 to 1.
  const crop = createRegionToChw(root, FACE_INPUT_SIZE, { range: [-1, 1] });
  // The image size, then the detector's outputs.
  const sizeBytes = 2 * Uint32Array.BYTES_PER_ELEMENT;
  const readbacks = createReadbacks(root.device, sizeBytes + FACE_TOTAL * BYTES);
  const dispose = () => {
    model.dispose();
    input.destroy();
    crop.dispose();
    readbacks.dispose();
    executor.dispose();
  };
  try {
    await model.loadStateDict(weights, { onProgress: opts.onProgress });
    const record = () =>
      executor.captureFrame(() => {
        const targets = model
          .forward(materialized(tensor3d(3, FACE_INPUT_SIZE, FACE_INPUT_SIZE), input))
          .flatMap(({ score, box }) => [score, box]);
        evalValues(targets, executor);
        return targets;
      });
    // The recording submit is the pipelines' first use, so it is warm-up work.
    const warm = opts.warmUp !== false;
    const frame = warm ? withAsyncCompile(root.device, record) : record();
    await frame.ready;
    if (warm) await crop.compile();

    const anchors = ssdAnchors(FACE_INPUT_SIZE, FACE_LEVELS);
    // forward() ends every output in toChw to f32.
    const outputs = frame.targets.map((target) => root.unwrap(target.buffer as F32Buffer));

    /** One submit: the detector's FACE_TOTAL values for `source`, and the
     *  image's width and height. */
    const read = async (source: GPUTexture | GPUExternalTexture) => {
      const staging = readbacks.take();
      try {
        // Recorded and submitted before anything is awaited: an external
        // texture is alive only until this task ends.
        const encoder = root.device.createCommandEncoder();
        crop.encode(encoder, source, input);
        frame.encodeReplay(encoder);
        let at = sizeBytes;
        outputs.forEach((buffer, i) => {
          encoder.copyBufferToBuffer(buffer, 0, staging, at, FACE_SIZES[i]! * BYTES);
          at += FACE_SIZES[i]! * BYTES;
        });
        encoder.copyBufferToBuffer(root.unwrap(crop.size), 0, staging, 0, sizeBytes);
        root.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const bytes = staging.getMappedRange();
        const [width, height] = new Uint32Array(bytes, 0, 2);
        // slice() copies: the mapped range dies with unmap()
        return {
          imageSize: [width!, height!] as const,
          values: new Float32Array(bytes, sizeBytes, FACE_TOTAL).slice(),
        };
      } finally {
        readbacks.release(staging);
      }
    };

    if (warm) {
      // One run of the network, as the siblings make: a device that cannot
      // run it fails here, at load, and not with no faces ever.
      const blank = root.device.createTexture({
        size: [1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
      try {
        await warmUp(root.device, async () => (await read(blank)).values, 'face detector warm-up');
      } finally {
        blank.destroy();
      }
    }

    const run: FaceModel['run'] = async (source, scoreThreshold) => {
      const { imageSize, values } = await read(source);
      const { scores, boxes } = ssdOutputsByAnchor(
        values,
        FACE_INPUT_SIZE,
        FACE_LEVELS,
        FACE_VALUES,
      );
      return decodeDetections(boxes, scores, anchors, scoreThreshold).map((face) =>
        detectionToImage(face, FACE_INPUT_SIZE, imageSize),
      );
    };
    return { run, dispose };
  } catch (err) {
    dispose();
    throw err;
  }
}
