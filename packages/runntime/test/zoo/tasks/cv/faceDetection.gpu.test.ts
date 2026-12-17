/** createFaceDetector on weights that pass the red of the image to the
 *  scores of the second level and are zero elsewhere, so a face is found
 *  where the image is red, and its box and landmarks follow from
 *  arithmetic. */
import { describe, expect, it, onTestFinished } from 'vitest';
import { nn } from '../../../../src/core/index.ts';
import { BlazeFaceModel } from '../../../../src/zoo/blazeface/model.ts';
import { FACE_LANDMARKS, FACE_VALUES } from '../../../../src/zoo/blazeface/pipeline.ts';
import {
  createFaceDetector,
  type FaceDetection,
} from '../../../../src/zoo/tasks/cv/faceDetection.ts';
import { buffersSince, expectClose, gpu, liveBuffers, requireFeature } from '../../../gpu.ts';
import { tensorsFile } from '../../randomWeights.ts';
import { rgbaTexture } from './images.ts';

const { root } = await gpu();

/** The image is twice the detector's 128 pixel input across and half as
 *  high as wide: one pixel of the input is 2 of the image, and the image
 *  fills the input's rows 32 to 96. */
const WIDTH = 256;
const HEIGHT = 128;
const IMAGE_PIXELS_PER_INPUT_PIXEL = 2;

/** What every anchor says, in pixels of the detector's input: a box on the
 *  anchor, FACE_SIZE wide and high, and landmark `i` at
 *  (i − 2, 3 − i) from the anchor. Every value is one f16 holds exactly. */
const FACE_SIZE = 24;
const LANDMARK_OFFSETS = FACE_LANDMARKS.map((_, i) => [i - 2, 3 - i] as const);
const FACE_BOX = [0, 0, FACE_SIZE, FACE_SIZE, ...LANDMARK_OFFSETS.flat()];

/** A cell of the second level scores −FACE_SCORE + (FACE_SCORE + marked) ·
 *  red, with red the most of its 16 × 16 input pixels, 0 to 1:
 *  −FACE_SCORE without red, a sigmoid under 0.0001, and `marked` in a
 *  mark. */
const FACE_SCORE = 10;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

interface DetectorOptions {
  /** The raw score of a cell that holds a mark. Default FACE_SCORE. */
  marked?: number;
  /** A tensor to fill with NaN. */
  notANumber?: string;
  /** False loads without the run of the network. */
  warmUp?: boolean;
}

async function faceDetector({ marked = FACE_SCORE, notANumber, warmUp }: DetectorOptions = {}) {
  const template = new BlazeFaceModel({ root });
  const values: Record<string, (i: number) => number> = {
    // The first conv writes the red of the input pixel under its middle tap
    // to channel 0, and its ReLU makes the black of −1 a 0. Every block
    // adds its input to its output, so with weights of zero channel 0
    // reaches the 8 × 8 map as the most red in each cell.
    'stem.conv.weight': (i) => (i === (5 * 5 - 1) / 2 ? 1 : 0),
    'heads.0.score.bias': () => -FACE_SCORE,
    'heads.1.score.bias': () => -FACE_SCORE,
    // [anchors, 96, 1, 1]: channel 0 of the map to every anchor's score.
    'heads.1.score.weight': (i) => (i % 96 === 0 ? FACE_SCORE + marked : 0),
    'heads.0.box.bias': (i) => FACE_BOX[i % FACE_VALUES]!,
    'heads.1.box.bias': (i) => FACE_BOX[i % FACE_VALUES]!,
  };
  if (notANumber !== undefined) values[notANumber] = () => NaN;
  // A checkpoint holds a conv weight as [out, in / groups, k, k].
  const convShapes = new Map<string, number[]>();
  for (const [name, layer] of template.namedModules()) {
    if (!(layer instanceof nn.Conv2d)) continue;
    const { kernelSize, groups = 1 } = layer.opts;
    // Every kernel of this network is square.
    const taps = typeof kernelSize === 'number' ? kernelSize : kernelSize[0];
    convShapes.set(`${name}.weight`, [layer.outChannels, layer.inChannels / groups, taps, taps]);
  }
  const tensors = [...template.namedParameters()].map(([name, parameter]) => {
    const shape = convShapes.get(name) ?? [...(parameter.shape.dims ?? [parameter.shape.elems])];
    const elems = shape.reduce((a, b) => a * b, 1);
    return {
      name,
      shape,
      data: Float32Array.from({ length: elems }, (_, i) => values[name]?.(i) ?? 0),
    };
  });
  template.dispose();
  expect(tensors.map(({ name }) => name)).toEqual(expect.arrayContaining(Object.keys(values)));
  const runner = await createFaceDetector({ modelPath: tensorsFile(tensors) }, { warmUp });
  onTestFinished(() => runner.dispose());
  return runner;
}

/** Side of a mark in the image: one cell of the detector's 8 × 8 map, 16
 *  input pixels, is 32 image pixels. */
const MARK = 16 * IMAGE_PIXELS_PER_INPUT_PIXEL;

/** The image pixel of the top left corner of a mark, both multiples of
 *  MARK: the image's rows start on a cell's edge. */
type Mark = readonly [number, number];

/** RGBA bytes of a black image with a red square of MARK at each of
 *  `marks`. A face is found on each square's middle. */
function paintedBytes(marks: readonly Mark[]): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const marked = marks.some(
        ([left, top]) => x >= left && x < left + MARK && y >= top && y < top + MARK,
      );
      bytes.set([marked ? 255 : 0, 0, 0, 255], (y * WIDTH + x) * 4);
    }
  }
  return bytes;
}

const painted = (marks: readonly Mark[]) => rgbaTexture(root, paintedBytes(marks), WIDTH, HEIGHT);

/** A painted image as a camera gives it. Its external texture is gone once
 *  the frame is closed. */
function paintedVideoFrame(marks: readonly Mark[]): VideoFrame {
  const canvas = new OffscreenCanvas(WIDTH, HEIGHT);
  const pixels = new ImageData(new Uint8ClampedArray(paintedBytes(marks)), WIDTH, HEIGHT);
  canvas.getContext('2d')!.putImageData(pixels, 0, 0);
  return new VideoFrame(canvas, { timestamp: 0 });
}

/** The messages of the GPU errors no error scope caught, from now to the
 *  end of the test. Await the queue's submitted work before reading it. */
function uncapturedGpuErrors(): string[] {
  const messages: string[] = [];
  const listen = (event: GPUUncapturedErrorEvent) => messages.push(event.error.message);
  root.device.addEventListener('uncapturederror', listen);
  onTestFinished(() => root.device.removeEventListener('uncapturederror', listen));
  return messages;
}

/** The box and the landmarks of a face as numbers. */
const positions = ({ box, landmarks }: FaceDetection) => [
  box.xmin,
  box.ymin,
  box.xmax,
  box.ymax,
  ...FACE_LANDMARKS.flatMap((name) => [landmarks[name].x, landmarks[name].y]),
];

/** The same numbers for the face found on `mark`: its six anchors sit on
 *  the middle of the mark and say the same, so they merge into that. */
function markedFace([left, top]: Mark): number[] {
  const x = left + MARK / 2;
  const y = top + MARK / 2;
  const half = (FACE_SIZE * IMAGE_PIXELS_PER_INPUT_PIXEL) / 2;
  return [
    x - half,
    y - half,
    x + half,
    y + half,
    ...LANDMARK_OFFSETS.flatMap(([dx, dy]) => [
      x + dx * IMAGE_PIXELS_PER_INPUT_PIXEL,
      y + dy * IMAGE_PIXELS_PER_INPUT_PIXEL,
    ]),
  ];
}

const LEFT_MARK = [64, 32] as const;
const RIGHT_MARK = [192, 96] as const;

describe('createFaceDetector', () => {
  it('names the landmarks in the order of the model', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    expect(runner.landmarkNames).toEqual([
      'rightEye',
      'leftEye',
      'noseTip',
      'mouthCenter',
      'rightEarTragion',
      'leftEarTragion',
    ]);
  });

  it('finds no face in an image without one', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    expect(await runner.detectFaces(painted([]))).toEqual([]);
  });

  it('gives the box and the landmarks of a face in pixels of the image', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    const faces = await runner.detectFaces(painted([LEFT_MARK]));
    expect(faces.length).toBe(1);
    expect(faces[0]!.box.format).toBe('xyxy');
    expectClose(positions(faces[0]!), markedFace(LEFT_MARK), { atol: 1e-3 });
    expectClose([faces[0]!.confidence], [sigmoid(FACE_SCORE)], { atol: 1e-4 });
  });

  it('finds every face of an image, the best first', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    const faces = await runner.detectFaces(painted([LEFT_MARK, RIGHT_MARK]));
    expect(faces.length).toBe(2);
    const byX = [...faces].sort((a, b) => a.box.xmin - b.box.xmin);
    expectClose(positions(byX[0]!), markedFace(LEFT_MARK), { atol: 1e-3 });
    expectClose(positions(byX[1]!), markedFace(RIGHT_MARK), { atol: 1e-3 });
    expect(faces[0]!.confidence).toBeGreaterThanOrEqual(faces[1]!.confidence);
  });

  it('leaves a box that reaches past the image as the model gives it', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    // The mark's middle is 16 pixels from the image's left and top, and
    // the box reaches 24 from it.
    const [face] = await runner.detectFaces(painted([[0, 0]]));
    expectClose(positions(face!), markedFace([0, 0]), { atol: 1e-3 });
    expectClose([face!.box.xmin, face!.box.ymin], [-8, -8], { atol: 1e-3 });
  });

  it('drops the faces scored under confidenceThreshold', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    // sigmoid(1) is 0.731.
    const runner = await faceDetector({ marked: 1 });
    const picture = painted([LEFT_MARK]);
    const faces = await runner.detectFaces(picture);
    expectClose(
      faces.map(({ confidence }) => confidence),
      [sigmoid(1)],
      { atol: 2e-3 },
    );
    expect((await runner.detectFaces(picture, { confidenceThreshold: 0.7 })).length).toBe(1);
    expect(await runner.detectFaces(picture, { confidenceThreshold: 0.8 })).toEqual([]);
  });

  it('reads video frames that are closed as soon as the call returns', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    const errors = uncapturedGpuErrors();
    const detect = (mark: Mark) => {
      const videoFrame = paintedVideoFrame([mark]);
      const faces = runner.detectFaces(root.device.importExternalTexture({ source: videoFrame }));
      videoFrame.close();
      return faces;
    };
    // Two calls in flight at once: each submits its own image.
    const [left, right] = await Promise.all([detect(LEFT_MARK), detect(RIGHT_MARK)]);
    expectClose(positions(left![0]!), markedFace(LEFT_MARK), { atol: 0.05 });
    expectClose(positions(right![0]!), markedFace(RIGHT_MARK), { atol: 0.05 });
    await root.device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  });

  it('takes a TypeGPU texture as the image', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    const texture = root.createTexture({ size: [WIDTH, HEIGHT], format: 'rgba8unorm' });
    onTestFinished(() => texture.destroy());
    expect(await runner.detectFaces(texture.$usage('sampled'))).toEqual([]);
  });

  it.for<{ name: string; format: GPUTextureFormat; usage: number }>([
    { name: 'an sRGB texture', format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING },
    {
      name: 'a texture without TEXTURE_BINDING',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST,
    },
  ])('refuses $name as the image', async ({ format, usage }, ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    const texture = root.device.createTexture({ size: [WIDTH, HEIGHT], format, usage });
    onTestFinished(() => texture.destroy());
    await expect(runner.detectFaces(texture)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
      message: expect.stringMatching(/^image: /),
    });
  });

  it.for([{ confidenceThreshold: NaN }, { confidenceThreshold: -1 }, { confidenceThreshold: 2 }])(
    'refuses the options %o',
    async (options, ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await faceDetector();
      await expect(runner.detectFaces(painted([]), options)).rejects.toMatchObject({
        code: 'INVALID_ARGUMENT',
        message: expect.stringContaining('confidenceThreshold: '),
      });
    },
  );

  // The load runs the network once and refuses outputs no image can give.
  it('fails the load when the network gives NaN', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    await expect(faceDetector({ notANumber: 'heads.1.box.bias' })).rejects.toMatchObject({
      code: 'EXECUTION_FAILED',
    });
    await faceDetector({ notANumber: 'heads.1.box.bias', warmUp: false });
  });

  it('rejects the calls in flight when dispose() runs during them', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    const errors = uncapturedGpuErrors();
    const calls = [runner.detectFaces(painted([])), runner.detectFaces(painted([LEFT_MARK]))];
    runner.dispose();
    for (const call of calls)
      await expect(call).rejects.toMatchObject({ code: 'RESOURCE_DISPOSED' });
    await root.device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  });

  it('makes no buffer once warm, and frees every one of its own on dispose()', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const picture = painted([LEFT_MARK]);
    const beforeLoad = liveBuffers();
    const runner = await faceDetector();
    await runner.detectFaces(picture);
    const warm = liveBuffers();
    for (let call = 0; call < 20; call++) await runner.detectFaces(picture);
    expect(buffersSince(warm)).toEqual([]);
    runner.dispose();
    expect(buffersSince(beforeLoad)).toEqual([]);
  });

  it('refuses an image after dispose()', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await faceDetector();
    runner.dispose();
    await expect(runner.detectFaces(painted([]))).rejects.toMatchObject({
      code: 'RESOURCE_DISPOSED',
    });
  });
});
