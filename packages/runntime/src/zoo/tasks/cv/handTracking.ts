/** Hand tracking task: video frames in, the hands in each out, with 21
 *  landmarks per hand. Runs MediaPipe Hands on the initRunntime() device:
 *  a palm detector finds a hand once, and the landmark model then follows
 *  it from frame to frame. */

import { createResourceScope, RunntimeError } from '../../../core/internal.ts';
import { asLoadError, rethrowRunError } from '../../errors.ts';
import { createHandModels } from '../../hands/detector.ts';
import {
  duplicateHands,
  HAND_LANDMARKS,
  HAND_SKELETON,
  LANDMARK_DEPTH_SCALE,
  regionFromLandmarks,
  regionFromPalm,
  regionToImage,
  withNewHands,
  worldToImageAxes,
  type HandLandmark,
  type HandRegion,
} from '../../hands/pipeline.ts';
import { openWeights, throwIfAborted, type LoadOptions, type ModelPath } from '../../load.ts';
import { unwrapSource, type GpuImage } from '../gpu.ts';
import type { Point } from './ops/point.ts';

/** What to load. */
export interface HandTrackerModel {
  /** The weights: a safetensors file with MediaPipe's hand detector under
   *  `palm.` and its hand landmarks detector under `landmarks.`. */
  readonly modelPath: ModelPath;
  /** Hands followed at once, 1 to 16. Default 2. Each hand is one more run
   *  of the landmark model per frame. */
  readonly maxHands?: number;
}

export interface TrackHandsOptions {
  /** A palm scored below this, 0 to 1, starts no hand. Default 0.5. */
  readonly palmThreshold?: number;
  /** A hand is kept while its presence is over this, 0 to 1. Otherwise it
   *  is lost, and the palm detector looks for it again. Default 0.5. */
  readonly presenceThreshold?: number;
}

/** One landmark of a hand: `x` and `y` in pixels of the frame, `z` its
 *  depth from the wrist, smaller towards the camera, as MediaPipe scales
 *  it: its `z` times the frame's width. */
export interface HandPoint extends Point {
  readonly z: number;
}

/** One hand in the frame. */
export interface Hand {
  /** How sure the model is that this is a hand, 0 to 1. */
  readonly presence: number;
  /** 0 to 1: towards 1 for a right hand, when the frame is a mirrored
   *  picture, as a front camera's preview is. */
  readonly handedness: number;
  /** The 21 landmarks by name, `wrist` to `pinkyTip`. A landmark outside
   *  the frame keeps its position. */
  readonly landmarks: Readonly<Record<HandLandmark, HandPoint>>;
  /** The same landmarks in metres, from the middle of the hand, `x` and
   *  `y` along the frame's. */
  readonly worldLandmarks: Readonly<Record<HandLandmark, HandPoint>>;
}

export interface HandTracker {
  /** The landmark names, in the model's order. */
  readonly landmarkNames: readonly HandLandmark[];
  /** Pairs of landmark names to draw as bones. */
  readonly skeleton: readonly (readonly [HandLandmark, HandLandmark])[];
  /** The hands in `frame`, the next frame of one video. A hand that enters
   *  the picture is found on one frame and has its landmarks from the next.
   *  One submit and one readback per call. A call reads the hands where the
   *  last finished call left them: made before the call before it has
   *  resolved, it does not know that call's result, and looks where that
   *  call looked.
   *  @throws RunntimeError `INVALID_ARGUMENT` for a frame of the wrong
   *  format or usage, or a threshold out of range. `RESOURCE_DISPOSED`
   *  after dispose(), or when dispose() runs during the call. Both reject
   *  the promise. */
  trackHands(frame: GpuImage, options?: TrackHandsOptions): Promise<Hand[]>;
  /** Forgets the hands followed so far, for a new video. */
  reset(): void;
  /** Frees the weights and every GPU buffer the runner holds. */
  dispose(): void;
}

const DEFAULT_MAX_HANDS = 2;

/** The most hands a tracker follows. Every hand takes GPU buffers from load
 *  on and a run of the landmark model per frame. */
const MAX_HANDS_LIMIT = 16;

/** `values` as x, y, z per landmark, by name. */
function byName(
  values: Float32Array,
  point: (x: number, y: number, z: number) => HandPoint,
): Record<HandLandmark, HandPoint> {
  const at = (landmark: number) =>
    point(values[landmark * 3]!, values[landmark * 3 + 1]!, values[landmark * 3 + 2]!);
  return {
    wrist: at(0),
    thumbCmc: at(1),
    thumbMcp: at(2),
    thumbIp: at(3),
    thumbTip: at(4),
    indexMcp: at(5),
    indexPip: at(6),
    indexDip: at(7),
    indexTip: at(8),
    middleMcp: at(9),
    middlePip: at(10),
    middleDip: at(11),
    middleTip: at(12),
    ringMcp: at(13),
    ringPip: at(14),
    ringDip: at(15),
    ringTip: at(16),
    pinkyMcp: at(17),
    pinkyPip: at(18),
    pinkyDip: at(19),
    pinkyTip: at(20),
  };
}

/** Loads the checkpoint, warms the GPU path once, and returns the runner.
 *  Needs a device with `shader-f16`. */
export async function createHandTracker(
  config: HandTrackerModel,
  opts: LoadOptions = {},
): Promise<HandTracker> {
  const scope = createResourceScope();
  try {
    const { modelPath, maxHands = DEFAULT_MAX_HANDS } = config;
    if (!Number.isInteger(maxHands) || maxHands < 1 || maxHands > MAX_HANDS_LIMIT) {
      throw new RunntimeError(
        'INVALID_ARGUMENT',
        `maxHands: expected an integer from 1 to ${MAX_HANDS_LIMIT}, got ${maxHands}`,
      );
    }
    // Cache keys. The whole path, so same-named files stay apart.
    const path = typeof modelPath === 'string' ? modelPath.replace(/^https?:\/\//, '') : undefined;
    const weights = await openWeights(modelPath, {
      ...opts,
      cacheId: opts.cacheId ?? (path && `hands-v1/${path}`),
    });
    throwIfAborted(opts.signal);
    const models = scope.track(await createHandModels(weights, { ...opts, maxHands }));

    let disposed = false;
    /** Where to read each followed hand in the next frame. */
    let regions: HandRegion[] = [];
    /** How many times reset() ran. A call that finishes after a reset()
     *  made during it leaves `regions` alone. */
    let resets = 0;
    // Calls finish one after another, so `regions` end as the last call left them.
    let queue: Promise<unknown> = Promise.resolve();
    return {
      landmarkNames: HAND_LANDMARKS,
      skeleton: HAND_SKELETON.map(([a, b]) => [HAND_LANDMARKS[a]!, HAND_LANDMARKS[b]!] as const),
      async trackHands(frame, options = {}) {
        if (disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'hand tracker is disposed');
        const { palmThreshold = 0.5, presenceThreshold = 0.5 } = options;
        for (const [name, threshold] of Object.entries({ palmThreshold, presenceThreshold })) {
          if (typeof threshold !== 'number' || !(threshold >= 0 && threshold <= 1)) {
            throw new RunntimeError(
              'INVALID_ARGUMENT',
              `${name}: expected a number from 0 to 1, got ${threshold}`,
            );
          }
        }
        const source = unwrapSource(frame, 0, 'frame');
        if ('tensor' in source) {
          throw new RunntimeError('INVALID_ARGUMENT', 'frame: expected a texture, got a buffer');
        }
        // The frame is submitted in this call, before anything is awaited:
        // an external texture is gone after this task.
        const read = regions;
        const resetsBefore = resets;
        const run = models.run(source.image, read, read.length < maxHands, palmThreshold);
        // Awaited below, after the calls before this one: a failure before
        // then is reported there, not as an unhandled rejection.
        run.catch(() => undefined);
        const job = queue.then(async () => {
          const out = await run;
          const hands: Hand[] = [];
          const points: Point[][] = [];
          out.hands.forEach((reading, i) => {
            // As MediaPipe: a presence on the threshold is not over it.
            if (!(reading.presence > presenceThreshold)) return;
            const region = read[i]!;
            const landmarks = byName(reading.landmarks, (x, y, z) => ({
              ...regionToImage(region, x, y),
              z: (z * region.size) / LANDMARK_DEPTH_SCALE,
            }));
            hands.push({
              presence: reading.presence,
              handedness: reading.handedness,
              landmarks,
              worldLandmarks: byName(reading.worldLandmarks, (x, y, z) => ({
                ...worldToImageAxes(x, y, region.rotation),
                z,
              })),
            });
            points.push(HAND_LANDMARKS.map((name) => landmarks[name]));
          });
          // Two regions can drift onto one hand: it is returned and followed once.
          const duplicates = duplicateHands(points);
          const once = <T>(perHand: readonly T[]) =>
            perHand.filter((_, hand) => !duplicates.includes(hand));
          const next = withNewHands(
            once(points).map(regionFromLandmarks),
            out.palms.map(regionFromPalm),
            maxHands,
          );
          if (resets === resetsBefore) regions = next;
          return once(hands);
        });
        queue = job.catch(() => undefined);
        return job.catch((err: unknown) => {
          // dispose() destroyed the buffer this call was reading back.
          if (disposed) {
            throw new RunntimeError(
              'RESOURCE_DISPOSED',
              'hand tracker was disposed during the call',
            );
          }
          return rethrowRunError(err);
        });
      },
      reset() {
        regions = [];
        resets++;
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
