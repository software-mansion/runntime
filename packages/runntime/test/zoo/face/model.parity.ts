/** Both public paths on full frames. The reference runs the released
 *  MediaPipe graph, including detection, cropping, projection and expressions. */
import { expect } from 'vitest';
import { createFaceTracker, FACE_BLENDSHAPES, imageBuffer } from '../../../src/zoo/index.ts';
import { gpu } from '../../gpu.ts';
import {
  readImage,
  readJson,
  readTensors,
  reversedWeights,
  rows,
  runParity,
  summaryCell,
} from '../../parity/harness.ts';
import { summarize } from '../../parity/metrics.ts';
import { FACE_PARITY } from './parity.manifest.ts';

const { root } = await gpu();
const files = await readJson<string[]>('face/inputs.json');
const frames = await Promise.all(files.map((name) => readImage('face/' + name)));
const reference = await readTensors('face/reference.safetensors');
const points = rows(reference.get('landmarks')!, frames.length);
const scores = rows(reference.get('scores')!, frames.length);
const sequence = reference.get('sequence')!;
const tracked = rows(reference.get('tracked')!, sequence.length);
expect(frames).toHaveLength(FACE_PARITY.inputs.count);

const mean = (values: number[]) => values.reduce((a, b) => a + b) / values.length;

await runParity({
  manifest: FACE_PARITY,
  load: (_, modelPath) => createFaceTracker({ modelPath }),
  async measure(tracker) {
    const target = root.createBuffer(tracker.schemas.output).$usage('storage');
    const errors = {
      xy: [] as number[],
      tracking: [] as number[],
      z: [] as number[],
      scores: [] as number[],
      pucker: [] as number[],
    };
    try {
      for (const [i, frame] of frames.entries()) {
        tracker.reset();
        const face = await tracker.trackFace(frame);
        const { width, height } = frame;
        const source = root.device.createTexture({
          size: [width, height],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
        });
        try {
          root.device.queue.writeTexture(
            { texture: source },
            new Uint8Array(frame.data),
            { bytesPerRow: width * 4 },
            [width, height],
          );
          tracker.reset();
          tracker.encodeTrackFace({ source, target });
          const data = await target.read();
          expect(data.presence).toBe(face?.presence ?? 0);
          if (!face) {
            // A missed face must fail every gate, even for an expression near zero.
            for (const values of Object.values(errors)) values.push(Infinity);
            continue;
          }
          expect(data.landmarks).toEqual(face.landmarks);
          expect(Array.from(data.blendshapes)).toEqual(
            FACE_BLENDSHAPES.map((key) => face.blendshapes[key]),
          );
          const delta = face.landmarks
            .flatMap(({ x, y, z }) => [x, y, z])
            .map((v, j) => Math.abs(v - points[i]![j]!));
          errors.xy.push(mean(delta.filter((_, j) => j % 3 !== 2)));
          errors.z.push(mean(delta.filter((_, j) => j % 3 === 2)));
          errors.scores.push(
            mean(
              FACE_BLENDSHAPES.map((key, j) => Math.abs(face.blendshapes[key] - scores[i]![j]!)),
            ),
          );
          errors.pucker.push(Math.abs(face.blendshapes.mouthPucker - scores[i]![38]!));
        } finally {
          source.destroy();
        }
      }
      // The reference also loses the fast-moving face mid-turn. A missed
      // detection or an extra face fails the gate before comparing positions.
      tracker.reset();
      const { width, height } = frames[0]!;
      const blank = imageBuffer(new Uint8Array(width * height), width, height, 'gray');
      for (const [tick, index] of sequence.entries()) {
        const face = await tracker.trackFace(index < 0 ? blank : frames[index]!);
        const expected = tracked[tick]!;
        if (Boolean(face) !== expected.some((v) => v !== 0)) errors.tracking.push(Infinity);
        else if (face) {
          const values = face.landmarks.flatMap(({ x, y }) => [x, y]);
          errors.tracking.push(mean(values.map((v, j) => Math.abs(v - expected[j]!))));
        }
      }
    } finally {
      target.destroy();
    }
    const entries = Object.entries(errors).map(
      ([name, values]) => [name, summarize(values)] as const,
    );
    return {
      cells: Object.fromEntries(entries.map(([name, stats]) => [name, summaryCell(stats)])),
      metrics: Object.fromEntries(entries.map(([name, stats]) => [name, stats.max])),
    };
  },
  broken: {
    label: 'first detector convolution reversed',
    weights: (path) => reversedWeights(path, 'detector.stem.weight'),
  },
});
