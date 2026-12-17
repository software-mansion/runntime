/** Captured forwards of the three networks, interleaved with GPU crop,
 *  projection and tracking passes in the caller's command encoder. */
import { d } from 'typegpu';
import {
  createRegionToChw,
  createResourceScope,
  defaultRoot,
  evalValues,
  gpuExecutor,
  materialized,
  matrix,
  narrowBuffer,
  tensor3d,
  warmUp,
  withAsyncCompile,
  type LazyStateDict,
  type Value,
  type ValueMeta,
} from '../../core/internal.ts';
import type { ModelLoadOptions } from '../load.ts';
import { BLENDSHAPE_LANDMARKS } from './landmarks.ts';
import { DETECTOR_SIZE, FaceModel, MESH_SIZE } from './model.ts';
import { createFacePipeline, type FaceThresholds } from './pipeline.ts';

/** Builds a replay for each network and owns its fixed-size inputs and outputs. */
export async function createFaceModels(weights: LazyStateDict, opts: ModelLoadOptions) {
  const root = defaultRoot();
  const scope = createResourceScope();
  try {
    const model = scope.track(new FaceModel());
    await model.loadStateDict(weights, { onProgress: opts.onProgress });
    const warm = opts.warmUp !== false;
    const capture = async (shape: ValueMeta, forward: (x: Value) => Value[]) => {
      const executor = scope.track(gpuExecutor(root));
      const input = root.createBuffer(d.arrayOf(d.f32, shape.elems)).$usage('storage');
      scope.track({ dispose: () => input.destroy() });
      const record = () =>
        executor.captureFrame(() => {
          const outputs = forward(materialized(shape, input));
          evalValues(outputs, executor);
          return outputs;
        });
      const frame = warm ? withAsyncCompile(root.device, record) : record();
      await frame.ready;
      // A blank frame has no face. Check raw outputs before masking.
      if (warm)
        await warmUp(
          root.device,
          async () => {
            const read = executor.readbackManyOnSubmit(frame.targets);
            frame.replay();
            return Float32Array.from((await read).flatMap((values) => Array.from(values)));
          },
          'face tracking warm-up',
        );
      // Every network ends in f32, including both f16 conv networks.
      const outputs = frame.targets.map((v) => narrowBuffer(v.buffer, 'f32'));
      return { input, outputs, encode: frame.encodeReplay };
    };
    const detector = await capture(tensor3d(3, DETECTOR_SIZE, DETECTOR_SIZE), (x) =>
      model.detector.forward(x),
    );
    const mesh = await capture(tensor3d(3, MESH_SIZE, MESH_SIZE), (x) =>
      model.landmarks.forward(x),
    );
    const mixer = await capture(matrix(BLENDSHAPE_LANDMARKS.length, 2), (x) => [
      model.blendshapes.forward(x),
    ]);
    const image = scope.track(createRegionToChw(root, DETECTOR_SIZE));
    const crop = scope.track(createRegionToChw(root, MESH_SIZE, { outside: 'edge' }));
    const pipeline = scope.track(
      createFacePipeline(root, {
        detector: detector.outputs,
        size: image.size,
        crop,
        points: mesh.outputs[0]!,
        presence: mesh.outputs[1]!,
        input: mixer.input,
        scores: mixer.outputs[0]!,
      }),
    );
    if (warm) {
      await Promise.all([
        image.compile(),
        pipeline.locate.initAsync(),
        pipeline.project.initAsync(),
        pipeline.expressions.initAsync(),
      ]);
    }
    return {
      encode(
        encoder: GPUCommandEncoder,
        source: GPUTexture | GPUExternalTexture,
        target: GPUBuffer,
        thresholds: FaceThresholds,
      ) {
        const result = pipeline.bind(target);
        pipeline.encodeThresholds(encoder, thresholds);
        image.encode(encoder, source, detector.input);
        detector.encode(encoder);
        const locate = encoder.beginComputePass();
        pipeline.locate.with(locate).dispatchWorkgroups(1);
        locate.end();
        crop.encode(encoder, source, mesh.input);
        mesh.encode(encoder);
        const project = encoder.beginComputePass();
        pipeline.project.with(project).with(result).dispatchWorkgroups(1);
        project.end();
        mixer.encode(encoder);
        const expressions = encoder.beginComputePass();
        pipeline.expressions.with(expressions).with(result).dispatchWorkgroups(1);
        expressions.end();
      },
      reset: pipeline.reset,
      dispose: scope.dispose,
    };
  } catch (err) {
    scope.dispose();
    throw err;
  }
}
