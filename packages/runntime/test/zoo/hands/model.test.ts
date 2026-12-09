/** The two hand networks as a Node test sees them, with no GPU: the graph
 *  forward() builds, and the weight a stride 2 conv loads. The parity test
 *  checks the numbers; this one runs where no GPU is. */
import { describe, expect, it } from 'vitest';
import { pending, type OpName, type Value } from '../../../src/core/graph/value.ts';
import { ACT_CODE } from '../../../src/core/kernels/activations.ts';
import type { AnyModule } from '../../../src/core/nn/module.ts';
import { memoryStateDict } from '../../../src/core/weights/safetensors.ts';
import { HandsModel } from '../../../src/zoo/hands/model.ts';
import { hwc4Input, input } from '../../core/graph/values.ts';

/** Binds every parameter to a stand-in of its declared shape, so forward()
 *  can build its graph without weights. */
function withoutWeights<M extends AnyModule>(model: M): M {
  for (const [, parameter] of model.namedParameters()) {
    parameter.bind(pending(parameter.shape, 'reshape', []));
  }
  return model;
}

/** Every value `outputs` are computed from, themselves included, once. */
function graphOf(outputs: readonly Value[]): Value[] {
  const seen = new Set<Value>();
  const visit = (value: Value) => {
    if (seen.has(value)) return;
    seen.add(value);
    value.pending?.inputs.forEach(visit);
  };
  outputs.forEach(visit);
  return [...seen];
}

const withOp = (values: readonly Value[], op: OpName) =>
  values.filter((value) => value.pending?.op === op);

/** Where conv2d keeps its activation in `attrs`: kH, kW, stride, padding,
 *  groups, hasBias, activation. */
const CONV_ACTIVATION = 6;

describe('PalmDetectorModel', () => {
  const { palm } = withoutWeights(new HandsModel());

  it('ends the first conv, every block and both steps up in a PReLU', () => {
    const graph = graphOf(
      palm.forward(input([3, 192, 192])).flatMap(({ score, box }) => [score, box]),
    );
    // The first conv, 4 blocks at 96 pixels and 5 at each of 48, 24, 12 and
    // 6, and the two steps back up to 12 and 24, each a conv and 2 blocks.
    expect(withOp(graph, 'preluHwc4').length).toBe(1 + 4 + 4 * 5 + 2 * (1 + 2));
    // No conv has an activation of its own.
    const activations = withOp(graph, 'conv2dHwc4').map(
      (conv) => conv.pending!.attrs![CONV_ACTIVATION],
    );
    expect(new Set(activations)).toEqual(new Set([ACT_CODE.none]));
  });

  it('adds the input of a block to its convs, before the PReLU', () => {
    // Block 0: 32 channels at stride 1.
    const x = hwc4Input(32, 96, 96);
    const out = palm.blocks.items[0]!.forward(x);
    expect(out.pending?.op).toBe('preluHwc4');
    const sum = out.pending!.inputs[0]!;
    expect(sum.pending?.op).toBe('add');
    expect(sum.pending!.inputs[0]).toBe(x);
    expect(sum.pending!.inputs[1]!.pending?.op).toBe('conv2dHwc4');
  });

  it('pools the input of a stride 2 block for the sum, with zeros as its new channels', () => {
    // Block 4: 32 channels to 64, at stride 2.
    const x = hwc4Input(32, 96, 96);
    const sum = palm.blocks.items[4]!.forward(x).pending!.inputs[0]!;
    const skip = sum.pending!.inputs[0]!;
    expect(skip.shape.dims).toEqual([64, 48, 48]);
    expect(skip.pending?.op).toBe('concatChannelsHwc4');
    const [pooled, zeros] = skip.pending!.inputs;
    expect(pooled!.pending?.op).toBe('maxPool2dHwc4');
    expect(pooled!.pending!.inputs[0]).toBe(x);
    expect(zeros!.pending?.op).toBe('mulScalar');
    expect(zeros!.pending?.scalar).toBe(0);
  });
});

describe('HandLandmarksModel', () => {
  const { landmarks } = withoutWeights(new HandsModel());
  const out = landmarks.forward(input([3, 224, 224]));
  const graph = graphOf([out.landmarks, out.presence, out.handedness, out.worldLandmarks]);

  it('clips at 6 after every conv but the one that narrows a block', () => {
    const activations = withOp(graph, 'conv2dHwc4').map(
      (conv) => conv.pending!.attrs![CONV_ACTIVATION],
    );
    const count = (code: number) => activations.filter((activation) => activation === code).length;
    // The first conv, the widening conv of 14 blocks (the first block has
    // none), the depthwise conv of all 15, and the two convs after them.
    expect(count(ACT_CODE.relu6)).toBe(1 + 14 + 15 + 2);
    // The narrowing conv of each block.
    expect(count(ACT_CODE.none)).toBe(15);
    expect(activations.length).toBe(47);
  });

  it('adds the input of the 9 blocks that keep their shape', () => {
    expect(withOp(graph, 'add').length).toBe(9);
  });
});

describe('a stride 2 conv', () => {
  // TensorFlow's SAME at stride 2 on an even input pads nothing before the
  // image and one pixel after it: output i reads pixels 2i to 2i + 2. The
  // conv runs with torch's padding of 1, from pixel 2i − 1, so the kernel
  // it loads has a row and a column of zeros in front.
  it('loads its 3×3 kernel a row and a column in, in a 4×4 one', async () => {
    const { conv } = new HandsModel().landmarks.stem;
    const checkpoint = memoryStateDict({
      'stem.weight': { data: Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]), shape: [1, 1, 3, 3] },
    });
    conv.transformStateDict(checkpoint, 'stem');
    const weight = checkpoint.tensors.get('stem.weight')!;
    expect(weight.shape).toEqual([1, 1, 4, 4]);
    expect([...(await weight.f32())]).toEqual([0, 0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9]);
  });

  it('keeps the kernel of a stride 1 conv', () => {
    const { depthwise } = new HandsModel().landmarks.tail;
    const checkpoint = memoryStateDict({
      'tail.weight': { data: new Float32Array(9), shape: [1, 1, 3, 3] },
    });
    const before = checkpoint.tensors.get('tail.weight');
    depthwise.transformStateDict(checkpoint, 'tail');
    expect(checkpoint.tensors.get('tail.weight')).toBe(before);
  });
});
