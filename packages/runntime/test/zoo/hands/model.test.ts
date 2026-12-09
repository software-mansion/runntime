/** The two hand networks as a Node test sees them, with no GPU: the graph
 *  forward() builds, and the weight a stride 2 conv loads. The parity test
 *  checks the numbers; this one runs where no GPU is. */
import { describe, expect, it } from 'vitest';
import { pending, type Value } from '../../../src/core/graph/value.ts';
import { nn } from '../../../src/core/index.ts';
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

/** The values of `graph` computed straight from `input`. */
const readersOf = (graph: readonly Value[], input: Value) =>
  graph.filter((value) => value.pending?.inputs.includes(input));

/** Whether `value`, or a value it is computed from, reads `input`. */
const dependsOn = (value: Value, input: Value) => readersOf(graphOf([value]), input).length > 0;

/** The convs of `model` by name, with the options each was made with. */
const convsOf = (model: AnyModule) =>
  [...model.namedModules()].flatMap(([name, layer]) =>
    layer instanceof nn.Conv2d ? [{ name, ...layer.opts }] : [],
  );

describe('PalmDetectorModel', () => {
  const { palm } = withoutWeights(new HandsModel());

  it('runs the PReLU after the first conv, every block and both steps up', () => {
    const graph = graphOf(
      palm.forward(input([3, 192, 192])).flatMap(({ score, box }) => [score, box]),
    );
    const slopes = [...palm.namedModules()].flatMap(([, layer]) =>
      layer instanceof nn.PReLU ? [layer.weight.value] : [],
    );
    // The first conv, 4 blocks at 96 pixels and 5 at each of 48, 24, 12 and
    // 6, and the two steps back up to 12 and 24, each a conv and 2 blocks.
    expect(slopes.length).toBe(1 + 4 + 4 * 5 + 2 * (1 + 2));
    // forward() reads the slopes of every one of them.
    expect(slopes.filter((slope) => readersOf(graph, slope).length === 0)).toEqual([]);
    // No conv has an activation of its own.
    expect(convsOf(palm).filter(({ activation }) => activation !== undefined)).toEqual([]);
  });

  it('adds the input of a block to its convs', () => {
    // Block 0: 32 channels at stride 1.
    const block = palm.blocks.items[0]!;
    const x = hwc4Input(32, 96, 96);
    const graph = graphOf([block.forward(x)]);
    // The depthwise conv reads the input, and so does the sum, which also
    // has the convs' output.
    const readers = readersOf(graph, x);
    expect(readers.length).toBe(2);
    const sums = readers.filter((value) => dependsOn(value, block.pointwise.weight.value));
    expect(sums.length).toBe(1);
    expect(sums[0]!.pending!.inputs).toContain(x);
  });

  it('halves the input of a stride 2 block for the sum, and doubles its channels', () => {
    // Block 4: 32 channels to 64, at stride 2.
    const block = palm.blocks.items[4]!;
    const x = hwc4Input(32, 96, 96);
    const out = block.forward(x);
    expect(out.shape.dims).toEqual([64, 48, 48]);
    // Next to the depthwise conv, the input is read at half its size.
    const besideConvs = readersOf(graphOf([out]), x).filter(
      (value) => !dependsOn(value, block.depthwise.weight.value),
    );
    expect(besideConvs.map((value) => value.shape.dims)).toEqual([[32, 48, 48]]);
  });
});

describe('HandLandmarksModel', () => {
  const { landmarks } = withoutWeights(new HandsModel());

  it('clips at 6 after every conv but the one that narrows a block', () => {
    const convs = convsOf(landmarks);
    const narrowing = convs.filter(({ name }) => name.endsWith('.project'));
    expect(narrowing.length).toBe(15);
    expect(narrowing.filter(({ activation }) => activation !== undefined)).toEqual([]);
    // The first conv, the widening conv of 14 blocks (the first block has
    // none), the depthwise conv of all 15, and the two convs after them.
    const others = convs.filter(({ name }) => !name.endsWith('.project'));
    expect(others.length).toBe(1 + 14 + 15 + 2);
    expect(others.filter(({ activation }) => activation !== 'relu6')).toEqual([]);
  });

  it('adds the input of a block that keeps its shape', () => {
    // Block 2: 24 channels at 56 pixels, in and out.
    const block = landmarks.blocks.items[2]!;
    const x = hwc4Input(24, 56, 56);
    const out = block.forward(x);
    expect(out.pending!.inputs).toContain(x);
    expect(dependsOn(out, block.project.weight.value)).toBe(true);
  });

  it('adds nothing in a block that changes its shape', () => {
    // Block 1: 16 channels to 24, at stride 2. Only its first conv reads x.
    const block = landmarks.blocks.items[1]!;
    const x = hwc4Input(16, 112, 112);
    expect(readersOf(graphOf([block.forward(x)]), x).length).toBe(1);
  });
});

describe('the stride 2 convs', () => {
  // TensorFlow's SAME at stride 2 on an even input pads (k − 1) / 2 − 1
  // pixels before the image and (k − 1) / 2 after it. The conv runs with
  // torch's padding of (k − 1) / 2 on both sides and a kernel of k + 1,
  // whose first row and column are zeros.
  it.each([
    { network: 'palm' as const, kernels: [5, 5, 5, 5, 5] },
    // The first conv, then blocks 1, 3, 5 and 11.
    { network: 'landmarks' as const, kernels: [3, 3, 5, 3, 5] },
  ])('of $network run one tap larger, padded as a kernel of $kernels', ({ network, kernels }) => {
    const convs = convsOf(new HandsModel()[network]).filter(({ stride }) => stride === 2);
    expect(convs.map(({ kernelSize }) => kernelSize)).toEqual(kernels.map((k) => k + 1));
    expect(convs.map(({ padding }) => padding)).toEqual(kernels.map((k) => (k - 1) / 2));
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
