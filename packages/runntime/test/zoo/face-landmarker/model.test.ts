/** The face landmark model as a Node test sees it, with no GPU: the graph
 *  forward() builds, and how its convs are made. The parity test checks the
 *  numbers; this one runs where no GPU is. */
import { describe, expect, it } from 'vitest';
import { pending, type Value } from '../../../src/core/graph/value.ts';
import { nn } from '../../../src/core/index.ts';
import type { AnyModule } from '../../../src/core/nn/module.ts';
import { FaceLandmarksModel } from '../../../src/zoo/face-landmarker/model.ts';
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

describe('FaceLandmarksModel', () => {
  const model = withoutWeights(new FaceLandmarksModel());

  it('gives 478 landmarks of 3 values and one presence for a 256 pixel crop', () => {
    const out = model.forward(input([3, 256, 256]));
    expect(out.landmarks.shape).toMatchObject({ dims: [1434, 1, 1], dtype: 'f32' });
    expect(out.presence.shape).toMatchObject({ dims: [1, 1, 1], dtype: 'f32' });
  });

  it('names its parameters as the checkpoint does', () => {
    const names = [...model.namedParameters()].map(([name]) => name);
    // The first conv and its PReLU, 34 blocks of 3 convs and 2 PReLUs, the
    // depthwise conv without a bias, and 2 heads.
    expect(names.length).toBe(3 + 34 * 7 + 4);
    expect(names).toEqual(
      expect.arrayContaining([
        'stem.conv.weight',
        'stem.conv.bias',
        'stem.prelu.weight',
        'blocks.0.narrow.weight',
        'blocks.0.narrow.bias',
        'blocks.0.narrow_prelu.weight',
        'blocks.0.depthwise.weight',
        'blocks.0.pointwise.weight',
        'blocks.0.pointwise.bias',
        'blocks.0.prelu.weight',
        'blocks.33.prelu.weight',
        'landmarks.weight',
        'landmarks.bias',
        'presence.weight',
        'presence.bias',
      ]),
    );
    expect(names).not.toContain('blocks.0.depthwise.bias');
  });

  it('runs the PReLU after the first conv, and twice in every block', () => {
    const out = model.forward(input([3, 256, 256]));
    const graph = graphOf([out.landmarks, out.presence]);
    const slopes = [...model.namedModules()].flatMap(([, layer]) =>
      layer instanceof nn.PReLU ? [layer.weight.value] : [],
    );
    // 4 blocks at 128 pixels and 5 at each of 64, 32, 16, 8, 4 and 2.
    expect(slopes.length).toBe(1 + 2 * (4 + 6 * 5));
    expect(slopes.filter((slope) => readersOf(graph, slope).length === 0)).toEqual([]);
    // No conv has an activation of its own.
    expect(convsOf(model).filter(({ activation }) => activation !== undefined)).toEqual([]);
  });

  it('adds the input of a block to its convs', () => {
    // Block 0: 16 channels at stride 1, through 8.
    const block = model.blocks.items[0]!;
    const x = hwc4Input(16, 128, 128);
    const out = block.forward(x);
    expect(out.shape.dims).toEqual([16, 128, 128]);
    expect(block.narrow.forward(x).shape.dims).toEqual([8, 128, 128]);
    // The first conv reads the input, and so does the sum, which also has
    // the convs' output.
    const readers = readersOf(graphOf([out]), x);
    expect(readers.length).toBe(2);
    const sums = readers.filter((value) => dependsOn(value, block.pointwise.weight.value));
    expect(sums.length).toBe(1);
    expect(sums[0]!.pending!.inputs).toContain(x);
  });

  it.each([
    // Block 4: 16 channels to 32. Block 19: 128 to 128.
    { block: 4, channels: 16, size: 128, outChannels: 32 },
    { block: 19, channels: 128, size: 16, outChannels: 128 },
  ])(
    'halves the input of block $block for the sum, and gives $outChannels channels',
    ({ block: index, channels, size, outChannels }) => {
      const block = model.blocks.items[index]!;
      const x = hwc4Input(channels, size, size);
      const out = block.forward(x);
      expect(out.shape.dims).toEqual([outChannels, size / 2, size / 2]);
      // Next to the first conv, the input is read at half its size.
      const besideConvs = readersOf(graphOf([out]), x).filter(
        (value) => !dependsOn(value, block.narrow.weight.value),
      );
      expect(besideConvs.map((value) => value.shape.dims)).toEqual([
        [channels, size / 2, size / 2],
      ]);
    },
  );
});

describe('the convs of FaceLandmarksModel', () => {
  const convs = convsOf(new FaceLandmarksModel());
  const pads = ({ padding, padTop, padBottom, padLeft, padRight }: (typeof convs)[number]) => ({
    padding,
    padTop,
    padBottom,
    padLeft,
    padRight,
  });
  const NONE = {
    padding: undefined,
    padTop: undefined,
    padBottom: undefined,
    padLeft: undefined,
    padRight: undefined,
  };

  // TensorFlow's SAME gives ceil(in / stride) outputs. A 3×3 kernel at
  // stride 2 on an even input takes one pixel of zeros, after the image.
  it('pad the first conv after the image only', () => {
    const stem = convs.find(({ name }) => name === 'stem.conv')!;
    expect(stem).toMatchObject({ kernelSize: 3, stride: 2 });
    expect(pads(stem)).toEqual({ ...NONE, padTop: 0, padBottom: 1, padLeft: 0, padRight: 1 });
  });

  // At stride 1 SAME takes one pixel of zeros on every side of a 3×3 kernel.
  it('pad the 34 depthwise convs by one pixel on every side', () => {
    const depthwise = convs.filter(({ name }) => name.endsWith('.depthwise'));
    expect(depthwise.length).toBe(34);
    for (const conv of depthwise) {
      expect(conv).toMatchObject({ kernelSize: 3, bias: false });
      expect(conv.stride ?? 1).toBe(1);
      expect(pads(conv)).toEqual({ ...NONE, padding: 1 });
    }
  });

  // A 2×2 kernel at stride 2 covers an even input with no zeros, and so
  // does a 1×1 kernel at stride 1.
  it('pad no other conv', () => {
    const others = convs.filter(({ name }) => name !== 'stem.conv' && !name.endsWith('.depthwise'));
    expect(others.map(pads).filter((pad) => Object.values(pad).some(Boolean))).toEqual([]);
    const halving = others.filter(({ stride }) => stride === 2);
    // The blocks that start stages 2 to 7.
    expect(halving.map(({ name }) => name)).toEqual(
      [4, 9, 14, 19, 24, 29].map((block) => `blocks.${block}.narrow`),
    );
    expect(halving.filter(({ kernelSize }) => kernelSize !== 2)).toEqual([]);
  });

  it('read the whole 2 pixel map in each head', () => {
    const heads = convs.filter(({ name }) => name === 'landmarks' || name === 'presence');
    expect(heads.map(({ kernelSize }) => kernelSize)).toEqual([2, 2]);
  });
});
