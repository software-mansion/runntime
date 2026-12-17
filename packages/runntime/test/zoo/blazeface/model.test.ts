/** BlazeFace as a Node test sees it, with no GPU: the graph forward()
 *  builds, and the checkpoint's names. The parity test checks the numbers;
 *  this one runs where no GPU is. */
import { describe, expect, it } from 'vitest';
import { pending, type Value } from '../../../src/core/graph/value.ts';
import { nn } from '../../../src/core/index.ts';
import type { AnyModule } from '../../../src/core/nn/module.ts';
import { BlazeFaceModel } from '../../../src/zoo/blazeface/model.ts';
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

describe('BlazeFaceModel', () => {
  const model = withoutWeights(new BlazeFaceModel());

  it('gives the scores and the boxes of 2 anchors a cell at 16 × 16 and 6 at 8 × 8', () => {
    const outputs = model.forward(input([3, 128, 128]));
    expect(outputs.map(({ score, box }) => [score.shape.dims, box.shape.dims])).toEqual([
      [
        [2, 16, 16],
        [2 * 16, 16, 16],
      ],
      [
        [6, 8, 8],
        [6 * 16, 8, 8],
      ],
    ]);
  });

  it("names its parameters as the checkpoint's", () => {
    const names = [...model.namedParameters()].map(([name]) => name);
    // A weight and a bias for the first conv, the 2 convs of 16 blocks and
    // the 2 convs of 2 heads.
    expect(names.length).toBe(2 * (1 + 2 * 16 + 2 * 2));
    expect(names).toEqual(
      expect.arrayContaining([
        'stem.conv.weight',
        'blocks.0.depthwise.bias',
        'blocks.15.pointwise.weight',
        'heads.0.score.weight',
        'heads.1.box.bias',
      ]),
    );
  });

  it('has a ReLU in the first conv only: a block clips after its sum', () => {
    const withActivation = [...model.namedModules()].flatMap(([name, layer]) =>
      layer instanceof nn.Conv2d && layer.opts.activation !== undefined
        ? [[name, layer.opts.activation]]
        : [],
    );
    expect(withActivation).toEqual([['stem.conv', 'relu']]);
  });

  it('adds the input of a block that keeps its shape to its convs, then clips at 0', () => {
    // Block 0: 24 channels at 64 pixels, in and out.
    const block = model.blocks.items[0]!;
    const x = hwc4Input(24, 64, 64);
    const out = block.forward(x);
    expect(out.shape).toEqual(x.shape);
    expect(out.pending!.op).toBe('clampScalar');
    // The depthwise conv reads the input, and so does the sum.
    const readers = readersOf(graphOf([out]), x);
    expect(readers.length).toBe(2);
    const sums = readers.filter((value) => dependsOn(value, block.pointwise.weight.value));
    expect(sums.length).toBe(1);
    expect(out.pending!.inputs).toContain(sums[0]);
  });

  it('gives the input channels of zeros for the sum where a block widens', () => {
    // Block 4: 36 channels to 42, at stride 1.
    const block = model.blocks.items[4]!;
    const x = hwc4Input(36, 32, 32);
    const out = block.forward(x);
    expect(out.shape).toEqual(hwc4Input(42, 32, 32).shape);
    const besideConvs = readersOf(graphOf([out]), x).filter(
      (value) => !dependsOn(value, block.depthwise.weight.value),
    );
    expect(besideConvs.map((value) => [value.pending!.op, value.shape.dims])).toEqual([
      ['padChannelsHwc4', [42, 32, 32]],
    ]);
  });

  it('halves the input of a stride 2 block for the sum with a max pool', () => {
    // Block 2: 28 channels to 32, at stride 2.
    const block = model.blocks.items[2]!;
    const x = hwc4Input(28, 64, 64);
    const out = block.forward(x);
    expect(out.shape).toEqual(hwc4Input(32, 32, 32).shape);
    const besideConvs = readersOf(graphOf([out]), x).filter(
      (value) => !dependsOn(value, block.depthwise.weight.value),
    );
    expect(besideConvs.map((value) => value.shape.dims)).toEqual([[28, 32, 32]]);
  });

  // TensorFlow's SAME at stride 2 on an even input takes k − 2 pixels of
  // zeros in all, the smaller half before the image.
  it('pads its stride 2 convs one less before than after', () => {
    const convs = [...model.namedModules()].flatMap(([name, layer]) =>
      layer instanceof nn.Conv2d && layer.opts.stride === 2 ? [{ name, ...layer.opts }] : [],
    );
    expect(
      convs.map(({ name, kernelSize, padTop, padBottom, padLeft, padRight }) => ({
        name,
        kernelSize,
        pads: [padTop, padBottom, padLeft, padRight],
      })),
    ).toEqual([
      { name: 'stem.conv', kernelSize: 5, pads: [1, 2, 1, 2] },
      { name: 'blocks.2.depthwise', kernelSize: 3, pads: [0, 1, 0, 1] },
      { name: 'blocks.5.depthwise', kernelSize: 3, pads: [0, 1, 0, 1] },
      { name: 'blocks.11.depthwise', kernelSize: 3, pads: [0, 1, 0, 1] },
    ]);
  });
});
