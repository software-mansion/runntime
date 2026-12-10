/** The two hand networks as a Node test sees them, with no GPU: the graph
 *  forward() builds, and how its convs are padded. The parity test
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

describe('the padding of the convs', () => {
  const pads = ({ padTop, padBottom, padLeft, padRight }: ReturnType<typeof convsOf>[number]) => ({
    padTop,
    padBottom,
    padLeft,
    padRight,
  });

  // TensorFlow's SAME gives ceil(in / stride) outputs. At stride 2 on an
  // even input that takes k − 2 pixels of zeros in all, the smaller half
  // before the image: 0 and 1 for a 3×3 kernel, 1 and 2 for a 5×5 one.
  it.each([
    { network: 'palm' as const, kernels: [5, 5, 5, 5, 5] },
    // The first conv, then blocks 1, 3, 5 and 11.
    { network: 'landmarks' as const, kernels: [3, 3, 5, 3, 5] },
  ])(
    'of $network at stride 2 is one less before than after, for $kernels',
    ({ network, kernels }) => {
      const convs = convsOf(new HandsModel()[network]).filter(({ stride }) => stride === 2);
      expect(convs.map(({ kernelSize }) => kernelSize)).toEqual(kernels);
      expect(convs.map(pads)).toEqual(
        kernels.map((k) => {
          const before = Math.floor((k - 2) / 2);
          const after = k - 2 - before;
          return { padTop: before, padBottom: after, padLeft: before, padRight: after };
        }),
      );
      expect(convs.filter(({ padding }) => padding !== undefined)).toEqual([]);
    },
  );

  // At stride 1 SAME takes k − 1 pixels of zeros, half on each side.
  it.each(['palm', 'landmarks'] as const)(
    'of %s at stride 1 is the same on every side',
    (network) => {
      const convs = convsOf(new HandsModel()[network]).filter(
        ({ stride = 1, kernelSize }) => stride === 1 && kernelSize !== 1,
      );
      expect(convs.length).toBeGreaterThan(0);
      for (const conv of convs) {
        // Every kernel of these networks is square.
        const half = (Number(conv.kernelSize) - 1) / 2;
        expect({ name: conv.name, ...pads(conv) }).toEqual({
          name: conv.name,
          padTop: half,
          padBottom: half,
          padLeft: half,
          padRight: half,
        });
      }
    },
  );

  it.each(['palm', 'landmarks'] as const)('of the 1×1 convs of %s is none', (network) => {
    const convs = convsOf(new HandsModel()[network]).filter(({ kernelSize }) => kernelSize === 1);
    expect(convs.length).toBeGreaterThan(0);
    expect(
      convs.filter((conv) => conv.padding !== undefined || Object.values(pads(conv)).some(Boolean)),
    ).toEqual([]);
  });
});

describe('a stride 2 conv', () => {
  it.each([
    { name: "the palm detector's first conv", network: 'palm' as const, size: 192, kernel: 5 },
    {
      name: "the landmark model's first conv",
      network: 'landmarks' as const,
      size: 224,
      kernel: 3,
    },
  ])('$name halves a $size pixel image', ({ network, size, kernel }) => {
    const { conv } = withoutWeights(new HandsModel())[network].stem;
    expect(conv.weight.shape.dims).toEqual([conv.outChannels, 3 * kernel * kernel]);
    const out = conv.forward(hwc4Input(3, size, size));
    expect(out.shape).toEqual(hwc4Input(conv.outChannels, size / 2, size / 2).shape);
  });

  it('loads the kernel as the checkpoint stores it', () => {
    const { conv } = new HandsModel().landmarks.stem;
    const checkpoint = memoryStateDict({
      'stem.weight': { data: new Float32Array(24 * 3 * 9), shape: [24, 3, 3, 3] },
    });
    const stored = checkpoint.tensors.get('stem.weight');
    conv.transformStateDict?.(checkpoint, 'stem');
    expect(checkpoint.tensors.get('stem.weight')).toBe(stored);
  });
});
