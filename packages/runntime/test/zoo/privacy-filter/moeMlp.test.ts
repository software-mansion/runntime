import { describe, expect, it, vi } from 'vitest';
import { pending, type Value } from '../../../src/core/graph/value.ts';
import { f16ToF32 } from '../../../src/core/weights/convert.ts';
import {
  bufferSource,
  fromSafetensors,
  type LazyStateDict,
} from '../../../src/core/weights/safetensors.ts';
import { EagerMoeMlp } from '../../../src/zoo/privacy-filter/moeMlp.ts';
import { checkpoint, quantFile, type QuantEntry } from '../../core/weights/checkpoint.ts';

// topk routes over at least 4 experts.
const [EXPERTS, HIDDEN] = [4, 8];
const EXPERT_ROWS = EXPERTS * HIDDEN;

const count = (length: number, from = 0) => Array.from({ length }, (_, i) => from + i);

/** The router and the expert biases of a checkpoint of the MLP alone. Every
 *  value is exact in f16. */
const FLOATS = {
  'router.weight': { values: count(EXPERT_ROWS), shape: [EXPERTS, HIDDEN] },
  'router.bias': { values: count(EXPERTS), shape: [EXPERTS] },
  'experts.gate_up_proj_bias': {
    values: count(EXPERTS * 2 * HIDDEN, 300),
    shape: [EXPERTS, 2 * HIDDEN],
  },
  'experts.down_proj_bias': { values: count(EXPERT_ROWS, 400), shape: [EXPERTS, HIDDEN] },
};

/** Loads `sd` into an MLP, with what was uploaded for each bound Value. The
 *  load must not warn: every tensor of the file is read. */
async function load(sd: LazyStateDict, half = false) {
  const mlp = new EagerMoeMlp({ experts: EXPERTS, hidden: HIDDEN });
  if (half) mlp.half();
  const uploaded = new Map<Value, number[]>();
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
  try {
    await mlp.loadStateDict(sd, {
      upload: (data, shape) => {
        const value = pending(shape, 'reshape', []);
        uploaded.set(value, [...(data instanceof Uint16Array ? f16ToF32(data) : data)]);
        return value;
      },
    });
    expect(warn).not.toHaveBeenCalled();
  } finally {
    warn.mockRestore();
  }
  return { mlp, uploaded };
}

const activations = (rows: number, dtype: 'f32' | 'f16' = 'f32') =>
  pending({ elems: rows * HIDDEN, dtype, dims: [rows, HIDDEN] }, 'reshape', []);

describe('the experts of EagerMoeMlp', () => {
  it.for([
    { dtype: 'F32', half: false },
    { dtype: 'F16', half: true },
  ] as const)('load a $dtype gate_up_proj as its gate and up halves', async ({ dtype, half }) => {
    // [E, K, 2H] and [E, H, K], as the checkpoint has them.
    const gateUp = count(EXPERT_ROWS * 2 * HIDDEN);
    const down = count(EXPERT_ROWS * HIDDEN, 1000);
    const sd = await checkpoint(dtype, {
      ...FLOATS,
      'experts.gate_up_proj': { values: gateUp, shape: [EXPERTS, HIDDEN, 2 * HIDDEN] },
      'experts.down_proj': { values: down, shape: [EXPERTS, HIDDEN, HIDDEN] },
    });
    const { mlp, uploaded } = await load(sd, half);
    const { experts } = mlp;

    // The first half of each row's columns is gate, the second up.
    const halfOf = (values: number[], first: boolean) =>
      values.filter((_, i) => i % (2 * HIDDEN) < HIDDEN === first);
    const type = half ? 'f16' : 'f32';
    for (const [param, dims, values] of [
      [experts._halves.gate_proj, [EXPERT_ROWS, HIDDEN], halfOf(gateUp, true)],
      [experts._halves.up_proj, [EXPERT_ROWS, HIDDEN], halfOf(gateUp, false)],
      [
        experts._halves.gate_proj_bias,
        [EXPERTS, HIDDEN],
        halfOf(FLOATS['experts.gate_up_proj_bias'].values, true),
      ],
      [
        experts._halves.up_proj_bias,
        [EXPERTS, HIDDEN],
        halfOf(FLOATS['experts.gate_up_proj_bias'].values, false),
      ],
      [experts.down_proj, [EXPERT_ROWS, HIDDEN], down],
    ] as const) {
      expect(param.shape).toEqual({ elems: values.length, dtype: type, dims });
      expect(uploaded.get(param.value)).toEqual(values);
    }
    // The whole gate_up_proj and its bias are never uploaded.
    expect(experts.gate_up_proj.loaded).toBe(false);
    expect(experts.gate_up_proj_bias.loaded).toBe(false);
    expect(mlp.forward(activations(3, type), activations(3, type)).pending?.op).toBe('add');
  });

  /** Ints in [-8, 7], so they fit int4, and scales exact in f16: one per 4
   *  columns of a [K, cols] expert weight, stored [E, K·cols]. */
  const quantEntry = (cols: number, seed: number): QuantEntry => ({
    ints: count(EXPERT_ROWS * cols).map((i) => ((i * 7 + seed) % 16) - 8),
    scales: count((EXPERT_ROWS * cols) / 4).map((i) => (i + seed) / 64),
    shape: [EXPERTS, HIDDEN * cols],
  });

  it.for([8, 4] as const)(
    'load int%i gate_up_proj and down_proj as the ints of the file, scales by group',
    async (bits) => {
      const entries = {
        'experts.gate_up_proj': quantEntry(2 * HIDDEN, 1),
        'experts.down_proj': quantEntry(HIDDEN, 2),
      };
      const floats = Object.fromEntries(
        Object.entries(FLOATS).map(([name, { values, shape }]) => [
          name,
          { data: Float32Array.from(values), shape },
        ]),
      );
      const sd = await fromSafetensors(bufferSource(quantFile(bits, 4, entries, floats)));
      const { mlp, uploaded } = await load(sd);
      const { experts } = mlp;

      for (const [weight, scale, { ints, scales }, cols] of [
        [experts.gate_up_proj, experts.gate_up_proj_scale, entries['experts.gate_up_proj'], 16],
        [experts.down_proj, experts.down_proj_scale, entries['experts.down_proj'], 8],
      ] as const) {
        // Row-major, `bits` per int, lowest bits first.
        const words = new Uint32Array((ints.length * bits) / 32);
        ints.forEach((int, i) => {
          const bit = i * bits;
          words[bit >> 5] = words[bit >> 5]! | ((int & (2 ** bits - 1)) << (bit & 31));
        });
        expect(weight.shape).toEqual({
          elems: words.length,
          dtype: 'quantW',
          dims: [EXPERT_ROWS, cols],
        });
        expect(uploaded.get(weight.value)).toEqual([...words]);

        // The file's [E·K, groups] as [E·groups, K].
        const groups = cols / 4;
        const byGroup = new Array<number>(scales.length);
        for (let e = 0; e < EXPERTS; e++) {
          for (let k = 0; k < HIDDEN; k++) {
            for (let g = 0; g < groups; g++) {
              byGroup[(e * groups + g) * HIDDEN + k] = scales[(e * HIDDEN + k) * groups + g]!;
            }
          }
        }
        expect(scale?.shape).toEqual({
          elems: scales.length,
          dtype: 'f32',
          dims: [EXPERTS * groups, HIDDEN],
        });
        expect(uploaded.get(scale!.value)).toEqual(byGroup);
      }
      expect(uploaded.get(experts.gate_up_proj_bias.value)).toEqual(
        FLOATS['experts.gate_up_proj_bias'].values,
      );
      expect(experts.quantization).toEqual({
        gateUp: { bits, groupSize: 4 },
        down: { bits, groupSize: 4 },
      });
      expect(experts._halves.gate_proj.loaded).toBe(false);
      expect(mlp.forward(activations(3), activations(3)).pending?.op).toBe('moeDown');
    },
  );

  it.for<{ name: string; quant: Record<string, QuantEntry>; groupSize: number; message: string }>([
    {
      name: 'a quantized gate_up_proj with a float down_proj',
      quant: { 'experts.gate_up_proj': quantEntry(2 * HIDDEN, 1) },
      groupSize: 4,
      message:
        "privacy-filter experts: only one of 'experts.gate_up_proj' and 'experts.down_proj' " +
        'is quantized: quantize both or neither',
    },
    {
      name: 'groups longer than a weight row',
      quant: {
        'experts.gate_up_proj': { ...quantEntry(2 * HIDDEN, 1), scales: count(16, 1) },
        'experts.down_proj': { ...quantEntry(HIDDEN, 2), scales: count(8, 1) },
      },
      groupSize: 32,
      message:
        "privacy-filter experts: 'experts.gate_up_proj' is quantized in groups of 32, " +
        'expected a multiple of 4 that divides its 16 columns',
    },
  ])('refuse $name with CHECKPOINT_MISMATCH', async ({ quant, groupSize, message }) => {
    const zeros = (shape: number[]) => ({
      data: new Float32Array(shape.reduce((a, b) => a * b, 1)),
      shape,
    });
    const floats = {
      'router.weight': zeros([EXPERTS, HIDDEN]),
      'router.bias': zeros([EXPERTS]),
      'experts.gate_up_proj_bias': zeros([EXPERTS, 2 * HIDDEN]),
      'experts.down_proj_bias': zeros([EXPERTS, HIDDEN]),
      ...('experts.down_proj' in quant
        ? {}
        : { 'experts.down_proj': zeros([EXPERTS, HIDDEN, HIDDEN]) }),
    };
    const sd = await fromSafetensors(bufferSource(quantFile(8, groupSize, quant, floats)));
    await expect(load(sd)).rejects.toMatchObject({ code: 'CHECKPOINT_MISMATCH', message });
  });
});
