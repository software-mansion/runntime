import { describe, expect, it, vi } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import { CpuParameter } from '../../../src/core/nn/module.ts';
import { bufferSource, fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import {
  renameExportedTensors,
  transformHfPrivacyFilterStateDict,
} from '../../../src/zoo/privacy-filter/stateDictHooks.ts';
import { EagerModel, HIDDEN } from '../../../src/zoo/privacy-filter/model.ts';
import {
  checkpoint,
  contents,
  safetensorsFile,
  storeAsQuantizedRows,
  type Entry,
} from '../../core/weights/checkpoint.ts';
import { chunksFetched, onceInFileOrder } from '../chunkedLoad.ts';
import { hfShapes, zeroFile } from './checkpoints.ts';

const ZERO = { values: [0, 0], shape: [2] };

/** Tensors that bind under their checkpoint name, untouched by the hook. */
const KEPT = [
  'model.layers.0.input_layernorm.weight',
  'model.layers.0.post_attention_layernorm.weight',
  'model.layers.0.self_attn.q_proj.weight',
  'model.layers.0.self_attn.q_proj.bias',
  'model.layers.0.self_attn.k_proj.weight',
  'model.layers.0.self_attn.k_proj.bias',
  'model.layers.0.self_attn.v_proj.weight',
  'model.layers.0.self_attn.v_proj.bias',
  'model.layers.0.self_attn.o_proj.weight',
  'model.layers.0.self_attn.o_proj.bias',
  'model.layers.0.self_attn.sinks',
  'model.layers.0.mlp.router.weight',
  'model.layers.0.mlp.router.bias',
  'model.layers.0.mlp.experts.down_proj_bias',
  'model.embed_tokens.weight',
  'model.norm.weight',
  'score.weight',
];

/** A one-layer checkpoint in the transformers layout, with 2 experts, hidden
 *  1 and expert width 2. Every value is exact in f16. */
const CHECKPOINT: Record<string, Entry> = {
  ...Object.fromEntries(KEPT.map((name) => [name, ZERO])),
  'score.bias': ZERO,
  // [E, K, 2H] = [2, 1, 4]: expert 0 is 1 2 | 3 4, expert 1 is 5 6 | 7 8.
  'model.layers.0.mlp.experts.gate_up_proj': {
    values: [1, 2, 3, 4, 5, 6, 7, 8],
    shape: [2, 1, 4],
  },
  // [E, 2H] = [2, 4]: expert 0 is 10 11 | 12 13, expert 1 is 14 15 | 16 17.
  'model.layers.0.mlp.experts.gate_up_proj_bias': {
    values: [10, 11, 12, 13, 14, 15, 16, 17],
    shape: [2, 4],
  },
  // [E, H, K] = [2, 2, 1].
  'model.layers.0.mlp.experts.down_proj': { values: [1, 2, 3, 4], shape: [2, 2, 1] },
};

describe('transformHfPrivacyFilterStateDict', () => {
  it.for([
    { dtype: 'F32', type: 'f32', elemBytes: 4 },
    { dtype: 'F16', type: 'f16', elemBytes: 2 },
  ] as const)('maps a $dtype checkpoint', async ({ dtype, type, elemBytes }) => {
    const sd = await checkpoint(dtype, CHECKPOINT);
    const total = sd.totalBytes();
    const before = new Map(sd.tensors);
    transformHfPrivacyFilterStateDict(sd);
    const get = (name: string) => sd.tensors.get(name)!;

    const experts = 'model.layers.0.mlp.experts';
    const mapped = ['gluWeight', 'linWeight', 'gluBias', 'linBias', 'down_proj'].map(
      (name) => `${experts}.${name}`,
    );
    // score.bias is dropped.
    expect([...sd.tensors.keys()].sort()).toEqual([...KEPT, ...mapped].sort());
    for (const name of KEPT) expect(get(name)).toBe(before.get(name));

    // Each expert's first half of columns is glu, the second lin, with the
    // expert axis folded into rows.
    for (const [name, shape, values] of [
      ['gluWeight', [2, 2], [1, 2, 5, 6]],
      ['linWeight', [2, 2], [3, 4, 7, 8]],
      ['gluBias', [2, 2], [10, 11, 14, 15]],
      ['linBias', [2, 2], [12, 13, 16, 17]],
    ] as const) {
      const half = get(`${experts}.${name}`);
      expect(half.shape).toEqual(shape);
      expect(half.byteLength).toBe(4 * elemBytes);
      expect(await contents(half)).toEqual({ type, values });
    }

    // down_proj only folds [2, 2, 1] → [4, 1]: the source tensor, reshaped.
    const source = before.get(`${experts}.down_proj`)!;
    const outWeight = get(`${experts}.down_proj`);
    expect(outWeight.shape).toEqual([4, 1]);
    expect(outWeight.byteLength).toBe(4 * elemBytes);
    if (source.kind === 'quant' || outWeight.kind === 'quant') {
      throw new Error('expected float tensors');
    }
    expect([outWeight.kind, outWeight.dtype]).toEqual([source.kind, source.dtype]);
    expect([...(await outWeight.f32())]).toEqual([1, 2, 3, 4]);

    // The dropped score.bias (2 elems) is the only byte loss.
    expect(sd.totalBytes()).toBe(total - 2 * elemBytes);
  });

  // A file stores a quantized [E, K, 2H] as rows [E, K·2H], which the hook
  // cannot split into glu and lin halves per expert.
  it.for([
    'model.layers.0.mlp.experts.gate_up_proj',
    'model.layers.0.mlp.experts.gate_up_proj_bias',
    'model.layers.0.mlp.experts.down_proj',
  ])('refuses a quantized %s with CHECKPOINT_MISMATCH', async (name) => {
    const sd = await checkpoint('F32', CHECKPOINT);
    await storeAsQuantizedRows(sd, name, CHECKPOINT[name]!.values, 2);
    expect(() => transformHfPrivacyFilterStateDict(sd)).toThrow(
      expect.objectContaining({
        code: 'CHECKPOINT_MISMATCH',
        message:
          `privacy-filter state dict: '${name}' is quantized, and a quantized expert ` +
          'tensor cannot be split into experts: keep it float in the file',
      }),
    );
  });
});

describe('the official checkpoint', () => {
  // The hook splits every expert tensor before the load. Each must still
  // bind where the file holds it, or the loader fetches an evicted chunk
  // again.
  it('lets the model fetch each chunk once', async () => {
    const [blocks, experts, vocab, logits] = [2, 2, 8, 4];
    const model = new EagerModel({ blocks, experts, vocab, logits, weightFormat: 'f32' });
    // A block is about 15 MB, so the file spans far more chunks than the 4
    // the source keeps. A chunk holds o_proj.weight, which sits between the
    // k and q biases that one tensor reads.
    const chunks = await chunksFetched(
      model,
      zeroFile(hfShapes({ blocks, experts, vocab, logits })),
      2 ** 21,
      transformHfPrivacyFilterStateDict,
    );
    expect(chunks.length).toBeGreaterThan(12);
    // Once each, but not in order: the stacked q, k and v bias reads the v
    // bias, a chunk past the q weight that binds next.
    expect([...chunks].sort((a, b) => a - b)).toEqual(onceInFileOrder(chunks));
  });
});

/** q is 14 heads of 64, k and v 2 heads of 64 each. */
const [Q, KV] = [896, 128];

/** Every tensor name of one block of an exported file and what the model
 *  reads it as, with the shape a float export stores. `experts` experts. */
const exportedLayer = (experts: number): Record<string, { to: string; shape: number[] }> => ({
  'attn.norm.scale': { to: 'input_layernorm.weight', shape: [HIDDEN] },
  'attn.out.weight': { to: 'self_attn.o_proj.weight', shape: [HIDDEN, Q] },
  'attn.out.bias': { to: 'self_attn.o_proj.bias', shape: [HIDDEN] },
  'attn.sinks': { to: 'self_attn.sinks', shape: [14] },
  'mlp.norm.scale': { to: 'post_attention_layernorm.weight', shape: [HIDDEN] },
  'mlp.gate.weight': { to: 'mlp.router.weight', shape: [experts, HIDDEN] },
  'mlp.gate.bias': { to: 'mlp.router.bias', shape: [experts] },
  'mlp.gluWeight': { to: 'mlp.experts.gluWeight', shape: [experts * HIDDEN, HIDDEN] },
  'mlp.gluBias': { to: 'mlp.experts.gluBias', shape: [experts, HIDDEN] },
  'mlp.linWeight': { to: 'mlp.experts.linWeight', shape: [experts * HIDDEN, HIDDEN] },
  'mlp.linBias': { to: 'mlp.experts.linBias', shape: [experts, HIDDEN] },
  'mlp.outWeight': { to: 'mlp.experts.down_proj', shape: [experts * HIDDEN, HIDDEN] },
  'mlp.outBias': { to: 'mlp.experts.down_proj_bias', shape: [experts, HIDDEN] },
});

/** The tensor shapes of a float exported file: `block.N.` names, the RMSNorm
 *  scales as `scale`, and q, k and v stacked as `attn.qkv`. */
function exportedShapes(dims: { blocks: number; experts: number; vocab: number; logits: number }) {
  const shapes: Record<string, number[]> = {
    'embedding.weight': [dims.vocab, HIDDEN],
    'norm.scale': [HIDDEN],
    'unembedding.weight': [dims.logits, HIDDEN],
  };
  for (let n = 0; n < dims.blocks; n++) {
    shapes[`block.${n}.attn.qkv.weight`] = [Q + 2 * KV, HIDDEN];
    shapes[`block.${n}.attn.qkv.bias`] = [Q + 2 * KV];
    for (const [name, { shape }] of Object.entries(exportedLayer(dims.experts))) {
      shapes[`block.${n}.${name}`] = shape;
    }
  }
  return shapes;
}

describe('renameExportedTensors', () => {
  it('renames every tensor of an exported file to the name the model reads', async () => {
    const outside = {
      'embedding.weight': 'model.embed_tokens.weight',
      'norm.scale': 'model.norm.weight',
      'unembedding.weight': 'score.weight',
    };
    // A quantized export also stores each expert weight's scales.
    const renamed: Record<string, string> = { ...outside };
    for (const [from, to] of [
      ...Object.entries(exportedLayer(2)).map(([from, { to }]) => [from, to] as const),
      ['mlp.gluScales', 'mlp.experts.gluScales'] as const,
      ['mlp.linScales', 'mlp.experts.linScales'] as const,
      ['mlp.outScales', 'mlp.experts.down_proj_scales'] as const,
    ]) {
      renamed[`block.1.${from}`] = `model.layers.1.${to}`;
    }
    const sd = await checkpoint('F32', {
      ...Object.fromEntries(Object.keys(renamed).map((name) => [name, ZERO])),
      'block.1.mlp.unknown': ZERO,
    });
    const before = new Map(sd.tensors);
    renameExportedTensors(sd);
    // A name the export never wrote stays, for the load to report.
    expect([...sd.tensors.keys()].sort()).toEqual(
      [...Object.values(renamed), 'block.1.mlp.unknown'].sort(),
    );
    for (const [from, to] of Object.entries(renamed)) {
      expect(sd.tensors.get(to)).toBe(before.get(from));
    }
  });

  // The name tables are plain objects, whose prototype has a `constructor`
  // and a `toString`.
  it('keeps a tensor named like an Object.prototype member, for the load to report', async () => {
    const dims = { blocks: 1, experts: 2, vocab: 8, logits: 4 };
    const extra = { constructor: [2], 'block.0.toString': [2] };
    const sd = await fromSafetensors(bufferSource(zeroFile({ ...exportedShapes(dims), ...extra })));
    renameExportedTensors(sd);
    for (const name of Object.keys(extra)) expect(sd.tensors.has(name)).toBe(true);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const model = new EagerModel({ ...dims, weightFormat: 'f32' });
      await model.loadStateDict(sd, { upload: (_data, shape) => pending(shape, 'reshape', []) });
      expect(warn.mock.calls).toEqual([
        [
          'loadStateDict: state dict has tensors the model does not read: ' +
            'block.0.toString, constructor.',
        ],
      ]);
    } finally {
      warn.mockRestore();
    }
  });

  it.for([
    { name: 'block.0.attn.qkv.weight', shape: [HIDDEN, Q + 2 * KV], want: '[1152, 640]' },
    { name: 'block.0.attn.qkv.bias', shape: [Q], want: '[1152]' },
  ])('refuses a $shape $name with CHECKPOINT_MISMATCH', async ({ name, shape, want }) => {
    const size = shape.reduce((a, b) => a * b, 1);
    const sd = await checkpoint('F32', {
      [name]: { values: new Array<number>(size).fill(0), shape },
    });
    expect(() => renameExportedTensors(sd)).toThrow(
      expect.objectContaining({
        code: 'CHECKPOINT_MISMATCH',
        message: `privacy-filter state dict: '${name}' has shape [${shape.join(', ')}], expected ${want}`,
      }),
    );
  });

  it.for([
    { dtype: 'F32', type: 'f32' },
    { dtype: 'F16', type: 'f16' },
  ] as const)('splits a stacked $dtype qkv into its q, k and v rows', async ({ dtype, type }) => {
    // Row r of the weight holds r and −r in turn, and the bias holds r. Exact
    // in f16.
    const rows = Array.from({ length: Q + 2 * KV }, (_, r) => r);
    const row = (r: number) => Array.from({ length: HIDDEN }, (_, c) => (c % 2 ? -r : r));
    const sd = await checkpoint(dtype, {
      'block.3.attn.qkv.weight': { values: rows.flatMap(row), shape: [1152, HIDDEN] },
      'block.3.attn.qkv.bias': { values: rows, shape: [1152] },
    });
    const total = sd.totalBytes();
    renameExportedTensors(sd);
    const attn = 'model.layers.3.self_attn';
    expect([...sd.tensors.keys()].sort()).toEqual(
      ['q', 'k', 'v'].flatMap((p) => [`${attn}.${p}_proj.bias`, `${attn}.${p}_proj.weight`]).sort(),
    );
    for (const [part, from, count] of [
      ['q', 0, Q],
      ['k', Q, KV],
      ['v', Q + KV, KV],
    ] as const) {
      const partRows = rows.slice(from, from + count);
      const weight = sd.tensors.get(`${attn}.${part}_proj.weight`)!;
      expect(weight.shape).toEqual([count, HIDDEN]);
      expect(await contents(weight)).toEqual({ type, values: partRows.flatMap(row) });
      const bias = sd.tensors.get(`${attn}.${part}_proj.bias`)!;
      expect(bias.shape).toEqual([count]);
      expect(await contents(bias)).toEqual({ type, values: partRows });
    }
    expect(sd.totalBytes()).toBe(total);
  });

  // The hosted int8 file stores qkv as floats, and each expert weight as
  // packed int8 words with its scales next to it. `runntime quantize` on that
  // file stores qkv as int8 rows too.
  it.for([
    { qkv: 'float', scales: [] },
    { qkv: 'int8', scales: ['model.layers.0.self_attn.qkv.weightScale'] },
  ])('loads every parameter of an int8 exported file with $qkv qkv', async ({ qkv, scales }) => {
    const dims = { blocks: 1, experts: 2, vocab: 8, logits: 4 };
    const tensors: Parameters<typeof safetensorsFile>[0] = {};
    for (const [name, shape] of Object.entries(exportedShapes(dims))) {
      const size = shape.reduce((a, b) => a * b, 1);
      // Four int8 to a u32 word.
      tensors[name] = /Weight$/.test(name)
        ? { data: new Uint32Array(size / 4), shape: [size / 4] }
        : { data: new Float32Array(size), shape };
    }
    for (const part of ['glu', 'lin', 'out']) {
      const data = new Float32Array(dims.experts * HIDDEN);
      tensors[`block.0.mlp.${part}Scales`] = { data, shape: [dims.experts, HIDDEN] };
    }
    const sd = await fromSafetensors(bufferSource(safetensorsFile(tensors)));
    if (qkv === 'int8') {
      const values = new Array<number>((Q + 2 * KV) * HIDDEN).fill(0);
      await storeAsQuantizedRows(sd, 'block.0.attn.qkv.weight', values, Q + 2 * KV);
    }
    renameExportedTensors(sd);
    const model = new EagerModel({ ...dims, weightFormat: 'quantInt8', groupSize: HIDDEN });
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      await model.loadStateDict(sd, { upload: (_data, shape) => pending(shape, 'reshape', []) });
      expect(warn).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
    }
    const params = [...model.storageParameters()];
    // A CpuParameter's data throws until it is bound.
    const unbound = params.filter(([, p]) => (p instanceof CpuParameter ? !p.data : !p.loaded));
    expect(unbound.map(([name]) => name)).toEqual([]);
    const experts = 'model.layers.0.mlp.experts';
    expect(params.map(([name]) => name).filter((name) => /[sS]cales?$/.test(name))).toEqual([
      ...scales,
      `${experts}.gluScales`,
      `${experts}.linScales`,
      `${experts}.down_proj_scales`,
    ]);
  });

  // The renamed tensors sit all over an exported file. Each must bind where
  // the file holds it, or the loader fetches an evicted chunk again.
  it('lets the model fetch each chunk of an exported file once, in file order', async () => {
    const dims = { blocks: 2, experts: 2, vocab: 8, logits: 4 };
    const model = new EagerModel({ ...dims, weightFormat: 'f32' });
    // The file is about 30 MB, far more chunks than the 4 the source keeps.
    const chunks = await chunksFetched(
      model,
      zeroFile(exportedShapes(dims)),
      2 ** 20,
      renameExportedTensors,
    );
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });
});
