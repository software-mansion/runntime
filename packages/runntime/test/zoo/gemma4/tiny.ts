/** A small Gemma 4 for the tests: two rounds of four sliding layers and a
 *  full one, the second round on shared keys and values, and a random
 *  checkpoint laid out like the released one. */
import { nn } from '../../../src/core/internal.ts';
import type { Gemma4Config } from '../../../src/zoo/gemma4/config.ts';
import { bufferSource } from '../../../src/core/weights/safetensors.ts';
import { Gemma4Model } from '../../../src/zoo/gemma4/model.ts';
import {
  dequantizeWeight,
  quantFile,
  quantizeWeight,
  type QuantEntry,
} from '../../core/weights/checkpoint.ts';
import { randomF32 } from '../../gpu.ts';
import { randomTensorsFile, tensorsFile, type RandomTensor } from '../randomWeights.ts';

/** Its vocabulary is the tiny tokenizer's 512 pieces, and its sliding
 *  window of 8 is shorter than a chat prompt. */
export const TINY: Gemma4Config = {
  vocab: 512,
  hidden: 64,
  ffn: 128,
  layers: 10,
  heads: 4,
  pleDim: 16,
  eps: 1e-6,
  slidingWindow: 8,
  layerTypes: Array.from({ length: 10 }, (_, i) => (i % 5 === 4 ? 'full' : 'sliding')),
  attention: {
    sliding: { headDim: 16, theta: 10000, rotary: 1 },
    full: { headDim: 32, theta: 1000000, rotary: 0.25 },
  },
  kvSharedLayers: 5,
  maxPositions: 64,
};

/** The tensors of the released file, by name: Linear weights [out, in],
 *  and the per-layer table no parameter holds. `table` marks a tensor the
 *  released file quantizes. */
function tensors(cfg: Gemma4Config): (RandomTensor & { table: boolean })[] {
  const template = new Gemma4Model(cfg);
  const linears = new Set(
    [...template.namedModules()].filter(([, m]) => m instanceof nn.Linear).map(([name]) => name),
  );
  const list = [
    {
      name: 'model.language_model.embed_tokens_per_layer.weight',
      shape: [cfg.vocab, cfg.layers * cfg.pleDim],
      table: true,
    },
  ];
  for (const [name, p] of template.namedParameters()) {
    const dims = [...p.shape.dims!];
    const isLinearWeight =
      name.endsWith('.weight') && linears.has(name.slice(0, -'.weight'.length));
    list.push({ name, shape: isLinearWeight ? dims.reverse() : dims, table: isLinearWeight });
  }
  template.dispose();
  return list;
}

/** A random checkpoint with the released file's names and shapes, in f32. */
export function tinyCheckpoint(cfg: Gemma4Config) {
  return randomTensorsFile(tensors(cfg), 0.1);
}

/** The same checkpoint with its Linear weights and its tables in int4, in
 *  groups of 16 as the released file has them, and the f32 file of the
 *  values that one stands for. */
export function tinyInt4Checkpoint(cfg: Gemma4Config) {
  const quant: Record<string, QuantEntry> = {};
  const floats: Record<string, { data: Float32Array; shape: number[] }> = {};
  const values: { name: string; shape: number[]; data: Float32Array }[] = [];
  tensors(cfg).forEach(({ name, shape, table }, i) => {
    const data = randomF32(
      shape.reduce((a, b) => a * b, 1),
      i + 1,
    ).map((v) => v * 0.1);
    if (!table) {
      floats[name] = { data, shape };
      values.push({ name, shape, data });
      return;
    }
    quant[name] = quantizeWeight(data, [shape[0]!, shape[1]!], 4, 16);
    values.push({ name, shape, data: dequantizeWeight(quant[name]) });
  });
  return { int4: bufferSource(quantFile(4, 16, quant, floats)), f32: tensorsFile(values) };
}
