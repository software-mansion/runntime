import { afterEach, describe, expect, it, vi } from 'vitest';
import { MOONSHINE_STREAMING_TINY } from '../../../src/zoo/moonshine-streaming/config.ts';
import { MoonshineStreamingModel } from '../../../src/zoo/moonshine-streaming/model.ts';
import { chunksFetched, onceInFileOrder, zeroCheckpoint } from '../chunkedLoad.ts';
import { stackedParts } from '../stackedParts.ts';
import { frontendFrames } from '../../../src/zoo/moonshine-streaming/frontend.ts';
import type { Value } from '../../../src/core/graph/value.ts';
import { input, materializedInput } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { ropeLayouts } from '../ropeLayouts.ts';

const tiny = MOONSHINE_STREAMING_TINY;
const small = { hidden: 16, ffn: 32, layers: 2, heads: 2, headDim: 8 };
const size = { hidden: small.hidden, vocab: 64 };
const QKV = ['q_proj', 'k_proj', 'v_proj'];
const model = () =>
  new MoonshineStreamingModel({
    ...tiny,
    enc: { ...tiny.enc, ...small, windows: tiny.enc.windows.slice(0, small.layers) },
    dec: { ...tiny.dec, ...small, rotaryDim: 6 },
    vocab: size.vocab,
    maxPositions: 32,
  });

/** The hosted file: every tensor the model reads, as the checkpoint stores
 *  it, and the tied `proj_out.weight`, which it does not. */
const hostedFile = () =>
  zeroCheckpoint(model(), [], { 'proj_out.weight': [size.vocab, size.hidden] });

/** Every pending node under `output`, each once. */
function nodes(output: Value): Value[] {
  const seen = new Set<Value>();
  const stack = [output];
  while (stack.length > 0) {
    const v = stack.pop()!;
    if (seen.has(v) || !v.pending) continue;
    seen.add(v);
    stack.push(...v.pending.inputs);
  }
  return [...seen];
}

describe('MoonshineStreamingModel', () => {
  afterEach(() => vi.restoreAllMocks());

  it('loads the hosted file as stored without a warning, each chunk once', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const chunks = await chunksFetched(model(), hostedFile(), 2048);
    expect(warn).not.toHaveBeenCalled();
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });

  it('reads the encoder norms as gamma and the compression scale as log_k', () => {
    const names = [...model().namedParameters()].map(([name]) => name);
    expect(names).toEqual(
      expect.arrayContaining([
        'model.encoder.embedder.comp.log_k',
        'model.encoder.layers.0.input_layernorm.gamma',
        'model.encoder.layers.0.post_attention_layernorm.gamma',
        'model.encoder.final_norm.gamma',
      ]),
    );
  });

  it('stacks q, k and v, and the cross-attention k and v, in that order', async () => {
    const layers = (side: string) =>
      Array.from({ length: small.layers }, (_, i) => `model.${side}.layers.${i}`);
    expect(await stackedParts(model(), hostedFile())).toEqual(
      Object.fromEntries([
        ...layers('encoder').map((l) => [`${l}.self_attn.qkv`, QKV]),
        ...layers('decoder').flatMap((l) => [
          [`${l}.self_attn.qkv`, QKV],
          [`${l}.encoder_attn.kv`, ['k_proj', 'v_proj']],
        ]),
      ]),
    );
  });
});

describe('MoonshineStreamingModel encoder', () => {
  // HF scales each encoder norm by gamma + 1 and compresses with
  // asinh(exp(log_k) · x).
  it('scales its layerNorms by gamma + 1 and its asinh input by exp(log_k)', () => {
    const m = standInWeights(model());
    const { encoder } = m.model;
    const graph = nodes(encoder.forward(input([16, m.cfg.frameLen])));
    const ops = (op: string) => graph.filter((v) => v.pending!.op === op);

    // Two norms per layer and the final norm each read gamma + 1; the CMVN
    // reads its ones as they are.
    const weights = ops('layerNorm').map((v) => v.pending!.inputs[1]!);
    const offset = weights.filter((w) => w.pending?.op === 'addScalar');
    expect(offset.map((w) => w.pending!.scalar)).toEqual(Array(2 * small.layers + 1).fill(1));
    expect(weights.length).toBe(offset.length + 1);
    expect(offset.map((w) => w.pending!.inputs[0])).toContain(encoder.final_norm.gamma.value);

    const [compression, ...others] = ops('asinh');
    expect(others).toEqual([]);
    const scaled = compression!.pending!.inputs[0]!;
    expect(scaled.pending!.op).toBe('mul');
    const [scale] = ops('exp');
    expect(scaled.pending!.inputs).toContain(scale);
    expect(scale!.pending!.inputs).toEqual([encoder.embedder.comp.log_k.value]);
  });
});

describe('MoonshineStreamingModel attention', () => {
  it('scales the encoder, decoder and cross-attention scores by 1/√headDim', () => {
    const m = standInWeights(model());
    const { encoder, decoder } = m.model;
    const frames = frontendFrames(1600, m.cfg.frameLen).input;
    const encOut = encoder.forward(input([frames, m.cfg.frameLen]));
    const cross = decoder.precomputeCrossKV(decoder.adapt(encOut));
    const table = input([3, small.headDim]);
    const out = decoder.forward(input([3, small.hidden]), table, table, cross);
    const attentions = 3 * small.layers;
    expect(attentionScales(out)).toEqual(Array(attentions).fill(1 / Math.sqrt(small.headDim)));
  });

  // HF's Moonshine Streaming rotate_half takes x[..., 0::2] and x[..., 1::2]:
  // pairs (2p, 2p + 1). Only the decoder self-attention has a rope.
  it('ropes the decoder q and k in the interleaved layout', () => {
    const m = standInWeights(model());
    const { encoder, decoder } = m.model;
    const frames = frontendFrames(1600, m.cfg.frameLen).input;
    const encOut = encoder.forward(input([frames, m.cfg.frameLen]));
    const cross = decoder.precomputeCrossKV(decoder.adapt(encOut));
    const table = input([3, small.headDim]);
    const out = decoder.forward(input([3, small.hidden]), table, table, cross);
    expect(ropeLayouts(out)).toEqual(
      Array(2 * small.layers).fill({ layout: 'interleaved', ropesPerHead: 1 }),
    );
  });

  // The transcriber decodes with forwardStep, which the streaming decoder
  // takes from Moonshine's: one token against the KV caches.
  it('ropes the decoder q and k of a decode step in the interleaved layout', () => {
    const m = standInWeights(model());
    const { encoder, decoder } = m.model;
    const frames = frontendFrames(1600, m.cfg.frameLen).input;
    const encOut = encoder.forward(input([frames, m.cfg.frameLen]));
    const cross = decoder.precomputeCrossKV(decoder.adapt(encOut));
    const qw = small.heads * small.headDim;
    const caches = Array.from({ length: small.layers }, () => ({
      k: materializedInput([4, qw]),
      v: materializedInput([4, qw]),
    }));
    const row = input([1, small.headDim]);
    const out = decoder.forwardStep(input([1, small.hidden]), row, row, cross, caches, 2);
    expect(ropeLayouts(out)).toEqual(
      Array(2 * small.layers).fill({ layout: 'interleaved', ropesPerHead: 1 }),
    );
  });
});
