import { afterEach, describe, expect, it, vi } from 'vitest';
import { WHISPER_SMALL } from '../../../src/zoo/whisper/config.ts';
import { WhisperModel } from '../../../src/zoo/whisper/model.ts';
import { input, materializedInput } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { chunksFetched, onceInFileOrder, zeroCheckpoint } from '../chunkedLoad.ts';
import { stackedParts } from '../stackedParts.ts';

const cfg = {
  ...WHISPER_SMALL,
  dModel: 16,
  ffn: 32,
  encLayers: 2,
  decLayers: 2,
  heads: 2,
  headDim: 8,
  melBins: 8,
  encPositions: 10,
  decPositions: 6,
  vocab: 64,
};
const model = () => new WhisperModel(cfg);
/** A zero checkpoint with the tensor names of openai/whisper-small. */
const file = () => zeroCheckpoint(model(), [], {});
const QKV = ['q_proj', 'k_proj', 'v_proj'];

describe('WhisperModel', () => {
  afterEach(() => vi.restoreAllMocks());

  it('loads the checkpoint without a warning, each chunk once', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const chunks = await chunksFetched(model(), file(), 2048);
    expect(warn).not.toHaveBeenCalled();
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });

  it('still warns about a tensor it does not know', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const extra = zeroCheckpoint(model(), [], { 'proj_out.bias': [cfg.vocab] });
    await chunksFetched(model(), extra, 2048);
    expect(warn).toHaveBeenCalledExactlyOnceWith(
      'loadStateDict: state dict has tensors the model does not read: proj_out.bias.',
    );
  });

  it('stacks q, k and v, and the cross-attention k and v, in that order', async () => {
    const layers = (side: string, n: number) =>
      Array.from({ length: n }, (_, i) => `model.${side}.layers.${i}`);
    expect(await stackedParts(model(), file())).toEqual(
      Object.fromEntries([
        ...layers('encoder', cfg.encLayers).map((l) => [`${l}.self_attn.qkv`, QKV]),
        ...layers('decoder', cfg.decLayers).flatMap((l) => [
          [`${l}.self_attn.qkv`, QKV],
          [`${l}.encoder_attn.kv`, ['k_proj', 'v_proj']],
        ]),
      ]),
    );
  });
});

describe('WhisperModel attention', () => {
  // HF's WhisperAttention scales by headDim^-½: the encoder and decoder
  // self-attention and the cross-attention alike.
  it('scales the encoder, decoder and cross-attention scores by 1/√headDim', () => {
    const { encoder, decoder } = standInWeights(model()).model;
    // conv2 halves the frames to encPositions.
    const cross = decoder.precomputeCross(
      encoder.forward(input([2 * cfg.encPositions, cfg.melBins])),
    );
    const caches = Array.from({ length: cfg.decLayers }, () => ({
      k: materializedInput([cfg.decPositions, cfg.dModel]),
      v: materializedInput([cfg.decPositions, cfg.dModel]),
    }));
    const out = decoder.forward(input([1, cfg.dModel]), 2, caches, cross);
    const attentions = cfg.encLayers + 2 * cfg.decLayers;
    expect(attentionScales(out)).toEqual(Array(attentions).fill(1 / Math.sqrt(cfg.headDim)));
  });
});
