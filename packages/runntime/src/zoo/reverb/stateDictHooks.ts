/** Derives what a Reverb release checkpoint stores differently from
 *  ReverbModel's parameters, as lazy tensors; nothing is fetched here. Every
 *  other tensor binds under its own name, since the modules are named like
 *  the checkpoint. `codebook_layer_offsets`, which the model never reads, is
 *  dropped.
 *
 *  q_norm is tiled over the q heads, k_norm over the kv heads. The audio
 *  heads are centered per codebook. */

import { concatRows, derive, type LazyStateDict, type LazyTensor } from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';
import type { ReverbConfig } from './config.ts';

const WHAT = 'reverb state dict';

/** The heads [codebooks·codes, hidden] with each codebook's mean row
 *  subtracted from its rows, in f32. Softmax over a codebook's codes ignores
 *  that mean, but left in, it rides in every logit and eats f16 precision.
 *  Only the hosted fp16 file stores its heads centered; the fp32, int8 and
 *  int4 files we publish do not, so the centering stays here for them. */
function centeredHeads(t: LazyTensor, { codebooks, codes, hidden }: ReverbConfig): LazyTensor {
  return derive([codebooks * codes, hidden], [t], ([src]) => {
    const out = new Float32Array(codebooks * codes * hidden);
    const mean = new Float64Array(hidden);
    for (let b = 0; b < codebooks; b++) {
      const base = b * codes * hidden;
      mean.fill(0);
      for (let c = 0; c < codes; c++) {
        for (let i = 0; i < hidden; i++) mean[i]! += src[base + c * hidden + i]!;
      }
      for (let i = 0; i < hidden; i++) mean[i]! /= codes;
      for (let c = 0; c < codes; c++) {
        const row = base + c * hidden;
        for (let i = 0; i < hidden; i++) out[row + i] = src[row + i]! - mean[i]!;
      }
    }
    return out;
  });
}

const qualify = (prefix: string, name: string): string => (prefix ? `${prefix}.${name}` : name);

export function transformReverbStateDict(
  sd: LazyStateDict,
  prefix: string,
  cfg: ReverbConfig,
): void {
  const q = (name: string) => qualify(prefix, name);
  const take = (name: string): LazyTensor => {
    const t = sd.tensors.get(q(name));
    if (!t) throw checkpointMismatch(WHAT, `missing tensor '${q(name)}'`);
    sd.tensors.delete(q(name));
    return t;
  };
  const put = (name: string, t: LazyTensor) => sd.tensors.set(q(name), t);
  const { heads, kvHeads, codebooks, codes, hidden } = cfg;

  // Each codebook's offset into audio_embeddings is fixed at codebook·codes.
  sd.tensors.delete(q('codebook_layer_offsets'));

  const audioHeads = take('audio_heads.weight');
  if (audioHeads.shape.join() !== `${codebooks * codes},${hidden}`) {
    throw checkpointMismatch(
      WHAT,
      `audio_heads.weight has shape [${audioHeads.shape.join(', ')}], expected [${codebooks * codes}, ${hidden}]`,
    );
  }
  put('audio_heads.weight', centeredHeads(audioHeads, cfg));

  for (let i = 0; i < cfg.layers; i++) {
    const attn = `llm.layers.${i}.self_attn`;
    const qn = take(`${attn}.q_norm.weight`);
    const kn = take(`${attn}.k_norm.weight`);
    const norms = concatRows([
      ...Array<LazyTensor>(heads).fill(qn),
      ...Array<LazyTensor>(kvHeads).fill(kn),
    ]);
    // concatRows reads a part listed several times once.
    put(`${attn}.qk_norm`, { ...norms, byteLength: qn.byteLength + kn.byteLength });
  }
}
