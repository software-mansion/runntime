/** Derives what a Reverb release checkpoint stores differently from
 *  ReverbModel's parameters, as lazy tensors; nothing is fetched here. Every
 *  other tensor binds under its own name, since the modules are named like
 *  the checkpoint. `codebook_layer_offsets`, which the model never reads, is
 *  dropped.
 *
 *  q_norm is tiled over the q heads, k_norm over the kv heads. */

import { concatRows, type LazyStateDict, type LazyTensor } from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';
import type { ReverbConfig } from './config.ts';

const WHAT = 'reverb state dict';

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
  const { heads, kvHeads } = cfg;

  // Each codebook's offset into audio_embeddings is fixed at codebook·codes.
  sd.tensors.delete(q('codebook_layer_offsets'));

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
