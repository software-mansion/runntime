/** Derives what the official openai/privacy-filter checkpoint (transformers
 *  layout) stores differently from EagerModel's parameters. Nothing is fetched
 *  here: every tensor stays lazy until loadStateDict reads it. Every other
 *  tensor binds under its own name, since the modules are named like the
 *  checkpoint.
 *  - each expert tensor splits by column into glu and lin halves, with the
 *    expert axis folded into rows: [E, K, 2H] → two [E·K, H];
 *  - score.bias is all zero and the head has no bias, so it is dropped.
 *  An F16 checkpoint gives f16 derived tensors.
 *  Exported files with `model: privacy-filter` metadata carry other names,
 *  which renameExportedTensors maps onto the checkpoint's. */

import {
  reshapeWeight,
  splitCols,
  splitRows,
  type LazyStateDict,
  type LazyTensor,
} from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';
import { KV_WIDTH, Q_WIDTH } from './attnBlock.ts';
import { HIDDEN } from './model.ts';

function take(sd: LazyStateDict, name: string): LazyTensor {
  const t = sd.tensors.get(name);
  if (!t) throw checkpointMismatch('privacy-filter state dict', `missing tensor '${name}'`);
  sd.tensors.delete(name);
  return t;
}

function move(sd: LazyStateDict, from: string, to: string): void {
  sd.tensors.set(to, take(sd, from));
}

/** An expert tensor [E, …]. Throws CHECKPOINT_MISMATCH on a quantized one. A
 *  file stores a 3D expert weight as rows [E, everything else], so splitting
 *  or folding it would mix the experts' values. The bias is 2D and would
 *  split, but its halves go with float weights, so it is refused with them. */
function takeExperts(sd: LazyStateDict, name: string): LazyTensor {
  const t = take(sd, name);
  if (t.kind === 'quant') {
    throw checkpointMismatch(
      'privacy-filter state dict',
      `'${name}' is quantized, and a quantized expert tensor cannot be split into experts: ` +
        'keep it float in the file',
    );
  }
  return t;
}

/** Folds every leading dim into rows: [E, K, H] → [E·K, H]. */
function foldRows(t: LazyTensor): LazyTensor {
  const cols = t.shape[t.shape.length - 1]!;
  return reshapeWeight(t, [t.shape.reduce((a, b) => a * b, 1) / cols, cols]);
}

/** Splits the last dim into glu and lin halves, each folded to 2D:
 *  [E, K, 2H] → two [E·K, H], and a [E, 2H] bias → two [E, H]. */
function splitHalves(t: LazyTensor): [LazyTensor, LazyTensor] {
  const half = t.shape[t.shape.length - 1]! / 2;
  const [glu, lin] = splitCols(t, [half, half]);
  return [foldRows(glu!), foldRows(lin!)];
}

/** Splits and folds the expert tensors of the official checkpoint in `sd`
 *  and drops score.bias. Throws CHECKPOINT_MISMATCH for a layer without its
 *  expert tensors, or with a quantized one. */
export function transformHfPrivacyFilterStateDict(sd: LazyStateDict): void {
  for (let n = 0; sd.tensors.has(`model.layers.${n}.input_layernorm.weight`); n++) {
    const experts = `model.layers.${n}.mlp.experts`;
    const [gluWeight, linWeight] = splitHalves(takeExperts(sd, `${experts}.gate_up_proj`));
    sd.tensors.set(`${experts}.gluWeight`, gluWeight);
    sd.tensors.set(`${experts}.linWeight`, linWeight);
    const [gluBias, linBias] = splitHalves(takeExperts(sd, `${experts}.gate_up_proj_bias`));
    sd.tensors.set(`${experts}.gluBias`, gluBias);
    sd.tensors.set(`${experts}.linBias`, linBias);
    sd.tensors.set(`${experts}.down_proj`, foldRows(takeExperts(sd, `${experts}.down_proj`)));
  }
  sd.tensors.delete('score.bias');
}

/** An exported file's tensor names inside `block.N.`, mapped to the
 *  checkpoint's inside `model.layers.N.`. */
const EXPORTED_LAYER_NAMES = new Map([
  ['attn.norm.scale', 'input_layernorm.weight'],
  ['attn.out.weight', 'self_attn.o_proj.weight'],
  ['attn.out.bias', 'self_attn.o_proj.bias'],
  ['attn.sinks', 'self_attn.sinks'],
  ['mlp.norm.scale', 'post_attention_layernorm.weight'],
  ['mlp.gate.weight', 'mlp.router.weight'],
  ['mlp.gate.bias', 'mlp.router.bias'],
  ['mlp.gluWeight', 'mlp.experts.gluWeight'],
  ['mlp.gluBias', 'mlp.experts.gluBias'],
  ['mlp.gluScales', 'mlp.experts.gluScales'],
  ['mlp.linWeight', 'mlp.experts.linWeight'],
  ['mlp.linBias', 'mlp.experts.linBias'],
  ['mlp.linScales', 'mlp.experts.linScales'],
  ['mlp.outWeight', 'mlp.experts.down_proj'],
  ['mlp.outBias', 'mlp.experts.down_proj_bias'],
  ['mlp.outScales', 'mlp.experts.down_proj_scales'],
]);

/** An exported file's tensor names outside the blocks, mapped to the
 *  checkpoint's. */
const EXPORTED_NAMES = new Map([
  ['embedding.weight', 'model.embed_tokens.weight'],
  ['norm.scale', 'model.norm.weight'],
  ['unembedding.weight', 'score.weight'],
]);

/** Renames the tensors of an exported file, the hosted int8 file among them,
 *  to EagerModel's names, and splits each stacked qkv weight and bias into
 *  the q, k and v rows the model stacks again. Such a file names a layer's
 *  tensors `block.N.`, the RMSNorm scales `scale`, and stacks q, k and v as
 *  `attn.qkv`. A tensor with a name the export never wrote stays as it is.
 *  Throws CHECKPOINT_MISMATCH for a stacked qkv of the wrong shape.
 *
 *  Goes away once the hosted file is exported again under the checkpoint's
 *  names. */
export function renameExportedTensors(sd: LazyStateDict): void {
  for (const name of [...sd.tensors.keys()]) {
    const [, n, inLayer] = /^block\.(\d+)\.(.+)$/.exec(name) ?? [];
    if (n === undefined || inLayer === undefined) {
      const to = EXPORTED_NAMES.get(name);
      if (to) move(sd, name, to);
      continue;
    }
    const layer = `model.layers.${n}`;
    const [, suffix] = /^attn\.qkv\.(weight|bias)$/.exec(inLayer) ?? [];
    if (suffix) {
      const qkv = take(sd, name);
      const rows = Q_WIDTH + 2 * KV_WIDTH;
      const want = suffix === 'weight' ? [rows, HIDDEN] : [rows];
      if (qkv.shape.join() !== want.join()) {
        throw checkpointMismatch(
          'privacy-filter state dict',
          `'${name}' has shape [${qkv.shape.join(', ')}], expected [${want.join(', ')}]`,
        );
      }
      const parts = splitRows(qkv, [Q_WIDTH, KV_WIDTH, KV_WIDTH]);
      for (const [i, p] of ['q', 'k', 'v'].entries()) {
        sd.tensors.set(`${layer}.self_attn.${p}_proj.${suffix}`, parts[i]!);
      }
      continue;
    }
    const to = EXPORTED_LAYER_NAMES.get(inLayer);
    if (to) move(sd, name, `${layer}.${to}`);
  }
}
