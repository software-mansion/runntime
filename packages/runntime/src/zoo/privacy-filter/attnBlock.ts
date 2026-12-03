/** The privacy filter's attention block, composed from core primitives:
 *
 *      x + o_proj( sdpa( rope(qkv(normed)) ) )
 *
 *  `normed` is the layer's input_layernorm of x. qkv's row is q(14×64),
 *  k(2×64) and v(2×64) side by side. The q and k slabs are roped in one
 *  dispatch each, covering all head sections at once, and sdpa runs the banded
 *  GQA-with-sinks attention fused, with no per-head fan-out and no [T,T]
 *  scratch.
 *
 *  The caller passes the cos and sin rope tables into forward(), computed once
 *  per forward pass and uploaded as materialized Values.
 *
 *  This block folds the residual add in, which is why the composing block in
 *  model.ts adds nothing of its own. */

import {
  add,
  nn,
  scaleWeight,
  sdpa,
  slice,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import { applyRope } from './rope.ts';

const HIDDEN = 640;
const Q_HEADS = 14;
const KV_HEADS = 2;
export const HEAD = 64;
/** Columns of q in the qkv row: 14 heads of 64. The k sections start here. */
const Q_WIDTH = Q_HEADS * HEAD;
/** Columns of k, and of v: 2 heads of 64. */
const KV_WIDTH = KV_HEADS * HEAD;
const WINDOW = 128; // bidirectional: attend within |i−j| ≤ 128
const V_OFF = Q_WIDTH + KV_WIDTH; // 1024: the v sections start here

export class EagerAttnBlock extends nn.Module<[Value, Value, Value, Value], Value> {
  readonly q_proj = new nn.Linear(HIDDEN, Q_WIDTH);
  readonly k_proj = new nn.Linear(HIDDEN, KV_WIDTH);
  readonly v_proj = new nn.Linear(HIDDEN, KV_WIDTH);
  /** q, k and v as one matmul, in that order. */
  readonly qkv = new nn.FusedLinear([this.q_proj, this.k_proj, this.v_proj]);
  readonly o_proj = new nn.Linear(Q_WIDTH, HIDDEN);
  readonly sinks = new nn.Parameter(
    { elems: Q_HEADS, dtype: 'f32', dims: [1, Q_HEADS] },
    undefined,
    true, // attention sinks are f32 in every kernel variant
  );

  /** The checkpoint holds the sink logits in nats, as HF's
   *  OpenAIPrivacyFilter adds them to the scores. sdpa reads sinks in bits,
   *  so they load divided by ln 2. */
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    const name = prefix ? `${prefix}.sinks` : 'sinks';
    const sinks = sd.tensors.get(name);
    if (sinks) sd.tensors.set(name, scaleWeight(sinks, 1 / Math.LN2));
  }

  override forward(x: Value, normed: Value, cos: Value, sin: Value): Value {
    const qkv = this.qkv.forward(normed); // [T,1152]

    const qRoped = applyRope(slice(qkv, 1, 0, Q_WIDTH), cos, sin); // [T, 896]
    const kRoped = applyRope(slice(qkv, 1, Q_WIDTH, V_OFF), cos, sin); // [T, 128]
    const vAll = slice(qkv, 1, V_OFF, V_OFF + KV_WIDTH); // [T, 128]

    const attnOut = sdpa(qRoped, kRoped, vAll, {
      qHeads: Q_HEADS,
      kvHeads: KV_HEADS,
      headDim: HEAD,
      windowLeft: WINDOW,
      windowRight: WINDOW,
      sinks: this.sinks.value,
    });
    return add(x, this.o_proj.forward(attnOut));
  }
}
