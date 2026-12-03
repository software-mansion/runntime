/** The full privacy-filter network: a CPU-resident embedding table, N blocks
 *  of attention and MLP, a final RMSNorm, then the score head. The modules are
 *  named like the official checkpoint.
 *
 *  Rope tables are computed per call rather than stored, so one model instance
 *  serves every sequence length. */

import { nn, tensor, type Value } from '../../core/internal.ts';
import { EagerAttnBlock, HEAD } from './attnBlock.ts';
import { EagerMoeMlp, type MoeDims } from './moeMlp.ts';
import { ropeConstants } from './rope.ts';

const HIDDEN = 640;
export { HIDDEN };
/** The reference model's RMSNorm eps. RMSNorm's own default of 1e-6 would
 *  silently diverge from it. */
const RMS_EPS = 1e-5;

export class EagerBlock extends nn.Module<[Value, Value, Value], Value> {
  readonly input_layernorm = new nn.RMSNorm(HIDDEN, RMS_EPS);
  readonly self_attn = new EagerAttnBlock();
  readonly post_attention_layernorm = new nn.RMSNorm(HIDDEN, RMS_EPS);
  readonly mlp: EagerMoeMlp;

  constructor(moe: MoeDims) {
    super();
    this.mlp = new EagerMoeMlp(moe);
  }

  override forward(x: Value, cos: Value, sin: Value): Value {
    x = this.self_attn.forward(x, this.input_layernorm.forward(x), cos, sin);
    return this.mlp.forward(x, this.post_attention_layernorm.forward(x));
  }
}

export interface ModelDims {
  blocks: number;
  experts: number;
  vocab: number;
  logits: number;
  weightFormat: MoeDims['weightFormat'];
  groupSize?: number;
}

/** The uploads of one forward, made by EagerModel.inputs(). */
export interface ModelInputs {
  /** The embedded tokens, [T, hidden]. */
  x: Value;
  /** The rope tables, [T, head] each. */
  cos: Value;
  sin: Value;
}

/** The checkpoint's `model`: the embedding, the blocks and the final norm. */
class Backbone extends nn.Module {
  readonly embed_tokens: nn.Embedding;
  readonly layers: nn.ModuleList<EagerBlock>;
  readonly norm = new nn.RMSNorm(HIDDEN, RMS_EPS);

  constructor(dims: ModelDims) {
    super();
    this.embed_tokens = new nn.Embedding(dims.vocab, HIDDEN, { device: 'cpu' });
    this.layers = new nn.ModuleList(
      Array.from(
        { length: dims.blocks },
        () =>
          new EagerBlock({
            experts: dims.experts,
            hidden: HIDDEN,
            weightFormat: dims.weightFormat,
            groupSize: dims.groupSize,
          }),
      ),
    );
  }
}

export class EagerModel extends nn.Module<[ModelInputs], Value> {
  readonly model: Backbone;
  /** The token classification head. The checkpoint's score.bias is all zero,
   *  so the head has none. */
  readonly score: nn.Linear;

  constructor(readonly dims: ModelDims) {
    super();
    this.model = new Backbone(dims);
    this.score = new nn.Linear(HIDDEN, dims.logits, { bias: false });
  }

  /** Uploads what one forward reads. The caller destroys all three after
   *  the forward. */
  inputs(tokenIds: readonly number[]): ModelInputs {
    const T = tokenIds.length;
    const { cosE, sinE } = ropeConstants(T);
    return {
      x: this.model.embed_tokens.forward(tokenIds),
      cos: tensor(cosE, [T, HEAD]),
      sin: tensor(sinE, [T, HEAD]),
    };
  }

  /** The logits of every token, [T, logits]. */
  override forward({ x, cos, sin }: ModelInputs): Value {
    for (const b of this.model.layers.items) x = b.forward(x, cos, sin);
    return this.score.forward(this.model.norm.forward(x));
  }
}
