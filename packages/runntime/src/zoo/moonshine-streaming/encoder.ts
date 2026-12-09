/** Moonshine v2 encoder: the embedder, then pre-norm transformer layers
 *  carrying no positional information. Locality comes entirely from
 *  per-layer asymmetric sliding-window attention, with windows converted from
 *  HF's strict bounds to the kernel's inclusive form.
 *
 *  Module fields are named like the checkpoint. */

import { chunk, gelu, layerNorm, nn, type Value } from '../../core/internal.ts';
import type { MoonshineStreamingConfig } from './config.ts';
import { StreamingEmbedder } from './frontend.ts';

/** HF's MoonshineStreamingLayerNorm: a bias-free LayerNorm scaled by
 *  gamma + 1. The checkpoint stores gamma, and the kernel adds the 1 in f32,
 *  so an f16 gamma keeps its low bits. */
class UnitOffsetLayerNorm extends nn.Module {
  readonly gamma: nn.Parameter;
  constructor(n: number) {
    super();
    this.gamma = new nn.Parameter({ elems: n, dtype: 'f32', dims: [n] });
  }
  forward(x: Value): Value {
    return layerNorm(x, this.gamma.value, undefined, undefined, { weightOffset: 1 });
  }
}

class EncoderAttn extends nn.Module {
  readonly q_proj: nn.Linear;
  readonly k_proj: nn.Linear;
  readonly v_proj: nn.Linear;
  readonly qkv: nn.FusedLinear;
  readonly mha: nn.MultiHeadAttention;
  readonly o_proj: nn.Linear;
  constructor(
    private readonly cfg: MoonshineStreamingConfig,
    window: readonly [number, number],
  ) {
    super();
    const { hidden, heads, headDim } = cfg.enc;
    const qw = heads * headDim;
    this.q_proj = new nn.Linear(hidden, qw, { bias: false });
    this.k_proj = new nn.Linear(hidden, qw, { bias: false });
    this.v_proj = new nn.Linear(hidden, qw, { bias: false });
    this.qkv = new nn.FusedLinear([this.q_proj, this.k_proj, this.v_proj]);
    this.mha = new nn.MultiHeadAttention({
      qHeads: heads,
      kvHeads: heads,
      headDim,
      windowLeft: window[0] - 1,
      windowRight: Math.max(0, window[1] - 1),
    });
    this.o_proj = new nn.Linear(qw, hidden, { bias: false });
  }
  forward(x: Value, residual?: Value): Value {
    const qkv = this.qkv.forward(x); // [T, 3·qw], columns q|k|v
    const [q, k, v] = chunk(qkv, 3, 1) as [Value, Value, Value];
    return this.o_proj.forward(this.mha.forward(q, k, v), { addend: residual });
  }
}

class EncoderMlp extends nn.Module {
  readonly fc1: nn.Linear;
  readonly fc2: nn.Linear;
  constructor(cfg: MoonshineStreamingConfig) {
    super();
    this.fc1 = new nn.Linear(cfg.enc.hidden, cfg.enc.ffn);
    this.fc2 = new nn.Linear(cfg.enc.ffn, cfg.enc.hidden);
  }
  forward(x: Value, residual?: Value): Value {
    return this.fc2.forward(gelu(this.fc1.forward(x)), { addend: residual });
  }
}

export class EncoderLayer extends nn.Module {
  readonly input_layernorm: UnitOffsetLayerNorm;
  readonly self_attn: EncoderAttn;
  readonly post_attention_layernorm: UnitOffsetLayerNorm;
  readonly mlp: EncoderMlp;
  constructor(cfg: MoonshineStreamingConfig, window: readonly [number, number]) {
    super();
    this.input_layernorm = new UnitOffsetLayerNorm(cfg.enc.hidden);
    this.self_attn = new EncoderAttn(cfg, window);
    this.post_attention_layernorm = new UnitOffsetLayerNorm(cfg.enc.hidden);
    this.mlp = new EncoderMlp(cfg);
  }
  forward(x: Value): Value {
    const h = this.self_attn.forward(this.input_layernorm.forward(x), x);
    return this.mlp.forward(this.post_attention_layernorm.forward(h), h);
  }
}

export class StreamingEncoder extends nn.Module {
  readonly embedder: StreamingEmbedder;
  readonly layers: nn.ModuleList<EncoderLayer>;
  readonly final_norm: UnitOffsetLayerNorm;
  constructor(cfg: MoonshineStreamingConfig) {
    super();
    this.embedder = new StreamingEmbedder(cfg);
    this.layers = new nn.ModuleList(cfg.enc.windows.map((w) => new EncoderLayer(cfg, w)));
    this.final_norm = new UnitOffsetLayerNorm(cfg.enc.hidden);
  }
  /** Audio frames [T, frameLen] to encoder frames [T/4, enc.hidden]. */
  forward(x: Value): Value {
    let h = this.embedder.forward(x);
    for (const layer of this.layers.items) h = layer.forward(h);
    return this.final_norm.forward(h);
  }
}
