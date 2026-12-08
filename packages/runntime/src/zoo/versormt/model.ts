/** versorMT-EU10: a post-norm encoder-decoder translator for 10 languages.
 *  The module tree is named like the checkpoint.
 *
 *  Source in language x, target y: the source embeddings go through
 *  W_xy = maps[x] · maps[y]ᵀ and src_proj, then the encoder layers run
 *  encoderLoops times. The decoder reads the encoder output rotated by
 *  hidden_rotations[y]. Decoder layers end in a mixture of experts: a shared
 *  SwiGLU plus the one expert the router picks. Logits are
 *  head_proj(h) · out_tableᵀ + head_bias.
 *
 *  The decoder steps every beam at once. Its self-attention cache holds one
 *  row per position with the beams side by side, [positions, beams·dModel],
 *  so one attention call over beams·heads heads serves all beams. */

import {
  add,
  derive,
  gatherRowsFrom,
  linear,
  logitStats,
  matmul,
  nn,
  reshape,
  rope,
  sdpa,
  slice,
  swigluChunk,
  transpose,
  writeRows,
  materialized,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import { requireTensor } from '../errors.ts';
import type { VersorMTConfig } from './config.ts';

/** The columns of a head that rotate together: the first half against the
 *  second, as the reference's rope builds them. */
const ROPE_LAYOUT = 'half';
/** Rope base frequency. */
export const ROPE_THETA = 10_000;
/** LayerNorm epsilon, PyTorch's default. */
const LN_EPS = 1e-5;

/** w2(silu(a) · b), [a, b] = w13 x, no biases. */
class SwiGLU extends nn.Module<[Value, Value], Value> {
  readonly w13: nn.Linear;
  readonly w2: nn.Linear;
  constructor(d: number, hidden: number) {
    super();
    this.w13 = new nn.Linear(d, 2 * hidden, { bias: false });
    this.w2 = new nn.Linear(hidden, d, { bias: false });
  }
  /** w2(...) + residual. */
  forward(x: Value, residual: Value): Value {
    const h = swigluChunk(this.w13.forward(x), { gateFirst: true });
    return this.w2.forward(h, { addend: residual });
  }
}

/** A shared SwiGLU plus the one expert SwiGLU the router's argmax picks, its
 *  output added with weight 1. The experts run as RoutedLinears, so each row
 *  computes only its own expert. */
class MoE extends nn.Module<[Value], Value> {
  readonly shared: SwiGLU;
  readonly experts: nn.ModuleList<SwiGLU>;
  readonly router: nn.Linear;
  readonly expert_w13: nn.RoutedLinear;
  readonly expert_w2: nn.RoutedLinear;
  constructor(d: number, cfg: VersorMTConfig['moe']) {
    super();
    this.shared = new SwiGLU(d, cfg.shared);
    this.experts = new nn.ModuleList(
      Array.from({ length: cfg.experts }, () => new SwiGLU(d, cfg.expert)),
    );
    this.router = new nn.Linear(d, cfg.experts, { bias: false });
    this.expert_w13 = new nn.RoutedLinear(this.experts.items.map((e) => e.w13));
    this.expert_w2 = new nn.RoutedLinear(this.experts.items.map((e) => e.w2));
  }
  /** x + shared(x) + expert(x). */
  forward(x: Value): Value {
    const scores = this.router.forward(x);
    const n = scores.shape.dims![1]!;
    const pick = slice(logitStats(scores, { blocks: 1, block: n, argmaxCols: n }), 1, 0, 1);
    const h = swigluChunk(this.expert_w13.forward(x, pick), { gateFirst: true });
    return add(this.shared.forward(x, x), this.expert_w2.forward(h, pick));
  }
}

/** Multi-head attention with q, k and v stacked in one input projection. */
class Attention extends nn.Module {
  readonly in_proj: nn.Linear;
  readonly out_proj: nn.Linear;
  constructor(private readonly d: number) {
    super();
    this.in_proj = new nn.Linear(d, 3 * d);
    this.out_proj = new nn.Linear(d, d);
  }
  /** Self-attention's roped q and k and plain v, each [rows, d]. */
  qkv(x: Value, cos: Value, sin: Value, headDim: number): [Value, Value, Value] {
    const { d } = this;
    const qkv = this.in_proj.forward(x);
    const opts = { headDim, layout: ROPE_LAYOUT, width: d } as const;
    return [
      rope(qkv, cos, sin, { ...opts, srcStart: 0 }),
      rope(qkv, cos, sin, { ...opts, srcStart: d }),
      slice(qkv, 1, 2 * d, 3 * d),
    ];
  }
  /** Cross-attention's query of x, with no positions. The query cap is left
   *  out: it scales a head's query only past norm 500, and the norms stay far
   *  below it. in_proj computes k and v too; at a decode step's few rows
   *  that costs less than a second weight. */
  q(x: Value): Value {
    return slice(this.in_proj.forward(x), 1, 0, this.d);
  }
  /** Cross-attention's keys and values of the encoder output. */
  kv(memory: Value): CrossKV {
    const { d } = this;
    const kv = this.in_proj.forward(memory);
    return { k: slice(kv, 1, d, 2 * d), v: slice(kv, 1, 2 * d, 3 * d) };
  }
}

class EncoderLayer extends nn.Module<[Value, Value, Value], Value> {
  readonly self_attn: Attention;
  readonly norm_sa: nn.LayerNorm;
  readonly ff: SwiGLU;
  readonly norm_ff: nn.LayerNorm;
  constructor(private readonly cfg: VersorMTConfig) {
    super();
    const d = cfg.dModel;
    this.self_attn = new Attention(d);
    this.norm_sa = new nn.LayerNorm(d, LN_EPS, { bias: true });
    this.ff = new SwiGLU(d, cfg.encoderFf);
    this.norm_ff = new nn.LayerNorm(d, LN_EPS, { bias: true });
  }
  forward(x: Value, cos: Value, sin: Value): Value {
    const { heads, dModel } = this.cfg;
    const headDim = dModel / heads;
    const [q, k, v] = this.self_attn.qkv(x, cos, sin, headDim);
    const o = sdpa(q, k, v, {
      qHeads: heads,
      kvHeads: heads,
      headDim,
      windowLeft: Infinity,
      windowRight: Infinity,
    });
    const h = this.norm_sa.forward(this.self_attn.out_proj.forward(o, { addend: x }));
    return this.norm_ff.forward(this.ff.forward(h, h));
  }
}

/** One beam row's cross K/V, [source tokens, dModel] each. */
export interface CrossKV {
  k: Value;
  v: Value;
}

/** One layer's self-attention cache, [positions, beams·dModel] each, written
 *  in place. */
export interface SelfKV {
  k: Value;
  v: Value;
}

class DecoderLayer extends nn.Module {
  readonly self_attn: Attention;
  readonly norm_sa: nn.LayerNorm;
  readonly cross_attn: Attention;
  readonly norm_ca: nn.LayerNorm;
  readonly ff: MoE;
  readonly norm_ff: nn.LayerNorm;
  constructor(private readonly cfg: VersorMTConfig) {
    super();
    const d = cfg.dModel;
    this.self_attn = new Attention(d);
    this.norm_sa = new nn.LayerNorm(d, LN_EPS, { bias: true });
    this.cross_attn = new Attention(d);
    this.norm_ca = new nn.LayerNorm(d, LN_EPS, { bias: true });
    this.ff = new MoE(d, cfg.moe);
    this.norm_ff = new nn.LayerNorm(d, LN_EPS, { bias: true });
  }
  /** The beams' rows x [beams, d] at position t, against this layer's cache
   *  (extended here) and the cross K/V. cos and sin hold position t's rope
   *  row once per beam. */
  step(x: Value, cos: Value, sin: Value, cache: SelfKV, cross: CrossKV, t: number): Value {
    const { heads, dModel } = this.cfg;
    const headDim = dModel / heads;
    const beams = x.shape.dims![0]!;
    const wide = [1, beams * dModel];
    const [q, k, v] = this.self_attn.qkv(x, cos, sin, headDim);
    const keys = writeRows(cache.k, reshape(k, wide), t);
    const values = writeRows(cache.v, reshape(v, wide), t);
    const o = sdpa(reshape(q, wide), keys, values, {
      qHeads: beams * heads,
      kvHeads: beams * heads,
      headDim,
      windowLeft: Infinity,
      windowRight: Infinity,
    });
    let h = this.norm_sa.forward(
      this.self_attn.out_proj.forward(reshape(o, [beams, dModel]), { addend: x }),
    );
    const ca = this.cross_attn;
    const oc = sdpa(ca.q(h), cross.k, cross.v, {
      qHeads: heads,
      kvHeads: heads,
      headDim,
      windowLeft: Infinity,
      windowRight: Infinity,
    });
    h = this.norm_ca.forward(ca.out_proj.forward(oc, { addend: h }));
    return this.norm_ff.forward(this.ff.forward(h));
  }
}

export class VersorMT extends nn.Module {
  /** Token embeddings [vocab, embeddingDim], kept on the CPU: a forward
   *  reads only its tokens' rows. */
  readonly embeddings: nn.CpuParameter;
  /** One orthogonal [embeddingDim, embeddingDim] map per language, stacked. */
  readonly maps: nn.Parameter;
  readonly src_proj: nn.Linear;
  /** Added to the decoder input of <s>. */
  readonly bos: nn.Parameter;
  readonly encoder: nn.ModuleList<EncoderLayer>;
  /** One [dModel, dModel] rotation of the encoder output per target
   *  language, stacked. */
  readonly hidden_rotations: nn.Parameter;
  readonly decoder: nn.ModuleList<DecoderLayer>;
  readonly head_proj: nn.Linear;
  readonly head_bias: nn.Parameter;
  /** The output table transposed, [embeddingDim, vocab]: the embeddings with
   *  the rows emptyRows replaced by head_extra. */
  readonly out_table: nn.Parameter;

  constructor(readonly cfg: VersorMTConfig) {
    super();
    const { vocabSize: v, embeddingDim: e, dModel: d, languages } = cfg;
    const n = languages.length;
    this.embeddings = new nn.CpuParameter({ elems: v * e, dtype: 'f32', dims: [v, e] });
    this.maps = new nn.Parameter({ elems: n * e * e, dtype: 'f32', dims: [n * e, e] });
    this.src_proj = new nn.Linear(e, d);
    this.bos = new nn.Parameter({ elems: d, dtype: 'f32', dims: [1, d] });
    this.encoder = new nn.ModuleList(
      Array.from({ length: cfg.encoderLayers }, () => new EncoderLayer(cfg)),
    );
    this.hidden_rotations = new nn.Parameter({ elems: n * d * d, dtype: 'f32', dims: [n * d, d] });
    this.decoder = new nn.ModuleList(
      Array.from({ length: cfg.decoderLayers }, () => new DecoderLayer(cfg)),
    );
    this.head_proj = new nn.Linear(d, e);
    this.head_bias = new nn.Parameter({ elems: v, dtype: 'f32', dims: [1, v] });
    this.out_table = new nn.Parameter({ elems: e * v, dtype: 'f32', dims: [e, v] });
  }

  override transformStateDict(sd: LazyStateDict): void {
    const { vocabSize: v, embeddingDim: e, emptyRows } = this.cfg;
    const embeddings = requireTensor(sd, 'embeddings', 'VersorMT');
    // head_extra and head_empty only build the output table: the table is the
    // derived tensor the model reads.
    const extra = requireTensor(sd, 'head_extra', 'VersorMT');
    sd.tensors.delete('head_extra');
    sd.tensors.delete('head_empty'); // int64; config.json's empty_rows holds the same rows
    sd.tensors.set(
      'out_table',
      derive([e, v], [embeddings, extra], ([table, rows]) => {
        const out = new Float32Array(e * v);
        for (let r = 0; r < v; r++) {
          for (let c = 0; c < e; c++) out[c * v + r] = table[r * e + c]!;
        }
        emptyRows.forEach((r, i) => {
          for (let c = 0; c < e; c++) out[c * v + r] = rows[i * e + c]!;
        });
        return out;
      }),
    );
  }

  /** Embedding rows of `ids`, [ids, embeddingDim] f32 on the CPU. */
  embed(ids: readonly number[]): Float32Array {
    const e = this.cfg.embeddingDim;
    const table = this.embeddings.data;
    const out = new Float32Array(ids.length * e);
    ids.forEach((id, i) => out.set(table.subarray(id * e, (id + 1) * e), i * e));
    return out;
  }

  /** Encoder output [tokens, dModel] for the source rows `emb` (embed() of
   *  the ids, uploaded) in language x, translated into y. cos and sin are
   *  the rope tables of positions 0 … tokens − 1. */
  encode(emb: Value, x: number, y: number, cos: Value, sin: Value): Value {
    const e = this.cfg.embeddingDim;
    const mapY = transpose(slice(this.maps.value, 0, y * e, (y + 1) * e));
    const mapped = matmul(matmul(emb, this.maps.value, { baseRow: x * e }), mapY);
    let h = this.src_proj.forward(mapped);
    for (let loop = 0; loop < this.cfg.encoderLoops; loop++) {
      for (const layer of this.encoder.items) h = layer.forward(h, cos, sin);
    }
    return h;
  }

  /** Every decoder layer's cross K/V of the encoder output, rotated for
   *  target language y. */
  crossKV(memory: Value, y: number): CrossKV[] {
    const d = this.cfg.dModel;
    const rotated = matmul(memory, this.hidden_rotations.value, { baseRow: y * d });
    return this.decoder.items.map((layer) => layer.cross_attn.kv(rotated));
  }

  /** Logits [beams, vocab] of the token after each beam's last token, whose
   *  embedding rows are `emb` [beams, embeddingDim]. bosRows [beams, 1] is 1
   *  where that token is <s>, else 0; undefined when none is. Extends every
   *  layer's cache at position t. */
  stepLogits(
    emb: Value,
    bosRows: Value | undefined,
    cos: Value,
    sin: Value,
    caches: readonly SelfKV[],
    cross: readonly CrossKV[],
    t: number,
  ): Value {
    let x = this.src_proj.forward(emb);
    if (bosRows) x = add(x, matmul(bosRows, this.bos.value));
    this.decoder.items.forEach((layer, i) => {
      x = layer.step(x, cos, sin, caches[i]!, cross[i]!, t);
    });
    return linear(this.head_proj.forward(x), this.out_table.value, this.head_bias.value);
  }

  /** Beam reorder: rewrites every cache's first idx rows in place, row r
   *  becoming row idx[r]. idx is reorderIndex() uploaded, f32, and stays
   *  the caller's to destroy once the writes have run. Returns the writes,
   *  to evaluate in their own submit before the next step, since that step
   *  reads the caches through other views. */
  reorder(caches: readonly SelfKV[], idx: Value): Value[] {
    const d = this.cfg.dModel;
    return caches.flatMap(({ k, v }) =>
      [k, v].map((cache) => {
        const rows = materializedRows(cache, cache.shape.elems / d, d);
        return writeRows(rows, gatherRowsFrom(rows, idx), 0);
      }),
    );
  }

  /** The cache rows reorder() copies so that beam b's positions 0 … t − 1
   *  become those of beam pick[b]: row s·beams + b reads s·beams + pick[b]. */
  reorderIndex(pick: readonly number[], t: number): Float32Array {
    const beams = pick.length;
    const idx = new Float32Array(t * beams);
    for (let s = 0; s < t; s++) {
      pick.forEach((p, b) => (idx[s * beams + b] = s * beams + p));
    }
    return idx;
  }

  override forward(): Value {
    throw new Error('VersorMT: use encode(), crossKV() and stepLogits()');
  }
}

/** The buffer of a materialized `cache` seen as [rows, cols]. */
function materializedRows(cache: Value, rows: number, cols: number): Value {
  return materialized(
    { elems: rows * cols, dtype: cache.shape.dtype, dims: [rows, cols] },
    cache.buffer,
  );
}
