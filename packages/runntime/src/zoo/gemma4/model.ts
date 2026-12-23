/** Gemma 4 text model: a causal Gemma decoder with per-layer embeddings
 *  (PLE) and shared keys and values.
 *
 *  Every layer is attention, a GeGLU MLP and a PLE block, each between a pre
 *  and a post RMSNorm. Four sliding layers (head 256) alternate with one
 *  full layer (head 512), all with eight query heads and one kv head. q, k
 *  and v are RMS-normed per head, so scores carry no 1/√d scale.
 *
 *  The first layers compute keys and values. The last `kvSharedLayers` have
 *  no key or value projection: each reads the keys and values of the last
 *  sliding or full layer before them, on the last row alone: the next
 *  token comes from that row. So does the last layer with keys and values
 *  of its own, once it has made them for every row.
 *
 *  Module fields are named like the checkpoint: everything sits under
 *  `model.language_model`. */

import type { TgpuRoot } from 'typegpu';
import {
  mul,
  nn,
  rmsNorm,
  rope,
  sdpa,
  slice,
  tensor,
  writeRows,
  type Value,
} from '../../core/internal.ts';
import { scalarOf } from '../embeddinggemma2/model.ts';
import { firstSharedLayer, kvSource, type Gemma4Config, type LayerType } from './config.ts';
import { ropeTables } from '../shared/rope.ts';

/** One forward's inputs: the rows of the tokens it adds to the context. */
export interface Gemma4Inputs {
  /** The rows of the embedding table [n, hidden], as stored. */
  embed: Value;
  /** The rows of the per-layer table [n, layers · pleDim], scaled by
   *  √pleDim. */
  ple: Value;
}

/** The keys and values a layer made, roped and normed, [positions,
 *  headDim]. */
interface KeysValues {
  k: Value;
  v: Value;
}

/** A context a model generates in: what its forwards keep between calls. */
export interface Gemma4Context {
  /** Most tokens it holds. */
  readonly positions: number;
  /** Tokens it holds now. */
  length: number;
  /** Rope rows [positions, headDim] per layer kind, f32. */
  readonly rope: RopeRows;
  /** The keys and values of each layer that computes its own, by layer. */
  readonly caches: readonly KeysValues[];
  dispose(): void;
}

/** Rope rows per layer kind. */
type RopeRows = Record<LayerType, { cos: Value; sin: Value }>;

/** What the layers of one forward share. */
interface Pass {
  /** The position of the forward's first row. */
  start: number;
  /** The position of its last row. */
  last: number;
  context: Gemma4Context;
  /** The rope rows of the forward's rows, and of its last row. */
  rope: RopeRows;
  lastRope: RopeRows;
  /** The last row of a value that holds the forward's rows. */
  lastRow(v: Value): Value;
  shared: Partial<Record<LayerType, KeysValues>>;
}

/** GeGLU MLP, GELU in the gate matmul's epilogue. */
class Mlp extends nn.Module {
  readonly gate_proj: nn.Linear;
  readonly up_proj: nn.Linear;
  readonly down_proj: nn.Linear;
  constructor(hidden: number, ffn: number) {
    super();
    this.gate_proj = new nn.Linear(hidden, ffn, { bias: false, activation: 'geluTanh' });
    this.up_proj = new nn.Linear(hidden, ffn, { bias: false });
    this.down_proj = new nn.Linear(ffn, hidden, { bias: false });
  }
  forward(x: Value): Value {
    return this.down_proj.forward(mul(this.gate_proj.forward(x), this.up_proj.forward(x)));
  }
}

/** Attention of a layer that computes its keys and values: the three
 *  projections run as one matmul, and the per-head norms. */
class OwnAttention extends nn.Module {
  readonly q_proj: nn.Linear;
  readonly k_proj: nn.Linear;
  readonly v_proj: nn.Linear;
  readonly qkv: nn.FusedLinear;
  readonly q_norm: nn.RMSNorm;
  readonly k_norm: nn.RMSNorm;
  readonly o_proj: nn.Linear;
  constructor(hidden: number, heads: number, headDim: number, eps: number) {
    super();
    this.q_proj = new nn.Linear(hidden, heads * headDim, { bias: false });
    this.k_proj = new nn.Linear(hidden, headDim, { bias: false });
    this.v_proj = new nn.Linear(hidden, headDim, { bias: false });
    this.qkv = new nn.FusedLinear([this.q_proj, this.k_proj, this.v_proj]);
    this.q_norm = new nn.RMSNorm(headDim, eps);
    this.k_norm = new nn.RMSNorm(headDim, eps);
    this.o_proj = new nn.Linear(heads * headDim, hidden, { bias: false });
  }
}

/** Attention of a layer that reads shared keys and values. */
class SharedAttention extends nn.Module {
  /** A checkpoint may hold keys and values the layer never computes. */
  override readonly ignoredTensors = [/^(k_proj|v_proj|k_norm)\./];
  readonly q_proj: nn.Linear;
  readonly q_norm: nn.RMSNorm;
  readonly o_proj: nn.Linear;
  constructor(hidden: number, heads: number, headDim: number, eps: number) {
    super();
    this.q_proj = new nn.Linear(hidden, heads * headDim, { bias: false });
    this.q_norm = new nn.RMSNorm(headDim, eps);
    this.o_proj = new nn.Linear(heads * headDim, hidden, { bias: false });
  }
}

class Layer extends nn.Module<[Value, Value, Pass], Value> {
  readonly input_layernorm: nn.RMSNorm;
  readonly self_attn: OwnAttention | SharedAttention;
  readonly post_attention_layernorm: nn.RMSNorm;
  readonly pre_feedforward_layernorm: nn.RMSNorm;
  readonly mlp: Mlp;
  readonly post_feedforward_layernorm: nn.RMSNorm;
  readonly per_layer_input_gate: nn.Linear;
  readonly per_layer_projection: nn.Linear;
  readonly post_per_layer_input_norm: nn.RMSNorm;
  /** One number that scales the layer's output; read on the CPU. */
  readonly layer_scalar: nn.CpuParameter;
  readonly type: LayerType;

  constructor(
    private readonly cfg: Gemma4Config,
    private readonly index: number,
  ) {
    super();
    const { hidden, heads, ffn, pleDim, eps } = cfg;
    this.type = cfg.layerTypes[index]!;
    const { headDim } = cfg.attention[this.type];
    const shared = index >= firstSharedLayer(cfg);
    const norm = () => new nn.RMSNorm(hidden, eps);
    this.input_layernorm = norm();
    this.self_attn = shared
      ? new SharedAttention(hidden, heads, headDim, eps)
      : new OwnAttention(hidden, heads, headDim, eps);
    this.post_attention_layernorm = norm();
    this.pre_feedforward_layernorm = norm();
    this.mlp = new Mlp(hidden, shared ? 2 * ffn : ffn);
    this.post_feedforward_layernorm = norm();
    this.per_layer_input_gate = new nn.Linear(hidden, pleDim, {
      bias: false,
      activation: 'geluTanh',
    });
    this.per_layer_projection = new nn.Linear(pleDim, hidden, { bias: false });
    this.post_per_layer_input_norm = norm();
    this.layer_scalar = new nn.CpuParameter({ elems: 1, dtype: 'f32', dims: [1] });
  }

  /** x is every row for a layer with its own keys and values, the last row
   *  alone for a shared one. The output is the last row alone from the last
   *  layer with its own on. */
  override forward(x: Value, perLayer: Value, pass: Pass): Value {
    const { heads, eps, slidingWindow } = this.cfg;
    const { headDim: d } = this.cfg.attention[this.type];
    const { start, last } = pass;
    const attention = {
      qHeads: heads,
      kvHeads: 1,
      headDim: d,
      // The window counts the query's own row.
      windowLeft: this.type === 'sliding' ? slidingWindow - 1 : Infinity,
      windowRight: 0,
      scale: 1, // q and k are RMS-normed per head
    };
    /** q rows over the keys and values up to `last`. */
    const attend = (q: Value, kv: KeysValues): Value =>
      sdpa(q, kv.k, kv.v, { ...attention, qPosOffset: last - q.shape.dims![0]! + 1 });
    const postNorm = (norm: nn.RMSNorm, y: Value, residual: Value, scale?: number) =>
      rmsNorm(y, norm.weight.value, norm.eps, { residual, scale });

    const { self_attn } = this;
    const h = this.input_layernorm.forward(x);
    let a: Value;
    if (self_attn instanceof OwnAttention) {
      // Columns of n: q heads, then k, then v, every head RMS-normed: q by
      // q_norm, k by k_norm, v with no weight.
      const n = rmsNorm(self_attn.qkv.forward(h), self_attn.q_norm.weight.value, eps, {
        group: d,
        qkv: { kWeight: self_attn.k_norm.weight.value, qHeads: heads, kvHeads: 1 },
      });
      const { cos, sin } = pass.rope[this.type];
      const roped = (from: number, width: number) =>
        rope(n, cos, sin, { headDim: d, layout: 'half', srcStart: from, width });
      // The new rows go behind the ones the context holds.
      const cache = pass.context.caches[this.index]!;
      const kv = {
        k: writeRows(cache.k, roped(heads * d, d), start),
        v: writeRows(cache.v, slice(n, 1, (heads + 1) * d, (heads + 2) * d), start),
      };
      if (this.index === firstSharedLayer(this.cfg) - 1) {
        // The keys and values take every row. No layer reads another row of
        // the output than the last.
        const last = pass.lastRope[this.type];
        const q = rope(pass.lastRow(n), last.cos, last.sin, {
          headDim: d,
          layout: 'half',
          srcStart: 0,
          width: heads * d,
        });
        a = attend(q, kv);
        x = pass.lastRow(x);
        perLayer = pass.lastRow(perLayer);
      } else {
        a = attend(roped(0, heads * d), kv);
      }
      if (this.index === kvSource(this.cfg, this.type)) pass.shared[this.type] = kv;
    } else {
      // The layer of this kind that fills it runs before every shared one.
      const kv = pass.shared[this.type]!;
      const q = rmsNorm(self_attn.q_proj.forward(h), self_attn.q_norm.weight.value, eps, {
        group: d,
      });
      const { cos, sin } = pass.lastRope[this.type];
      a = attend(rope(q, cos, sin, { headDim: d, layout: 'half' }), kv);
    }
    x = postNorm(this.post_attention_layernorm, self_attn.o_proj.forward(a), x);

    const m = this.mlp.forward(this.pre_feedforward_layernorm.forward(x));
    x = postNorm(this.post_feedforward_layernorm, m, x);

    // PLE: gate against this layer's slice, project back, then scale the layer.
    const g = mul(this.per_layer_input_gate.forward(x), perLayer);
    const p = this.per_layer_projection.forward(g);
    return postNorm(this.post_per_layer_input_norm, p, x, scalarOf(this.layer_scalar));
  }
}

/** The checkpoint's `language_model`: the whole text model but its two
 *  tables' lookups, which a forward gets as rows. */
class LanguageModel extends nn.Module {
  /** The per-layer table is read by row from the file. */
  override readonly ignoredTensors = [/^embed_tokens_per_layer\./];
  /** The embedding table as the head it is tied to: logits = hidden · rows. */
  readonly embed_tokens: nn.Linear;
  readonly per_layer_model_projection: nn.Linear;
  readonly per_layer_projection_norm: nn.RMSNorm;
  readonly layers: nn.ModuleList<Layer>;
  readonly norm: nn.RMSNorm;
  constructor(cfg: Gemma4Config) {
    super();
    const { vocab, hidden, layers, pleDim, eps } = cfg;
    this.embed_tokens = new nn.Linear(hidden, vocab, { bias: false });
    this.per_layer_model_projection = new nn.Linear(hidden, layers * pleDim, { bias: false });
    this.per_layer_projection_norm = new nn.RMSNorm(pleDim, eps);
    this.layers = new nn.ModuleList(Array.from({ length: layers }, (_, i) => new Layer(cfg, i)));
    this.norm = new nn.RMSNorm(hidden, eps);
  }
}

class Inner extends nn.Module {
  readonly language_model: LanguageModel;
  constructor(cfg: Gemma4Config) {
    super();
    this.language_model = new LanguageModel(cfg);
  }
}

/** The text model of `cfg`. A forward adds rows to a context it gets. */
export class Gemma4Model extends nn.Module<[Gemma4Inputs, Gemma4Context], Value> {
  readonly model: Inner;
  constructor(readonly cfg: Gemma4Config) {
    super();
    this.model = new Inner(cfg);
  }

  /** The width its activations run at. */
  get dtype(): 'f16' | 'f32' {
    return this.model.language_model.norm.weight.shape.dtype === 'f16' ? 'f16' : 'f32';
  }

  /** The token a hidden state [1, hidden] scores highest, [1, 1]. The
   *  reference caps its logits with a tanh, which keeps their order. */
  nextToken(hidden: Value): Value {
    return this.model.language_model.embed_tokens.argmax(hidden);
  }

  /** An empty context of up to `positions` tokens. */
  createContext(root: TgpuRoot, positions: number): Gemma4Context {
    const { cfg, dtype } = this;
    const made: Value[] = [];
    const upload = (data: Float32Array, cols: number, as: 'f16' | 'f32') => {
      const value = tensor(root, data, { elems: data.length, dtype: as, dims: [positions, cols] });
      made.push(value);
      return value;
    };
    const ropeOf = (type: LayerType) => {
      const { headDim, theta, rotary } = cfg.attention[type];
      const { cos, sin } = ropeTables(positions, headDim, theta, rotary);
      return { cos: upload(cos, headDim, 'f32'), sin: upload(sin, headDim, 'f32') };
    };
    const rows = (type: LayerType) =>
      upload(
        new Float32Array(positions * cfg.attention[type].headDim),
        cfg.attention[type].headDim,
        dtype,
      );
    const dispose = () => {
      for (const value of made) value.buffer.destroy();
    };
    try {
      return {
        positions,
        length: 0,
        rope: { sliding: ropeOf('sliding'), full: ropeOf('full') },
        caches: cfg.layerTypes
          .slice(0, firstSharedLayer(cfg))
          .map((type) => ({ k: rows(type), v: rows(type) })),
        dispose,
      };
    } catch (err) {
      // An upload the device refuses leaves the ones before it.
      dispose();
      throw err;
    }
  }

  /** Adds the rows of new tokens to `context` and gives the normed hidden
   *  state of the last one [1, hidden], which the logits of the next token
   *  come from. The first forward of a context takes at least two rows, and
   *  the context has room for the rows it gets. */
  override forward(inp: Gemma4Inputs, context: Gemma4Context): Value {
    const { cfg } = this;
    const lm = this.model.language_model;
    const rows = inp.embed.shape.dims![0]!;
    const start = context.length;
    context.length = start + rows;
    const pd = cfg.pleDim;
    const x0 = mul(inp.embed, Math.sqrt(cfg.hidden));
    // (projection of x0 · hidden^-½, normed per layer, + the table's rows)
    // / √2. x0 · hidden^-½ is the rows as stored.
    const norm = lm.per_layer_projection_norm;
    const perLayer = rmsNorm(
      lm.per_layer_model_projection.forward(inp.embed),
      norm.weight.value,
      norm.eps,
      { group: pd, residual: inp.ple, scale: Math.SQRT1_2 },
    );
    const last = start + rows - 1;
    const ropeFrom = (from: number): RopeRows => {
      const rowsOf = ({ cos, sin }: RopeRows[LayerType]) => ({
        cos: slice(cos, 0, from, last + 1),
        sin: slice(sin, 0, from, last + 1),
      });
      return { sliding: rowsOf(context.rope.sliding), full: rowsOf(context.rope.full) };
    };
    const rope = ropeFrom(start);
    const lastRope = rows === 1 ? rope : ropeFrom(last);
    const lastRow = (v: Value) => (rows === 1 ? v : slice(v, 0, rows - 1, rows));
    const pass: Pass = { start, last, context, rope, lastRope, lastRow, shared: {} };
    const first = firstSharedLayer(cfg);
    let x = x0;
    let per = perLayer;
    lm.layers.items.forEach((layer, i) => {
      if (i === first) per = lastRow(perLayer);
      x = layer.forward(x, slice(per, 1, i * pd, (i + 1) * pd), pass);
    });
    return lm.norm.forward(x);
  }
}
