/** RF-DETR Nano as ruNNtime modules. The field names are the tensor names
 *  py/convert.py writes. The forward is cut into four stages, because three
 *  steps in between (top-k query selection + sine embedding, and the two
 *  deformable cross-attention samplings) have no ruNNtime op and run as
 *  small custom kernels (see kernels.ts). */

import {
  add,
  astype,
  fromHwc,
  gatherRowsFrom,
  matrix,
  nn,
  reshape,
  silu,
  slice,
  toHwc,
  Value,
} from 'runntime/core';

export const GRID = 24; // 384 / 16
export const TOKENS = 580; // 4 windows x (cls + 144 patches)
export const WINDOW_TOKENS = 145;
export const PATCH_DIM = 768; // 3 * 16 * 16
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 91;
export const D_MODEL = 256;
export const DEC_HEADS = 16; // cross-attention heads
export const DEC_POINTS = 2;
export const SO_COLS = DEC_HEADS * DEC_POINTS * 3; // 64 offsets + 32 weights

const BB = 384;
/** Backbone layers with global attention. The rest attend inside a window. */
const GLOBAL_LAYERS = new Set([3, 6, 9]);
/** Layers whose output feeds the projector (stage3, 6, 9, 12). */
const OUT_LAYERS = [2, 5, 8, 11];

const ln = (n: number, eps: number) => new nn.LayerNorm(n, eps, { bias: true });

/** Row-major [rows, C] as an hwc4 image [C, H, W]. With C a multiple of 4
 *  the bytes are the same, so neither direction copies. */
function asImage(x: Value, c: number): Value {
  return fromHwc(reshape(x, [GRID, GRID, c]));
}
/** The inverse of asImage. */
function asRows(x: Value, c: number): Value {
  return reshape(toHwc(x), [GRID * GRID, c]);
}

class BackboneLayer extends nn.Module<[Value, Value | undefined], Value> {
  norm1 = ln(BB, 1e-6);
  qkv = new nn.Linear(BB, 3 * BB);
  attn = new nn.MultiHeadAttention({
    qHeads: 6,
    kvHeads: 6,
    headDim: 64,
    windowLeft: Infinity,
    windowRight: Infinity,
  });
  /** Output projection, layer scale folded in. */
  proj = new nn.Linear(BB, BB);
  norm2 = ln(BB, 1e-6);
  fc1 = new nn.Linear(BB, 4 * BB, { activation: 'gelu' });
  /** Layer scale folded in. */
  fc2 = new nn.Linear(4 * BB, BB);

  /** With `halfBranches`, the four Linears and the attention run in f16
   *  while the residual stream and both norms are f32, so the rounding of
   *  one branch never compounds through the next layers' residuals. It costs
   *  6 more dispatches per layer. Without it the layer runs in whatever
   *  dtype the model has. */
  constructor(readonly halfBranches: boolean) {
    super();
  }

  forward(x: Value, segments: Value | undefined): Value {
    const call = segments ? { segments, maxSegment: WINDOW_TOKENS } : {};
    if (!this.halfBranches) {
      const a = this.attn.forwardPacked(this.qkv.forward(this.norm1.forward(x)), call);
      const h = this.proj.forward(a, { addend: x });
      return this.fc2.forward(this.fc1.forward(this.norm2.forward(h)), { addend: h });
    }
    const a = this.attn.forwardPacked(this.qkv.forward(astype(this.norm1.forward(x), 'f16')), call);
    const h = add(x, astype(this.proj.forward(a), 'f32'));
    const mlp = this.fc2.forward(this.fc1.forward(astype(this.norm2.forward(h), 'f16')));
    return add(h, astype(mlp, 'f32'));
  }
}

class ConvNorm extends nn.Module {
  conv: nn.Conv2d;
  norm = ln(128, 1e-5);
  /** Winograd is ruNNtime's faster 3x3 kernel; it exists in f16 only. */
  constructor(winograd: boolean) {
    super();
    this.conv = new nn.Conv2d(128, 128, { kernelSize: 3, padding: 1, bias: false, winograd });
  }
  forward(x: Value): Value {
    return silu(this.norm.forward(this.conv.forward(x)));
  }
}

class Bottleneck extends nn.Module {
  cv1: ConvNorm;
  cv2: ConvNorm;
  constructor(winograd: boolean) {
    super();
    this.cv1 = new ConvNorm(winograd);
    this.cv2 = new ConvNorm(winograd);
  }
  forward(x: Value): Value {
    return this.cv2.forward(this.cv1.forward(x));
  }
}

/** The C2f projector. Its two 1x1 convs read a channel concat, so each runs
 *  as one matmul per concat input, chained through the matmul addend. */
class Projector extends nn.Module<[Value[], Value], Value> {
  cv1 = new nn.ModuleList(OUT_LAYERS.map(() => new nn.Linear(BB, D_MODEL, { bias: false })));
  cv1_norm = ln(D_MODEL, 1e-5);
  m: nn.ModuleList<Bottleneck>;
  constructor(winograd: boolean) {
    super();
    this.m = new nn.ModuleList([0, 1, 2].map(() => new Bottleneck(winograd)));
  }
  cv2 = new nn.ModuleList(
    [256, 128, 128, 128].map((w) => new nn.Linear(w, D_MODEL, { bias: false })),
  );
  cv2_norm = ln(D_MODEL, 1e-5);
  norm = ln(D_MODEL, 1e-6);

  /** `features` are [580, 384] token tables in window order. `tokenOfRaster`
   *  picks the 576 patch rows in raster order. Returns [576, 256]. */
  forward(features: Value[], tokenOfRaster: Value): Value {
    let acc: Value | undefined;
    features.forEach((f, k) => {
      acc = this.cv1.items[k]!.forward(f, { addend: acc });
    });
    const c1 = silu(this.cv1_norm.forward(gatherRowsFrom(acc!, tokenOfRaster)));
    const parts = [c1];
    let h = asImage(slice(c1, 1, 128, 256), 128);
    for (const block of this.m.items) {
      h = block.forward(h);
      parts.push(asRows(h, 128));
    }
    let out: Value | undefined;
    parts.forEach((p, k) => {
      out = this.cv2.items[k]!.forward(p, { addend: out });
    });
    return this.norm.forward(silu(this.cv2_norm.forward(out!)));
  }
}

class DecoderLayer extends nn.Module {
  /** q | k | v of the hidden state. */
  sa_qkv = new nn.Linear(D_MODEL, 3 * D_MODEL);
  /** q | k | 0 of the query position, added on top. */
  sa_pos = new nn.Linear(D_MODEL, 3 * D_MODEL, { bias: false });
  attn = new nn.MultiHeadAttention({
    qHeads: 8,
    kvHeads: 8,
    headDim: 32,
    windowLeft: Infinity,
    windowRight: Infinity,
  });
  sa_out = new nn.Linear(D_MODEL, D_MODEL);
  norm1 = ln(D_MODEL, 1e-5);
  /** Sampling offsets (64) | attention weights (32). */
  ca_so = new nn.Linear(D_MODEL, SO_COLS);
  ca_out = new nn.Linear(D_MODEL, D_MODEL);
  norm2 = ln(D_MODEL, 1e-5);
  fc1 = new nn.Linear(D_MODEL, 2048, { activation: 'relu' });
  fc2 = new nn.Linear(2048, D_MODEL);
  norm3 = ln(D_MODEL, 1e-5);

  /** Self-attention, then what the deformable sampling kernel needs. */
  before(h: Value, pos: Value): { h: Value; so: Value } {
    const qkv = this.sa_pos.forward(pos, { addend: this.sa_qkv.forward(h) });
    const a = this.attn.forwardPacked(qkv);
    const h1 = this.norm1.forward(this.sa_out.forward(a, { addend: h }));
    return { h: h1, so: this.ca_so.forward(add(h1, pos)) };
  }
  /** `sampled` is the deformable sampling of the value map, [300, 256]. */
  after(h: Value, sampled: Value): Value {
    const h2 = this.norm2.forward(this.ca_out.forward(sampled, { addend: h }));
    return this.norm3.forward(this.fc2.forward(this.fc1.forward(h2), { addend: h2 }));
  }
}

const mlp3 = () =>
  new nn.ModuleList([
    new nn.Linear(D_MODEL, D_MODEL, { activation: 'relu' }),
    new nn.Linear(D_MODEL, D_MODEL, { activation: 'relu' }),
    new nn.Linear(D_MODEL, 4),
  ]);

/** How the f16 model is built. */
export interface HalfOptions {
  /** Keep the backbone's residual stream and norms in f32 (see
   *  BackboneLayer). More accurate, 72 more dispatches. */
  residualF32?: boolean;
  /** Run the projector's 3x3 convs as Winograd. */
  winograd?: boolean;
}

export class RfDetrNano extends nn.Module<never[], never> {
  layers: nn.ModuleList<BackboneLayer>;
  proj: Projector;
  private readonly residualF32: boolean;
  /** 'f16' stores every weight and activation as half floats; sums inside
   *  the kernels (matmul, norms, attention) are still f32. The two tables
   *  the custom kernels and the row gather read stay f32. */
  constructor(
    readonly precision: 'f32' | 'f16' = 'f32',
    half: HalfOptions = {},
  ) {
    super();
    const f16 = precision === 'f16';
    this.residualF32 = f16 && half.residualF32 === true;
    this.layers = new nn.ModuleList(
      Array.from({ length: 12 }, () => new BackboneLayer(this.residualF32)),
    );
    this.proj = new Projector(f16 && half.winograd === true);
  }
  /** Call once, before loadStateDict. Fields declared below the constructor
   *  do not exist yet inside it, so the retype is its own step. */
  applyPrecision(): this {
    if (this.precision !== 'f16') return this;
    this.half();
    if (this.residualF32) {
      this.backbone_norm.float();
      for (const layer of this.layers.items) {
        layer.norm1.float();
        layer.norm2.float();
      }
    }
    return this;
  }
  patch = new nn.Linear(PATCH_DIM, BB);
  /** Position embeddings in window order; the cls rows also hold the cls
   *  token minus the patch bias (their patch row is zero). */
  embed_add = new nn.Parameter(matrix(TOKENS, BB));
  /** Pinned f32: row indices, which gatherRowsFrom reads as f32. */
  token_of_raster = new nn.Parameter(
    { elems: GRID * GRID, dtype: 'f32', dims: [GRID * GRID] },
    undefined,
    true,
  );
  backbone_norm = ln(BB, 1e-6);

  enc_output = new nn.Linear(D_MODEL, D_MODEL);
  enc_norm = ln(D_MODEL, 1e-5);
  enc_class = new nn.Linear(D_MODEL, NUM_CLASSES);
  enc_bbox = mlp3();
  /** value_proj of decoder layer 0 | layer 1. */
  value_proj = new nn.Linear(D_MODEL, 2 * D_MODEL);

  query_feat = new nn.Parameter(matrix(NUM_QUERIES, D_MODEL));
  /** Pinned f32: the query selection kernel reads it. */
  refpoint = new nn.Parameter(matrix(NUM_QUERIES, 4), undefined, true);
  ref_point_head = new nn.ModuleList([
    new nn.Linear(2 * D_MODEL, D_MODEL, { activation: 'relu' }),
    new nn.Linear(D_MODEL, D_MODEL),
  ]);
  dec = new nn.ModuleList([new DecoderLayer(), new DecoderLayer()]);
  dec_norm = ln(D_MODEL, 1e-5);
  class_embed = new nn.Linear(D_MODEL, NUM_CLASSES);
  bbox_embed = mlp3();

  /** Stage A. `patches` [580, 768]: normalized pixels per token, zero rows
   *  for cls. `segments` [580, 2]: each token's window as a row range.
   *  Returns the proposal class logits [576, 91], box deltas [576, 4] and
   *  the value maps of both decoder layers [576, 512]. */
  encode(patches: Value, segments: Value): { cls: Value; delta: Value; values: Value } {
    let x = this.patch.forward(patches, { addend: this.embed_add.value });
    if (this.residualF32) x = astype(x, 'f32');
    const features: Value[] = [];
    this.layers.items.forEach((layer, i) => {
      x = layer.forward(x, GLOBAL_LAYERS.has(i) ? undefined : segments);
      if (OUT_LAYERS.includes(i)) {
        features.push(astype(this.backbone_norm.forward(x), this.precision));
      }
    });
    const src = this.proj.forward(features, this.token_of_raster.value);
    const q = this.enc_norm.forward(this.enc_output.forward(src));
    return {
      cls: this.enc_class.forward(q),
      delta: this.enc_bbox.forward(q),
      values: this.value_proj.forward(src),
    };
  }

  /** Stage B. `sine` [300, 512] is the sine embedding of the reference
   *  boxes. Returns the query position embedding and decoder layer 0 up to
   *  its sampling. */
  decodeStart(sine: Value): { pos: Value; h: Value; so: Value } {
    const pos = this.ref_point_head.forward(sine);
    return { pos, ...this.dec.items[0]!.before(this.query_feat.value, pos) };
  }

  /** Stage C: the rest of layer 0, and layer 1 up to its sampling. */
  decodeMiddle(h: Value, sampled: Value, pos: Value): { h: Value; so: Value } {
    return this.dec.items[1]!.before(this.dec.items[0]!.after(h, sampled), pos);
  }

  /** Stage D: the rest of layer 1 and the heads. `boxDelta` [300, 4] is
   *  relative to the reference boxes. */
  decodeEnd(h: Value, sampled: Value): { logits: Value; boxDelta: Value } {
    const out = this.dec_norm.forward(this.dec.items[1]!.after(h, sampled));
    return { logits: this.class_embed.forward(out), boxDelta: this.bbox_embed.forward(out) };
  }
}
