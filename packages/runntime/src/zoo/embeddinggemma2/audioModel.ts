/** EmbeddingGemma 2 audio tower: a conformer over a clip's log-mel frames,
 *  one token per 40 ms, projected to the text model's width.
 *
 *  Two stride-2 convs shrink time and frequency 4×. They run in f32 for
 *  both files, since a conv in f16 adds up its sum in f16: the F16 file's
 *  f16 conv weights load into f32 parameters. Each layer is a
 *  half-weighted feed-forward, local attention over this token and the 11
 *  before it, a gated causal depthwise conv, a second feed-forward and a
 *  norm. Most linears clamp their input and output to bounds from the
 *  checkpoint.
 *
 *  Module fields are named like the checkpoint: the tower under
 *  `audio_tower`, its projection to the text model under `embed_audio`. */

import type { TgpuRoot } from 'typegpu';
import {
  add,
  astype,
  clamp,
  evalValues,
  gluConv1d,
  localAttention,
  nn,
  reshape,
  rmsNorm,
  silu,
  tensor,
  toHwc,
  toHwc4,
  type LazyStateDict,
  type LoadStateDictOpts,
  type MemoryStateDict,
  type RunntimeExecutor,
  type Value,
} from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';
import {
  EMBEDDINGGEMMA2_AUDIO,
  EMBEDDINGGEMMA2_TEXT,
  type EmbeddingGemma2AudioConfig,
} from './config.ts';
import { scalarOf } from './model.ts';

/** k's scale in every score, fixed by the architecture. */
const K_SCALE = Math.log1p(Math.E) / Math.LN2;
/** The bounds of a clipped linear, in checkpoint order. */
const BOUNDS = ['input_min', 'input_max', 'output_min', 'output_max'] as const;

/** A bound of a clipped linear, read on the CPU. */
const bound = () => new nn.CpuParameter({ elems: 1, dtype: 'f32', dims: [1] });

/** A linear that clamps its input and output to the checkpoint's bounds. */
class ClippedLinear extends nn.Module {
  readonly linear: nn.Linear;
  readonly input_min = bound();
  readonly input_max = bound();
  readonly output_min = bound();
  readonly output_max = bound();

  constructor(inFeatures: number, outFeatures: number) {
    super();
    this.linear = new nn.Linear(inFeatures, outFeatures, { bias: false });
  }

  /** Bounds of the output. */
  get outBounds(): { lo: number; hi: number } {
    return { lo: scalarOf(this.output_min), hi: scalarOf(this.output_max) };
  }

  /** `x` clamped to the bounds of the input. */
  clampInput(x: Value): Value {
    return clamp(x, scalarOf(this.input_min), scalarOf(this.input_max));
  }

  /** The matmul on the clamped input, its output left unclamped. */
  unclamped(x: Value): Value {
    return this.linear.forward(this.clampInput(x));
  }

  forward(x: Value): Value {
    const { lo, hi } = this.outBounds;
    return clamp(this.unclamped(x), lo, hi);
  }
}

class FeedForward extends nn.Module<[Value], Value> {
  readonly pre_layer_norm: nn.RMSNorm;
  readonly ffw_layer_1: ClippedLinear;
  readonly ffw_layer_2: ClippedLinear;
  readonly post_layer_norm: nn.RMSNorm;

  constructor(private readonly cfg: EmbeddingGemma2AudioConfig) {
    super();
    const { hidden, ffn, eps } = cfg;
    this.pre_layer_norm = new nn.RMSNorm(hidden, eps);
    this.ffw_layer_1 = new ClippedLinear(hidden, ffn);
    this.ffw_layer_2 = new ClippedLinear(ffn, hidden);
    this.post_layer_norm = new nn.RMSNorm(hidden, eps);
  }

  override forward(x: Value): Value {
    const h = silu(this.ffw_layer_1.forward(this.pre_layer_norm.forward(x)));
    const post = this.post_layer_norm;
    return rmsNorm(this.ffw_layer_2.forward(h), post.weight.value, post.eps, {
      residual: x,
      normScale: this.cfg.residualWeight,
    });
  }
}

class LightConv extends nn.Module<[Value], Value> {
  readonly pre_layer_norm: nn.RMSNorm;
  /** The two GLU halves, value then gate. */
  readonly linear_start: ClippedLinear;
  /** Causal and depthwise. forward() runs its weight through gluConv1d,
   *  which fuses the GLU before it into the same dispatch. */
  readonly depthwise_conv1d: nn.Conv1d;
  readonly conv_norm: nn.RMSNorm;
  readonly linear_end: ClippedLinear;

  constructor(cfg: EmbeddingGemma2AudioConfig) {
    super();
    const { hidden, eps, convKernel } = cfg;
    this.pre_layer_norm = new nn.RMSNorm(hidden, eps);
    this.linear_start = new ClippedLinear(hidden, 2 * hidden);
    this.depthwise_conv1d = new nn.Conv1d(hidden, hidden, convKernel, {
      groups: hidden,
      padLeft: convKernel - 1,
      bias: false,
    });
    this.conv_norm = new nn.RMSNorm(hidden, eps);
    this.linear_end = new ClippedLinear(hidden, hidden);
  }

  override forward(x: Value): Value {
    const z = this.linear_start.unclamped(this.pre_layer_norm.forward(x));
    const g = gluConv1d(z, this.depthwise_conv1d.weight.value, this.linear_start.outBounds);
    return add(this.linear_end.forward(silu(this.conv_norm.forward(g))), x);
  }
}

/** Sinusoidal rows for key distances 0 … window − 1 [window, hidden], f32:
 *  sines, then cosines. */
function relativePositions(window: number, hidden: number): Float32Array {
  const half = hidden / 2;
  const out = new Float32Array(window * hidden);
  for (let j = 0; j < window; j++) {
    for (let i = 0; i < half; i++) {
      const angle = j * Math.exp((-i * Math.log(10000)) / (half - 1));
      out[j * hidden + i] = Math.sin(angle);
      out[j * hidden + half + i] = Math.cos(angle);
    }
  }
  return out;
}

/** Local attention. q, k and v run as one matmul; the distance bias rows
 *  come from `relative_k_proj`, once per load. */
class AudioAttention extends nn.Module {
  /** Its bounds clamp all of qkv: the load checks k_proj and v_proj have
   *  the same. */
  readonly q_proj: ClippedLinear;
  readonly k_proj: ClippedLinear;
  readonly v_proj: ClippedLinear;
  readonly qkv: nn.FusedLinear;
  /** Turns the sinusoidal distance rows into one bias row per key distance.
   *  Kept f32 by half(): the attention kernel reads the bias as f32. Freed
   *  once the model has computed its bias rows. */
  readonly relative_k_proj: nn.Linear;
  /** Raw scale of each column of q [headDim], f32; the attention kernel
   *  puts it through a softplus. */
  readonly per_dim_scale: nn.Parameter;
  readonly post: ClippedLinear;

  constructor({ hidden, headDim }: EmbeddingGemma2AudioConfig) {
    super();
    this.q_proj = new ClippedLinear(hidden, hidden);
    this.k_proj = new ClippedLinear(hidden, hidden);
    this.v_proj = new ClippedLinear(hidden, hidden);
    this.qkv = new nn.FusedLinear([this.q_proj.linear, this.k_proj.linear, this.v_proj.linear]);
    this.relative_k_proj = new nn.Linear(hidden, hidden, { bias: false });
    // Pinned: the attention kernel reads it as f32.
    this.per_dim_scale = new nn.Parameter(
      { elems: headDim, dtype: 'f32', dims: [headDim] },
      undefined,
      true,
    );
    this.post = new ClippedLinear(hidden, hidden);
  }

  /** q | k | v of `x` in one matmul, input and output clamped. */
  project(x: Value): Value {
    const { lo, hi } = this.q_proj.outBounds;
    return clamp(this.qkv.forward(this.q_proj.clampInput(x)), lo, hi);
  }

  /** Throws CHECKPOINT_MISMATCH unless k_proj and v_proj have q_proj's
   *  bounds, which clamp all of qkv. */
  checkSharedBounds(name: string): void {
    for (const bound of BOUNDS) {
      const q = scalarOf(this.q_proj[bound]);
      if (scalarOf(this.k_proj[bound]) !== q || scalarOf(this.v_proj[bound]) !== q) {
        throw checkpointMismatch(
          'embeddinggemma2 audio state dict',
          `${name}: q, k and v have different ${bound}`,
        );
      }
    }
  }
}

class AudioLayer extends nn.Module<[Value, Value], Value> {
  readonly feed_forward1: FeedForward;
  readonly norm_pre_attn: nn.RMSNorm;
  readonly self_attn: AudioAttention;
  readonly norm_post_attn: nn.RMSNorm;
  readonly lconv1d: LightConv;
  readonly feed_forward2: FeedForward;
  readonly norm_out: nn.RMSNorm;

  constructor(private readonly cfg: EmbeddingGemma2AudioConfig) {
    super();
    const { hidden, eps } = cfg;
    this.feed_forward1 = new FeedForward(cfg);
    this.norm_pre_attn = new nn.RMSNorm(hidden, eps);
    this.self_attn = new AudioAttention(cfg);
    this.norm_post_attn = new nn.RMSNorm(hidden, eps);
    this.lconv1d = new LightConv(cfg);
    this.feed_forward2 = new FeedForward(cfg);
    this.norm_out = new nn.RMSNorm(hidden, eps);
  }

  /** `x` through the layer; `relativeBias` holds its distance bias rows
   *  [window, hidden], f32. */
  override forward(x: Value, relativeBias: Value): Value {
    const { heads, headDim, window, logitCap } = this.cfg;
    const { self_attn } = this;
    x = this.feed_forward1.forward(x);
    const qkv = self_attn.project(this.norm_pre_attn.forward(x));
    const a = localAttention(qkv, relativeBias, self_attn.per_dim_scale.value, {
      heads,
      headDim,
      window,
      kScale: K_SCALE,
      softcap: logitCap,
      // q's scale before the per-column softplus, fixed by the architecture.
      qScaleSoftplus: headDim ** -0.5 / Math.LN2,
    });
    const norm = this.norm_post_attn;
    x = rmsNorm(self_attn.post.forward(a), norm.weight.value, norm.eps, { residual: x });
    x = this.lconv1d.forward(x);
    return this.norm_out.forward(this.feed_forward2.forward(x));
  }
}

/** A 3×3 stride-2 conv, LayerNorm over channels, ReLU, on an hwc4 image
 *  [channels, frames, frequencies]. */
class ConvLayer extends nn.Module {
  readonly conv: nn.Conv2d;
  readonly norm: nn.LayerNorm;
  constructor(inChannels: number, channels: number, eps: number) {
    super();
    this.conv = new nn.Conv2d(inChannels, channels, {
      kernelSize: 3,
      stride: 2,
      padding: 1,
      bias: false,
    });
    this.norm = new nn.LayerNorm(channels, eps);
  }
  forward(x: Value): Value {
    return clamp(this.norm.forward(this.conv.forward(x)), 0, Infinity);
  }
}

/** The two convs over the mel frames and the projection to the layers'
 *  width. */
class SubsampleConvProjection extends nn.Module {
  readonly layer0: ConvLayer;
  readonly layer1: ConvLayer;
  readonly input_proj_linear: nn.Linear;
  constructor({ hidden, mels, eps, convChannels: [c0, c1] }: EmbeddingGemma2AudioConfig) {
    super();
    this.layer0 = new ConvLayer(1, c0, eps);
    this.layer1 = new ConvLayer(c0, c1, eps);
    this.input_proj_linear = new nn.Linear((mels / 4) * c1, hidden, { bias: false });
  }
}

/** The sinusoidal distance rows every layer's relative_k_proj reads. Not in
 *  the checkpoint. */
class RelativePositions extends nn.Module {
  readonly table: nn.Buffer;
  constructor({ window, hidden }: EmbeddingGemma2AudioConfig) {
    super();
    this.table = new nn.Buffer(relativePositions(window, hidden), {
      elems: window * hidden,
      dtype: 'f32',
      dims: [window, hidden],
    });
  }
}

class AudioTower extends nn.Module {
  readonly subsample_conv_projection: SubsampleConvProjection;
  readonly relative_positions: RelativePositions;
  readonly layers: nn.ModuleList<AudioLayer>;
  readonly output_proj: nn.Linear;
  constructor(cfg: EmbeddingGemma2AudioConfig) {
    super();
    this.subsample_conv_projection = new SubsampleConvProjection(cfg);
    this.relative_positions = new RelativePositions(cfg);
    this.layers = new nn.ModuleList(Array.from({ length: cfg.layers }, () => new AudioLayer(cfg)));
    this.output_proj = new nn.Linear(cfg.hidden, cfg.outputDim);
  }
}

/** The tower output's projection to the text model's width. */
class EmbedAudio extends nn.Module {
  private readonly eps: number;
  /** A weightless norm: its weight is ones, a Buffer since the checkpoint
   *  has none. */
  readonly embedding_pre_projection_norm: nn.Buffer;
  readonly embedding_projection: nn.Linear;
  constructor({ outputDim, eps }: EmbeddingGemma2AudioConfig) {
    super();
    this.eps = eps;
    this.embedding_pre_projection_norm = new nn.Buffer(new Float32Array(outputDim).fill(1), {
      elems: outputDim,
      dtype: 'f32',
      dims: [outputDim],
    });
    this.embedding_projection = new nn.Linear(outputDim, EMBEDDINGGEMMA2_TEXT.hidden, {
      bias: false,
    });
  }
  forward(x: Value): Value {
    return this.embedding_projection.forward(
      rmsNorm(x, this.embedding_pre_projection_norm.value, this.eps),
    );
  }
}

export class EmbeddingGemma2AudioModel extends nn.Module<[Value], Value> {
  readonly audio_tower: AudioTower;
  readonly embed_audio: EmbedAudio;
  /** Each layer's distance bias rows [window, hidden], f32: its
   *  relative_k_proj of the sinusoidal rows. They depend on the weights
   *  alone, so computeRelativeBias() makes them once and every forward()
   *  reads them. Uploads the model owns, freed by dispose(). */
  private relativeBias: readonly Value[] = [];

  constructor(readonly cfg: EmbeddingGemma2AudioConfig = EMBEDDINGGEMMA2_AUDIO) {
    super();
    this.audio_tower = new AudioTower(cfg);
    this.embed_audio = new EmbedAudio(cfg);
  }

  /** Stores every float parameter and buffer as f16, like Module.half(),
   *  except the two subsample convs and their norms, and the distance rows
   *  and relative_k_proj that make the attention's f32 bias, which stay f32. */
  override half(root?: TgpuRoot): this {
    super.half(root);
    const { subsample_conv_projection, relative_positions, layers } = this.audio_tower;
    subsample_conv_projection.layer0.float();
    subsample_conv_projection.layer1.float();
    relative_positions.float();
    for (const layer of layers.items) layer.self_attn.relative_k_proj.float();
    return this;
  }

  /** Loads like Module.loadStateDict, then throws CHECKPOINT_MISMATCH when a
   *  layer's q, k and v projections have different bounds. Throws once the
   *  bias rows exist: dispose() first. */
  override async loadStateDict(
    sd: LazyStateDict | string | MemoryStateDict,
    opts?: LoadStateDictOpts,
  ): Promise<void> {
    // The rows come from the relative_k_proj weights of the first load.
    if (this.relativeBias.length > 0) {
      throw new Error('EmbeddingGemma2AudioModel: dispose() before loading again');
    }
    await super.loadStateDict(sd, opts);
    this.audio_tower.layers.items.forEach((layer, i) =>
      layer.self_attn.checkSharedBounds(`audio_tower.layers.${i}.self_attn`),
    );
  }

  /** Computes every layer's distance bias rows on `ex` in one submit, reads
   *  them back and uploads them to buffers the model owns, then frees the
   *  relative_k_proj weights, which nothing reads again. Runs once per load:
   *  does nothing while the rows exist. */
  async computeRelativeBias(ex: RunntimeExecutor): Promise<void> {
    if (this.relativeBias.length > 0) return;
    const { relative_positions, layers } = this.audio_tower;
    const positions = relative_positions.table.value;
    const rows = layers.items.map((layer) => layer.self_attn.relative_k_proj.forward(positions));
    let data: Float32Array[];
    try {
      const read = ex.readbackManyOnSubmit(rows);
      evalValues(rows, ex);
      data = await read;
    } finally {
      for (const row of rows) row.dispose();
    }
    const uploaded: Value[] = [];
    try {
      for (const [i, row] of rows.entries()) uploaded.push(tensor(data[i]!, row.shape));
    } catch (err) {
      for (const value of uploaded) value.buffer.destroy();
      throw err;
    }
    this.relativeBias = uploaded;
    for (const layer of layers.items) layer.self_attn.relative_k_proj.dispose();
  }

  /** Frees the parameters, the buffers and the distance bias rows. */
  override dispose(): void {
    super.dispose();
    for (const rel of this.relativeBias) rel.buffer.destroy();
    this.relativeBias = [];
  }

  /** One clip's f32 log-mel frames [1, frames, mels] to its tokens [tokens,
   *  text hidden], ready to stand in for the placeholder rows of the text
   *  model's input. Tokens are frames / 4, rounded up. Needs
   *  computeRelativeBias() first. */
  override forward(mel: Value): Value {
    if (this.relativeBias.length === 0) {
      throw new Error('EmbeddingGemma2AudioModel: call computeRelativeBias() before forward()');
    }
    const { subsample_conv_projection: sub, layers, output_proj } = this.audio_tower;
    const y = sub.layer1.forward(sub.layer0.forward(toHwc4(mel, 'f32')));
    // Each token's frequencies and channels become one row.
    const [channels, tokens, frequencies] = y.shape.dims as [number, number, number];
    const rows = reshape(toHwc(y), [tokens, frequencies * channels]);
    // The layers run in the dtype half() left them. The pre-projection norm's
    // weight names it: a quantized Linear weight is quantW either way.
    const activation =
      this.embed_audio.embedding_pre_projection_norm.shape.dtype === 'f16' ? 'f16' : 'f32';
    let x = sub.input_proj_linear.forward(astype(rows, activation));
    for (const [i, layer] of layers.items.entries()) x = layer.forward(x, this.relativeBias[i]!);
    return this.embed_audio.forward(output_proj.forward(x));
  }
}
