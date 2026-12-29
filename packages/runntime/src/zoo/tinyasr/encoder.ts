/** TinyASR's Zipformer encoder: six stacks of layers, each at a width and a
 *  frame rate of its own, over rows at 50 Hz, down to 512 columns at 25 Hz.
 *
 *  A layer computes one set of attention weights and uses it three times:
 *  in a gated attention with the first head alone and in two self-attention
 *  modules. Between them run three feed-forwards and two convolution
 *  modules, each adding to its input. A learned bypass mixes the layer's
 *  input back in halfway and at the end.
 *
 *  Attention sees the whole clip. Module fields are named like the
 *  checkpoint. */

import {
  add,
  applyAttentionWeights,
  biasNorm,
  cat,
  derive,
  gatherRowsFrom,
  gluChunkwiseConv1d,
  lerp,
  matmul,
  mul,
  nn,
  poolRows,
  relativeAttentionWeights,
  slice,
  tanh,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import type { TinyAsrConfig, ZipformerStackConfig } from './config.ts';

/** Replaces the tensor `name` with the one `compute` makes of its values.
 *  Leaves a missing one to the key check of the load. */
function deriveTensor(
  sd: LazyStateDict,
  name: string,
  shape: number[],
  compute: (values: Float32Array) => Float32Array,
): void {
  const tensor = sd.tensors.get(name);
  if (tensor)
    sd.tensors.set(
      name,
      derive(shape, [tensor], ([values]) => compute(values)),
    );
}

/** `values` [groups, cols, rows] as [groups · rows, cols], the order the conv
 *  kernels read. */
function rowsFirst(values: Float32Array, groups: number, cols: number, rows: number): Float32Array {
  const out = new Float32Array(values.length);
  for (let g = 0; g < groups; g++) {
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        out[(g * rows + r) * cols + c] = values[(g * cols + c) * rows + r]!;
      }
    }
  }
  return out;
}

/** One value per column. */
const perColumn = (cols: number) => new nn.Parameter({ elems: cols, dtype: 'f32', dims: [cols] });

/** x · exp(log_scale) / √(mean((x − bias)²)) over each row. */
export class BiasNorm extends nn.Module<[Value], Value> {
  readonly bias: nn.Parameter;
  readonly log_scale = new nn.Parameter({ elems: 1, dtype: 'f32', dims: [1] });
  constructor(dim: number) {
    super();
    this.bias = perColumn(dim);
  }
  override forward(x: Value): Value {
    return biasNorm(x, this.bias.value, this.log_scale.value);
  }
}

/** Mixes a module's output with its input, a weight per column. */
class Bypass extends nn.Module<[Value, Value], Value> {
  readonly bypass_scale: nn.Parameter;
  constructor(dim: number) {
    super();
    this.bypass_scale = perColumn(dim);
  }
  override forward(original: Value, x: Value): Value {
    return lerp(original, x, this.bypass_scale.value);
  }
}

/** Two linears with SwooshL between them, added to the input. */
class FeedForward extends nn.Module<[Value], Value> {
  readonly in_proj: nn.Linear;
  readonly out_proj: nn.Linear;
  constructor(dim: number, hidden: number) {
    super();
    this.in_proj = new nn.Linear(dim, hidden, { activation: 'swooshL' });
    this.out_proj = new nn.Linear(hidden, dim);
  }
  override forward(x: Value): Value {
    return add(this.out_proj.forward(this.in_proj.forward(x)), x);
  }
}

/** The attention weights [heads · T, T] of a layer. */
class AttentionWeights extends nn.Module<[Value, Value], Value> {
  readonly in_proj: nn.Linear;
  readonly linear_pos: nn.Linear;
  constructor(
    dim: number,
    private readonly heads: number,
    private readonly cfg: TinyAsrConfig,
  ) {
    super();
    const { queryDim, positionDim, positionFeatures } = cfg;
    this.in_proj = new nn.Linear(dim, heads * (2 * queryDim + positionDim));
    this.linear_pos = new nn.Linear(positionFeatures, heads * positionDim, { bias: false });
  }
  override forward(x: Value, positions: Value): Value {
    const { heads, cfg } = this;
    return relativeAttentionWeights(this.in_proj.forward(x), this.linear_pos.forward(positions), {
      heads,
      queryDim: cfg.queryDim,
      positionDim: cfg.positionDim,
    });
  }
}

class SelfAttention extends nn.Module<[Value, Value], Value> {
  readonly in_proj: nn.Linear;
  readonly out_proj: nn.Linear;
  constructor(dim: number, heads: number, valueDim: number) {
    super();
    this.in_proj = new nn.Linear(dim, heads * valueDim);
    this.out_proj = new nn.Linear(heads * valueDim, dim);
  }
  override forward(x: Value, weights: Value): Value {
    return add(this.out_proj.forward(applyAttentionWeights(weights, this.in_proj.forward(x))), x);
  }
}

/** Attention with the first head's weights over gated values: in_proj gives
 *  s, x and y, and the module y · attention(tanh(s) · x). */
class NonlinAttention extends nn.Module<[Value, Value], Value> {
  readonly in_proj: nn.Linear;
  readonly out_proj: nn.Linear;
  constructor(
    dim: number,
    private readonly hidden: number,
  ) {
    super();
    this.in_proj = new nn.Linear(dim, 3 * hidden);
    this.out_proj = new nn.Linear(hidden, dim);
  }
  override forward(input: Value, weights: Value): Value {
    const { hidden } = this;
    const projected = this.in_proj.forward(input);
    const s = slice(projected, 1, 0, hidden);
    const x = slice(projected, 1, hidden, 2 * hidden);
    const y = slice(projected, 1, 2 * hidden, 3 * hidden);
    const firstHead = slice(weights, 0, 0, input.shape.dims![0]!);
    const attended = matmul(firstHead, mul(tanh(s), x));
    return add(this.out_proj.forward(mul(attended, y)), input);
  }
}

/** The weights of a depthwise conv, tap-major [kernel, channels]. */
class DepthwiseWeights extends nn.Module {
  readonly weight: nn.Parameter;
  readonly bias: nn.Parameter;
  constructor(
    private readonly channels: number,
    private readonly kernel: number,
  ) {
    super();
    this.weight = new nn.Parameter({
      elems: kernel * channels,
      dtype: 'f32',
      dims: [kernel, channels],
    });
    this.bias = perColumn(channels);
  }
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    const { channels, kernel } = this;
    deriveTensor(sd, `${prefix}.weight`, [kernel, channels], (values) =>
      rowsFirst(values, 1, channels, kernel),
    );
  }
}

/** A causal and a centred depthwise conv, the centred one scaled near the
 *  ends of the clip. */
class ChunkCausalDepthwiseConv1d extends nn.Module {
  readonly causal_conv: DepthwiseWeights;
  readonly chunkwise_conv: DepthwiseWeights;
  /** [2 · kernel, channels]: the first kernel frames, then the last. */
  readonly chunkwise_conv_scale: nn.Parameter;
  constructor(
    private readonly channels: number,
    private readonly kernel: number,
  ) {
    super();
    this.causal_conv = new DepthwiseWeights(channels, (kernel + 1) / 2);
    this.chunkwise_conv = new DepthwiseWeights(channels, kernel);
    this.chunkwise_conv_scale = new nn.Parameter({
      elems: 2 * kernel * channels,
      dtype: 'f32',
      dims: [2 * kernel, channels],
    });
  }
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    const { channels, kernel } = this;
    deriveTensor(sd, `${prefix}.chunkwise_conv_scale`, [2 * kernel, channels], (values) =>
      rowsFirst(values, 2, channels, kernel),
    );
  }
}

/** GLU, depthwise convs and SwooshR between two linears, added to the input.
 *  All but the linears run as one dispatch. */
class ConvolutionModule extends nn.Module<[Value], Value> {
  readonly in_proj: nn.Linear;
  readonly depthwise_conv: ChunkCausalDepthwiseConv1d;
  readonly out_proj: nn.Linear;
  constructor(dim: number, kernel: number) {
    super();
    this.in_proj = new nn.Linear(dim, 2 * dim);
    this.depthwise_conv = new ChunkCausalDepthwiseConv1d(dim, kernel);
    this.out_proj = new nn.Linear(dim, dim);
  }
  override forward(x: Value): Value {
    const { causal_conv, chunkwise_conv, chunkwise_conv_scale } = this.depthwise_conv;
    const h = gluChunkwiseConv1d(this.in_proj.forward(x), {
      causal: causal_conv.weight.value,
      causalBias: causal_conv.bias.value,
      weight: chunkwise_conv.weight.value,
      bias: chunkwise_conv.bias.value,
      edgeScale: chunkwise_conv_scale.value,
    });
    return add(this.out_proj.forward(h), x);
  }
}

class ZipformerLayer extends nn.Module<[Value, Value], Value> {
  readonly self_attn_weights: AttentionWeights;
  readonly feed_forward1: FeedForward;
  readonly nonlin_attention: NonlinAttention;
  readonly self_attn1: SelfAttention;
  readonly conv_module1: ConvolutionModule;
  readonly feed_forward2: FeedForward;
  readonly bypass_mid: Bypass;
  readonly self_attn2: SelfAttention;
  readonly conv_module2: ConvolutionModule;
  readonly feed_forward3: FeedForward;
  readonly norm: BiasNorm;
  readonly bypass: Bypass;
  /** Left over from training. */
  override readonly ignoredTensors = ['bypass_scale'];

  constructor(stack: ZipformerStackConfig, cfg: TinyAsrConfig) {
    super();
    const { dim, heads, feedForward, convKernel } = stack;
    this.self_attn_weights = new AttentionWeights(dim, heads, cfg);
    this.feed_forward1 = new FeedForward(dim, (feedForward * 3) / 4);
    this.nonlin_attention = new NonlinAttention(dim, (dim * 3) / 4);
    this.self_attn1 = new SelfAttention(dim, heads, cfg.valueDim);
    this.conv_module1 = new ConvolutionModule(dim, convKernel);
    this.feed_forward2 = new FeedForward(dim, feedForward);
    this.bypass_mid = new Bypass(dim);
    this.self_attn2 = new SelfAttention(dim, heads, cfg.valueDim);
    this.conv_module2 = new ConvolutionModule(dim, convKernel);
    this.feed_forward3 = new FeedForward(dim, (feedForward * 5) / 4);
    this.norm = new BiasNorm(dim);
    this.bypass = new Bypass(dim);
  }

  override forward(original: Value, positions: Value): Value {
    const weights = this.self_attn_weights.forward(original, positions);
    let x = this.feed_forward1.forward(original);
    x = this.nonlin_attention.forward(x, weights);
    x = this.self_attn1.forward(x, weights);
    x = this.conv_module1.forward(x);
    x = this.feed_forward2.forward(x);
    x = this.bypass_mid.forward(original, x);
    x = this.self_attn2.forward(x, weights);
    x = this.conv_module2.forward(x);
    x = this.feed_forward3.forward(x);
    // The norm and the bypass that ends the layer, in one dispatch.
    return biasNorm(x, this.norm.bias.value, this.norm.log_scale.value, {
      bypass: { original, scale: this.bypass.bypass_scale.value },
    });
  }
}

/** A weighted mean of each `factor` frames. The file holds the logits of the
 *  weights, which load as their softmax. */
class Downsample extends nn.Module<[Value], Value> {
  readonly bias: nn.Parameter;
  constructor(private readonly factor: number) {
    super();
    this.bias = perColumn(factor);
  }
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    deriveTensor(sd, `${prefix}.bias`, [this.factor], (logits) => {
      const weights = logits.map(Math.exp);
      const sum = weights.reduce((a, b) => a + b, 0);
      return weights.map((w) => w / sum);
    });
  }
  override forward(x: Value): Value {
    return poolRows(x, this.bias.value);
  }
}

/** The layers of one stack. */
class ZipformerStack extends nn.Module<[Value, EncoderUploads], Value> {
  readonly layers: nn.ModuleList<ZipformerLayer>;
  constructor(stack: ZipformerStackConfig, cfg: TinyAsrConfig) {
    super();
    this.layers = new nn.ModuleList(
      Array.from({ length: stack.layers }, () => new ZipformerLayer(stack, cfg)),
    );
  }
  override forward(x: Value, uploads: EncoderUploads): Value {
    const rows = uploads.positions(x.shape.dims![0]!);
    for (const layer of this.layers.items) x = layer.forward(x, rows);
    return x;
  }
}

/** A stack that runs at a lower frame rate than its input: pooled, run,
 *  repeated back to the input's frames and mixed with the input. */
class DownsampledZipformerStack extends nn.Module<[Value, EncoderUploads], Value> {
  readonly downsample: Downsample;
  readonly encoder: ZipformerStack;
  readonly out_combiner: Bypass;
  constructor(
    private readonly stack: ZipformerStackConfig,
    cfg: TinyAsrConfig,
  ) {
    super();
    this.downsample = new Downsample(stack.downsampling);
    this.encoder = new ZipformerStack(stack, cfg);
    this.out_combiner = new Bypass(stack.dim);
  }
  override forward(x: Value, uploads: EncoderUploads): Value {
    const frames = x.shape.dims![0]!;
    const y = this.encoder.forward(this.downsample.forward(x), uploads);
    const source = Array.from({ length: frames }, (_, t) =>
      Math.floor(t / this.stack.downsampling),
    );
    return this.out_combiner.forward(x, gatherRowsFrom(y, uploads.rowIds(source)));
  }
}

/** Uploads the encoder needs for the frame counts of a clip. The caller frees
 *  them after the readback. */
export interface EncoderUploads {
  /** relativePositions() for `frames` frames, in the encoder's dtype. */
  positions(frames: number): Value;
  /** Row indices for gatherRowsFrom. */
  rowIds(ids: readonly number[]): Value;
}

/** Features of the distances −(frames − 1) … frames − 1, [2 · frames − 1,
 *  dim]: cosines and sines of a compressed distance, then a constant 1. */
export function relativePositions(frames: number, dim: number): Float32Array {
  const out = new Float32Array((2 * frames - 1) * dim);
  const compression = Math.sqrt(dim);
  const lengthScale = dim / (2 * Math.PI);
  for (let row = 0; row < 2 * frames - 1; row++) {
    const distance = row - (frames - 1);
    const compressed =
      compression *
      Math.sign(distance) *
      (Math.log(Math.abs(distance) + compression) - Math.log(compression));
    const angle = Math.atan(compressed / lengthScale);
    for (let f = 0; f < dim / 2; f++) {
      out[row * dim + 2 * f] = Math.cos(angle * (f + 1));
      out[row * dim + 2 * f + 1] = Math.sin(angle * (f + 1));
    }
    out[(row + 1) * dim - 1] = 1;
  }
  return out;
}

/** `x` [T, C] cut or zero-padded to `cols` columns. */
function toWidth(x: Value, cols: number): Value {
  const have = x.shape.dims![1]!;
  if (have === cols) return x;
  if (have > cols) return slice(x, 1, 0, cols);
  return cat([x, mul(slice(x, 1, 0, cols - have), 0)], 1);
}

export class ZipformerEncoder extends nn.Module<[Value, EncoderUploads], Value> {
  readonly encoders: nn.ModuleList<ZipformerStack | DownsampledZipformerStack>;
  /** Halves the frame rate of the output. */
  readonly downsample_output = new Downsample(2);
  constructor(private readonly cfg: TinyAsrConfig) {
    super();
    this.encoders = new nn.ModuleList(
      cfg.stacks.map((stack) =>
        stack.downsampling === 1
          ? new ZipformerStack(stack, cfg)
          : new DownsampledZipformerStack(stack, cfg),
      ),
    );
  }

  /** [T, first stack's width] to [⌈T / 2⌉, widest stack's width]. */
  override forward(x: Value, uploads: EncoderUploads): Value {
    const outputs = this.cfg.stacks.map(({ dim }, i) => {
      x = this.encoders.items[i]!.forward(toWidth(x, dim), uploads);
      return x;
    });
    // The last stack gives the first columns, and each column past its width
    // comes from the latest stack wide enough to have it.
    const parts: Value[] = [];
    let width = 0;
    for (const output of outputs.reverse()) {
      const cols = output.shape.dims![1]!;
      if (cols <= width) continue;
      parts.push(width === 0 ? output : slice(output, 1, width, cols));
      width = cols;
    }
    return this.downsample_output.forward(cat(parts, 1));
  }
}
