/** TinyASR: a transducer. Convs and a Zipformer turn log-mel frames into one
 *  row per 40 ms; a decoder turns the last two tokens into a row; the joiner
 *  scores every token for a pair of the two.
 *
 *  The decoder's lookup and grouped conv run on the CPU: a context costs a
 *  few thousand multiplies. With half() the encoder runs in f16, while the
 *  front convs, the decoder and the joiner stay f32: a conv in f16 adds up
 *  its sum in f16, and the beam search compares sums of the joiner's
 *  log-probabilities.
 *
 *  Module fields are named like the checkpoint. */

import type { TgpuRoot } from 'typegpu';
import {
  add,
  astype,
  derive,
  gatherRowsFrom,
  matmul,
  nn,
  reshape,
  slice,
  tanh,
  toHwc,
  toHwc4,
  type ConvAct,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import { TINYASR_EN_ES_IT_PT, vocabOf, type TinyAsrConfig } from './config.ts';
import { BiasNorm, ZipformerEncoder, type EncoderUploads } from './encoder.ts';

/** Tokens the decoder sees. */
export const CONTEXT_SIZE = 2;
/** Input channels per output channel of the decoder's conv. */
const DECODER_CONV_GROUP = 4;
/** Taps of the ConvNeXt's depthwise conv, in both directions. */
const CONVNEXT_KERNEL = 7;
/** Channels of the ConvNeXt's middle conv per channel of its input. */
const CONVNEXT_EXPANSION = 3;

const conv3x3 = (
  inChannels: number,
  outChannels: number,
  opts: { stride?: number | [number, number]; padLeft?: number; padRight?: number } = {},
) => new nn.Conv2d(inChannels, outChannels, { kernelSize: 3, activation: 'swooshR', ...opts });

/** The three 3×3 convs, under their indices in torch's nn.Sequential. */
class FrontConvs extends nn.Module<[Value], Value> {
  readonly 0: nn.Conv2d;
  readonly 4: nn.Conv2d;
  readonly 7: nn.Conv2d;
  constructor([c0, c1, c2]: TinyAsrConfig['embedChannels']) {
    super();
    // Padded in frequency only.
    this[0] = conv3x3(1, c0, { padLeft: 1, padRight: 1 });
    this[4] = conv3x3(c0, c1, { stride: 2 });
    this[7] = conv3x3(c1, c2, { stride: [1, 2] });
  }
  override forward(x: Value): Value {
    return this[7].forward(this[4].forward(this[0].forward(x)));
  }
}

class ConvNeXt extends nn.Module<[Value], Value> {
  readonly depthwise_conv: nn.Conv2d;
  readonly pointwise_conv1: nn.Conv2d;
  readonly pointwise_conv2: nn.Conv2d;
  constructor(channels: number) {
    super();
    const activation: ConvAct = 'swooshL';
    this.depthwise_conv = new nn.Conv2d(channels, channels, {
      kernelSize: CONVNEXT_KERNEL,
      padding: (CONVNEXT_KERNEL - 1) / 2,
      groups: channels,
    });
    this.pointwise_conv1 = new nn.Conv2d(channels, CONVNEXT_EXPANSION * channels, {
      kernelSize: 1,
      activation,
    });
    this.pointwise_conv2 = new nn.Conv2d(CONVNEXT_EXPANSION * channels, channels, {
      kernelSize: 1,
    });
  }
  override forward(x: Value): Value {
    const h = this.pointwise_conv1.forward(this.depthwise_conv.forward(x));
    return add(x, this.pointwise_conv2.forward(h));
  }
}

/** Mel frames at 100 Hz to encoder rows at 50 Hz. */
class ConvEmbed extends nn.Module<[Value], Value> {
  readonly conv: FrontConvs;
  readonly convnext: ConvNeXt;
  readonly out: nn.Linear;
  readonly out_norm: BiasNorm;
  private readonly channels: number;
  /** Frequencies the convs leave of the mel bands. */
  private readonly frequencies: number;
  constructor({ embedChannels, melBins, stacks }: TinyAsrConfig) {
    super();
    const dim = stacks[0]!.dim;
    this.channels = embedChannels[2];
    this.frequencies = Math.floor((Math.floor((melBins - 1) / 2) - 1) / 2);
    this.conv = new FrontConvs(embedChannels);
    this.convnext = new ConvNeXt(this.channels);
    this.out = new nn.Linear(this.channels * this.frequencies, dim);
    this.out_norm = new BiasNorm(dim);
  }

  /** Torch's `out` reads all frequencies of a channel, then the next
   *  channel; forward() has all channels of a frequency together. */
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    const name = `${prefix}.out.weight`;
    const tensor = sd.tensors.get(name);
    if (!tensor) return; // a missing key is reported by the key check
    const { channels, frequencies } = this;
    const cols = channels * frequencies;
    const rows = this.out.outFeatures;
    sd.tensors.set(
      name,
      derive([rows, cols], [tensor], ([torch]) => {
        const out = new Float32Array(torch.length);
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < channels; c++) {
            for (let f = 0; f < frequencies; f++) {
              out[r * cols + f * channels + c] = torch[r * cols + c * frequencies + f]!;
            }
          }
        }
        return out;
      }),
    );
  }

  /** f32 log-mel frames [1, frames, mel bands] to about frames / 2 rows of
   *  the first stack's width, in the dtype of `out`. */
  override forward(mel: Value): Value {
    const y = this.convnext.forward(this.conv.forward(toHwc4(mel, 'f32')));
    const [channels, rows, frequencies] = y.shape.dims as [number, number, number];
    const flat = reshape(toHwc(y), [rows, frequencies * channels]);
    const dtype = this.out_norm.bias.shape.dtype === 'f16' ? 'f16' : 'f32';
    return this.out_norm.forward(this.out.forward(astype(flat, dtype)));
  }
}

/** The decoder's conv over the context, its weight [channels, group, context]
 *  on the CPU. */
class ContextConv extends nn.Module {
  readonly weight: nn.CpuParameter;
  constructor(channels: number) {
    super();
    const dims = [channels, DECODER_CONV_GROUP, CONTEXT_SIZE];
    this.weight = new nn.CpuParameter({
      elems: channels * DECODER_CONV_GROUP * CONTEXT_SIZE,
      dtype: 'f32',
      dims,
    });
  }
}

/** The last two tokens to one row: their embeddings through a grouped conv
 *  and a ReLU. */
export class ContextDecoder extends nn.Module {
  readonly embedding: nn.Embedding;
  readonly conv: ContextConv;
  constructor(
    vocab: number,
    private readonly dim: number,
  ) {
    super();
    this.embedding = new nn.Embedding(vocab, dim, { device: 'cpu' });
    this.conv = new ContextConv(dim);
  }

  /** A row per context, [contexts, dim]. */
  rows(contexts: readonly (readonly number[])[]): Float32Array {
    const { dim } = this;
    const weight = this.conv.weight.data;
    if (!(weight instanceof Float32Array)) throw new Error('ContextDecoder: weight must be f32');
    const out = new Float32Array(contexts.length * dim);
    for (const [i, context] of contexts.entries()) {
      const embedded = this.embedding.gather(context);
      for (let c = 0; c < dim; c++) {
        const group = c - (c % DECODER_CONV_GROUP);
        let sum = 0;
        for (let g = 0; g < DECODER_CONV_GROUP; g++) {
          for (let tap = 0; tap < CONTEXT_SIZE; tap++) {
            const w = weight[(c * DECODER_CONV_GROUP + g) * CONTEXT_SIZE + tap]!;
            sum += w * embedded[tap * dim + group + g]!;
          }
        }
        out[i * dim + c] = Math.max(sum, 0);
      }
    }
    return out;
  }
}

/** The output layer cut to one language: its columns of the weight and bias. */
export interface LanguageOutput {
  weight: Value;
  bias: Value;
}

export class Joiner extends nn.Module {
  readonly encoder_proj: nn.Linear;
  readonly decoder_proj: nn.Linear;
  readonly output_linear: nn.Linear;
  constructor(encoderDim: number, dim: number, vocab: number) {
    super();
    this.encoder_proj = new nn.Linear(encoderDim, dim);
    this.decoder_proj = new nn.Linear(dim, dim);
    this.output_linear = new nn.Linear(dim, vocab);
  }

  /** Token logits [contexts · frames, language tokens], context by context,
   *  of `encoded` (encoder_proj's output) at the frames [from, to). */
  logits(
    encoded: Value,
    from: number,
    to: number,
    decoderRows: Value,
    output: LanguageOutput,
    rowIds: EncoderUploads['rowIds'],
  ): Value {
    const contexts = decoderRows.shape.dims![0]!;
    const frames = to - from;
    const pairs = Array.from({ length: contexts * frames }, (_, i) => i);
    const encoderRows = gatherRowsFrom(encoded, rowIds(pairs.map((i) => from + (i % frames))));
    const contextRows = gatherRowsFrom(
      this.decoder_proj.forward(decoderRows),
      rowIds(pairs.map((i) => Math.floor(i / frames))),
    );
    return matmul(tanh(add(encoderRows, contextRows)), output.weight, { bias: output.bias });
  }
}

export class TinyAsrModel extends nn.Module {
  readonly encoder_embed: ConvEmbed;
  /** A row per language, added to every encoder row. */
  readonly lang_embed: nn.Embedding;
  readonly encoder: ZipformerEncoder;
  readonly decoder: ContextDecoder;
  readonly joiner: Joiner;
  /** Heads that only train the model. */
  override readonly ignoredTensors = [/^simple_(am|lm)_proj\./];

  constructor(readonly cfg: TinyAsrConfig = TINYASR_EN_ES_IT_PT) {
    super();
    const { stacks, decoderDim, languageRows } = cfg;
    const vocab = vocabOf(cfg);
    this.encoder_embed = new ConvEmbed(cfg);
    this.lang_embed = new nn.Embedding(languageRows, stacks[0]!.dim);
    this.encoder = new ZipformerEncoder(cfg);
    this.decoder = new ContextDecoder(vocab, decoderDim);
    this.joiner = new Joiner(Math.max(...stacks.map((s) => s.dim)), decoderDim, vocab);
  }

  /** Stores the encoder as f16, like Module.half(). The front convs, the
   *  decoder and the joiner stay f32. */
  override half(root?: TgpuRoot): this {
    super.half(root);
    this.encoder_embed.conv.float();
    this.encoder_embed.convnext.float();
    this.decoder.float();
    this.joiner.float();
    return this;
  }

  /** f32 log-mel frames [1, frames, mel bands] to rows
   *  at 25 Hz, projected for the joiner, f32. */
  encode(mel: Value, language: number, uploads: EncoderUploads): Value {
    const x = this.encoder_embed.forward(mel);
    const languageRow = slice(this.lang_embed.weight.value, 0, language, language + 1);
    const y = this.encoder.forward(add(x, languageRow), uploads);
    return this.joiner.encoder_proj.forward(astype(y, 'f32'));
  }
}
