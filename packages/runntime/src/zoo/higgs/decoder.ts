/** The Higgs Audio v2 codec decoder: codes [8, frames] at 25 frames per
 *  second to 24 kHz mono audio, loaded from the codec's transformers
 *  checkpoint.
 *
 *  A frame's input is one codebook row per codebook through that codebook's
 *  project_out, summed, then fc2. Then DAC's decoder without the final tanh:
 *  a conv, five upsampling blocks (Snake, transposed conv, three dilated
 *  residual units), Snake and a conv to one channel. Time-major throughout. */

import {
  add,
  dequantize,
  derive,
  gatherRowsFrom,
  matrix,
  nn,
  RunntimeError,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import { HIGGS_DECODER, type HiggsDecoderConfig } from './config.ts';

/** DAC's residual unit: Snake, a dilated conv, Snake, a 1×1 conv, plus the
 *  input. The encoder's blocks use it too. */
export class ResidualUnit extends nn.Module {
  readonly snake1: nn.Snake;
  readonly conv1: nn.Conv1d;
  readonly snake2: nn.Snake;
  readonly conv2: nn.Conv1d;
  constructor(channels: number, kernel: number, dilation: number) {
    super();
    this.snake1 = new nn.Snake(channels);
    this.conv1 = new nn.Conv1d(channels, channels, kernel, {
      dilation,
      padding: ((kernel - 1) / 2) * dilation,
    });
    this.snake2 = new nn.Snake(channels);
    this.conv2 = new nn.Conv1d(channels, channels, 1);
  }
  override forward(x: Value): Value {
    const y = this.conv2.forward(this.snake2.forward(this.conv1.forward(this.snake1.forward(x))));
    return add(x, y);
  }
}

/** Snake, the upsampling conv, then three residual units with dilations 1,
 *  3 and 9. */
class Block extends nn.Module {
  readonly snake1: nn.Snake;
  readonly conv_t1: nn.ConvTranspose1d;
  readonly res_unit1: ResidualUnit;
  readonly res_unit2: ResidualUnit;
  readonly res_unit3: ResidualUnit;
  constructor(inChannels: number, stride: number, kernel: number) {
    super();
    const out = inChannels / 2;
    this.snake1 = new nn.Snake(inChannels);
    this.conv_t1 = new nn.ConvTranspose1d(inChannels, out, 2 * stride, {
      stride,
      padding: Math.ceil(stride / 2),
      outputPadding: stride % 2,
    });
    this.res_unit1 = new ResidualUnit(out, kernel, 1);
    this.res_unit2 = new ResidualUnit(out, kernel, 3);
    this.res_unit3 = new ResidualUnit(out, kernel, 9);
  }
  /** A quantized conv_t1 stored as its equivalent conv, [out, in·kernel]
   *  with the kernel reversed, loads as its dequantized floats in torch's
   *  [in, out, kernel]. Every block halves the channels, so the shape tells
   *  it from torch's [in, out·kernel]. */
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    const name = `${prefix}.conv_t1.weight`;
    const t = sd.tensors.get(name);
    const { inChannels: cIn, outChannels: out, kernelSize: k } = this.conv_t1;
    if (t?.kind !== 'quant' || t.shape.join() !== `${out},${cIn * k}`) return;
    sd.tensors.set(
      name,
      derive([cIn, out, k], [dequantize(t)], ([src]) => {
        const dst = new Float32Array(src.length);
        for (let o = 0; o < out; o++) {
          for (let c = 0; c < cIn; c++) {
            for (let kk = 0; kk < k; kk++) {
              dst[(c * out + o) * k + kk] = src[(o * cIn + c) * k + k - 1 - kk]!;
            }
          }
        }
        return dst;
      }),
    );
  }
  override forward(x: Value): Value {
    const h = this.conv_t1.forward(this.snake1.forward(x));
    return this.res_unit3.forward(this.res_unit2.forward(this.res_unit1.forward(h)));
  }
}

class AcousticDecoder extends nn.Module {
  readonly conv1: nn.Conv1d;
  readonly block: nn.ModuleList<Block>;
  readonly snake1: nn.Snake;
  readonly conv2: nn.Conv1d;
  constructor(cfg: HiggsDecoderConfig) {
    super();
    const { latent, channels, strides, kernel } = cfg;
    const pad = (kernel - 1) / 2;
    this.conv1 = new nn.Conv1d(latent, channels, kernel, { padding: pad });
    this.block = new nn.ModuleList(strides.map((s, i) => new Block(channels / 2 ** i, s, kernel)));
    const last = channels / 2 ** strides.length;
    this.snake1 = new nn.Snake(last);
    this.conv2 = new nn.Conv1d(last, 1, kernel, { padding: pad });
  }
  override forward(x: Value): Value {
    return this.conv2.forward(this.snake1.forward(this.block.forward(this.conv1.forward(x))));
  }
}

/** A codebook's rows [size, dim]. The rest of the codebook's state only
 *  training reads. */
class Codebook extends nn.Module {
  readonly embed: nn.Parameter;
  override readonly ignoredTensors = ['cluster_size', 'embed_avg', 'inited'];
  constructor(size: number, dim: number) {
    super();
    this.embed = new nn.Parameter(matrix(size, dim));
  }
}

/** A codebook and the project_out that takes its rows to the hidden width.
 *  project_in only the encoder reads. */
class VectorQuantizer extends nn.Module {
  readonly codebook: Codebook;
  readonly project_out: nn.Linear;
  override readonly ignoredTensors = [/^project_in\./];
  constructor(size: number, dim: number, hidden: number) {
    super();
    this.codebook = new Codebook(size, dim);
    this.project_out = new nn.Linear(dim, hidden);
  }
}

class ResidualVectorQuantizer extends nn.Module {
  readonly quantizers: nn.ModuleList<VectorQuantizer>;
  constructor({ codebooks, codebookSize, codebookDim, hidden }: HiggsDecoderConfig) {
    super();
    this.quantizers = new nn.ModuleList(
      Array.from(
        { length: codebooks },
        () => new VectorQuantizer(codebookSize, codebookDim, hidden),
      ),
    );
  }
}

export class HiggsDecoder extends nn.Module<[readonly Value[]], Value> {
  readonly quantizer: ResidualVectorQuantizer;
  readonly fc2: nn.Linear;
  readonly acoustic_decoder: AcousticDecoder;
  /** The codec checkpoint's encoder half, which the decoder does not read. */
  override readonly ignoredTensors = [
    /^(acoustic_encoder|semantic_model|encoder_semantic|decoder_semantic|fc|fc1)\./,
  ];

  constructor(readonly cfg: HiggsDecoderConfig = HIGGS_DECODER) {
    super();
    this.quantizer = new ResidualVectorQuantizer(cfg);
    this.fc2 = new nn.Linear(cfg.hidden, cfg.latent);
    this.acoustic_decoder = new AcousticDecoder(cfg);
  }

  /** Codes [codebooks, frames], codebook-major, each in [0, codebookSize),
   *  as forward()'s input: each codebook's codes as f32 row indices. */
  ids(codes: Int32Array, frames: number): Float32Array[] {
    const { codebooks, codebookSize } = this.cfg;
    if (codes.length !== codebooks * frames) {
      throw new RunntimeError(
        'INVALID_ARGUMENT',
        `HiggsDecoder: ${codes.length} codes for ${codebooks} codebooks × ${frames} frames`,
      );
    }
    for (const code of codes) {
      if (code < 0 || code >= codebookSize) {
        throw new RunntimeError(
          'INVALID_ARGUMENT',
          `HiggsDecoder: code ${code} out of range [0, ${codebookSize})`,
        );
      }
    }
    return Array.from({ length: codebooks }, (_, k) =>
      Float32Array.from(codes.subarray(k * frames, (k + 1) * frames)),
    );
  }

  /** Each codebook's row indices [frames, 1], from ids(), to samples
   *  [frames·∏strides, 1]. A frame's input is its row of each codebook
   *  through that codebook's project_out, summed, then fc2. */
  override forward(ids: readonly Value[]): Value {
    let hidden: Value | undefined;
    for (const [k, { codebook, project_out }] of this.quantizer.quantizers.items.entries()) {
      const rows = gatherRowsFrom(codebook.embed.value, ids[k]!);
      hidden = project_out.forward(rows, { addend: hidden });
    }
    return this.acoustic_decoder.forward(this.fc2.forward(hidden!));
  }
}
