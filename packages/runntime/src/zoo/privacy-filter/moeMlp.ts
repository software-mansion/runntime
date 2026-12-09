/** The privacy filter's MoE MLP block. Topk routing stays on the GPU: the
 *  expert matmuls read the selected ids straight from topk's output, so a
 *  forward is one DAG with no readback.
 *
 *  forward takes x and `xn`, the layer's post_attention_layernorm of x. The
 *  residual is folded in here, so composing callers must not re-add it.
 *  K is assumed equal to H. */

import {
  astype,
  add,
  deriveFromTensors,
  f16ToF32,
  matmulGather,
  moeDown,
  moeUp,
  mul,
  slice,
  splitCols,
  swiglu,
  topk,
  nn,
  type LazyStateDict,
  type QuantTensor,
  type Value,
} from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';

export interface MoeDims {
  experts: number;
  hidden: number; // H (== K for the privacy filter)
}

/** The ints of a quantized expert weight, row-major, as the u32 words moeUp
 *  and moeDown read: `bits` per value, lowest bits first. int8 bytes are the
 *  words as the file has them. */
function intWords(ints: Int8Array, bits: 4 | 8): Uint32Array {
  if (bits === 8) {
    return ints.byteOffset % 4 === 0
      ? new Uint32Array(ints.buffer, ints.byteOffset, ints.length / 4)
      : new Uint32Array(ints.slice().buffer);
  }
  const words = new Uint32Array(ints.length / 8);
  for (let i = 0; i < ints.length; i++) {
    words[i >> 3] = words[i >> 3]! | ((ints[i]! & 0xf) << ((i & 7) * 4));
  }
  return words;
}

/** The file's scales [E·K, groups], one row per weight row, as moeUp and
 *  moeDown read them: [E·groups, K]. The values stay as they are. */
function scalesByGroup(scales: Float32Array, experts: number, k: number): Float32Array {
  const groups = scales.length / (experts * k);
  const out = new Float32Array(scales.length);
  for (let e = 0; e < experts; e++) {
    for (let j = 0; j < k; j++) {
      for (let g = 0; g < groups; g++) {
        out[(e * groups + g) * k + j] = scales[(e * k + j) * groups + g]!;
      }
    }
  }
  return out;
}

/** The expert weights under the checkpoint's names, float or quantized by
 *  `runntime quantize`.
 *
 *  Quantized gate_up_proj and down_proj load as the file has them: the ints
 *  as quantW words, with the scales in `gate_up_proj_scale` and
 *  `down_proj_scale`. They run on f32 activations.
 *
 *  A float gate_up_proj and its bias load as their gate and up column halves
 *  instead. Whole, the f16 weight is 200 MiB, past WebGPU's default
 *  maxStorageBufferBindingSize of 128 MiB. */
class Experts extends nn.Module {
  readonly gate_up_proj: nn.Parameter;
  readonly gate_up_proj_bias: nn.Parameter;
  readonly down_proj: nn.Parameter;
  readonly down_proj_bias: nn.Parameter;
  /** Set when quantized weights load. */
  gate_up_proj_scale?: nn.Parameter;
  down_proj_scale?: nn.Parameter;
  /** How the loaded weights are quantized, or undefined for float weights. */
  quantization?: {
    gateUp: { bits: 4 | 8; groupSize: number };
    down: { bits: 4 | 8; groupSize: number };
  };
  /** The halves a float gate_up_proj and its bias load as. The checkpoint
   *  has no such tensors, so they stay off the module's parameters. */
  readonly _halves: Record<
    'gate_proj' | 'up_proj' | 'gate_proj_bias' | 'up_proj_bias',
    nn.Parameter
  >;

  constructor(private readonly dims: MoeDims) {
    super();
    const { experts: e, hidden: h } = dims;
    const float = (rows: number, cols: number) =>
      new nn.Parameter({ elems: rows * cols, dtype: 'f32', dims: [rows, cols] });
    this.gate_up_proj = float(e * h, 2 * h);
    this.gate_up_proj_bias = float(e, 2 * h);
    this.down_proj = float(e * h, h);
    this.down_proj_bias = float(e, h);
    this._halves = {
      gate_proj: float(e * h, h),
      up_proj: float(e * h, h),
      gate_proj_bias: float(e, h),
      up_proj_bias: float(e, h),
    };
  }

  /** Float weights: the halves in place of gate_up_proj and its bias. */
  override *storageParameters(prefix = ''): Generator<readonly [string, nn.Parameter]> {
    for (const entry of super.storageParameters(prefix)) {
      const whole = entry[1] === this.gate_up_proj || entry[1] === this.gate_up_proj_bias;
      if (this.quantization || !whole) yield entry;
    }
    if (this.quantization) return;
    for (const [name, half] of Object.entries(this._halves)) {
      half.qualifiedName = `${prefix}.${name}`;
      yield [half.qualifiedName, half];
    }
  }

  /** Splits a float gate_up_proj and its bias into the halves, or turns
   *  quantized weights into the words and scales the kernels read. It runs
   *  after the key check's snapshot of the file's names, which the halves
   *  are not among. Throws CHECKPOINT_MISMATCH when only one of gate_up_proj
   *  and down_proj is quantized, or for a quantized one of another size or
   *  with groups the kernels cannot read. */
  override fuseStateDict(
    sd: LazyStateDict,
    paths: ReadonlyMap<nn.AnyModule, readonly string[]>,
  ): void {
    const [prefix = ''] = paths.get(this) ?? [];
    const gateUp = sd.tensors.get(`${prefix}.gate_up_proj`);
    const bias = sd.tensors.get(`${prefix}.gate_up_proj_bias`);
    const down = sd.tensors.get(`${prefix}.down_proj`);
    if (!gateUp || !bias || !down) return; // the key check reports a missing tensor
    if (gateUp.kind === 'quant' && down.kind === 'quant') {
      this.quantization = {
        gateUp: { bits: gateUp.bits, groupSize: gateUp.groupSize },
        down: { bits: down.bits, groupSize: down.groupSize },
      };
      this.gate_up_proj_scale = this.loadQuantized(
        sd,
        `${prefix}.gate_up_proj`,
        this.gate_up_proj,
        gateUp,
      );
      this.down_proj_scale = this.loadQuantized(sd, `${prefix}.down_proj`, this.down_proj, down);
      return;
    }
    if (gateUp.kind === 'quant' || down.kind === 'quant') {
      throw checkpointMismatch(
        'privacy-filter experts',
        `only one of '${prefix}.gate_up_proj' and '${prefix}.down_proj' is quantized: ` +
          'quantize both or neither',
      );
    }
    const h = this.dims.hidden;
    const [gate, up] = splitCols(gateUp, [h, h]);
    const [gateBias, upBias] = splitCols(bias, [h, h]);
    sd.tensors.set(`${prefix}.gate_proj`, gate!);
    sd.tensors.set(`${prefix}.up_proj`, up!);
    sd.tensors.set(`${prefix}.gate_proj_bias`, gateBias!);
    sd.tensors.set(`${prefix}.up_proj_bias`, upBias!);
  }

  /** Turns `weight`, the parameter at `name`, into quantW words [E·K, cols]
   *  of `t`'s ints, and puts the scales [E·cols/groupSize, K] next to it as
   *  `<name>_scale`. Returns the scale parameter. */
  private loadQuantized(
    sd: LazyStateDict,
    name: string,
    weight: nn.Parameter,
    t: QuantTensor,
  ): nn.Parameter {
    const { experts: e, hidden: k } = this.dims;
    const cols = weight.shape.dims![1]!;
    if (t.shape.reduce((a, b) => a * b, 1) !== e * k * cols) {
      throw checkpointMismatch(
        'privacy-filter experts',
        `'${name}' has shape [${t.shape.join(', ')}], expected ${e} experts of [${k}, ${cols}]`,
      );
    }
    if (t.groupSize % 4 !== 0 || cols % t.groupSize !== 0) {
      throw checkpointMismatch(
        'privacy-filter experts',
        `'${name}' is quantized in groups of ${t.groupSize}, expected a multiple of 4 ` +
          `that divides its ${cols} columns`,
      );
    }
    weight.retype('quantW', (e * k * cols * t.bits) / 32, [e * k, cols]);
    sd.tensors.set(
      name,
      deriveFromTensors([e * k, cols], [t], async ([t]) => intWords(await t.ints(), t.bits)),
    );
    const dims = [(e * cols) / t.groupSize, k];
    sd.tensors.set(
      `${name}_scale`,
      deriveFromTensors(
        dims,
        [t],
        async ([t]) => {
          const scales = await t.scales();
          return scalesByGroup(scales instanceof Float32Array ? scales : f16ToF32(scales), e, k);
        },
        // The words carry the tensor's whole download size.
        0,
      ),
    );
    return new nn.Parameter({ elems: dims[0]! * k, dtype: 'f32', dims }, undefined, true);
  }
}

export class EagerMoeMlp extends nn.Module<[Value, Value], Value> {
  readonly router: nn.Linear;
  readonly experts: Experts;

  constructor(readonly dims: MoeDims) {
    super();
    this.router = new nn.Linear(dims.hidden, dims.experts);
    this.experts = new Experts(dims);
  }

  override forward(x: Value, xn: Value): Value {
    const { experts } = this;

    const packed = topk(this.router.forward(xn), 4); // [T, 8]: 4 ids ‖ 4 weights, on GPU

    if (experts.quantization) {
      const gluLin = moeUp(
        xn,
        packed,
        {
          w: experts.gate_up_proj.value,
          scales: experts.gate_up_proj_scale!.value,
          bias: experts.gate_up_proj_bias.value,
        },
        experts.quantization.gateUp,
      );
      // moeDown applies the SwiGLU and adds the residual.
      return moeDown(
        gluLin,
        packed,
        {
          w: experts.down_proj.value,
          scales: experts.down_proj_scale!.value,
          bias: experts.down_proj_bias.value,
        },
        x,
        experts.quantization.down,
      );
    }

    const actDtype = xn.shape.dtype === 'f16' ? 'f16' : 'f32';
    let y: Value | undefined;
    for (let s = 0; s < 4; s++) {
      const ids = slice(packed, 1, s, s + 1);
      // topk's output is f32 in every variant; narrow it to the activation
      // dtype.
      const wgt = astype(slice(packed, 1, 4 + s, 5 + s), actDtype);
      const glu = matmulGather(xn, experts._halves.gate_proj.value, ids, {
        bias: experts._halves.gate_proj_bias.value,
      });
      const lin = matmulGather(xn, experts._halves.up_proj.value, ids, {
        bias: experts._halves.up_proj_bias.value,
      });
      const act = swiglu(glu, lin);
      const out = matmulGather(act, experts.down_proj.value, ids, {
        bias: experts.down_proj_bias.value,
      });
      const contrib = mul(out, wgt);
      y = y ? add(y, contrib) : contrib;
    }
    return add(x, y!);
  }
}
