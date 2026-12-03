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
  matmulGather,
  moeDown,
  moeUp,
  mul,
  slice,
  swiglu,
  topk,
  nn,
  type Value,
  type ValueMeta,
} from '../../core/internal.ts';

export interface MoeDims {
  experts: number;
  hidden: number; // H (== K for the privacy filter)
  weightFormat: 'f32' | 'quantInt8' | 'quantInt4';
  groupSize?: number;
}

/** The expert weights, with the expert axis folded into rows. The
 *  checkpoint's gate_up_proj and its bias are split at load into the glu and
 *  lin halves (stateDictHooks). */
class Experts extends nn.Module {
  readonly gluWeight: nn.Parameter;
  readonly linWeight: nn.Parameter;
  readonly down_proj: nn.Parameter;
  readonly gluBias: nn.Parameter;
  readonly linBias: nn.Parameter;
  readonly down_proj_bias: nn.Parameter;
  readonly gluScales?: nn.Parameter;
  readonly linScales?: nn.Parameter;
  readonly down_proj_scales?: nn.Parameter;

  constructor({ experts: e, hidden: h, weightFormat, groupSize = h }: MoeDims) {
    super();
    const quant = weightFormat === 'quantInt8' || weightFormat === 'quantInt4';
    const perU32 = weightFormat === 'quantInt8' ? 4 : weightFormat === 'quantInt4' ? 8 : 0;
    if (quant && h % groupSize !== 0)
      throw new Error(`EagerMoeMlp: groupSize ${groupSize} must divide hidden ${h}`);
    const kg = quant ? h / groupSize : 0;
    // Logical dims in every format; quantW's elems is a u32 word count.
    const weightMeta = (): ValueMeta =>
      quant
        ? { elems: (e * h * h) / perU32, dtype: 'quantW', dims: [e * h, h] }
        : { elems: e * h * h, dtype: 'f32', dims: [e * h, h] };
    this.gluWeight = new nn.Parameter(weightMeta());
    this.linWeight = new nn.Parameter(weightMeta());
    this.down_proj = new nn.Parameter(weightMeta());
    this.gluBias = new nn.Parameter({ elems: e * h, dtype: 'f32', dims: [e, h] });
    this.linBias = new nn.Parameter({ elems: e * h, dtype: 'f32', dims: [e, h] });
    this.down_proj_bias = new nn.Parameter({ elems: e * h, dtype: 'f32', dims: [e, h] });
    if (quant) {
      const scaleMeta: ValueMeta = { elems: e * kg * h, dtype: 'f32', dims: [e * kg, h] };
      this.gluScales = new nn.Parameter(scaleMeta);
      this.linScales = new nn.Parameter(scaleMeta);
      this.down_proj_scales = new nn.Parameter(scaleMeta);
    }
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
    const f = this.dims.weightFormat;
    const { experts } = this;

    const packed = topk(this.router.forward(xn), 4); // [T, 8]: 4 ids ‖ 4 weights, on GPU

    if (f === 'f32') {
      const actDtype = xn.shape.dtype === 'f16' ? 'f16' : 'f32';
      let y: Value | undefined;
      for (let s = 0; s < 4; s++) {
        const ids = slice(packed, 1, s, s + 1);
        // topk's output is f32 in every variant; narrow it to the activation
        // dtype.
        const wgt = astype(slice(packed, 1, 4 + s, 5 + s), actDtype);
        const glu = matmulGather(xn, experts.gluWeight.value, ids, {
          bias: experts.gluBias.value,
        });
        const lin = matmulGather(xn, experts.linWeight.value, ids, {
          bias: experts.linBias.value,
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

    const bits = f === 'quantInt8' ? 8 : 4;
    const h = this.dims.hidden;
    const groupSize = this.dims.groupSize ?? h;
    const weight = (w: nn.Parameter, scales: nn.Parameter, bias: nn.Parameter) => ({
      w: w.value,
      scales: scales.value,
      bias: bias.value,
    });
    const act = moeUp(
      xn,
      packed,
      weight(experts.gluWeight, experts.gluScales!, experts.gluBias),
      weight(experts.linWeight, experts.linScales!, experts.linBias),
      { bits, groupSize },
    );
    // moeDown adds the residual.
    return moeDown(
      act,
      packed,
      weight(experts.down_proj, experts.down_proj_scales!, experts.down_proj_bias),
      x,
      { bits, groupSize },
    );
  }
}
