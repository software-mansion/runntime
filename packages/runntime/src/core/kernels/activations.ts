/** Fused-epilogue activations: one body per activation, shared by every kernel
 *  that folds one into its epilogue and by the standalone unary kernels. */

import tgpu, { d, std } from 'typegpu';

export const ACT_CODE = {
  none: 0,
  tanh: 1,
  gelu: 2,
  silu: 3,
  relu: 4,
  geluTanh: 5,
  elu: 6,
  relu6: 7,
  swooshL: 8,
  swooshR: 9,
} as const;
export type ActName = keyof typeof ACT_CODE;
export type SlotAct = Exclude<ActName, 'none'>;

export type Activation = {
  (x: number): number;
  (x: d.v2f): d.v2f;
  (x: d.v4f): d.v4f;
};

export const identityAct = ((x: d.v4f) => {
  'use gpu';
  return x * 1;
}) as Activation;

export const tanhAct = ((x: d.v4f) => {
  'use gpu';
  return std.tanh(x);
}) as Activation;

const INV_SQRT2 = Math.SQRT1_2; // 1/√2
const ERF_P = 0.3275911;
const ERF_A1 = 0.254829592;
const ERF_A2 = -0.284496736;
const ERF_A3 = 1.421413741;
const ERF_A4 = -1.453152027;
const ERF_A5 = 1.061405429;

export const gelu = ((x: d.v4f) => {
  'use gpu';
  const z = x * INV_SQRT2;
  const az = std.abs(z);
  const t = 1 / (1 + az * ERF_P);
  // a1·t + … + a5·t⁵ in Horner form.
  const poly = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
  const erf = std.sign(z) * (1 - poly * std.exp(-az * az));
  return 0.5 * x * (1 + erf);
}) as Activation;

export const siluAct = ((x: d.v4f) => {
  'use gpu';
  return x / (1 + std.exp(-x));
}) as Activation;

export const reluAct = ((x: d.v4f) => {
  'use gpu';
  // A zero of x's own type: the plain matmul's tail calls this on an f32.
  // sign(x) * 0 stays finite where x * 0 would turn -inf into NaN.
  return std.max(x, std.sign(x) * 0);
}) as Activation;

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
/** The cubic term's weight in torch's tanh GELU. */
const GELU_TANH_COEF = 0.044715;

/** torch's gelu(approximate='tanh'). tanh is written as 1 − 2/(e^{2u} + 1),
 *  which saturates to ±1 for large |u| where WGSL tanh can return NaN. */
export const geluTanhAct = ((x: d.v4f) => {
  'use gpu';
  const u = SQRT_2_OVER_PI * (x + GELU_TANH_COEF * x * x * x);
  const th = 1 - 2 / (std.exp(2 * u) + 1);
  return 0.5 * x * (1 + th);
}) as Activation;

/** torch's ELU with alpha 1: x above 0, eˣ − 1 below. exp only ever sees
 *  x ≤ 0, so it never overflows, and the positive side adds an exact 0. */
export const eluAct = ((x: d.v4f) => {
  'use gpu';
  const zero = std.sign(x) * 0;
  return std.max(x, zero) + (std.exp(std.min(x, zero)) - 1);
}) as Activation;

/** The value relu6 caps at. */
export const RELU6_MAX = 6;

/** torch's ReLU6: min(max(x, 0), 6). */
export const relu6Act = ((x: d.v4f) => {
  'use gpu';
  // A zero of x's own type, finite for an infinite x, as in reluAct.
  const zero = std.sign(x) * 0;
  return std.min(std.max(x, zero), zero + RELU6_MAX);
}) as Activation;

/** ln(1 + e^x). exp only ever sees -|x|, so it never overflows. */
const softplus = ((x: d.v4f) => {
  'use gpu';
  // A zero of x's own type, as in reluAct.
  return std.max(x, std.sign(x) * 0) + std.log(1 + std.exp(-std.abs(x)));
}) as Activation;

/** The slope both Swoosh activations subtract from their softplus. */
const SWOOSH_SLOPE = 0.08;
const SWOOSH_L_SHIFT = 4;
const SWOOSH_L_OFFSET = 0.035;
const SWOOSH_R_SHIFT = 1;
/** ln(1 + 1/e), so SwooshR(0) = 0. */
const SWOOSH_R_OFFSET = 0.313261687;

/** Zipformer's SwooshL: ln(1 + e^(x − 4)) − 0.08x − 0.035. */
export const swooshLAct = ((x: d.v4f) => {
  'use gpu';
  return softplus(x - SWOOSH_L_SHIFT) - SWOOSH_SLOPE * x - SWOOSH_L_OFFSET;
}) as Activation;

/** Zipformer's SwooshR: ln(1 + e^(x − 1)) − 0.08x − 0.313261687. */
export const swooshRAct = ((x: d.v4f) => {
  'use gpu';
  return softplus(x - SWOOSH_R_SHIFT) - SWOOSH_SLOPE * x - SWOOSH_R_OFFSET;
}) as Activation;

export const ACTIVATIONS: readonly Activation[] = [
  identityAct,
  tanhAct,
  gelu,
  siluAct,
  reluAct,
  geluTanhAct,
  eluAct,
  relu6Act,
  swooshLAct,
  swooshRAct,
];

const ACT_NAMES = [
  'none',
  'tanh',
  'gelu',
  'silu',
  'relu',
  'geluTanh',
  'elu',
  'relu6',
  'swooshL',
  'swooshR',
] as const;
for (const [i, name] of ACT_NAMES.entries()) {
  if (ACT_CODE[name] !== i || ACTIVATIONS[i] === undefined) {
    throw new Error(
      `activations: ACT_CODE.${name} is ${ACT_CODE[name]} but ACTIVATIONS has its body at ${i} — the two tables drifted`,
    );
  }
}
if (ACTIVATIONS.length !== Object.keys(ACT_CODE).length) {
  throw new Error('activations: ACT_CODE and ACTIVATIONS have different lengths');
}

export function activationFor(code: number | undefined): Activation {
  const body = ACTIVATIONS[code ?? 0];
  if (!body) {
    throw new Error(
      `unknown activation code ${code} — valid codes are 0..${ACTIVATIONS.length - 1}`,
    );
  }
  return body;
}

export const actSlot = tgpu.slot<Activation>(identityAct);

/** Bound on both SwiGLU inputs. */
const SWIGLU_LIMIT = 7.0;
/** Slope of the gate's sigmoid. */
const SWIGLU_ALPHA = 1.702;

/** gpt-oss SwiGLU on 4 values: gate·sigmoid(SWIGLU_ALPHA·gate)·(lin + 1),
 *  with the gate capped at SWIGLU_LIMIT and lin clamped to ±SWIGLU_LIMIT.
 *  Scalar callers splat into a vec4 and read .x. */
export const clampedSwiglu = (gate: d.v4f, lin: d.v4f): d.v4f => {
  'use gpu';
  const g = std.min(gate, d.vec4f(SWIGLU_LIMIT));
  const l = std.clamp(lin, d.vec4f(-SWIGLU_LIMIT), d.vec4f(SWIGLU_LIMIT));
  return (g / (1 + std.exp(-SWIGLU_ALPHA * g))) * (l + 1);
};
