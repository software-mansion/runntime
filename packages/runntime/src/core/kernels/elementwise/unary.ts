import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import {
  type F32Buffer,
  type FloatBuffer,
  type KernelHandle,
  flatIndex,
  makeHandle,
  WORKGROUP_SIZE,
} from '../common.ts';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import { eluAct, gelu } from '../activations.ts';
import { type Elem, F32_ELEM } from '../elem.ts';

/** `a` is the scalar operand, or clamp's lo bound; `b` is clamp's hi bound. */
const Meta = d.struct({ total: d.u32, a: d.f32, b: d.f32 });

const asinhOf = (x: number): number => {
  'use gpu';
  const ax = std.abs(x);
  return std.sign(x) * std.log(ax + std.sqrt(ax * ax + 1));
};

function makeUnaryVariant(elem: Elem) {
  const layout = tgpu.bindGroupLayout({
    x: { storage: d.arrayOf(elem.scalar), access: 'readonly' },
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' },
    meta: { uniform: Meta },
  });
  /** asinh(exp(logScale[0]) · x): the scale's exp runs in the kernel. */
  const scaledLayout = tgpu.bindGroupLayout({
    x: { storage: d.arrayOf(elem.scalar), access: 'readonly' },
    logScale: { storage: d.arrayOf(d.f32), access: 'readonly' },
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' },
    meta: { uniform: Meta },
  });
  const store = elem.scalar;
  const shell = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  });

  const rsqrt = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(std.inverseSqrt(d.f32(layout.$.x[i]!)));
  });

  const addScalar = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(d.f32(layout.$.x[i]!) + layout.$.meta.a);
  });

  const sigmoid = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(1 / (1 + std.exp(-d.f32(layout.$.x[i]!))));
  });

  const mulScalar = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(d.f32(layout.$.x[i]!) * layout.$.meta.a);
  });

  const clampScalar = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(std.clamp(d.f32(layout.$.x[i]!), layout.$.meta.a, layout.$.meta.b));
  });

  const tanh = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(std.tanh(d.f32(layout.$.x[i]!)));
  });

  const exp = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(std.exp(d.f32(layout.$.x[i]!)));
  });

  const geluFn = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(gelu(d.f32(layout.$.x[i]!)));
  });

  const asinh = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(asinhOf(d.f32(layout.$.x[i]!)));
  });

  const scaledAsinh = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= scaledLayout.$.meta.total) return;
    const scale = std.exp(scaledLayout.$.logScale[0]!);
    scaledLayout.$.out[i] = store(asinhOf(scale * d.f32(scaledLayout.$.x[i]!)));
  });

  const silu = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    const x = d.f32(layout.$.x[i]!);
    layout.$.out[i] = store(x / (1 + std.exp(-x)));
  });

  const elu = shell(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.meta.total) return;
    layout.$.out[i] = store(eluAct(d.f32(layout.$.x[i]!)));
  });

  return {
    layout,
    scaledLayout,
    rsqrt,
    addScalar,
    sigmoid,
    mulScalar,
    clampScalar,
    tanh,
    exp,
    gelu: geluFn,
    asinh,
    scaledAsinh,
    silu,
    elu,
  };
}

const variants = new Map<string, ReturnType<typeof makeUnaryVariant>>();
export function unaryVariant(elem: Elem): ReturnType<typeof makeUnaryVariant> {
  let v = variants.get(elem.key);
  if (!v) {
    v = makeUnaryVariant(elem);
    variants.set(elem.key, v);
  }
  return v;
}

export function createRsqrtPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).rsqrt });
}
export function createAddScalarPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).addScalar });
}
export function createSigmoidPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).sigmoid });
}
export function createMulScalarPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).mulScalar });
}
export function createClampScalarPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).clampScalar });
}
export function createTanhPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).tanh });
}
export function createExpPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).exp });
}
export function createGeluPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).gelu });
}
export function createSiluPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).silu });
}
export function createAsinhPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).asinh });
}
export function createScaledAsinhPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).scaledAsinh });
}
export function createEluPipeline(root: TgpuRoot, elem: Elem = F32_ELEM) {
  return root.createComputePipeline({ compute: unaryVariant(elem).elu });
}

export function unaryHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createRsqrtPipeline>,
  name: string,
  total: number,
  a: number,
  b: number,
  buffers: { x: FloatBuffer; out: FloatBuffer },
  elem: Elem = F32_ELEM,
): KernelHandle {
  const meta = cachedUniform(root, Meta, { total, a, b });
  const bindGroup = cachedBindGroup(root, unaryVariant(elem).layout, { ...buffers, meta });
  return makeHandle(pipeline, name, bindGroup, Math.ceil(total / WORKGROUP_SIZE));
}

export function scaledAsinhHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createScaledAsinhPipeline>,
  total: number,
  buffers: { x: FloatBuffer; logScale: F32Buffer; out: FloatBuffer },
  elem: Elem = F32_ELEM,
): KernelHandle {
  const meta = cachedUniform(root, Meta, { total, a: 0, b: 0 });
  const bindGroup = cachedBindGroup(root, unaryVariant(elem).scaledLayout, { ...buffers, meta });
  return makeHandle(pipeline, 'asinh', bindGroup, Math.ceil(total / WORKGROUP_SIZE));
}
