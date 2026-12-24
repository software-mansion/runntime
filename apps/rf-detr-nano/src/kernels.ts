/** The WGSL this app adds on top of ruNNtime. Three things have no ruNNtime
 *  op (in the public `runntime/core` API):
 *   1. reading a GPUExternalTexture / GPUTexture into a normalized tensor,
 *   2. top-300 query selection with box refine and sine position embedding,
 *   3. bilinear sampling for deformable cross-attention (grid_sample).
 *  Everything else in the model is ruNNtime ops. */

import { DEC_HEADS, GRID, NUM_CLASSES, NUM_QUERIES, PATCH_DIM, SO_COLS, TOKENS } from './model.ts';

/** The element type of the model's activations. The kernels compute in f32
 *  and only read and write tensors as `t`. */
export type Elem = 'f32' | 'f16';
const header = (t: Elem) => (t === 'f16' ? 'enable f16;' : '');

/** Bilinear resize to 384x384 (half-pixel centers, clamp to edge, no
 *  antialias: what the HF processor does), ImageNet normalize, and write
 *  each pixel into its token's patch row in window order. Loads texels and
 *  blends in f32, so it matches a CPU resize bit-for-bit closer than a
 *  hardware sampler would. */
const preprocessWgsl = (external: boolean, t: Elem) => /* wgsl */ `${header(t)}
@group(0) @binding(0) var src: ${external ? 'texture_external' : 'texture_2d<f32>'};
@group(0) @binding(1) var<storage, read_write> patches: array<${t}>;

fn texel(p: vec2i) -> vec3f {
  return ${external ? 'textureLoad(src, p)' : 'textureLoad(src, p, 0)'}.rgb;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec2f(textureDimensions(src));
  let p = max((vec2f(gid.xy) + 0.5) * size / 384.0 - 0.5, vec2f(0.0));
  let p0 = floor(p);
  let f = p - p0;
  let hi = vec2i(size) - 1;
  let a = min(vec2i(p0), hi);
  let b = min(a + 1, hi);
  let top = mix(texel(a), texel(vec2i(b.x, a.y)), f.x);
  let bottom = mix(texel(vec2i(a.x, b.y)), texel(b), f.x);
  let rgb = clamp(mix(top, bottom, f.y), vec3f(0.0), vec3f(1.0));
  let v = (rgb - vec3f(0.485, 0.456, 0.406)) / vec3f(0.229, 0.224, 0.225);

  let cell = gid.xy / 16u;
  let inPatch = gid.xy % 16u;
  let window = (cell.y / 12u) * 2u + cell.x / 12u;
  let row = window * 145u + 1u + (cell.y % 12u) * 12u + (cell.x % 12u);
  let base = row * ${PATCH_DIM}u + inPatch.y * 16u + inPatch.x;
  patches[base] = ${t}(v.r);
  patches[base + 256u] = ${t}(v.g);
  patches[base + 512u] = ${t}(v.b);
}`;

/** Best class logit of each of the 576 proposals. */
const scoresWgsl = (t: Elem) => /* wgsl */ `${header(t)}
@group(0) @binding(0) var<storage, read> cls: array<${t}>;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= ${GRID * GRID}u) { return; }
  var best = f32(cls[i * ${NUM_CLASSES}u]);
  for (var c = 1u; c < ${NUM_CLASSES}u; c++) {
    best = max(best, f32(cls[i * ${NUM_CLASSES}u + c]));
  }
  scores[i] = best;
}`;

/** Top-300 by rank counting. A proposal of rank r < 300 becomes query r: its
 *  box is the grid proposal refined by the encoder box head, then by the
 *  learned reference embedding. Writes the reference box [cx, cy, w, h] and
 *  its sine embedding (cy | cx | w | h, 128 each). */
const selectWgsl = (t: Elem) => /* wgsl */ `${header(t)}
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read> delta: array<${t}>;
@group(0) @binding(2) var<storage, read> refEmbed: array<f32>;
@group(0) @binding(3) var<storage, read_write> refOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> sine: array<${t}>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= ${GRID * GRID}u) { return; }
  let s = scores[i];
  var rank = 0u;
  for (var j = 0u; j < ${GRID * GRID}u; j++) {
    let t = scores[j];
    if (t > s || (t == s && j < i)) { rank++; }
  }
  if (rank >= ${NUM_QUERIES}u) { return; }

  let gx = (f32(i % ${GRID}u) + 0.5) / ${GRID}.0;
  let gy = (f32(i / ${GRID}u) + 0.5) / ${GRID}.0;
  let d = vec4f(f32(delta[i * 4u]), f32(delta[i * 4u + 1u]), f32(delta[i * 4u + 2u]), f32(delta[i * 4u + 3u]));
  let cxcy = d.xy * 0.05 + vec2f(gx, gy);
  let wh = exp(d.zw) * 0.05;
  let e = vec4f(refEmbed[rank * 4u], refEmbed[rank * 4u + 1u], refEmbed[rank * 4u + 2u], refEmbed[rank * 4u + 3u]);
  let rc = e.xy * wh + cxcy;
  let rwh = exp(e.zw) * wh;
  refOut[rank * 4u] = rc.x;
  refOut[rank * 4u + 1u] = rc.y;
  refOut[rank * 4u + 2u] = rwh.x;
  refOut[rank * 4u + 3u] = rwh.y;

  let coords = array<f32, 4>(rc.y, rc.x, rwh.x, rwh.y);
  for (var b = 0u; b < 4u; b++) {
    for (var k = 0u; k < 128u; k++) {
      let dimT = pow(10000.0, f32(2u * (k / 2u)) / 128.0);
      let a = coords[b] * 6.283185307179586 / dimT;
      sine[rank * 512u + b * 128u + k] = ${t}(select(cos(a), sin(a), k % 2u == 0u));
    }
  }
}`;

/** Deformable attention sampling, one thread per (query, head): softmax of
 *  the 2 point weights, bilinear grid_sample (zeros outside, align_corners
 *  false) of the head's 16 value channels at each point. */
const sampleWgsl = (t: Elem) => /* wgsl */ `${header(t)}
struct Params { valueOffset: u32 }
@group(0) @binding(0) var<storage, read> value: array<${t}>;
@group(0) @binding(1) var<storage, read> so: array<${t}>;
@group(0) @binding(2) var<storage, read> refs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<${t}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= ${NUM_QUERIES * DEC_HEADS}u) { return; }
  let q = idx / ${DEC_HEADS}u;
  let h = idx % ${DEC_HEADS}u;
  let center = vec2f(refs[q * 4u], refs[q * 4u + 1u]);
  let size = vec2f(refs[q * 4u + 2u], refs[q * 4u + 3u]);
  let row = q * ${SO_COLS}u;
  let l0 = f32(so[row + 64u + h * 2u]);
  let l1 = f32(so[row + 64u + h * 2u + 1u]);
  let m = max(l0, l1);
  let e0 = exp(l0 - m);
  let e1 = exp(l1 - m);
  let weights = vec2f(e0, e1) / (e0 + e1);

  var acc: array<f32, 16>;
  for (var p = 0u; p < 2u; p++) {
    let off = vec2f(f32(so[row + h * 4u + p * 2u]), f32(so[row + h * 4u + p * 2u + 1u]));
    let loc = center + off * 0.5 * size * 0.5;
    let px = loc * ${GRID}.0 - 0.5;
    let p0 = floor(px);
    let f = px - p0;
    for (var corner = 0u; corner < 4u; corner++) {
      let cx = corner & 1u;
      let cy = corner >> 1u;
      let x = i32(p0.x) + i32(cx);
      let y = i32(p0.y) + i32(cy);
      if (x < 0 || y < 0 || x >= ${GRID} || y >= ${GRID}) { continue; }
      let wx = select(1.0 - f.x, f.x, cx == 1u);
      let wy = select(1.0 - f.y, f.y, cy == 1u);
      let w = weights[p] * wx * wy;
      let base = u32(y * ${GRID} + x) * 512u + params.valueOffset + h * 16u;
      for (var c = 0u; c < 16u; c++) {
        acc[c] += w * f32(value[base + c]);
      }
    }
  }
  for (var c = 0u; c < 16u; c++) {
    out[q * 256u + h * 16u + c] = ${t}(acc[c]);
  }
}`;

export interface CustomKernels {
  preprocessExternal: GPUComputePipeline;
  preprocessTexture: GPUComputePipeline;
  scores: GPUComputePipeline;
  select: GPUComputePipeline;
  sample: GPUComputePipeline;
}

export async function createKernels(device: GPUDevice, t: Elem): Promise<CustomKernels> {
  const make = (code: string, label: string) =>
    device.createComputePipelineAsync({
      label,
      layout: 'auto',
      compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
    });
  const [preprocessExternal, preprocessTexture, scores, select, sample] = await Promise.all([
    make(preprocessWgsl(true, t), 'preprocess-external'),
    make(preprocessWgsl(false, t), 'preprocess-texture'),
    make(scoresWgsl(t), 'proposal-scores'),
    make(selectWgsl(t), 'select-queries'),
    make(sampleWgsl(t), 'deformable-sample'),
  ]);
  return { preprocessExternal, preprocessTexture, scores, select, sample };
}

export const PATCH_ELEMS = TOKENS * PATCH_DIM;
