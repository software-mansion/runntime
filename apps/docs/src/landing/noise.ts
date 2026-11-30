/** Hash and value noise shared by the landing page shaders. */

import tgpu, { d, std } from 'typegpu';

/** x², without pow: WGSL's pow is exp2(y·log2(x)), undefined for negative x. */
export const sq = (x: number) => {
  'use gpu';
  return x * x;
};

/** hash21 on the CPU, in f32 steps, for tables computed once instead of per
 *  pixel. Matches the GPU to within float rounding. */
export function hash21Cpu(x: number, y: number): number {
  const f = Math.fround;
  const fract = (v: number) => f(v - Math.floor(v));
  const qx = fract(f(x * f(123.34)));
  const qy = fract(f(y * f(456.21)));
  const dot = f(f(qx * f(qx + f(45.32))) + f(qy * f(qy + f(45.32))));
  return fract(f(f(qx + dot) * f(qy + dot)));
}

/** A pseudo-random value in [0, 1) per point. */
export const hash21 = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  'use gpu';
  const q = std.fract(p * d.vec2f(123.34, 456.21));
  const r = q + std.dot(q, q + 45.32);
  return std.fract(r.x * r.y);
});

/** Smooth value noise in [0, 1], one lattice cell per unit. */
export const valueNoise = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  'use gpu';
  const i = std.floor(p);
  const f = std.fract(p);
  const u = f * f * (d.vec2f(3) - f * 2);
  const a = hash21(i);
  const b = hash21(i + d.vec2f(1, 0));
  const c = hash21(i + d.vec2f(0, 1));
  const e = hash21(i + d.vec2f(1, 1));
  return std.mix(std.mix(a, b, u.x), std.mix(c, e, u.x), u.y);
});
