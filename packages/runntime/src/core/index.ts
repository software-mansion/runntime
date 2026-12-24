/** The `runntime/core` package entry: what it takes to build a model, load
 *  its weights and run it. The zoo and the tests import internal.ts, which
 *  holds the rest of the core surface. A name added here is public API. */

// --- Values ---
import './graph/methods.ts'; // attaches the torch-style method forms to Value
export { Value, hwc4Meta, matrix, tensor3d } from './graph/value.ts';
export type { EagerDtype, ValueMeta } from './graph/value.ts';
export { tensor } from './gpu/buffers.ts';

// --- Device and executor ---
export { defaultRoot, supportsF16 } from './gpu/context.ts';
export {
  evalValues,
  gpuExecutor,
  initRunntime,
  toArray,
  type Executor,
  type Readback,
  type RunntimeExecutor,
} from './gpu/eval.ts';
export { warmUp } from './gpu/errorScopes.ts';

// --- Ops ---
export {
  type ConvAct,
  type MatmulOpts,
  add,
  asinh,
  astype,
  avgPool2d,
  cat,
  channelAffine,
  chunk,
  clamp,
  conv1d,
  conv2d,
  convTranspose2d,
  elu,
  exp,
  fromHwc,
  gatherRows,
  gatherRowsFrom,
  gelu,
  layerNorm,
  matmul,
  maxPool2d,
  mean,
  mul,
  pad2d,
  prelu,
  reshape,
  resizeBilinear2d,
  rmsNorm,
  rope,
  rsqrt,
  sdpa,
  sigmoid,
  silu,
  slice,
  softmax,
  split,
  sub,
  tanh,
  toChw,
  toHwc,
  toHwc4,
  transpose,
  upsample2d,
  writeRows,
} from './graph/ops.ts';
export { groupNorm, linear } from './graph/compose.ts';

// --- Modules ---
export * as nn from './nn/index.ts';

// --- Weights ---
export {
  bufferSource,
  derive,
  deriveFromTensors,
  eagerTensor,
  fromSafetensors,
  httpRangeSource,
  memoryStateDict,
} from './weights/safetensors.ts';
export type {
  LazyStateDict,
  LazyTensor,
  MemoryStateDict,
  QuantTensor,
  RangeSource,
} from './weights/safetensors.ts';
export type { WeightCache } from './weights/cache.ts';
export { createOpfsCache } from './weights/opfsCache.ts';
export { foldBnIntoConv } from './weights/foldBn.ts';
export {
  concatRows,
  dequantize,
  inTorchShape,
  reshapeWeight,
  scaleWeight,
  splitCols,
  splitRows,
  transposeWeight,
} from './weights/transforms.ts';

// --- Errors ---
export {
  RUNNTIME_ERROR_CODES,
  RunntimeError,
  isRunntimeError,
  type RunntimeErrorCode,
} from './error.ts';
