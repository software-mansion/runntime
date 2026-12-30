/** Op name → KernelSpec: how the GPU executor runs each op a pending node
 *  can name. `satisfies Record<OpName, AnySpec>` makes a missing or extra
 *  entry a type error here. */

import type { OpName } from '../../graph/value.ts';
import type { AnySpec } from './spec.ts';
import {
  addScalarSpec,
  addSpec,
  asinhSpec,
  clampScalarSpec,
  eluSpec,
  expSpec,
  geluSpec,
  mulScalarSpec,
  mulSpec,
  rsqrtSpec,
  sigmoidSpec,
  siluSpec,
  snakeSpec,
  subSpec,
  swigluChunkSpec,
  swigluSpec,
  tanhSpec,
  lerpSpec,
} from './elementwise.ts';
import {
  layerNormSpec,
  logitStatsSpec,
  meanSpec,
  rmsNormSpec,
  softmaxSpec,
  topkSpec,
  biasNormSpec,
  poolRowsSpec,
} from './reduce.ts';
import {
  attnSpec,
  localAttentionSpec,
  ropeSpec,
  relativeAttentionWeightsSpec,
  applyAttentionWeightsSpec,
} from './attention.ts';
import {
  avgPool2dHwc4Spec,
  channelAffineHwc4Spec,
  concatChannelsHwc4Spec,
  conv1dSpec,
  conv2dHwc4Spec,
  convTranspose2dSpec,
  depthwiseConv1dSpec,
  gluConv1dSpec,
  maxPool2dHwc4Spec,
  pad2dHwc4Spec,
  preluHwc4Spec,
  resizeBilinearHwc4Spec,
  sliceChannelsHwc4Spec,
  toChwSpec,
  toHwc4Spec,
  upsample2dHwc4Spec,
  gluChunkwiseConv1dSpec,
} from './conv.ts';
import { ssmScanMergeSpec, ssmScanProjectSpec, ssmSelectiveScanSpec } from './ssm.ts';
import {
  argmaxDotSpec,
  matmulGatherSpec,
  matmulQuantWSpec,
  matmulSpec,
  moeDownSpec,
  moeUpSpec,
} from './matmul.ts';
import {
  astypeSpec,
  concatChannelsSpec,
  concatColsSpec,
  concatRowsSpec,
  gatherRowsFromSpec,
  gatherRowsSpec,
  reshapeSpec,
  sliceChannelsSpec,
  sliceColsSpec,
  sliceRowsSpec,
  transposeSpec,
  writeRowsSpec,
} from './shape.ts';

export const specs = {
  // elementwise
  add: addSpec,
  mul: mulSpec,
  sub: subSpec,
  swiglu: swigluSpec,
  swigluChunk: swigluChunkSpec,
  rsqrt: rsqrtSpec,
  addScalar: addScalarSpec,
  sigmoid: sigmoidSpec,
  mulScalar: mulScalarSpec,
  clampScalar: clampScalarSpec,
  tanh: tanhSpec,
  exp: expSpec,
  gelu: geluSpec,
  silu: siluSpec,
  asinh: asinhSpec,
  elu: eluSpec,
  snake: snakeSpec,
  lerp: lerpSpec,
  // matmul
  matmul: matmulSpec,
  matmulQuantW: matmulQuantWSpec,
  matmulGather: matmulGatherSpec,
  moeUp: moeUpSpec,
  moeDown: moeDownSpec,
  argmaxDot: argmaxDotSpec,
  // attention
  attn: attnSpec,
  localAttention: localAttentionSpec,
  relativeAttentionWeights: relativeAttentionWeightsSpec,
  applyAttentionWeights: applyAttentionWeightsSpec,
  rope: ropeSpec,
  // conv
  conv1d: conv1dSpec,
  gluConv1d: gluConv1dSpec,
  gluChunkwiseConv1d: gluChunkwiseConv1dSpec,
  depthwiseConv1d: depthwiseConv1dSpec,
  convTranspose2d: convTranspose2dSpec,
  conv2dHwc4: conv2dHwc4Spec,
  maxPool2dHwc4: maxPool2dHwc4Spec,
  upsample2dHwc4: upsample2dHwc4Spec,
  avgPool2dHwc4: avgPool2dHwc4Spec,
  pad2dHwc4: pad2dHwc4Spec,
  resizeBilinearHwc4: resizeBilinearHwc4Spec,
  channelAffineHwc4: channelAffineHwc4Spec,
  preluHwc4: preluHwc4Spec,
  concatChannelsHwc4: concatChannelsHwc4Spec,
  sliceChannelsHwc4: sliceChannelsHwc4Spec,
  toHwc4: toHwc4Spec,
  toChw: toChwSpec,
  // ssm
  ssmScanProject: ssmScanProjectSpec,
  ssmSelectiveScan: ssmSelectiveScanSpec,
  ssmScanMerge: ssmScanMergeSpec,
  // reduce
  softmax: softmaxSpec,
  mean: meanSpec,
  layerNorm: layerNormSpec,
  rmsNorm: rmsNormSpec,
  biasNorm: biasNormSpec,
  poolRows: poolRowsSpec,
  topk: topkSpec,
  logitStats: logitStatsSpec,
  // shape
  astype: astypeSpec,
  transpose: transposeSpec,
  sliceCols: sliceColsSpec,
  concatCols: concatColsSpec,
  sliceRows: sliceRowsSpec,
  concatRows: concatRowsSpec,
  reshape: reshapeSpec,
  sliceChannels: sliceChannelsSpec,
  concatChannels: concatChannelsSpec,
  writeRows: writeRowsSpec,
  gatherRowsFrom: gatherRowsFromSpec,
  gatherRows: gatherRowsSpec,
} as const satisfies Record<OpName, AnySpec>;

export function specFor(op: OpName): AnySpec {
  return specs[op];
}
