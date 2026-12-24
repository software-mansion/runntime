/** Guards the `runntime/core` package entry: a name is public only once it is
 *  added to the lists here on purpose. */
import { describe, expect, it } from 'vitest';
import * as core from '../../src/core/index.ts';

/** Every runtime export of src/core/index.ts, sorted. */
const PUBLIC_EXPORTS = [
  'RUNNTIME_ERROR_CODES',
  'RunntimeError',
  'Value',
  'add',
  'asinh',
  'astype',
  'avgPool2d',
  'bufferSource',
  'cat',
  'channelAffine',
  'chunk',
  'clamp',
  'concatRows',
  'conv1d',
  'conv2d',
  'convTranspose2d',
  'createOpfsCache',
  'defaultRoot',
  'dequantize',
  'derive',
  'deriveFromTensors',
  'eagerTensor',
  'elu',
  'evalValues',
  'exp',
  'foldBnIntoConv',
  'fromHwc',
  'fromSafetensors',
  'gatherRows',
  'gatherRowsFrom',
  'gelu',
  'gpuExecutor',
  'groupNorm',
  'httpRangeSource',
  'hwc4Meta',
  'inTorchShape',
  'initRunntime',
  'isRunntimeError',
  'layerNorm',
  'linear',
  'matmul',
  'matrix',
  'maxPool2d',
  'mean',
  'memoryStateDict',
  'mul',
  'nn',
  'pad2d',
  'prelu',
  'reshape',
  'reshapeWeight',
  'resizeBilinear2d',
  'rmsNorm',
  'rope',
  'rsqrt',
  'scaleWeight',
  'sdpa',
  'sigmoid',
  'silu',
  'slice',
  'softmax',
  'split',
  'splitCols',
  'splitRows',
  'sub',
  'supportsF16',
  'tanh',
  'tensor',
  'tensor3d',
  'toArray',
  'toChw',
  'toHwc',
  'toHwc4',
  'transpose',
  'transposeWeight',
  'upsample2d',
  'warmUp',
  'writeRows',
];

/** Every runtime export of the `nn` namespace, sorted. */
const NN_EXPORTS = [
  'BatchNorm2d',
  'Buffer',
  'Conv1d',
  'Conv2d',
  'ConvTranspose1d',
  'ConvTranspose2d',
  'CpuParameter',
  'Embedding',
  'FusedLinear',
  'GroupNorm',
  'LayerNorm',
  'Linear',
  'Module',
  'ModuleList',
  'MultiHeadAttention',
  'PReLU',
  'Parameter',
  'RMSNorm',
  'RoutedLinear',
  'Snake',
  'gpuUpload',
  'loadLazyStateDict',
  'run',
];

/** Names internal.ts exports for the zoo, the tests and the benchmarks. */
const INTERNAL_ONLY = [
  // tuning and test hooks
  'getMatmulAccum',
  'setMatmulAccum',
  'ACC_F16',
  'ACC_F32',
  'WORKGROUP_SIZE',
  'resetRunntime',
  'inGpuErrorScopes',
  'withAsyncCompile',
  'BufferPool',
  'createReplayCache',
  // zoo task plumbing
  'createDecodeDetections',
  'detectionList',
  'objectDetection',
  'instanceSegmentation',
  'keypointDetection',
  'createSoftmaxTopK',
  'classScore',
  'classScoreList',
  'createImageToChw',
  'letterboxSide',
  'createMapToTexture',
  // model-specific ops
  'moeDown',
  'moeUp',
  'ssmScanMerge',
  'ssmScanProject',
  'ssmSelectiveScan',
  'SSM_DIRS',
  'SSM_STATE',
  'gluConv1d',
  'localAttention',
  'logitStats',
  'sdpaPacked',
  // weight packers
  'packQuantW',
  'packInts',
  'packConvHwc4',
  'packDwHwc4',
  'convToTapMajor',
  'permuteConvTransposeF16',
  // exported under nn only
  'gpuUpload',
];

describe('runntime/core exports', () => {
  it('exports exactly the public names', () => {
    expect(Object.keys(core).sort()).toEqual(PUBLIC_EXPORTS);
  });

  it('exports exactly the public names under nn', () => {
    expect(Object.keys(core.nn).sort()).toEqual(NN_EXPORTS);
  });

  it('gives Value no static way to make one: tensor() does that', () => {
    expect(Object.getOwnPropertyNames(core.Value).sort()).toEqual(['length', 'name', 'prototype']);
  });

  it.each(INTERNAL_ONLY)('does not export %s', (name) => {
    expect(Object.keys(core)).not.toContain(name);
  });
});
