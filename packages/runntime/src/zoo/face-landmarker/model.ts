/** The landmark model of MediaPipe's face landmarker, which reads 478
 *  landmarks from the crop of one face. Module and parameter field names
 *  are the keys of the checkpoint and cannot be renamed. */

import type { TgpuRoot } from 'typegpu';
import { add, maxPool2d, nn, padChannels, toChw, toHwc4, type Value } from '../../core/internal.ts';
import { SameConv2d } from '../shared/sameConv2d.ts';
import { FACE_LANDMARK_COUNT } from './pipeline.ts';

const { Conv2d, Module, ModuleList, PReLU } = nn;

/** The model's block: a conv to half the output's channels, a 3×3 depthwise
 *  conv and a 1×1 conv, added to the input, with PReLU after the first conv
 *  and after the sum. At stride 2 the first conv is 2×2 and the input is
 *  max-pooled for the sum, and where the channels double the new ones start
 *  from zero. */
class FaceBlock extends Module {
  readonly narrow: InstanceType<typeof Conv2d>;
  readonly narrow_prelu: InstanceType<typeof PReLU>;
  readonly depthwise: InstanceType<typeof Conv2d>;
  readonly pointwise: InstanceType<typeof Conv2d>;
  readonly prelu: InstanceType<typeof PReLU>;
  constructor(
    private readonly inChannels: number,
    private readonly outChannels: number,
    private readonly stride: number,
  ) {
    super();
    const narrowed = outChannels / 2;
    this.narrow = new Conv2d(inChannels, narrowed, { kernelSize: stride, stride });
    this.narrow_prelu = new PReLU(narrowed);
    this.depthwise = new Conv2d(narrowed, narrowed, {
      kernelSize: 3,
      padding: 1,
      groups: narrowed,
      bias: false,
    });
    this.pointwise = new Conv2d(narrowed, outChannels, { kernelSize: 1 });
    this.prelu = new PReLU(outChannels);
  }
  forward(x: Value): Value {
    let skip = x;
    if (this.stride === 2) skip = maxPool2d(x, { kernelSize: 2, stride: 2, padding: 0 });
    if (this.outChannels > this.inChannels) skip = padChannels(skip, this.outChannels);
    const narrowed = this.narrow_prelu.forward(this.narrow.forward(x));
    return this.prelu.forward(add(skip, this.pointwise.forward(this.depthwise.forward(narrowed))));
  }
}

class FaceStem extends Module {
  readonly conv: SameConv2d;
  readonly prelu: InstanceType<typeof PReLU>;
  constructor(channels: number) {
    super();
    this.conv = new SameConv2d(3, channels, { kernelSize: 3, stride: 2 });
    this.prelu = new PReLU(channels);
  }
  forward(x: Value): Value {
    return this.prelu.forward(this.conv.forward(x));
  }
}

/** Channels of the model's seven stages, the first at half the input's
 *  size and each next one at half the size before. */
const FACE_STAGES = [16, 32, 64, 128, 128, 128, 128] as const;
/** Blocks that keep the map's size in each stage, after the one that
 *  halves it. */
const FACE_STAGE_BLOCKS = 4;

/** Width and height of the last stage's map, which the conv of each head
 *  covers whole. */
const FACE_FEATURE_SIZE = 2;

/** What the landmark model gives for one crop, each f32. */
export interface FaceLandmarksOutput {
  /** x, y and z of the 478 landmarks, in pixels of the crop,
   *  `[3 · 478, 1, 1]`. z is the depth from the middle of the head, smaller
   *  towards the camera, on the scale of x. */
  landmarks: Value;
  /** How sure the model is that the crop holds a face, before the sigmoid,
   *  `[1, 1, 1]`. */
  presence: Value;
}

/** The landmark model. Input: RGB 0 to 1, `[3, 256, 256]`, the crop of one
 *  face, its eyes level. Needs `shader-f16`. */
export class FaceLandmarksModel extends Module<[Value], FaceLandmarksOutput> {
  readonly stem: FaceStem;
  readonly blocks: nn.ModuleList<FaceBlock>;
  readonly landmarks: InstanceType<typeof Conv2d>;
  readonly presence: InstanceType<typeof Conv2d>;
  constructor(opts: { root?: TgpuRoot } = {}) {
    super();
    this.stem = new FaceStem(FACE_STAGES[0]);
    const blocks: FaceBlock[] = [];
    FACE_STAGES.forEach((channels, stage) => {
      if (stage > 0) blocks.push(new FaceBlock(FACE_STAGES[stage - 1]!, channels, 2));
      for (let i = 0; i < FACE_STAGE_BLOCKS; i++) blocks.push(new FaceBlock(channels, channels, 1));
    });
    this.blocks = new ModuleList(blocks);
    const features = FACE_STAGES[FACE_STAGES.length - 1]!;
    this.landmarks = new Conv2d(features, 3 * FACE_LANDMARK_COUNT, {
      kernelSize: FACE_FEATURE_SIZE,
    });
    this.presence = new Conv2d(features, 1, { kernelSize: FACE_FEATURE_SIZE });
    this.half(opts.root);
  }
  override forward(crop: Value): FaceLandmarksOutput {
    const features = this.blocks.forward(this.stem.forward(toHwc4(crop)));
    return {
      landmarks: toChw(this.landmarks.forward(features), 'f32'),
      presence: toChw(this.presence.forward(features), 'f32'),
    };
  }
}
