/** The two networks of MediaPipe Hands: the palm detector, which finds
 *  hands in a whole image, and the landmark model, which reads 21 landmarks
 *  from the crop of one hand. Module and parameter field names are the keys
 *  of the checkpoint and cannot be renamed. */

import type { TgpuRoot } from 'typegpu';
import {
  add,
  astype,
  avgPool2d,
  cat,
  derive,
  maxPool2d,
  mul,
  nn,
  reshape,
  resizeBilinear2d,
  sigmoid,
  toChw,
  toHwc4,
  type ConvAct,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import { HAND_LANDMARKS, PALM_LEVELS, PALM_VALUES } from './pipeline.ts';

const { Conv2d, Linear, Module, ModuleList, PReLU } = nn;

/** A Conv2d padded as TensorFlow's SAME does, for odd kernels and an even
 *  input. At stride 1 that is torch's symmetric padding. At stride 2
 *  TensorFlow pads one pixel less before the image than after it, which
 *  torch's padding cannot say: the kernel gets a row and a column of zeros
 *  in front at load, and runs one tap larger. */
class SameConv2d extends Conv2d {
  private readonly taps: number;
  constructor(
    inChannels: number,
    outChannels: number,
    opts: { kernelSize: number; stride?: number; groups?: number; activation?: ConvAct },
  ) {
    const { kernelSize, stride = 1 } = opts;
    super(inChannels, outChannels, {
      ...opts,
      kernelSize: stride === 2 ? kernelSize + 1 : kernelSize,
      padding: (kernelSize - 1) / 2,
    });
    this.taps = kernelSize;
  }
  override transformStateDict(sd: LazyStateDict, prefix: string): void {
    const name = `${prefix}.weight`;
    const weight = sd.tensors.get(name);
    if (!weight || this.opts.stride !== 2) return;
    const [out, channels] = weight.shape as [number, number];
    const taps = this.taps;
    const padded = taps + 1;
    sd.tensors.set(
      name,
      derive([out, channels, padded, padded], [weight], ([values]) => {
        const grown = new Float32Array(out * channels * padded * padded);
        for (let kernel = 0; kernel < out * channels; kernel++) {
          for (let row = 0; row < taps; row++) {
            for (let column = 0; column < taps; column++) {
              grown[(kernel * padded + row + 1) * padded + column + 1] =
                values[(kernel * taps + row) * taps + column]!;
            }
          }
        }
        return grown;
      }),
    );
  }
}

/** The palm detector's block: a 5×5 depthwise conv and a 1×1 conv, added to
 *  the input, then PReLU. At stride 2 the input is max-pooled for the sum,
 *  and where the channels double the new ones start from zero. */
class PalmBlock extends Module {
  readonly depthwise: SameConv2d;
  readonly pointwise: InstanceType<typeof Conv2d>;
  readonly prelu: InstanceType<typeof PReLU>;
  constructor(
    private readonly inChannels: number,
    private readonly outChannels: number,
    private readonly stride: number,
  ) {
    super();
    this.depthwise = new SameConv2d(inChannels, inChannels, {
      kernelSize: 5,
      stride,
      groups: inChannels,
    });
    this.pointwise = new Conv2d(inChannels, outChannels, { kernelSize: 1 });
    this.prelu = new PReLU(outChannels);
  }
  forward(x: Value): Value {
    let skip = x;
    if (this.stride === 2) skip = maxPool2d(x, { kernelSize: 2, stride: 2, padding: 0 });
    if (this.outChannels === 2 * this.inChannels) skip = cat([skip, mul(skip, 0)], 0);
    return this.prelu.forward(add(skip, this.pointwise.forward(this.depthwise.forward(x))));
  }
}

/** One step up the palm detector's feature pyramid: the coarser map at
 *  twice the size, through a 1×1 conv, added to the backbone's map of that
 *  size, then two blocks. */
class PalmUpStep extends Module<[Value, Value], Value> {
  readonly conv: InstanceType<typeof Conv2d>;
  readonly prelu: InstanceType<typeof PReLU>;
  readonly blocks: nn.ModuleList<PalmBlock>;
  constructor(inChannels: number, outChannels: number) {
    super();
    this.conv = new Conv2d(inChannels, outChannels, { kernelSize: 1 });
    this.prelu = new PReLU(outChannels);
    this.blocks = new ModuleList([
      new PalmBlock(outChannels, outChannels, 1),
      new PalmBlock(outChannels, outChannels, 1),
    ]);
  }
  forward(coarse: Value, skip: Value): Value {
    const [, height, width] = skip.shape.dims as [number, number, number];
    const up = resizeBilinear2d(coarse, { outH: height, outW: width, mode: 'halfPixel' });
    return this.blocks.forward(add(skip, this.prelu.forward(this.conv.forward(up))));
  }
}

/** The two 1×1 convs that read one level's anchors: a raw score and
 *  PALM_VALUES box values for each anchor of a cell. */
class PalmHead extends Module<[Value], { score: Value; box: Value }> {
  readonly score: InstanceType<typeof Conv2d>;
  readonly box: InstanceType<typeof Conv2d>;
  constructor(channels: number, anchorsPerCell: number) {
    super();
    this.score = new Conv2d(channels, anchorsPerCell, { kernelSize: 1 });
    this.box = new Conv2d(channels, anchorsPerCell * PALM_VALUES, { kernelSize: 1 });
  }
  forward(x: Value): { score: Value; box: Value } {
    return {
      score: toChw(this.score.forward(x), 'f32'),
      box: toChw(this.box.forward(x), 'f32'),
    };
  }
}

/** Channels of the palm detector's five backbone stages, the first at half
 *  the input's size and each next one at half the size before. */
const PALM_STAGES = [32, 64, 128, 256, 256] as const;
const PALM_STAGE_BLOCKS = 4;

/** The palm detector. Input: RGB 0 to 1, `[3, 192, 192]`. Output: for each
 *  of PALM_LEVELS, the scores `[anchors, cells, cells]` and the boxes
 *  `[anchors · PALM_VALUES, cells, cells]`, f32. */
export class PalmDetectorModel extends Module<[Value], { score: Value; box: Value }[]> {
  readonly stem: PalmStem;
  readonly blocks: nn.ModuleList<PalmBlock>;
  readonly up: nn.ModuleList<PalmUpStep>;
  readonly heads: nn.ModuleList<PalmHead>;
  constructor(opts: { root?: TgpuRoot } = {}) {
    super();
    this.stem = new PalmStem(PALM_STAGES[0]);
    const blocks: PalmBlock[] = [];
    PALM_STAGES.forEach((channels, stage) => {
      if (stage > 0) blocks.push(new PalmBlock(PALM_STAGES[stage - 1]!, channels, 2));
      for (let i = 0; i < PALM_STAGE_BLOCKS; i++) blocks.push(new PalmBlock(channels, channels, 1));
    });
    this.blocks = new ModuleList(blocks);
    this.up = new ModuleList([new PalmUpStep(256, 128), new PalmUpStep(256, 256)]);
    this.heads = new ModuleList([
      new PalmHead(128, PALM_LEVELS[0].anchorsPerCell),
      new PalmHead(256, PALM_LEVELS[1].anchorsPerCell),
    ]);
    this.half(opts.root);
  }
  override forward(image: Value): { score: Value; box: Value }[] {
    let x = this.stem.forward(toHwc4(image));
    // The maps the pyramid adds back in: the last of stages 2 and 3
    const stageEnds: Value[] = [];
    this.blocks.items.forEach((block, i) => {
      x = block.forward(x);
      if ((i + 1) % (PALM_STAGE_BLOCKS + 1) === PALM_STAGE_BLOCKS) stageEnds.push(x);
    });
    const coarse = this.up.items[1]!.forward(x, stageEnds[3]!);
    const fine = this.up.items[0]!.forward(coarse, stageEnds[2]!);
    return [this.heads.items[0]!.forward(fine), this.heads.items[1]!.forward(coarse)];
  }
}

class PalmStem extends Module {
  readonly conv: SameConv2d;
  readonly prelu: InstanceType<typeof PReLU>;
  constructor(channels: number) {
    super();
    this.conv = new SameConv2d(3, channels, { kernelSize: 5, stride: 2 });
    this.prelu = new PReLU(channels);
  }
  forward(x: Value): Value {
    return this.prelu.forward(this.conv.forward(x));
  }
}

/** The landmark model's block: a 1×1 conv that widens, a depthwise conv and
 *  a 1×1 conv that narrows, the first two with ReLU6. Added to the input
 *  where the shape stays. The first block of the model has no widening. */
class InvertedResidual extends Module {
  readonly expand?: InstanceType<typeof Conv2d>;
  readonly depthwise: SameConv2d;
  readonly project: InstanceType<typeof Conv2d>;
  private readonly residual: boolean;
  constructor(
    inChannels: number,
    block: { expanded: number; kernelSize: number; stride: number; outChannels: number },
  ) {
    super();
    const { expanded, kernelSize, stride, outChannels } = block;
    if (expanded !== inChannels) {
      this.expand = new Conv2d(inChannels, expanded, { kernelSize: 1, activation: 'relu6' });
    }
    this.depthwise = new SameConv2d(expanded, expanded, {
      kernelSize,
      stride,
      groups: expanded,
      activation: 'relu6',
    });
    this.project = new Conv2d(expanded, outChannels, { kernelSize: 1 });
    this.residual = stride === 1 && inChannels === outChannels;
  }
  forward(x: Value): Value {
    const wide = this.expand ? this.expand.forward(x) : x;
    const out = this.project.forward(this.depthwise.forward(wide));
    return this.residual ? add(out, x) : out;
  }
}

const HAND_STEM_CHANNELS = 24;

/** The landmark model's blocks, in order. */
const HAND_BLOCKS = [
  { expanded: 24, kernelSize: 3, stride: 1, outChannels: 16 },
  { expanded: 64, kernelSize: 3, stride: 2, outChannels: 24 },
  { expanded: 144, kernelSize: 3, stride: 1, outChannels: 24 },
  { expanded: 144, kernelSize: 5, stride: 2, outChannels: 40 },
  { expanded: 240, kernelSize: 5, stride: 1, outChannels: 40 },
  { expanded: 240, kernelSize: 3, stride: 2, outChannels: 80 },
  { expanded: 480, kernelSize: 3, stride: 1, outChannels: 80 },
  { expanded: 480, kernelSize: 3, stride: 1, outChannels: 80 },
  { expanded: 480, kernelSize: 5, stride: 1, outChannels: 112 },
  { expanded: 672, kernelSize: 5, stride: 1, outChannels: 112 },
  { expanded: 672, kernelSize: 5, stride: 1, outChannels: 112 },
  { expanded: 672, kernelSize: 5, stride: 2, outChannels: 192 },
  { expanded: 1152, kernelSize: 5, stride: 1, outChannels: 192 },
  { expanded: 1152, kernelSize: 5, stride: 1, outChannels: 192 },
  { expanded: 1152, kernelSize: 5, stride: 1, outChannels: 192 },
] as const;

/** Channels of the map the heads read, and its width and height. */
const HAND_FEATURES = 1152;
const HAND_FEATURE_SIZE = 7;

class HandStem extends Module {
  readonly conv: SameConv2d;
  constructor() {
    super();
    this.conv = new SameConv2d(3, HAND_STEM_CHANNELS, {
      kernelSize: 3,
      stride: 2,
      activation: 'relu6',
    });
  }
  forward(x: Value): Value {
    return this.conv.forward(x);
  }
}

class HandTail extends Module {
  readonly expand: InstanceType<typeof Conv2d>;
  readonly depthwise: SameConv2d;
  constructor(inChannels: number) {
    super();
    this.expand = new Conv2d(inChannels, HAND_FEATURES, { kernelSize: 1, activation: 'relu6' });
    this.depthwise = new SameConv2d(HAND_FEATURES, HAND_FEATURES, {
      kernelSize: 3,
      groups: HAND_FEATURES,
      activation: 'relu6',
    });
  }
  forward(x: Value): Value {
    return this.depthwise.forward(this.expand.forward(x));
  }
}

/** What the landmark model gives for one crop, each f32 `[1, n]`. */
export interface HandLandmarksOutput {
  /** x, y and z of the 21 landmarks, in pixels of the crop. z is the depth
   *  from the wrist, smaller towards the camera. Over LANDMARK_DEPTH_SCALE
   *  it is on the scale of x. */
  landmarks: Value;
  /** How sure the model is that the crop holds a hand, 0 to 1. */
  presence: Value;
  /** 0 to 1: towards 1 for a right hand, as seen in a mirrored picture. */
  handedness: Value;
  /** x, y and z of the 21 landmarks in metres, from the hand's middle. */
  worldLandmarks: Value;
}

/** The landmark model. Input: RGB 0 to 1, `[3, 224, 224]`, the crop of one
 *  hand, fingers up. */
export class HandLandmarksModel extends Module<[Value], HandLandmarksOutput> {
  readonly stem: HandStem;
  readonly blocks: nn.ModuleList<InvertedResidual>;
  readonly tail: HandTail;
  readonly landmarks: InstanceType<typeof Linear>;
  readonly presence: InstanceType<typeof Linear>;
  readonly handedness: InstanceType<typeof Linear>;
  readonly world_landmarks: InstanceType<typeof Linear>;
  constructor(opts: { root?: TgpuRoot } = {}) {
    super();
    this.stem = new HandStem();
    let channels: number = HAND_STEM_CHANNELS;
    this.blocks = new ModuleList(
      HAND_BLOCKS.map((block) => {
        const made = new InvertedResidual(channels, block);
        channels = block.outChannels;
        return made;
      }),
    );
    this.tail = new HandTail(channels);
    const values = 3 * HAND_LANDMARKS.length;
    this.landmarks = new Linear(HAND_FEATURES, values);
    this.presence = new Linear(HAND_FEATURES, 1);
    this.handedness = new Linear(HAND_FEATURES, 1);
    this.world_landmarks = new Linear(HAND_FEATURES, values);
    this.half(opts.root);
  }
  override forward(crop: Value): HandLandmarksOutput {
    const map = this.tail.forward(this.blocks.forward(this.stem.forward(toHwc4(crop))));
    const pooled = avgPool2d(map, { kernelSize: HAND_FEATURE_SIZE });
    const features = reshape(toChw(pooled, 'f16'), [1, HAND_FEATURES]);
    const read = (head: InstanceType<typeof Linear>) => astype(head.forward(features), 'f32');
    return {
      landmarks: read(this.landmarks),
      presence: astype(sigmoid(this.presence.forward(features)), 'f32'),
      handedness: astype(sigmoid(this.handedness.forward(features)), 'f32'),
      worldLandmarks: read(this.world_landmarks),
    };
  }
}

/** Both networks as one checkpoint stores them: the palm detector under
 *  `palm.`, the landmark network under `landmarks.`. */
export class HandsModel extends Module<never[], never> {
  readonly palm: PalmDetectorModel;
  readonly landmarks: HandLandmarksModel;
  constructor(opts: { root?: TgpuRoot } = {}) {
    super();
    this.palm = new PalmDetectorModel(opts);
    this.landmarks = new HandLandmarksModel(opts);
  }
}
