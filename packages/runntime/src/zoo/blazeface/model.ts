/** BlazeFace, MediaPipe's short-range face detector: finds faces in a whole
 *  image. Module and parameter field names are the keys of the checkpoint
 *  and cannot be renamed. */

import type { TgpuRoot } from 'typegpu';
import { add, clamp, maxPool2d, nn, padChannels, toHwc4, type Value } from '../../core/internal.ts';
import { SameConv2d } from '../shared/sameConv2d.ts';
import { SsdHead } from '../shared/ssdHead.ts';
import { FACE_LEVELS, FACE_VALUES } from './pipeline.ts';

const { Conv2d, Module, ModuleList } = nn;

/** The detector's block: a 3×3 depthwise conv and a 1×1 conv, added to the
 *  input, then ReLU. At stride 2 the input is max-pooled for the sum, and
 *  where the channels grow the new ones start from zero. */
class FaceBlock extends Module {
  readonly depthwise: SameConv2d;
  readonly pointwise: InstanceType<typeof Conv2d>;
  constructor(
    private readonly inChannels: number,
    private readonly outChannels: number,
    private readonly stride: number,
  ) {
    super();
    this.depthwise = new SameConv2d(inChannels, inChannels, {
      kernelSize: 3,
      stride,
      groups: inChannels,
    });
    this.pointwise = new Conv2d(inChannels, outChannels, { kernelSize: 1 });
  }
  forward(x: Value): Value {
    let skip = x;
    if (this.stride === 2) skip = maxPool2d(x, { kernelSize: 2, stride: 2, padding: 0 });
    if (this.outChannels > this.inChannels) skip = padChannels(skip, this.outChannels);
    return clamp(add(skip, this.pointwise.forward(this.depthwise.forward(x))), 0, Infinity);
  }
}

/** The detector's first conv: 5×5 at stride 2, then ReLU. */
class FaceStem extends Module {
  readonly conv: SameConv2d;
  constructor(channels: number) {
    super();
    this.conv = new SameConv2d(3, channels, { kernelSize: 5, stride: 2, activation: 'relu' });
  }
  forward(x: Value): Value {
    return this.conv.forward(x);
  }
}

/** Channels the first conv gives, at half the input's size. */
const FACE_STEM_CHANNELS = 24;

/** The detector's blocks, in order. */
const FACE_BLOCKS = [
  { outChannels: 24, stride: 1 },
  { outChannels: 28, stride: 1 },
  { outChannels: 32, stride: 2 },
  { outChannels: 36, stride: 1 },
  { outChannels: 42, stride: 1 },
  { outChannels: 48, stride: 2 },
  { outChannels: 56, stride: 1 },
  { outChannels: 64, stride: 1 },
  { outChannels: 72, stride: 1 },
  { outChannels: 80, stride: 1 },
  { outChannels: 88, stride: 1 },
  { outChannels: 96, stride: 2 },
  { outChannels: 96, stride: 1 },
  { outChannels: 96, stride: 1 },
  { outChannels: 96, stride: 1 },
  { outChannels: 96, stride: 1 },
] as const;

/** The block whose map the head of the first level reads: the last one at
 *  an eighth of the input's size. The head of the second level reads the
 *  last block's. */
const FIRST_LEVEL_BLOCK = 10;

/** The detector. Input: RGB −1 to 1, `[3, 128, 128]`. Output: for each of
 *  FACE_LEVELS, the scores `[anchors, cells, cells]` and the boxes
 *  `[anchors · FACE_VALUES, cells, cells]`, f32. */
export class BlazeFaceModel extends Module<[Value], { score: Value; box: Value }[]> {
  readonly stem: FaceStem;
  readonly blocks: nn.ModuleList<FaceBlock>;
  readonly heads: nn.ModuleList<SsdHead>;
  constructor(opts: { root?: TgpuRoot } = {}) {
    super();
    this.stem = new FaceStem(FACE_STEM_CHANNELS);
    let channels: number = FACE_STEM_CHANNELS;
    this.blocks = new ModuleList(
      FACE_BLOCKS.map(({ outChannels, stride }) => {
        const block = new FaceBlock(channels, outChannels, stride);
        channels = outChannels;
        return block;
      }),
    );
    this.heads = new ModuleList([
      new SsdHead(
        FACE_BLOCKS[FIRST_LEVEL_BLOCK].outChannels,
        FACE_LEVELS[0].anchorsPerCell,
        FACE_VALUES,
      ),
      new SsdHead(channels, FACE_LEVELS[1].anchorsPerCell, FACE_VALUES),
    ]);
    this.half(opts.root);
  }
  override forward(image: Value): { score: Value; box: Value }[] {
    let x = this.stem.forward(toHwc4(image));
    let fine = x;
    this.blocks.items.forEach((block, i) => {
      x = block.forward(x);
      if (i === FIRST_LEVEL_BLOCK) fine = x;
    });
    return [this.heads.items[0]!.forward(fine), this.heads.items[1]!.forward(x)];
  }
}
