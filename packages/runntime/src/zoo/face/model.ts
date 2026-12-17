/** MediaPipe Face Landmarker v1. The detector and mesh use f16 convolutions.
 *  The blendshape mixer reads projected points and runs in f32. */
import {
  add,
  cat,
  clamp,
  matrix,
  maxPool2d,
  mul,
  nn,
  sigmoid,
  slice,
  toChw,
  toHwc4,
  transpose,
  type Value,
} from '../../core/internal.ts';
import { BLENDSHAPE_LANDMARKS, FACE_BLENDSHAPES, LANDMARKS } from './landmarks.ts';

const { Conv2d, LayerNorm, Linear, Module, ModuleList, Parameter, PReLU } = nn;

/** Side of the letterboxed detector input in pixels. */
export const DETECTOR_SIZE = 128;
/** Side of the eye-aligned crop in pixels. */
export const MESH_SIZE = 256;
/** BlazeFace anchors per cell at stride 8. */
export const FINE_PER_CELL = 2;
/** BlazeFace anchors per cell at stride 16. */
export const COARSE_PER_CELL = 6;
/** Box centre and size, then six pairs of keypoint coordinates per anchor. */
export const BOX_COORDS = 16;

/** The residual branch pools at stride two and pads new channels with zeros. */
function residual(x: Value, stride: number, extra: number): Value {
  const skip = stride === 2 ? maxPool2d(x, { kernelSize: 2, stride: 2, padding: 0 }) : x;
  if (!extra) return skip;
  if (extra % 4 === 0 && skip.shape.dims![0]! % 4 === 0) {
    const pad = extra === skip.shape.dims![0] ? skip : slice(skip, 0, 0, extra);
    return cat([skip, mul(pad, 0)], 0);
  }
  // BlazeFace grows by as few as four channels, sometimes across a vec4 boundary.
  const chw = toChw(skip, 'f32');
  return toHwc4(cat([chw, mul(slice(chw, 0, 0, extra), 0)], 0));
}

function depthwise(channels: number, stride: number) {
  return new Conv2d(channels, channels, {
    kernelSize: 3,
    stride,
    groups: channels,
    padTop: 2 - stride,
    padLeft: 2 - stride,
    padBottom: 1,
    padRight: 1,
  });
}

class BlazeBlock extends Module {
  readonly depthwise: nn.Conv2d;
  readonly pointwise: nn.Conv2d;
  constructor(
    input: number,
    output: number,
    private readonly stride: number,
  ) {
    super();
    this.depthwise = depthwise(input, stride);
    this.pointwise = new Conv2d(input, output, { kernelSize: 1 });
  }
  forward(x: Value): Value {
    const skip = residual(x, this.stride, this.pointwise.outChannels - this.pointwise.inChannels);
    return clamp(add(skip, this.pointwise.forward(this.depthwise.forward(x))), 0, Infinity);
  }
}

/** Widths of the stages at strides 2, 4, 8 and 16. The last two feed heads
 *  with two and six anchors per cell, respectively. */
const STAGES = [
  [24, 28],
  [32, 36, 42],
  [48, 56, 64, 72, 80, 88],
  [96, 96, 96, 96, 96],
];

class FaceDetector extends Module<[Value], Value[]> {
  readonly stem = new Conv2d(3, 24, {
    kernelSize: 5,
    stride: 2,
    padTop: 1,
    padLeft: 1,
    padRight: 2,
    padBottom: 2,
    activation: 'relu',
  });
  readonly stages: nn.ModuleList<nn.ModuleList<BlazeBlock>>;
  readonly fineScore = new Conv2d(88, FINE_PER_CELL, { kernelSize: 1 });
  readonly coarseScore = new Conv2d(96, COARSE_PER_CELL, { kernelSize: 1 });
  readonly fineBox = new Conv2d(88, FINE_PER_CELL * BOX_COORDS, { kernelSize: 1 });
  readonly coarseBox = new Conv2d(96, COARSE_PER_CELL * BOX_COORDS, { kernelSize: 1 });

  constructor() {
    super();
    let channels = 24;
    this.stages = new ModuleList(
      STAGES.map(
        (stage, level) =>
          new ModuleList(
            stage.map((out, i) => {
              const block = new BlazeBlock(channels, out, level > 0 && i === 0 ? 2 : 1);
              channels = out;
              return block;
            }),
          ),
      ),
    );
    this.half();
  }
  forward(image: Value): Value[] {
    const [a, b, c, d] = this.stages.items;
    const stem = this.stem.forward(toHwc4(add(mul(image, 2), -1)));
    const fine = c!.forward(b!.forward(a!.forward(stem)));
    const coarse = d!.forward(fine);
    return [
      this.fineScore.forward(fine),
      this.coarseScore.forward(coarse),
      this.fineBox.forward(fine),
      this.coarseBox.forward(coarse),
    ].map((x) => toChw(x, 'f32'));
  }
}

class MeshBlock extends Module {
  readonly reduce: nn.Conv2d;
  readonly prelu: nn.PReLU;
  readonly depthwise: nn.Conv2d;
  readonly expand: nn.Conv2d;
  readonly activation: nn.PReLU;
  constructor(
    input: number,
    output: number,
    private readonly stride: number,
  ) {
    super();
    const hidden = output / 2;
    this.reduce = new Conv2d(input, hidden, { kernelSize: stride, stride });
    this.prelu = new PReLU(hidden);
    this.depthwise = depthwise(hidden, 1);
    this.expand = new Conv2d(hidden, output, { kernelSize: 1 });
    this.activation = new PReLU(output);
  }
  forward(x: Value): Value {
    const skip = residual(x, this.stride, this.expand.outChannels - this.reduce.inChannels);
    const y = this.prelu.forward(this.reduce.forward(x));
    return this.activation.forward(add(skip, this.expand.forward(this.depthwise.forward(y))));
  }
}

/** Channels at each mesh resolution, from the stem to the prediction heads. */
const MESH_WIDTHS = [16, 32, 64, 128, 128, 128, 128] as const;
/** Residual blocks that keep the resolution within each stage. */
const MESH_BLOCKS_PER_STAGE = 4;
const MESH_HEAD_CHANNELS = MESH_WIDTHS[MESH_WIDTHS.length - 1]!;

class FaceMesh extends Module<[Value], Value[]> {
  readonly stem = new Conv2d(3, MESH_WIDTHS[0], {
    kernelSize: 3,
    stride: 2,
    padBottom: 1,
    padRight: 1,
  });
  readonly prelu = new PReLU(MESH_WIDTHS[0]);
  readonly blocks: nn.ModuleList<MeshBlock>;
  readonly presence = new Conv2d(MESH_HEAD_CHANNELS, 1, { kernelSize: 2, stride: 2 });
  readonly points = new Conv2d(MESH_HEAD_CHANNELS, LANDMARKS * 3, { kernelSize: 2, stride: 2 });

  constructor() {
    super();
    const blocks: MeshBlock[] = [];
    let channels: number = MESH_WIDTHS[0];
    for (const width of MESH_WIDTHS) {
      if (blocks.length) blocks.push(new MeshBlock(channels, width, 2));
      channels = width;
      for (let i = 0; i < MESH_BLOCKS_PER_STAGE; i++) blocks.push(new MeshBlock(width, width, 1));
    }
    this.blocks = new ModuleList(blocks);
    this.half();
  }
  forward(crop: Value): Value[] {
    const x = this.blocks.forward(this.prelu.forward(this.stem.forward(toHwc4(crop))));
    return [toChw(this.points.forward(x), 'f32'), sigmoid(toChw(this.presence.forward(x), 'f32'))];
  }
}

/** The blendshape graph stores the LayerNorm epsilon of 1e-6 in f16. */
const MIXER_EPSILON = 1.0132789611816406e-6;

/** The mixer prepends one learned token to the projected landmarks. */
const PROJECTED_TOKENS = 96;
/** Features per token in the blendshape checkpoint. */
const FEATURES = 64;
/** Both projections expand fourfold, excluding the learned token. */
const EXPANSION = 4;
/** Four pairs of token and feature mixing blocks. */
const MIXER_BLOCKS = 8;

/** Alternate mixing tokens and mixing features within each token. */
class MixerBlock extends Module {
  readonly norm = new LayerNorm(FEATURES, MIXER_EPSILON);
  readonly up: nn.Linear;
  readonly down: nn.Linear;
  constructor(private readonly tokens: boolean) {
    super();
    const width = tokens ? PROJECTED_TOKENS + 1 : FEATURES;
    const hidden = EXPANSION * (tokens ? PROJECTED_TOKENS : FEATURES);
    this.up = new Linear(width, hidden);
    this.down = new Linear(hidden, width);
  }
  forward(x: Value): Value {
    const y = this.norm.forward(x);
    const z = this.down.forward(
      clamp(this.up.forward(this.tokens ? transpose(y) : y), 0, Infinity),
    );
    return add(x, this.tokens ? transpose(z) : z);
  }
}

class Blendshapes extends Module {
  readonly token = new Parameter(matrix(1, FEATURES));
  readonly points = new Linear(BLENDSHAPE_LANDMARKS.length, PROJECTED_TOKENS);
  readonly features = new Linear(2, FEATURES);
  readonly blocks = new ModuleList(
    Array.from({ length: MIXER_BLOCKS }, (_, i) => new MixerBlock(i % 2 === 0)),
  );
  readonly scores = new Linear(FEATURES, FACE_BLENDSHAPES.length);
  forward(x: Value): Value {
    const features = this.features.forward(transpose(this.points.forward(transpose(x))));
    const tokens = this.blocks.forward(cat([this.token.value, features], 0));
    return sigmoid(this.scores.forward(slice(tokens, 0, 0, 1)));
  }
}

/** The three networks in one face tracking checkpoint. */
export class FaceModel extends Module<never[], never> {
  readonly detector = new FaceDetector();
  readonly landmarks = new FaceMesh();
  readonly blendshapes = new Blendshapes();
}
