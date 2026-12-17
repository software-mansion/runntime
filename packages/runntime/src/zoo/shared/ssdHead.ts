/** The head of MediaPipe's SSD detectors, the palm detector and BlazeFace:
 *  what reads one level's anchors off a feature map. Parameter field names
 *  are the keys of the checkpoints and cannot be renamed. */

import { nn, toChw, type Value } from '../../core/internal.ts';

const { Conv2d, Module } = nn;

/** The two 1×1 convs that read one level's anchors: a raw score and
 *  `values` box values for each anchor of a cell. Output: the scores
 *  `[anchors, cells, cells]` and the boxes `[anchors · values, cells,
 *  cells]`, f32. */
export class SsdHead extends Module<[Value], { score: Value; box: Value }> {
  readonly score: InstanceType<typeof Conv2d>;
  readonly box: InstanceType<typeof Conv2d>;
  constructor(channels: number, anchorsPerCell: number, values: number) {
    super();
    this.score = new Conv2d(channels, anchorsPerCell, { kernelSize: 1 });
    this.box = new Conv2d(channels, anchorsPerCell * values, { kernelSize: 1 });
  }
  forward(x: Value): { score: Value; box: Value } {
    return {
      score: toChw(this.score.forward(x), 'f32'),
      box: toChw(this.box.forward(x), 'f32'),
    };
  }
}
