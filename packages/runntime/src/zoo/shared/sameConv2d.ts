/** A Conv2d padded as TensorFlow pads, for the models that come from it. */

import { nn, type ConvAct } from '../../core/internal.ts';

/** A Conv2d padded as TensorFlow's SAME does, for odd kernels and an even
 *  input: (kernelSize − 1) / 2 zeros after the image, and as many before it
 *  at stride 1, one fewer at stride 2. */
export class SameConv2d extends nn.Conv2d {
  constructor(
    inChannels: number,
    outChannels: number,
    opts: { kernelSize: number; stride?: number; groups?: number; activation?: ConvAct },
  ) {
    const after = (opts.kernelSize - 1) / 2;
    const before = opts.stride === 2 ? after - 1 : after;
    super(inChannels, outChannels, {
      ...opts,
      padTop: before,
      padBottom: after,
      padLeft: before,
      padRight: after,
    });
  }
}
