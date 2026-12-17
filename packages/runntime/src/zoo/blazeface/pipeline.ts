/** The CPU side of BlazeFace: the detector's input, its levels and the
 *  landmarks it gives for a face. The constants are those of MediaPipe's
 *  face detector graph for the short-range model. */

import type { SsdLevel } from '../shared/ssd.ts';

/** Width and height of the detector's input, in pixels. */
export const FACE_INPUT_SIZE = 128;

/** The detector's two output levels: the stride of each, in input pixels,
 *  and how many anchors sit on each of its cells. MediaPipe lists four
 *  layers of 2 anchors, at strides 8, 16, 16 and 16: the last three share
 *  their cells. */
export const FACE_LEVELS = [
  { stride: 8, anchorsPerCell: 2 },
  { stride: 16, anchorsPerCell: 6 },
] as const satisfies readonly SsdLevel[];

/** The 6 face landmarks, in the model's order. Right and left are the
 *  person's own. A tragion is the notch of the ear, above the small flap in
 *  front of the ear canal. */
export const FACE_LANDMARKS = [
  'rightEye',
  'leftEye',
  'noseTip',
  'mouthCenter',
  'rightEarTragion',
  'leftEarTragion',
] as const;
/** The name of one of the 6 face landmarks. */
export type FaceLandmark = (typeof FACE_LANDMARKS)[number];

/** Values per anchor: a box as centre x, centre y, width, height, then the
 *  landmarks as x, y. */
export const FACE_VALUES = 4 + 2 * FACE_LANDMARKS.length;
