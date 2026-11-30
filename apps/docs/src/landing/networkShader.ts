/** The landing page hero: a convolutional network looking at an abstract image, drawn as
 *  a stack of feature maps in perspective and ray-traced in one fragment shader.
 *  The canvas is fixed behind the whole page; scrolling moves the camera deeper. */

import tgpu, { common, d, std, type TgpuRoot } from 'typegpu';
import { runCanvasLoop } from './canvasLoop';
import { hash21, hash21Cpu, sq, valueNoise } from './noise';

/** World distance between two feature maps along the network axis. */
const LAYER_GAP = 1.5;
/** Half width and half height of each feature map, in world units, front to back:
 *  the input image, then three conv layers (edges; conv then pool; deep), then
 *  the output vector the classifier reads off the deep layer. */
const HALF_SIZES = [
  [1, 1],
  [0.86, 0.86],
  [0.72, 0.72],
  [0.58, 0.58],
  [0.14, 0.62],
] as const;
/** Half size of the receptive-field window on maps 0 to 2, as a fraction of
 *  one channel. On a map split into channels the window repeats in every one:
 *  a conv reads the same place in every input channel. */
const WINDOW_HALF = [0.22, 0.3, 0.4] as const;
/** Maps 1 to 3 are split into this many channels per side, side by side. */
const EDGE_TILES = 2;
const POOLED_TILES = 3;
const DEEP_TILES = 4;
/** A conv unit writes the same place in every output channel. The lines into
 *  maps 2 and 3 go to it in one channel; the rest light up with the pass. */
const POOLED_TARGET = 4;
const DEEP_TARGET = 5;
/** The classifier head between the deep map and the output vector: a box,
 *  its half size in world units. It reads the whole deep map and writes the logits. */
const HEAD_HALF = [0.2, 0.2, 0.22] as const;
/** Units per side of one channel on maps 1 to 3. */
const EDGE_CELLS = 56;
const POOLED_CELLS = 13;
const DEEP_CELLS = 7;
/** Where each map starts in the features buffer: channel by channel, row by row. */
const EDGE_START = 0;
const POOLED_START = EDGE_START + EDGE_TILES ** 2 * EDGE_CELLS ** 2;
const DEEP_START = POOLED_START + POOLED_TILES ** 2 * POOLED_CELLS ** 2;
const FEATURE_COUNT = DEEP_START + DEEP_TILES ** 2 * DEEP_CELLS ** 2;
/** A channel's content spans 1 / CHANNEL_SCALE of its cell, so channels have a gap between them. */
const CHANNEL_SCALE = 1.1;
/** Faint filaments per gap that carry the background activity. */
const FILAMENTS = 9;
/** Pixel widths around a gap the slab test keeps, so no line or pulse halo is cut. */
const GAP_MARGIN_PIXELS = 6;
/** Nodes in the output vector, and the one that wins, counted from the top. */
const OUTPUT_NODES = 7;
const OUTPUT_WINNER = 2;
/** Seconds per forward pass: the wave crosses every gap, then rests. */
const PASS_SECONDS = 5.2;
/** A frozen moment for reduced motion: the pass mid-way through the network. */
const STILL_TIME = 2.1;
/** How many distinct wipe and streak patterns cycle. Time-derived hash seeds
 *  wrap at these counts so they stay small: a seed that grows with time loses
 *  its fraction in f32 after a minute or so, and the flicker freezes. */
const WIPE_FRAMES = 64;
const STREAK_FRAMES = 64;
/** Gray levels the ordered dither quantizes to, black included. */
const DITHER_LEVELS = 6;
/** Canvas pixels per CSS pixel: the dither cells show at 2 CSS px, or at 1
 *  on a canvas of at most `FINE_AREA` CSS px, like a phone's, where 2 px cells
 *  look coarse. A whole number of CSS px per cell keeps the cells even. */
const COARSE_SCALE = 0.5;
const FINE_SCALE = 1;
const FINE_AREA = 480_000;

/** Canvas pixels per CSS pixel for a canvas `width`×`height` CSS px. */
function renderScale(width: number, height: number): number {
  return width * height <= FINE_AREA ? FINE_SCALE : COARSE_SCALE;
}
/** Frames averaged per frame-rate check, and the average frame time above
 *  which a fine canvas drops to the coarse scale for good. */
const SLOW_CHECK_FRAMES = 90;
const SLOW_FRAME_SECONDS = 1 / 45;
/** Focal length of the camera, in halves of the screen's short side. */
const FOCAL = 2.6;

const outputHalf = HALF_SIZES[4][1];
/** Nodes the output vector opens into, one per zoo task, and their grid spacing in world units. */
const CONSTELLATION_NODES = 9;
const CONSTELLATION_PITCH = 0.42;
/** Depth of the output vector, in world units. */
const OUTPUT_Z = 4 * LAYER_GAP;
/** The winning output node's center, as a fraction of the output map's half height. */
const WINNER_Y =
  (-outputHalf + (OUTPUT_NODES - OUTPUT_WINNER - 0.5) * ((2 * outputHalf) / OUTPUT_NODES)) /
  outputHalf;

const Params = d.struct({
  resolution: d.vec2f,
  time: d.f32,
  /** The receptive field's center on the input image, each axis in [-1, 1]. */
  focus: d.vec2f,
  eye: d.vec3f,
  lookAt: d.vec3f,
  /** Moves the stack across the screen so the copy has room, in halves of the short side. */
  shift: d.vec2f,
  /** Scales the picture around the shift: below 1 the stack draws smaller. */
  zoom: d.f32,
  /** Where the forward pass is, in gaps crossed, -0.2 to 5.2. */
  wave: d.f32,
  /** Seconds of filament travel; runs faster where the story speeds the pulses up. */
  pulseTime: d.f32,
  /** How far the output vector has opened into the constellation, 0 to 1. */
  spread: d.f32,
  /** A dithered white wipe as the camera crosses a map, 0 to 1. */
  flash: d.f32,
  /** Motion streaks from scroll speed, 0 to 1. */
  streak: d.f32,
  /** How far the whole picture is dimmed, 0 to 1. */
  dim: d.f32,
  /** Opacity of the map panels, so the camera can see down the stack. */
  mapOpacity: d.f32,
});

const layout = tgpu.bindGroupLayout({ params: { uniform: Params } });
/** Every unit of maps 1 to 3, computed once a frame instead of per pixel. */
const featuresLayout = tgpu.bindGroupLayout({
  features: { storage: d.arrayOf(d.f32), access: 'readonly' },
});
const featuresWriteLayout = tgpu.bindGroupLayout({
  features: { storage: d.arrayOf(d.f32), access: 'mutable' },
});

/** The input image: soft blobs filled with an interference pattern, a ring and
 *  a few wave lines on a dark ground. `drift` moves the shapes slowly. `q`
 *  spans [-1, 1], y up. */
const inputImage = tgpu.fn(
  [d.vec2f, d.vec2f],
  d.f32,
)((q, drift) => {
  'use gpu';
  // Three metaballs merge into one organic shape with a crisp edge.
  const c0 = d.vec2f(-0.35, 0.2) + drift * 0.18;
  const c1 = d.vec2f(0.3, -0.15) - drift * d.vec2f(0.14, 0.2);
  const c2 = d.vec2f(0.15, 0.45) + d.vec2f(drift.y, -drift.x) * 0.16;
  const field =
    0.13 / std.max(std.dot(q - c0, q - c0), 1e-3) +
    0.1 / std.max(std.dot(q - c1, q - c1), 1e-3) +
    0.05 / std.max(std.dot(q - c2, q - c2), 1e-3);
  const blob = std.smoothstep(0.95, 1.05, field);
  const rim = std.exp(-sq((field - 1) * 9));

  // Two ring sources beat against each other inside the blob.
  const waveA = std.sin(std.length(q - d.vec2f(-0.8, -0.6)) * 34);
  const waveB = std.sin(std.length(q - d.vec2f(0.9, 0.7)) * 31);
  const moire = 0.5 + 0.5 * waveA * waveB;
  const fill = 0.38 + 0.6 * moire * std.smoothstep(1, 2.4, field);

  const ringCenter = d.vec2f(0.5, 0.48) - drift * 0.1;
  const ring = 1 - std.smoothstep(0.012, 0.026, std.abs(std.length(q - ringCenter) - 0.22));
  const lineY = q.y + 0.55 + 0.12 * std.sin(q.x * 4.2 + drift.x * 2);
  const lines = std.exp(-sq(lineY * 38)) + std.exp(-sq((lineY - 0.12) * 38)) * 0.6;
  const ground = 0.06 + 0.05 * valueNoise(q * 5 + drift);

  let value = std.mix(ground + lines * 0.55, fill, blob) + rim * 0.35;
  value = std.max(value, ring * 0.9);
  return std.clamp(value, 0, 1);
});

/** The gradient of the input image, by central differences `spacing` apart. */
const imageGradient = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32],
  d.vec2f,
)((q, drift, spacing) => {
  'use gpu';
  const right = d.vec2f(spacing, 0);
  const up = d.vec2f(0, spacing);
  const dx = inputImage(q + right, drift) - inputImage(q - right, drift);
  const dy = inputImage(q + up, drift) - inputImage(q - up, drift);
  return d.vec2f(dx, dy) / (2 * spacing);
});

/** Splits a map into `tiles`×`tiles` channels. Returns the position inside the
 *  channel in [-1, 1] (xy), the channel index (z) and whether it is inside (w). */
const channelTile = tgpu.fn(
  [d.vec2f, d.f32],
  d.vec4f,
)((q, tiles) => {
  'use gpu';
  const u = (q * 0.5 + 0.5) * tiles;
  const cell = std.floor(u);
  const inner = (std.fract(u) * 2 - 1) * CHANNEL_SCALE;
  const inside = std.step(std.max(std.abs(inner.x), std.abs(inner.y)), 1);
  return d.vec4f(inner, cell.x + cell.y * tiles, inside);
});

/** The inverse of `channelTile`: the map-relative point at `inner`, a position
 *  inside channel `index` of a map split into `tiles`×`tiles` channels. */
const tilePoint = tgpu.fn(
  [d.vec2f, d.f32, d.f32],
  d.vec2f,
)((inner, index, tiles) => {
  'use gpu';
  const cell = d.vec2f(index % tiles, std.floor(index / tiles));
  return ((cell + (inner / CHANNEL_SCALE) * 0.5 + 0.5) / tiles) * 2 - 1;
});

/** The response of a unit at `center` on the image to an oriented filter at
 *  `angle`, its gradient taken `spacing` apart. */
const orientedResponse = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32, d.f32],
  d.f32,
)((center, drift, angle, spacing) => {
  'use gpu';
  const gradient = imageGradient(center, drift, spacing);
  return std.dot(gradient, d.vec2f(std.cos(angle), std.sin(angle)));
});

/** The center on the image of unit `cell` in a channel `cells` units wide. */
const cellCenter = tgpu.fn(
  [d.vec2f, d.f32],
  d.vec2f,
)((cell, cells) => {
  'use gpu';
  return ((cell + 0.5) / cells) * 2 - 1;
});

/** Unit `index` of the features buffer, from what the image shows now:
 *  - map 1: four oriented edge filters, one per channel;
 *  - map 2: nine rectified orientations, coarser after pooling;
 *  - map 3: sixteen deep channels where few units respond, most near the focus. */
const featureValue = tgpu.fn(
  [d.u32, d.vec2f, d.vec2f],
  d.f32,
)((index, drift, focus) => {
  'use gpu';
  if (index < POOLED_START) {
    const area = d.u32(EDGE_CELLS * EDGE_CELLS);
    const channel = d.f32(std.intdiv(index, area));
    const inChannel = index % area;
    const cell = d.vec2f(d.f32(inChannel % EDGE_CELLS), d.f32(std.intdiv(inChannel, EDGE_CELLS)));
    const angle = channel * (Math.PI / 4);
    const response = orientedResponse(cellCenter(cell, EDGE_CELLS), drift, angle, 0.025);
    return std.min(std.abs(response) * 0.16, 1);
  }
  if (index < DEEP_START) {
    const area = d.u32(POOLED_CELLS * POOLED_CELLS);
    const local = index - POOLED_START;
    const channel = d.f32(std.intdiv(local, area));
    const inChannel = local % area;
    const cell = d.vec2f(
      d.f32(inChannel % POOLED_CELLS),
      d.f32(std.intdiv(inChannel, POOLED_CELLS)),
    );
    const angle = channel * ((2 * Math.PI) / 9);
    const response = orientedResponse(cellCenter(cell, POOLED_CELLS), drift, angle, 0.07);
    return std.min(std.max(response, 0) * 0.7, 1);
  }
  const area = d.u32(DEEP_CELLS * DEEP_CELLS);
  const local = index - DEEP_START;
  const channel = d.f32(std.intdiv(local, area));
  const inChannel = local % area;
  const cell = d.vec2f(d.f32(inChannel % DEEP_CELLS), d.f32(std.intdiv(inChannel, DEEP_CELLS)));
  const center = cellCenter(cell, DEEP_CELLS);
  const angle = channel * ((2 * Math.PI) / 16);
  const response = std.max(orientedResponse(center, drift, angle, 0.12), 0);
  const near = 1 - std.smoothstep(0.1, 0.5, std.length(center - focus));
  const unit = hash21(cell + channel * 13.1 + 7.1);
  return std.clamp(std.smoothstep(0.6, 2.2, response) * (0.3 + unit) + near * 0.5, 0, 1);
});

/** How far the image drifts at `time`, leaning toward the focus. */
const imageDrift = tgpu.fn(
  [d.f32, d.vec2f],
  d.vec2f,
)((time, focus) => {
  'use gpu';
  return d.vec2f(std.sin(time * 0.13), std.cos(time * 0.11)) + focus * 0.3;
});

/** The unit a map-relative `q` falls on, in a map split into `tiles`×`tiles`
 *  channels of `cells`×`cells` units starting at `start`: its value (x), its
 *  position inside the unit in [0, 1] (yz) and whether `q` is inside a channel (w). */
const readUnit = tgpu.fn(
  [d.vec2f, d.f32, d.f32, d.u32],
  d.vec4f,
)((q, tiles, cells, start) => {
  'use gpu';
  const tile = channelTile(q, tiles);
  const u = (tile.xy * 0.5 + 0.5) * cells;
  const cell = std.clamp(std.floor(u), d.vec2f(0), d.vec2f(cells - 1));
  const index = start + d.u32(tile.z * cells * cells + cell.y * cells + cell.x);
  const value = featuresLayout.$.features[index]!;
  return d.vec4f(value, std.fract(u), tile.w);
});

/** Map 1: the edge channels, unit by unit. */
const edgeMap = tgpu.fn(
  [d.vec2f],
  d.f32,
)((q) => {
  'use gpu';
  const unit = readUnit(q, EDGE_TILES, EDGE_CELLS, EDGE_START);
  return unit.x * unit.w;
});

/** Map 2: the pooled channels, each unit a separate block. */
const pooledMap = tgpu.fn(
  [d.vec2f],
  d.f32,
)((q) => {
  'use gpu';
  const unit = readUnit(q, POOLED_TILES, POOLED_CELLS, POOLED_START);
  const f = std.abs(unit.yz - 0.5);
  const block = std.step(std.max(f.x, f.y), 0.38);
  return unit.x * block * unit.w;
});

/** Map 3: the deep channels, each unit a disc that grows with its activation. */
const deepMap = tgpu.fn(
  [d.vec2f],
  d.f32,
)((q) => {
  'use gpu';
  const unit = readUnit(q, DEEP_TILES, DEEP_CELLS, DEEP_START);
  const radius = 0.12 + 0.26 * unit.x;
  const disc = 1 - std.smoothstep(radius - 0.05, radius, std.length(unit.yz - 0.5));
  return (0.12 + 0.88 * unit.x) * disc * unit.w;
});

/** The output vector, at `localPosition` in world units around the map center. `pulse`
 *  is the arrival of the forward pass, 0 to 1. */
const outputMap = tgpu.fn(
  [d.vec2f, d.f32],
  d.f32,
)((localPosition, pulse) => {
  'use gpu';
  const pitch = (2 * outputHalf) / OUTPUT_NODES;
  const slot = std.clamp(std.floor((localPosition.y + outputHalf) / pitch), 0, OUTPUT_NODES - 1);
  const center = d.vec2f(0, -outputHalf + (slot + 0.5) * pitch);
  const winner = 1 - std.step(0.5, std.abs(slot - (OUTPUT_NODES - 1 - OUTPUT_WINNER)));
  const activation = std.mix(
    0.12 + 0.3 * hash21(d.vec2f(slot, 3.3)),
    1,
    winner * (0.3 + 0.7 * pulse),
  );
  const r = std.length(localPosition - center);
  const node = 1 - std.smoothstep(0.045, 0.055, r);
  return activation * node + std.exp(-r * 22) * winner * pulse * 0.7;
});

/** Where the ray meets the map at depth `z`: local position (xy), inside (z), ray distance (w). */
const hitMap = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32, d.vec2f],
  d.vec4f,
)((rayOrigin, rayDirection, z, half) => {
  'use gpu';
  const t = (z - rayOrigin.z) / rayDirection.z;
  const p = rayOrigin + rayDirection * t;
  const inside = std.step(std.abs(p.x), half.x) * std.step(std.abs(p.y), half.y) * std.step(0, t);
  return d.vec4f(p.xy, inside, t);
});

/** The panel a map is printed on: dark fill, hairline border, the focus
 *  window, the marker where the window below converges, and the content,
 *  lit up inside the window and when the pass reaches the map. A map split
 *  into `tiles`×`tiles` channels shows the window and marker in every channel,
 *  at the same place inside each; `focus` and `windowHalf` are then inside one. */
const shadeMap = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32, d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((localPosition, half, content, focus, windowHalf, tiles, markerStrength, pixel, flash) => {
  'use gpu';
  const edge = std.min(half.x - std.abs(localPosition.x), half.y - std.abs(localPosition.y));
  const border = 1 - std.smoothstep(pixel * 0.5, pixel * 1.5, edge);
  const q = localPosition / half;
  const tile = channelTile(q, tiles);
  const isSplit = std.step(1.5, tiles);
  const inChannel = std.mix(q, tile.xy, isSplit);
  // Channel units per map unit, so the window and marker keep their sizes in map units.
  const channelPerMap = std.mix(1, tiles * CHANNEL_SCALE, isSplit);
  const shown = std.mix(1, tile.w, isSplit) * std.step(0.001, windowHalf);
  const w = std.abs(inChannel - focus) / channelPerMap;
  const box = std.max(w.x, w.y);
  const reach = windowHalf / channelPerMap;
  const inWindow = (1 - std.smoothstep(reach - 0.01, reach, box)) * shown;
  const outline = (1 - std.smoothstep(0, (pixel * 1.4) / half.x, std.abs(box - reach))) * shown;
  const marker =
    (1 - std.smoothstep(0.025, 0.04, std.length(inChannel - focus) / channelPerMap)) *
    std.mix(1, tile.w, isSplit);
  const lit = content * (0.6 + 0.6 * inWindow + 0.45 * flash);
  // The unit every channel computes lights up as the pass reaches the map.
  return 0.03 + lit + border * 0.3 + outline * 0.7 + marker * markerStrength * (1 + flash * 1.5);
});

/** Where a ray passes closest to a 3D segment: the point's place along the
 *  segment, 0 to 1 (x), the distance between them (y) and one pixel's width
 *  at that depth (z). */
const segmentApproach = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f, d.vec3f, d.f32],
  d.vec3f,
)((rayOrigin, rayDirection, a, b, pixelAngle) => {
  'use gpu';
  const segment = b - a;
  const startToOrigin = rayOrigin - a;
  const rayAlongSegment = std.dot(rayDirection, segment);
  const segmentLengthSquared = std.dot(segment, segment);
  const u = std.clamp(
    (std.dot(segment, startToOrigin) - rayAlongSegment * std.dot(rayDirection, startToOrigin)) /
      std.max(segmentLengthSquared - rayAlongSegment * rayAlongSegment, 1e-5),
    0,
    1,
  );
  const onSegment = a + segment * u;
  const alongRay = std.max(std.dot(onSegment - rayOrigin, rayDirection), 0);
  const dist = std.length(rayOrigin + rayDirection * alongRay - onSegment);
  // A segment behind the camera has no width; keep it from dividing by zero.
  return d.vec3f(u, dist, std.max(alongRay * pixelAngle, 1e-5));
});

/** The thin line of a segment, from its closest approach to the ray. */
const segmentLine = tgpu.fn(
  [d.vec3f],
  d.f32,
)((approach) => {
  'use gpu';
  return std.exp(-sq(approach.y / approach.z));
});

/** A pulse of light at `pulseAt` along a segment, 0 to 1, from its closest
 *  approach to the ray. */
const segmentPulse = tgpu.fn(
  [d.vec3f, d.f32],
  d.f32,
)((approach, pulseAt) => {
  'use gpu';
  return (
    std.exp(-sq((approach.x - pulseAt) * 14)) * std.exp(-sq(approach.y / (approach.z * 1.6))) * 0.8
  );
});

/** Glow of a 3D segment seen along a ray (`base` sets its brightness), with a
 *  pulse of light at `pulseAt` along it, 0 to 1. */
const segmentGlow = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f, d.vec3f, d.f32, d.f32, d.f32],
  d.f32,
)((rayOrigin, rayDirection, a, b, pixelAngle, base, pulseAt) => {
  'use gpu';
  const approach = segmentApproach(rayOrigin, rayDirection, a, b, pixelAngle);
  return segmentLine(approach) * base + segmentPulse(approach, pulseAt);
});

/** Whether a ray passes within `grow` world units of the gap between map
 *  `layer` and the next, as a box of the larger map's half size. */
const hitsGap = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32, d.vec2f, d.f32],
  d.bool,
)((rayOrigin, rayDirection, layer, half, grow) => {
  'use gpu';
  const boxMin = d.vec3f(half * -1 - grow, layer * LAYER_GAP - grow);
  const boxMax = d.vec3f(half + grow, (layer + 1) * LAYER_GAP + grow);
  // A zero direction component would divide by zero; nudge it.
  const safe = std.select(
    rayDirection,
    std.sign(rayDirection) * 1e-6 + rayDirection,
    std.lt(std.abs(rayDirection), d.vec3f(1e-6)),
  );
  const toMin = (boxMin - rayOrigin) / safe;
  const toMax = (boxMax - rayOrigin) / safe;
  const near = std.min(toMin, toMax);
  const far = std.max(toMin, toMax);
  const enter = std.max(std.max(near.x, near.y), near.z);
  const exit = std.min(std.min(far.x, far.y), far.z);
  return exit >= std.max(enter, 0);
});

const Filament = d.struct({
  /** Its ends, map-relative on this map and the next, each axis in [-0.9, 0.9]. */
  startPoint: d.vec2f,
  endPoint: d.vec2f,
  /** Offset of its travelling pulse, 0 to 1. */
  phase: d.f32,
});

/** Every gap's filaments, computed once instead of hashed per pixel. Gap
 *  `layer` holds entries `layer · FILAMENTS` onward. */
const filaments = tgpu.const(
  d.arrayOf(Filament, 4 * FILAMENTS),
  Array.from({ length: 4 * FILAMENTS }, (_, k) => {
    const [x, y] = [k % FILAMENTS, Math.floor(k / FILAMENTS)];
    const at = (offset: number) => hash21Cpu(x + offset, y + offset) * 1.8 - 0.9;
    return Filament({
      startPoint: d.vec2f(at(0), at(1.7)),
      endPoint: d.vec2f(at(3.1), at(4.9)),
      phase: hash21Cpu(x + 8.3, y + 8.3),
    });
  }),
);

const ConstellationEntry = d.struct({
  /** How far the node strays from its grid cell, 0 to 1 per axis. */
  jitter: d.vec3f,
  /** Where its filament starts on the last feature map, map-relative. */
  anchor: d.vec2f,
  /** Offset of the pulse along its filament, 0 to 1. */
  phase: d.f32,
});

/** The constellation's per-node values, computed once. */
const constellation = tgpu.const(
  d.arrayOf(ConstellationEntry, CONSTELLATION_NODES),
  Array.from({ length: CONSTELLATION_NODES }, (_, i) =>
    ConstellationEntry({
      jitter: d.vec3f(hash21Cpu(i, 1.3), hash21Cpu(i, 2.9), hash21Cpu(i, 4.1)),
      anchor: d.vec2f(hash21Cpu(i, 7.7) * 2 - 1, hash21Cpu(i, 9.1) * 2 - 1),
      phase: hash21Cpu(i, 5.3),
    }),
  ),
);

/** The point at map-relative `q` on the map `layer`, in world space. */
const mapPoint = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32],
  d.vec3f,
)((q, half, layer) => {
  'use gpu';
  return d.vec3f(q * half, layer * LAYER_GAP);
});

/** Light along the four edges of a receptive-field cone: from the corners of
 *  a window `windowHalf` around `center` to `tip`, all in world space. */
const coneGlow = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f, d.vec2f, d.vec3f, d.f32, d.f32, d.f32],
  d.f32,
)((rayOrigin, rayDirection, center, windowHalf, tip, pixelAngle, base, progress) => {
  'use gpu';
  const a = d.vec3f(windowHalf, 0);
  const b = d.vec3f(windowHalf.x, -windowHalf.y, 0);
  return (
    segmentGlow(rayOrigin, rayDirection, center - a, tip, pixelAngle, base, progress) +
    segmentGlow(rayOrigin, rayDirection, center + a, tip, pixelAngle, base, progress) +
    segmentGlow(rayOrigin, rayDirection, center - b, tip, pixelAngle, base, progress) +
    segmentGlow(rayOrigin, rayDirection, center + b, tip, pixelAngle, base, progress)
  );
});

/** The classifier head seen along a ray: the twelve edges of a box `boxHalf`
 *  around `center`, all in world space. */
const headGlow = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f, d.vec3f, d.f32, d.f32],
  d.f32,
)((rayOrigin, rayDirection, center, boxHalf, pixelAngle, base) => {
  'use gpu';
  let glow = d.f32(0);
  // Four edges along each axis: the axis runs from -1 to 1, the other two
  // take every combination of their two signs.
  for (const corner of std.range(4)) {
    const sign = d.vec2f(d.f32(corner % 2), d.f32(std.intdiv(corner, 2))) * 2 - 1;
    const alongX = d.vec3f(1, sign) * boxHalf;
    const alongY = d.vec3f(sign.x, 1, sign.y) * boxHalf;
    const alongZ = d.vec3f(sign, 1) * boxHalf;
    const startX = alongX * d.vec3f(-1, 1, 1);
    const startY = alongY * d.vec3f(1, -1, 1);
    const startZ = alongZ * d.vec3f(1, 1, -1);
    glow += segmentLine(
      segmentApproach(rayOrigin, rayDirection, center + startX, center + alongX, pixelAngle),
    );
    glow += segmentLine(
      segmentApproach(rayOrigin, rayDirection, center + startY, center + alongY, pixelAngle),
    );
    glow += segmentLine(
      segmentApproach(rayOrigin, rayDirection, center + startZ, center + alongZ, pixelAngle),
    );
  }
  return glow * base;
});

/** Light in the gap after the map `layer`: what one unit of the next map reads
 *  from this one, and the background filaments. `progress` is where the forward
 *  pass is along this gap, 0 to 1.
 *
 *  - Gap 0: the window on the image feeds the same unit of all four edge
 *    channels, so it opens into four cones.
 *  - Gaps 1 and 2: a unit reads the window at the same place in every channel
 *    of the map before, and every channel of its own map has a unit there. One
 *    line per window goes to that unit in one channel; the markers in the
 *    other channels light up with the pass.
 *  - Gap 3: the classifier head, a box, reads the whole deep map and writes
 *    the whole logits vector. */
const gapGlow = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32, d.vec2f, d.vec2f, d.vec2f, d.f32, d.f32, d.f32],
  d.f32,
)((rayOrigin, rayDirection, layer, half, nextHalf, focus, progress, pixelAngle, time) => {
  'use gpu';
  // Skip the gap when the ray misses it, by more than any line's halo.
  const gapCenter = d.vec3f(0, 0, (layer + 0.5) * LAYER_GAP);
  const reach = std.length(gapCenter - rayOrigin) + std.length(d.vec3f(half, LAYER_GAP * 0.5));
  if (!hitsGap(rayOrigin, rayDirection, layer, half, GAP_MARGIN_PIXELS * pixelAngle * reach)) {
    return 0;
  }
  let glow = d.f32(0);
  if (layer < 0.5) {
    const center = mapPoint(focus, half, 0);
    const windowHalf = half * WINDOW_HALF[0];
    for (const c of std.range(EDGE_TILES * EDGE_TILES)) {
      const tip = mapPoint(tilePoint(focus, d.f32(c), EDGE_TILES), nextHalf, 1);
      glow += coneGlow(
        rayOrigin,
        rayDirection,
        center,
        windowHalf,
        tip,
        pixelAngle,
        0.35,
        progress,
      );
    }
  } else if (layer < 1.5) {
    const tip = mapPoint(tilePoint(focus, POOLED_TARGET, POOLED_TILES), nextHalf, 2);
    for (const c of std.range(EDGE_TILES * EDGE_TILES)) {
      const source = mapPoint(tilePoint(focus, d.f32(c), EDGE_TILES), half, 1);
      glow += segmentGlow(rayOrigin, rayDirection, source, tip, pixelAngle, 0.5, progress);
    }
  } else if (layer < 2.5) {
    const tip = mapPoint(tilePoint(focus, DEEP_TARGET, DEEP_TILES), nextHalf, 3);
    for (const c of std.range(POOLED_TILES * POOLED_TILES)) {
      const source = mapPoint(tilePoint(focus, d.f32(c), POOLED_TILES), half, 2);
      glow += segmentGlow(rayOrigin, rayDirection, source, tip, pixelAngle, 0.4, progress);
    }
  } else {
    // The classifier head reads every unit of the deep map and writes every
    // logit: the whole map converges into the box, which opens onto the vector.
    const head = d.vec3f(0, 0, 3.5 * LAYER_GAP);
    const headHalf = d.vec3f(HEAD_HALF[0], HEAD_HALF[1], HEAD_HALF[2]);
    const front = head - d.vec3f(0, 0, headHalf.z);
    const back = head + d.vec3f(0, 0, headHalf.z);
    glow += headGlow(rayOrigin, rayDirection, head, headHalf, pixelAngle, 0.6);
    glow += coneGlow(
      rayOrigin,
      rayDirection,
      mapPoint(d.vec2f(0), half, 3),
      half,
      front,
      pixelAngle,
      0.3,
      // The pulse runs into the box over the first half of the gap, then out.
      progress * 2,
    );
    glow += coneGlow(
      rayOrigin,
      rayDirection,
      mapPoint(d.vec2f(0), nextHalf, 4),
      nextHalf,
      back,
      pixelAngle,
      0.3,
      2 - progress * 2,
    );
  }
  for (const i of std.range(FILAMENTS)) {
    const filament = filaments.$[d.u32(layer) * FILAMENTS + d.u32(i)]!;
    const travel = std.fract(time * 0.21 + filament.phase);
    const a = mapPoint(filament.startPoint, half, layer);
    const b = mapPoint(filament.endPoint, nextHalf, layer + 1);
    // One closest approach shades the faint line and both of its pulses.
    const approach = segmentApproach(rayOrigin, rayDirection, a, b, pixelAngle);
    glow += (segmentLine(approach) * 0.14 + segmentPulse(approach, travel)) * 0.22;
    glow += segmentPulse(approach, progress) * 0.4;
  }
  return glow;
});

/** Where node `i` of the constellation sits: on the output vector's column at
 *  `spread` 0, on a loose 3×3 grid around it at 1. */
const constellationNode = tgpu.fn(
  [d.f32, d.f32],
  d.vec3f,
)((i, spread) => {
  'use gpu';
  const column = d.vec3f(0, outputHalf * (1 - ((i + 0.5) / CONSTELLATION_NODES) * 2), 0);
  const cell = d.vec2f(i % 3, std.floor(i / 3)) - 1;
  const jitter = constellation.$[d.u32(i)]!.jitter;
  const grid = d.vec3f(cell * CONSTELLATION_PITCH, 0) + (jitter - 0.5) * d.vec3f(0.2, 0.2, 0.8);
  return std.mix(column, grid, spread) + d.vec3f(0, 0, OUTPUT_Z);
});

/** The output vector opened into nine glowing nodes, one per zoo task, each
 *  with a filament back into the last feature map. */
const constellationGlow = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32, d.f32, d.f32],
  d.f32,
)((rayOrigin, rayDirection, spread, pixelAngle, pulseTime) => {
  'use gpu';
  let glow = d.f32(0);
  for (const i of std.range(CONSTELLATION_NODES)) {
    const index = d.f32(i);
    const node = constellationNode(index, spread);
    const toNode = node - rayOrigin;
    const along = std.dot(toNode, rayDirection);
    const dist = std.length(toNode - rayDirection * along);
    const width = std.max(along, 1e-3) * pixelAngle;
    const beat = 0.6 + 0.4 * std.sin(pulseTime * 2.1 + index * 1.7);
    const core = std.exp(-sq(dist / (width * (3 + 4 * spread))));
    const halo = std.exp(-dist / (0.06 + 0.05 * spread)) * 0.35;
    glow += (core + halo) * beat * std.step(0, along);
    const entry = constellation.$[i]!;
    const anchor = d.vec3f(
      entry.anchor * d.vec2f(HALF_SIZES[3][0], HALF_SIZES[3][1]) * 0.8,
      3 * LAYER_GAP,
    );
    const travel = 1 - std.fract(pulseTime * 0.35 + entry.phase);
    glow += segmentGlow(rayOrigin, rayDirection, anchor, node, pixelAngle, 0.18, travel) * 0.35;
  }
  return glow * spread;
});

/** 4×4 Bayer threshold in [0, 1), from the pixel coordinate. */
const bayer4 = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  'use gpu';
  const a = std.floor(std.fract(p / 4) * 4);
  const b = std.floor(a * 0.5);
  const fine = std.fract(a.x * 0.5 + a.y * a.y * 0.75);
  const coarse = std.fract(b.x * 0.5 + b.y * b.y * 0.75);
  return coarse * 0.25 + fine;
});

/** How bright a map flashes when the pass reaches it. `wave` counts gaps crossed. */
const flashAt = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((wave, layer) => {
  'use gpu';
  return std.exp(-sq((wave - layer) * 2.2));
});

/** Fills the features buffer for this frame, one unit per thread. */
const computeFeatures = (index: number) => {
  'use gpu';
  const params = layout.$.params;
  const drift = imageDrift(params.time, params.focus);
  featuresWriteLayout.$.features[index] = featureValue(index, drift, params.focus);
};

const heroFragment = tgpu.fragmentFn({
  in: { pos: d.builtin.position },
  out: d.vec4f,
})(({ pos }) => {
  'use gpu';
  const params = layout.$.params;
  const resolution = params.resolution;
  // Units of half the short side, so a portrait screen still fits the stack.
  const shortSide = std.min(resolution.x, resolution.y);
  const screen =
    d.vec2f(pos.x * 2 - resolution.x, resolution.y - pos.y * 2) / shortSide - params.shift;

  const forward = std.normalize(params.lookAt - params.eye);
  const right = std.normalize(std.cross(d.vec3f(0, 1, 0), forward));
  const up = std.cross(forward, right);
  const rayOrigin = params.eye;
  const lens = screen / params.zoom;
  const rayDirection = std.normalize(forward * FOCAL + right * lens.x + up * lens.y);
  const pixelAngle = 2 / (shortSide * FOCAL * params.zoom);

  const wave = params.wave;
  const focus = params.focus;
  // The input image drifts slowly and leans toward the focus.
  const drift = imageDrift(params.time, focus);

  const half0 = d.vec2f(HALF_SIZES[0][0], HALF_SIZES[0][1]);
  const half1 = d.vec2f(HALF_SIZES[1][0], HALF_SIZES[1][1]);
  const half2 = d.vec2f(HALF_SIZES[2][0], HALF_SIZES[2][1]);
  const half3 = d.vec2f(HALF_SIZES[3][0], HALF_SIZES[3][1]);
  const half4 = d.vec2f(HALF_SIZES[4][0], HALF_SIZES[4][1]);
  const winner = d.vec2f(0, WINNER_Y);

  // Back to front: each map covers the light behind it.
  let color = d.f32(0);
  const hit4 = hitMap(rayOrigin, rayDirection, 4 * LAYER_GAP, half4);
  // The output vector's panel fades as it opens into the constellation.
  if (hit4.z > 0) {
    const pulse = std.smoothstep(3.7, 4.1, wave);
    const content = outputMap(hit4.xy, pulse);
    const shade = shadeMap(hit4.xy, half4, content, winner, 0, 1, 0, hit4.w * pixelAngle, 0);
    color = std.mix(color, shade, params.mapOpacity * (1 - params.spread));
  }
  if (params.spread > 0.001) {
    color += constellationGlow(
      rayOrigin,
      rayDirection,
      params.spread,
      pixelAngle,
      params.pulseTime,
    );
  }
  color += gapGlow(
    rayOrigin,
    rayDirection,
    3,
    half3,
    half4,
    focus,
    wave - 3,
    pixelAngle,
    params.pulseTime,
  );
  const hit3 = hitMap(rayOrigin, rayDirection, 3 * LAYER_GAP, half3);
  if (hit3.z > 0) {
    const content = deepMap(hit3.xy / half3);
    const shade = shadeMap(
      hit3.xy,
      half3,
      content,
      focus,
      0,
      DEEP_TILES,
      0.5,
      hit3.w * pixelAngle,
      flashAt(wave, 3),
    );
    color = std.mix(color, shade, params.mapOpacity);
  }
  color += gapGlow(
    rayOrigin,
    rayDirection,
    2,
    half2,
    half3,
    focus,
    wave - 2,
    pixelAngle,
    params.pulseTime,
  );
  const hit2 = hitMap(rayOrigin, rayDirection, 2 * LAYER_GAP, half2);
  if (hit2.z > 0) {
    const content = pooledMap(hit2.xy / half2);
    const shade = shadeMap(
      hit2.xy,
      half2,
      content,
      focus,
      WINDOW_HALF[2],
      POOLED_TILES,
      0.5,
      hit2.w * pixelAngle,
      flashAt(wave, 2),
    );
    color = std.mix(color, shade, params.mapOpacity);
  }
  color += gapGlow(
    rayOrigin,
    rayDirection,
    1,
    half1,
    half2,
    focus,
    wave - 1,
    pixelAngle,
    params.pulseTime,
  );
  const hit1 = hitMap(rayOrigin, rayDirection, LAYER_GAP, half1);
  if (hit1.z > 0) {
    const content = edgeMap(hit1.xy / half1);
    const shade = shadeMap(
      hit1.xy,
      half1,
      content,
      focus,
      WINDOW_HALF[1],
      EDGE_TILES,
      0.5,
      hit1.w * pixelAngle,
      flashAt(wave, 1),
    );
    color = std.mix(color, shade, params.mapOpacity);
  }
  color += gapGlow(
    rayOrigin,
    rayDirection,
    0,
    half0,
    half1,
    focus,
    wave,
    pixelAngle,
    params.pulseTime,
  );
  const hit0 = hitMap(rayOrigin, rayDirection, 0, half0);
  if (hit0.z > 0) {
    const content = inputImage(hit0.xy / half0, drift);
    const shade = shadeMap(
      hit0.xy,
      half0,
      content,
      focus,
      WINDOW_HALF[0],
      1,
      0,
      hit0.w * pixelAngle,
      flashAt(wave, 0),
    );
    color = std.mix(color, shade, params.mapOpacity);
  }

  // Crossing a map: a dithered white wipe, coarse cells flickering on and off.
  const wipeCell = hash21(
    std.floor(pos.xy / 3) + (std.floor(params.time * 24) % WIPE_FRAMES) * 17.1,
  );
  color += params.flash * (0.25 + 0.75 * wipeCell) * 0.45;

  // Scroll speed: thin dashed streaks radiating from the picture's center.
  const fromCenter = (pos.xy - resolution * 0.5) / shortSide;
  const radius = std.length(fromCenter);
  const spoke = std.floor((std.atan2(fromCenter.y, fromCenter.x) / (2 * Math.PI) + 0.5) * 90);
  const lit = std.step(
    1 - 0.16 * params.streak,
    hash21(d.vec2f(spoke, std.floor(params.time * 10) % STREAK_FRAMES)),
  );
  const dash = std.step(0.55, std.fract(radius * 7 - params.time * 9));
  color += lit * dash * std.smoothstep(0.2, 0.9, radius) * 0.45 * params.streak;

  const uv = pos.xy / resolution;
  const vignette =
    1 - 0.55 * std.smoothstep(0.35, 0.95, std.length((uv - 0.5) * d.vec2f(1.1, 1.4)));
  color = std.clamp(color * vignette * (1 - 0.8 * params.dim), 0, 1);

  // Ordered dither with a little moving grain, so it reads as print, not glow.
  // Scroll speed stirs the grain up into a shimmer.
  const grain =
    (hash21(pos.xy + std.fract(params.time * 7.3) * 91) - 0.5) * (0.35 + 0.5 * params.streak);
  const level = std.floor(
    color * (DITHER_LEVELS - 1) + bayer4(pos.xy) + grain * std.step(0.01, color),
  );
  const v = std.clamp(level / (DITHER_LEVELS - 1), 0, 1);
  return d.vec4f(v, v, v, 1);
});

/** Camera drift: seconds of period per axis, and how far it swings, in world units. */
const DRIFT_PERIODS = [41, 29, 53] as const;
const DRIFT_SWING = [0.45, 0.3, 0.3] as const;
/** How far the camera leans with the focus, in world units per unit of focus. */
const FOCUS_LEAN = [0.25, 0.2] as const;
/** How fast the focus follows the pointer, per second. */
const FOCUS_EASE = 3;
/** The idle focus: a slow figure-eight over the input image. Amplitude per
 *  axis, in map halves, and rate per axis, in radians per second. */
const WANDER_AMPLITUDE = [0.55, 0.35] as const;
const WANDER_RATE = [0.37, 0.53] as const;
/** How far the pointer can move the focus from the center, in map halves. */
const POINTER_REACH = 0.75;
/** Stiffness of the critically damped spring that follows the scroll story,
 *  in radians per second: higher settles faster. */
const STORY_SPRING = 6.5;
/** Story units per second of spring speed that give full motion streaks. */
const STREAK_SPEED = 1.6;
/** How close, in world units, the camera must pass a map for its crossing wipe. */
const CROSSING_RANGE = 0.32;
/** Story units per second at which a crossing wipe shows at full strength. */
const FLASH_SPEED = 0.5;
/** How far up the footer's wide shot sits, as a fraction of the screen height. */
const FOOTER_RAISE = 0.28;
/** How large the stack draws when framed in the top third of the screen. */
const TOP_FRAME_ZOOM = 0.6;
/** A screen this much taller than wide, and at least this wide in CSS px, is
 *  a large portrait screen: the hero stack goes behind the copy. Keep these in
 *  step with the hero's portrait media query in index.astro. */
const PORTRAIT_RATIO = 1.2;
const LARGE_PORTRAIT_WIDTH = 900;
/** How much of the screen's width the stack spans behind the copy: most of
 *  it, with its ends still on screen. */
const BEHIND_COVER = 0.9;
/** The largest the hero stack draws, as a zoom: on a very wide screen it
 *  stays a comfortable size rather than filling the whole free area. */
const MAX_HERO_ZOOM = 1.15;
/** Room kept clear around the stack, in CSS pixels. */
const STACK_MARGIN = 24;

/**
 * One stop of the scroll story. `at` is its place in the story: 0 is the
 * hero, 1 the performance section, 2 core, 3 zoo, 4 supported models and 5
 * the footer. Between stops every value eases with smootherstep, so the
 * camera settles at each stop and nothing jumps.
 */
interface Shot {
  at: number;
  eye: readonly [number, number, number];
  lookAt: readonly [number, number, number];
  /** Where the stack is framed: beside the hero copy, in the top-left area
   *  that a section leaves open as it scrolls in, or centered. */
  frame: 'hero' | 'topLeft' | 'center' | 'footer';
  /** Scales the framed stack: above 1 draws it larger. */
  scale: number;
  /** Speed of the forward pass, as a multiple of the hero's. */
  pulse: number;
  /** How far the output vector has opened into the constellation, 0 to 1. */
  spread: number;
  /** How far the picture is dimmed, 0 to 1. */
  dim: number;
  /** How much of the idle drift and pointer lean the camera keeps, 0 to 1. */
  sway: number;
  /** Opacity of the map panels over what is behind them. */
  opacity: number;
}

const SHOTS: readonly Shot[] = [
  // The hero: a three-quarter view of the whole stack.
  {
    at: 0,
    eye: [4.4, 1.7, -2.4],
    lookAt: [0, -0.1, 2.9],
    frame: 'hero',
    scale: 1,
    pulse: 1,
    spread: 0,
    dim: 0,
    sway: 1,
    opacity: 0.86,
  },
  // Performance: low and close behind the input, left of the axis and looking
  // down it, so the maps recede like a tunnel on the right, clear of the
  // section's text, and the faster pulses stream past.
  {
    at: 1,
    eye: [-1.9, 0.5, -2.6],
    lookAt: [-0.7, 0, 6],
    frame: 'center',
    scale: 1,
    pulse: 2.8,
    spread: 0,
    dim: 0.75,
    sway: 0.3,
    opacity: 0.6,
  },
  // Core: fly through the maps, one after another.
  {
    at: 2,
    eye: [0.12, 0.08, -1.7],
    lookAt: [0, 0, 7],
    frame: 'center',
    scale: 1,
    pulse: 1.8,
    spread: 0,
    dim: 0.75,
    sway: 0.1,
    opacity: 0.5,
  },
  {
    at: 2.8,
    eye: [0.06, 0.05, 5.15],
    lookAt: [0, 0, 8],
    frame: 'center',
    scale: 1,
    pulse: 1.4,
    spread: 0.15,
    dim: 0.75,
    sway: 0.1,
    opacity: 0.6,
  },
  // Zoo and supported models: the output vector opens into nine nodes.
  {
    at: 3,
    eye: [0.5, 0.35, 5.1],
    lookAt: [0, 0, 6.6],
    frame: 'topLeft',
    scale: 1,
    pulse: 1.2,
    spread: 0.75,
    dim: 0.75,
    sway: 0.2,
    opacity: 0.75,
  },
  {
    at: 4,
    eye: [0.9, 0.5, 4.7],
    lookAt: [0, 0, 6.2],
    frame: 'topLeft',
    scale: 1,
    pulse: 1,
    spread: 1,
    dim: 0.75,
    sway: 0.2,
    opacity: 0.8,
  },
  // Footer: pulled back to a wide, calm view of the whole network, set high
  // in the screen, clear of the footer's heading.
  {
    at: 5,
    eye: [5.8, 3.4, -5.8],
    lookAt: [0, 0.2, 3],
    frame: 'footer',
    scale: 1.35,
    pulse: 0.6,
    spread: 0.7,
    dim: 0.85,
    sway: 0.6,
    opacity: 0.86,
  },
];

/** smootherstep: zero speed and zero acceleration at both ends. */
const ease = (x: number) => x * x * x * (x * (x * 6 - 15) + 10);

/** Where the story's sections start, read from the page. */
export interface StoryLayout {
  /** Scroll offset, in CSS px, at which each story stop is reached. */
  anchors: number[];
  /** The hero copy, in CSS px from the page's left and top. */
  heroCopy: DOMRect | undefined;
  barBottom: number;
}

/** Story position for a scroll offset: linear between the measured anchors. */
function storyAt(scroll: number, anchors: readonly number[]): number {
  if (scroll <= anchors[0]!) return 0;
  for (let i = 1; i < anchors.length; i++) {
    if (scroll <= anchors[i]!) {
      const span = Math.max(anchors[i]! - anchors[i - 1]!, 1);
      return i - 1 + (scroll - anchors[i - 1]!) / span;
    }
  }
  return anchors.length - 1;
}

/** Where a world point lands on screen, in halves of the short side, for a
 *  camera at `eye` looking at `lookAt`, before zoom and shift. The same
 *  pinhole the fragment shader traces, run backwards. */
export function projectPoint(
  point: readonly number[],
  eye: readonly number[],
  lookAt: readonly number[],
): [number, number] {
  const sub = (a: readonly number[], b: readonly number[]) => [
    a[0]! - b[0]!,
    a[1]! - b[1]!,
    a[2]! - b[2]!,
  ];
  const dot = (a: number[], b: number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const cross = (a: number[], b: number[]) => [
    a[1]! * b[2]! - a[2]! * b[1]!,
    a[2]! * b[0]! - a[0]! * b[2]!,
    a[0]! * b[1]! - a[1]! * b[0]!,
  ];
  const normalize = (a: number[]) => {
    const length = Math.hypot(a[0]!, a[1]!, a[2]!);
    return [a[0]! / length, a[1]! / length, a[2]! / length];
  };
  const forward = normalize(sub(lookAt, eye));
  const right = normalize(cross([0, 1, 0], forward));
  const up = cross(forward, right);
  const toPoint = sub(point, eye);
  const depth = dot(toPoint, forward);
  return [(dot(toPoint, right) * FOCAL) / depth, (dot(toPoint, up) * FOCAL) / depth];
}

/** The hero stack's extent on screen at zoom 1 and no shift, in halves of the
 *  short side: every map corner from every corner of the camera's drift. */
export function heroStackExtent() {
  const [shot] = SHOTS;
  const extent = { left: Infinity, right: -Infinity, top: -Infinity, bottom: Infinity };
  for (const dx of [-1, 1]) {
    for (const dy of [-1, 1]) {
      for (const dz of [-1, 1]) {
        const eye = [
          shot!.eye[0] + dx * (DRIFT_SWING[0] + FOCUS_LEAN[0] * POINTER_REACH),
          shot!.eye[1] + dy * (DRIFT_SWING[1] + FOCUS_LEAN[1] * POINTER_REACH),
          shot!.eye[2] + dz * DRIFT_SWING[2],
        ];
        HALF_SIZES.forEach(([halfX, halfY], layer) => {
          for (const corner of [
            [-1, -1],
            [1, -1],
            [1, 1],
            [-1, 1],
          ]) {
            const point = [corner[0]! * halfX, corner[1]! * halfY, layer * LAYER_GAP];
            const [x, y] = projectPoint(point, eye, shot!.lookAt);
            extent.left = Math.min(extent.left, x);
            extent.right = Math.max(extent.right, x);
            extent.top = Math.max(extent.top, y);
            extent.bottom = Math.min(extent.bottom, y);
          }
        });
      }
    }
  }
  return extent;
}

/** Shift and zoom that fit the hero stack into the free area beside the hero
 *  copy, or above it when that leaves more room: never behind the copy and
 *  never past the screen edge. A large portrait screen instead puts a bigger
 *  stack behind the centered copy, which has its own backing there. */
function heroFrame(width: number, height: number, layout: StoryLayout) {
  const unit = Math.min(width, height) / 2;
  const extent = heroStackExtent();
  const spanX = extent.right - extent.left;
  const spanY = extent.top - extent.bottom;
  // A region in CSS px; returns the zoom and shift that center the stack in it.
  const fit = (left: number, right: number, top: number, bottom: number) => {
    const zoom = Math.min(
      MAX_HERO_ZOOM,
      (right - left - 2 * STACK_MARGIN) / unit / spanX,
      (bottom - top - 2 * STACK_MARGIN) / unit / spanY,
    );
    // Screen units of the region's center, then shift so the stack's center lands there.
    const centerX = ((left + right) / 2 - width / 2) / unit;
    const centerY = (height / 2 - (top + bottom) / 2) / unit;
    const shiftX = centerX - ((extent.left + extent.right) / 2) * zoom;
    const shiftY = centerY - ((extent.top + extent.bottom) / 2) * zoom;
    return { zoom, shiftX, shiftY };
  };
  const top = layout.barBottom;
  const copy = layout.heroCopy;
  if (!copy) return fit(0, width, top, height);
  if (height > width * PORTRAIT_RATIO && width >= LARGE_PORTRAIT_WIDTH) {
    const zoom = (width * BEHIND_COVER) / unit / spanX;
    return {
      zoom,
      shiftX: -((extent.left + extent.right) / 2) * zoom,
      shiftY: -((extent.top + extent.bottom) / 2) * zoom,
    };
  }
  const beside = fit(copy.right, width, top, height);
  const above = fit(0, width, top, copy.top);
  return beside.zoom >= above.zoom ? beside : above;
}

/** Starts the network on `canvas` and returns a function that stops it.
 *  Scrolling flies the camera through the story in SHOTS. Throws when the
 *  shader does not resolve; WGSL validation errors arrive later, on the
 *  device's error scope. */
export function startHero(
  root: TgpuRoot,
  canvas: HTMLCanvasElement,
  { still, measure }: { still: boolean; measure: () => StoryLayout },
): () => void {
  const context = root.configureContext({ canvas, alphaMode: 'opaque' });
  const paramsBuffer = root.createBuffer(Params).$usage('uniform');
  const featuresBuffer = root.createBuffer(d.arrayOf(d.f32, FEATURE_COUNT)).$usage('storage');
  const paramsGroup = root.createBindGroup(layout, { params: paramsBuffer });
  const pipeline = root
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: heroFragment,
      targets: { format: navigator.gpu.getPreferredCanvasFormat() },
    })
    .with(paramsGroup)
    .with(root.createBindGroup(featuresLayout, { features: featuresBuffer }));
  const featuresPipeline = root
    .createGuardedComputePipeline(computeFeatures)
    .with(paramsGroup)
    .with(root.createBindGroup(featuresWriteLayout, { features: featuresBuffer }));

  // Reused every frame, so drawing allocates nothing.
  const values = {
    resolution: d.vec2f(),
    time: 0,
    focus: d.vec2f(),
    eye: d.vec3f(),
    lookAt: d.vec3f(),
    shift: d.vec2f(),
    zoom: 1,
    wave: 0,
    pulseTime: 0,
    spread: 0,
    flash: 0,
    streak: 0,
    dim: 0,
    mapOpacity: 1,
  };
  let pointer: [number, number] | undefined;
  let storyLayout = measure();
  // The spring's position and speed, in story units.
  let story = 0;
  let storySpeed = 0;
  let firstFrame = true;
  let passPhase = STILL_TIME / PASS_SECONDS;
  let pulseTime = STILL_TIME;

  const onResize = () => {
    storyLayout = measure();
  };

  const frameFor = (kind: Shot['frame'], width: number, height: number) => {
    if (kind === 'hero') return heroFrame(width, height, storyLayout);
    if (kind === 'center') return { zoom: 1, shiftX: 0, shiftY: 0 };
    if (kind === 'footer') {
      const unit = Math.min(width, height) / 2;
      return { zoom: 1, shiftX: 0, shiftY: (height * FOOTER_RAISE) / unit };
    }
    // The middle of the top-left area: left of the code cards and charts that
    // fill each section's right column, above its text.
    const unit = Math.min(width, height) / 2;
    return { zoom: TOP_FRAME_ZOOM, shiftX: -width / 4 / unit, shiftY: height / 3 / unit };
  };

  // A device that cannot keep up at the fine scale renders coarse instead.
  let coarseOnly = false;
  let checkFrames = 0;
  let checkSeconds = 0;
  const watchFrameRate = (dt: number) => {
    if (coarseOnly || dt === 0) return;
    checkFrames++;
    checkSeconds += dt;
    if (checkFrames < SLOW_CHECK_FRAMES) return;
    if (checkSeconds / checkFrames > SLOW_FRAME_SECONDS) {
      coarseOnly = true;
      queueMicrotask(() => loop.resize());
    }
    checkFrames = 0;
    checkSeconds = 0;
  };

  const draw = (time: number, dt: number) => {
    watchFrameRate(dt);
    const { focus, eye, lookAt, shift, resolution } = values;
    // Without a pointer the focus wanders over the image on its own.
    const targetX = pointer?.[0] ?? WANDER_AMPLITUDE[0] * Math.sin(time * WANDER_RATE[0]);
    const targetY = pointer?.[1] ?? WANDER_AMPLITUDE[1] * Math.sin(time * WANDER_RATE[1] + 1);
    const focusEase = 1 - Math.exp(-FOCUS_EASE * dt);
    focus.x += (targetX - focus.x) * focusEase;
    focus.y += (targetY - focus.y) * focusEase;

    // Reduced motion keeps the hero still, whatever the scroll position.
    if (!still) {
      const target = storyAt(scrollY, storyLayout.anchors);
      // The first frame starts where the page is; later frames, resizes
      // included, follow through the spring so the camera never jumps.
      if (firstFrame) {
        story = target;
        storySpeed = 0;
      }
      // A critically damped spring, in small steps so a long frame stays stable.
      for (let left = dt; left > 0; left -= 1 / 120) {
        const step = Math.min(left, 1 / 120);
        storySpeed += (STORY_SPRING ** 2 * (target - story) - 2 * STORY_SPRING * storySpeed) * step;
        story += storySpeed * step;
      }
    }

    // The two shots around the story position, and how far between them.
    let next = SHOTS.findIndex((shot) => shot.at > story);
    if (next === -1) next = SHOTS.length - 1;
    const from = SHOTS[Math.max(next - 1, 0)]!;
    const to = SHOTS[next]!;
    const blend =
      to.at > from.at ? ease(Math.min(Math.max((story - from.at) / (to.at - from.at), 0), 1)) : 1;
    const mix = (a: number, b: number) => a + (b - a) * blend;

    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const frameA = frameFor(from.frame, width, height);
    const frameB = frameFor(to.frame, width, height);
    shift.x = mix(frameA.shiftX, frameB.shiftX);
    shift.y = mix(frameA.shiftY, frameB.shiftY);
    values.zoom = mix(frameA.zoom * from.scale, frameB.zoom * to.scale);

    const sway = mix(from.sway, to.sway);
    for (let axis = 0; axis < 3; axis++) {
      const swing = DRIFT_SWING[axis]! * Math.sin((2 * Math.PI * time) / DRIFT_PERIODS[axis]!);
      const lean = axis < 2 ? FOCUS_LEAN[axis]! * focus[axis]! : 0;
      eye[axis] = mix(from.eye[axis]!, to.eye[axis]!) + (swing + lean) * sway;
      lookAt[axis] = mix(from.lookAt[axis]!, to.lookAt[axis]!);
    }

    // The pass speeds up and slows down without jumping: its phase is summed.
    const pulse = mix(from.pulse, to.pulse);
    passPhase += (dt * pulse) / PASS_SECONDS;
    pulseTime += dt * pulse;
    values.wave = (passPhase % 1) * 5.4 - 0.2;
    values.pulseTime = pulseTime;
    values.spread = mix(from.spread, to.spread);
    values.dim = mix(from.dim, to.dim);
    values.mapOpacity = mix(from.opacity, to.opacity);
    values.streak = Math.min(Math.abs(storySpeed) / STREAK_SPEED, 1);

    // A wipe as the camera passes through a map, strongest at its plane.
    let flash = 0;
    for (let layer = 0; layer < 4; layer++) {
      const [halfX, halfY] = HALF_SIZES[layer]!;
      if (Math.abs(eye.x) > halfX || Math.abs(eye.y) > halfY) continue;
      flash = Math.max(flash, Math.exp(-(((eye.z - layer * LAYER_GAP) / CROSSING_RANGE) ** 2)));
    }
    // Only while moving: a camera left at rest on a plane shows the plane, not a wipe.
    values.flash = flash * Math.min(Math.abs(storySpeed) / FLASH_SPEED, 1);

    resolution.x = canvas.width;
    resolution.y = canvas.height;
    values.time = time;

    paramsBuffer.write(values);
    featuresPipeline.dispatchThreads(FEATURE_COUNT);
    pipeline.withColorAttachment({ view: context }).draw(3);
    firstFrame = false;
  };

  const onPointer = (event: PointerEvent) => {
    const x = (event.clientX / innerWidth) * 2 - 1;
    const y = 1 - (event.clientY / innerHeight) * 2;
    const clamp = (v: number) => Math.max(-POINTER_REACH, Math.min(POINTER_REACH, v));
    pointer = [clamp(x), clamp(y)];
  };
  const onLeave = () => {
    pointer = undefined;
  };

  // Fonts, images and the viewport all move the sections; re-read on any of them.
  const layoutObserver = new ResizeObserver(onResize);
  layoutObserver.observe(document.body);
  const loop = runCanvasLoop({
    canvas,
    scale: () => (coarseOnly ? COARSE_SCALE : renderScale(canvas.clientWidth, canvas.clientHeight)),
    still,
    startTime: still ? STILL_TIME : 0,
    draw,
  });
  if (!still) {
    window.addEventListener('pointermove', onPointer, { passive: true });
    document.documentElement.addEventListener('pointerleave', onLeave);
  }

  return () => {
    loop.stop();
    paramsBuffer.destroy();
    featuresBuffer.destroy();
    layoutObserver.disconnect();
    window.removeEventListener('pointermove', onPointer);
    document.documentElement.removeEventListener('pointerleave', onLeave);
  };
}
