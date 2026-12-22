/** Gemma 4 E2B text dimensions (google/gemma-4-E2B-it config.json,
 *  text_config). */

/** The two layer kinds: a sliding layer sees the last `slidingWindow`
 *  tokens, a full layer every token before it. */
export type LayerType = 'sliding' | 'full';

/** The sizes of a Gemma 4 text model. */
export interface Gemma4Config {
  vocab: number;
  hidden: number;
  /** MLP width of the layers that compute their own keys and values. */
  ffn: number;
  layers: number;
  heads: number;
  /** Width of each layer's per-layer input (PLE). */
  pleDim: number;
  eps: number;
  /** Keys a sliding layer sees, the query's own included. */
  slidingWindow: number;
  layerTypes: readonly LayerType[];
  /** Head size, rope theta and the share of a head's pairs rope turns, per
   *  layer kind. Every layer has one kv head. */
  attention: Record<LayerType, { headDim: number; theta: number; rotary: number }>;
  /** The last layers read the keys and values of the last sliding and the
   *  last full layer before them, and have an MLP twice as wide. */
  kvSharedLayers: number;
  /** Most tokens a context holds. */
  maxPositions: number;
}

/** google/gemma-4-E2B-it. */
export const GEMMA4_E2B: Gemma4Config = {
  vocab: 262144,
  hidden: 1536,
  ffn: 6144,
  layers: 35,
  heads: 8,
  pleDim: 256,
  eps: 1e-6,
  slidingWindow: 512,
  // Every fifth layer is full.
  layerTypes: Array.from({ length: 35 }, (_, i) => (i % 5 === 4 ? 'full' : 'sliding')),
  attention: {
    sliding: { headDim: 256, theta: 10000, rotary: 1 },
    full: { headDim: 512, theta: 1000000, rotary: 0.25 },
  },
  kvSharedLayers: 20,
  maxPositions: 131072,
};

/** The first layer that reads shared keys and values. */
export const firstSharedLayer = (cfg: Gemma4Config): number => cfg.layers - cfg.kvSharedLayers;

/** The layer whose keys and values the shared layers of `type` read: the
 *  last one of that kind before them. */
export const kvSource = (cfg: Gemma4Config, type: LayerType): number =>
  cfg.layerTypes.lastIndexOf(type, firstSharedLayer(cfg) - 1);
