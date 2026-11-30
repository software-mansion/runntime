/** Zero checkpoints of the privacy filter, for the tests that load one. */
import { HIDDEN } from '../../../src/zoo/privacy-filter/model.ts';
import { safetensorsFile } from '../../core/weights/checkpoint.ts';

/** The tensor shapes of the official openai/privacy-filter checkpoint, in
 *  the transformers layout, for a model of `dims`. */
export function hfShapes(dims: {
  blocks: number;
  experts: number;
  vocab: number;
  logits: number;
}): Record<string, number[]> {
  const { blocks, experts, vocab, logits } = dims;
  // q is 14 heads of 64, k and v 2 heads each.
  const [q, kv] = [896, 128];
  const shapes: Record<string, number[]> = {
    'model.embed_tokens.weight': [vocab, HIDDEN],
    'model.norm.weight': [HIDDEN],
    'score.weight': [logits, HIDDEN],
    'score.bias': [logits],
  };
  for (let n = 0; n < blocks; n++) {
    const layer = `model.layers.${n}`;
    Object.assign(shapes, {
      [`${layer}.input_layernorm.weight`]: [HIDDEN],
      [`${layer}.post_attention_layernorm.weight`]: [HIDDEN],
      [`${layer}.self_attn.q_proj.weight`]: [q, HIDDEN],
      [`${layer}.self_attn.q_proj.bias`]: [q],
      [`${layer}.self_attn.k_proj.weight`]: [kv, HIDDEN],
      [`${layer}.self_attn.k_proj.bias`]: [kv],
      [`${layer}.self_attn.v_proj.weight`]: [kv, HIDDEN],
      [`${layer}.self_attn.v_proj.bias`]: [kv],
      [`${layer}.self_attn.o_proj.weight`]: [HIDDEN, q],
      [`${layer}.self_attn.o_proj.bias`]: [HIDDEN],
      [`${layer}.self_attn.sinks`]: [14],
      [`${layer}.mlp.router.weight`]: [experts, HIDDEN],
      [`${layer}.mlp.router.bias`]: [experts],
      [`${layer}.mlp.experts.gate_up_proj`]: [experts, HIDDEN, 2 * HIDDEN],
      [`${layer}.mlp.experts.gate_up_proj_bias`]: [experts, 2 * HIDDEN],
      [`${layer}.mlp.experts.down_proj`]: [experts, HIDDEN, HIDDEN],
      [`${layer}.mlp.experts.down_proj_bias`]: [experts, HIDDEN],
    });
  }
  return shapes;
}

/** An F32 safetensors file of zeros with `shapes`, names sorted as a
 *  safetensors file holds them. */
export function zeroFile(shapes: Record<string, number[]>): Uint8Array {
  return safetensorsFile(
    Object.fromEntries(
      Object.keys(shapes)
        .sort()
        .map((name) => {
          const shape = shapes[name]!;
          return [name, { data: new Float32Array(shape.reduce((a, b) => a * b, 1)), shape }];
        }),
    ),
  );
}
