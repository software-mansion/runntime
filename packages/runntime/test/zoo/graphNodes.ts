/** Finds the nodes of one op in a model's graph, built on stand-in weights
 *  and inputs, with no GPU. */
import type { OpName, PendingOp, Value } from '../../src/core/graph/value.ts';

/** Every `op` node under `outputs`, each node once, in no set order. */
export function opNodes(op: OpName, ...outputs: Value[]): PendingOp[] {
  const seen = new Set<Value>();
  const nodes: PendingOp[] = [];
  const stack = [...outputs];
  while (stack.length > 0) {
    const v = stack.pop()!;
    if (seen.has(v)) continue;
    seen.add(v);
    if (!v.pending) continue;
    if (v.pending.op === op) nodes.push(v.pending);
    stack.push(...v.pending.inputs);
  }
  return nodes;
}

/** The one `op` node under `outputs` whose input `index` is `input`. */
export function nodeReading(op: OpName, input: Value, index: number, ...outputs: Value[]) {
  const nodes = opNodes(op, ...outputs).filter((n) => n.inputs[index] === input);
  if (nodes.length !== 1) {
    throw new Error(`expected one ${op} node reading that input, found ${nodes.length}`);
  }
  return nodes[0]!;
}
