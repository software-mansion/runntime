/** The runntime/core sample on the landing page, kept in a .ts file so it
 *  type-checks. The page shows only what follows the cut line. */

// ---cut---
import { nn, tensor, toArray, type Value } from 'runntime/core';

class Block extends nn.Module {
  fc1 = new nn.Linear(384, 1536, { activation: 'gelu' });
  fc2 = new nn.Linear(1536, 384);

  forward(x: Value) {
    return this.fc2.forward(this.fc1.forward(x), { addend: x });
  }
}

// 1. Weights load by name, straight from the PyTorch checkpoint.
const block = new Block();
await block.loadStateDict('/block.safetensors');

// 2. forward() only records the graph. toArray() submits it once.
const tokens = 16;
const x = tensor(new Float32Array(tokens * 384), [tokens, 384]);
const y = await toArray(block.forward(x));
console.log(y);
// Float32Array(6144)
