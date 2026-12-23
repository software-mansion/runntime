---
name: code-style
description: How to write and review code, comments and docs in this repo. Use whenever writing, editing or reviewing TypeScript in packages/runntime, code samples or prose in apps/docs, or before finishing any change.
---

# Code style

Write the least code that solves the task, in the style of the code around
it. How the engine works is in `AGENTS.md`; this file is about how to write.
Short bad/good pairs are in [examples.md](examples.md).

## Scope

- Do what was asked. The smallest diff that solves it is the best one.
- Simple means no extras, not a weaker fix. When the problem needs a
  harder solution (an edge case that can happen, a new kernel, a fix in
  the right place instead of a patch at the symptom), write it.
- No abstraction, option, parameter or generic type with one caller.
  Repeating similar code is fine; make a helper when it is needed in a
  third place.
- Validate at the public API (`create<Task>()`, runner methods). Inside the
  library, trust the types and skip checks for cases that cannot happen.
- A throw the user can see is a `RunntimeError` with a code, never a plain
  `Error`: apps check `err.code`, not the message. A new code also goes in
  the table in `apps/docs/src/content/docs/zoo/error-handling.mdx`.
- No fallbacks, "just in case" config, or code that keeps an old name or
  old behaviour working after a change. If it is not needed now, it is
  not written.
- Leave unrelated code alone: no refactors, renames or reformatting
  outside the task.
- Reuse what exists before adding: a helper in `core`, a pattern from a
  sibling task or model. A new file only when nothing fits.
- Delete dead code. Do not comment it out.

## Structure

- A new file starts with a doc comment: what the file is, one or two lines.
- A function does one thing and its name says what. Return early instead
  of nesting ifs.
- Numbers get a named constant with its unit or meaning in a doc comment,
  like `TICK_SAMPLES` or `MAX_SEGMENT_SECONDS`.
- Keep logic in pure functions: data in, result out. The code that runs
  the GPU, fetches files or holds state calls them.
- Match the file: naming, error messages, how options and defaults are
  destructured. If you see a better way, do not mix two styles: change
  every place in its own PR, or suggest it and leave it.
- Structure a model so its module tree matches the checkpoint: field
  names and nesting follow the state-dict keys, in their case
  (`self_attn`, `LayerNorm`, `model.decoder.embed_tokens`), so loading
  needs no renames. Moonshine, MiniLM and EmbeddingGemma 2 are the
  examples.
- Weights load as the checkpoint stores them. A state-dict hook only
  builds a derived tensor (a table computed on the CPU, a norm offset
  added back), under the checkpoint-named parent. A tensor the model never
  reads goes in the module's `ignoredTensors`, never in a hook that
  deletes it. A hook never reorders, splits, stacks or transposes a
  checkpoint weight to fit a kernel: that breaks quantized weights and
  hides the model's layout in load code. Fit the forward to the weight
  instead, and when core cannot run it, add the option or module to core:
  - a score scale goes to `sdpa`'s `scale`, never into q or k;
  - the pairs a rope rotates go to `rope`'s `layout`, never into the
    order of the q and k rows;
  - a fused projection stays one Linear and its output is sliced; a
    gate-first SwiGLU weight runs `swigluChunk(x, { gateFirst: true })`;
  - Linears that read the same input and run as one matmul get an
    `nn.FusedLinear` over them as one more field;
  - experts that each row picks one of get an `nn.RoutedLinear` over
    them as one more field.
- Keep a concept in one place. Two copies of the same logic drift apart.

## Types

- Avoid type assertions (`as T`, `as unknown as T`). An assertion makes
  the compiler trust you, and nothing checks it again when the code
  around it changes. `as const` is not one of them: keep it.
- Narrow with `typeof`, `instanceof` or `in` instead. When the same check
  is needed in more than one place, make it a type guard
  (`(x: unknown): x is T`), like `isRunntimeError`.
- Data that comes in as `unknown` gets checked, not cast: a config
  file, a safetensors header, a caught error. A config that does not fit
  the model is a `CHECKPOINT_MISMATCH`, a bad caller value an
  `INVALID_ARGUMENT`. For a caught error, use `isRunntimeError(err)` and
  `messageOf(err)`.
- To check an object literal against a type, use `satisfies`, not `as`.
- Cast only where the types cannot say what is true, like TypeGPU's
  `d.vec4h` used as `d.Vec4f`, or a `readonly` array that
  `Array.isArray` does not narrow.
- `arr[i]!` is fine when a loop bound or a length check already
  guarantees the index (`noUncheckedIndexedAccess` is on).

## Comments

- Describe the code as it is now. No history: "changed", "previously",
  "now uses", "new", "fixed", "no longer". History goes in the commit.
- Say why, not what. A comment that repeats the code is deleted.
- Short: one line if it fits. Plain words, and the exact term when it is the
  right one (EOS, KV cache, subgroup, letterbox).
- Every export gets a doc comment: what it does, units, defaults, what it
  returns or throws. Internal code only where the reason is not obvious.
- No filler: "Note:", "IMPORTANT", "This function...", "Helper to...",
  "Simply", emojis.
- Do not over-explain. Obvious code gets no comment.
- Doc comments on exports are standard JSDoc and say only what the caller has
  to know. Leave out implementation details: conversions, padding, who calls
  it, checks whose error already explains itself.

  ```ts
  // Bad: a page of internals in a tooltip.
  /** Makes a Value from data on the CPU or on the GPU, the way to get model
   *  input into a graph. A Float32Array is copied into a new GPU buffer,
   *  converted when the shape is f16. A TypeGPU storage buffer or a raw
   *  GPUBuffer is used as is, so what is written to it later is what the Value
   *  holds. An f16 shape with an odd element count needs room for one more
   *  element. Throws UNSUPPORTED_DEVICE for one larger than a shader can bind. */

  // Good
  /**
   * Makes a Value from a Float32Array or a GPU buffer.
   *
   * @param data A Float32Array is copied to the GPU. A GPU buffer is used
   *   without a copy and needs STORAGE usage.
   * @param shape The dims, like [3, 224, 224], or a ValueMeta.
   * @param dtype f32 by default.
   */
  ```

## Docs (apps/docs)

- Same rules for prose: short sentences, plain words, present tense.
- Say what the user gets and how to use it. Implementation details only when
  they change what the user does.
- Code samples are the shortest code that runs. Steps done in order are
  numbered (`// 1. Load the model once.`). Comments say what matters in the step,
  not the syntax.
- Usage samples are ` ```ts twoslash `: the docs build type-checks them.
  Setup the reader does not need goes above `// ---cut---`. A sample runs
  as a module, so no `return` outside a function. Type shapes
  (`interface DepthMap { ... }`) stay plain ` ```ts `.
- Show the expected output in a comment: `// 0.68, related`.
- Give formats, units and numbers, not vague words: "mono samples at
  16 kHz", "every half second", not "audio data", "regularly".
- Benchmark numbers come from measured runs only.

## Before finishing

Read your own diff and check:

1. Can any line, parameter, option or file be deleted and the task still
   works?
2. Does any new helper or type have one caller?
3. Does any comment talk about the past or repeat the code?
4. Does any type assertion skip a check the compiler could make?
5. Does it look like the code next to it?
6. Does any state-dict hook move a checkpoint weight around instead of
   building a derived tensor, or delete a tensor `ignoredTensors` should
   list?

Fix what you find, then finish.
