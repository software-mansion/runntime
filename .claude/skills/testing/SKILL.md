---
name: testing
description: How to write and run tests and benchmarks in this repo. Use whenever adding, changing or reviewing a test in packages/runntime/test, adding or changing a kernel or a kernel route, fixing a bug, or benchmarking a change.
---

# Testing

- Vitest, configured in `packages/runntime/vitest.config.ts`. `pnpm test`
  runs everything, `pnpm --filter runntime test:unit` only the Node tests,
  `pnpm --filter runntime test:gpu` only the GPU tests.
- Tests live in `packages/runntime/test`, never in `src`, and the test path
  mirrors the source path: `src/core/weights/convert.ts` is tested in
  `test/core/weights/convert.test.ts`. Import the source with its `.ts`
  extension.
- `*.test.ts` runs in Node with no GPU. `*.gpu.test.ts` runs in headless
  Chromium on the machine's real GPU (Vitest browser mode, Playwright).
  `test/gpu.ts` gives it the device (`gpu()`), uploads freed when the test
  ends (`upload`), feature skips (`requireFeature`), the float check
  (`expectClose`), seeded inputs (`randomF32`) and f16 rounding for
  references (`roundF16`). CI runners have no GPU, so the GPU tests run
  locally: run `test:gpu` before pushing any change to code that has a
  `*.gpu.test.ts` (kernels, dispatch, layers, task runners).
- Write the test once and put the cases in a list that `it.each` runs.
  Adding a case should be one line.
- Expected values come from the math, worked out by hand or from Hugging
  Face / PyTorch, never from running our code and copying its output. A CPU
  reference for a kernel is a plain loop written from the formula, not one
  that reuses the kernel's helpers, or a bug in them passes in both.
- A bug fix adds a case that fails without the fix.
- Compare floats with a tolerance (`|got - want| <= atol + rtol * |want|`)
  and let NaN fail. For f16, round the inputs to f16 before computing the
  reference.
- No snapshots of generated WGSL. They break on every refactor and catch
  nothing.
- A test that needs a device feature the machine lacks (`shader-f16`,
  `subgroups`) skips with a reason. It never passes silently.
- A known bug that is not fixed yet is an `it.fails` case with a comment
  naming the bug. The fix turns it into a plain `it`.

## Kernels

- Every kernel has a `*.gpu.test.ts` suite whose path mirrors the kernel's
  file under `src/core/kernels/`: `kernels/matmul/matmulGemv.ts` is tested in
  `test/core/kernels/matmul/matmulGemv.gpu.test.ts`. It runs the kernel
  through its op on a real device and checks the output against golden values
  from a trusted source (PyTorch, Hugging Face) or, where none fits, a plain
  CPU loop written from the formula.
- The cases cover, where the kernel allows them: very large inputs (buffers
  past 2^24 elements, near `maxStorageBufferBindingSize`), empty inputs, a
  dtype other than the declared one, sizes past a kernel's limit (it throws,
  it does not return garbage), and unusual shapes (1×1, odd sizes, sizes that
  are not a multiple of the tile or vec4 width).
- Cover every route a kernel can take: matmul alone has plain, gemv, gemvVec4, smallm,
  tiled and tiledVec4, each picked by shape and device features.
- A new route in a kernel lands with the cases that cover it fully: every
  dtype it runs, every option it handles, and shapes on both sides of each
  threshold that picks it, so the cases show which inputs take the route and
  which fall back.
- A case written for one route says so in a comment: the route it takes and
  the condition that picks it (`// smallm: m % 4 == 0, m <= 32, subgroups`).
  When the condition changes, the comment shows which cases to move.
- Run the suite after every meaningful change while tuning a kernel. A change
  to a kernel already on `main` also gets an A/B run against `main`'s output:
  any difference that was not intended means the suite is missing a case, so
  add it.

## Zoo

- Each model is tested against its PyTorch reference on the same inputs,
  corner cases included. Where our output differs on purpose, the test says
  why.

## Parity

- A parity test compares a zoo model with saved outputs of its PyTorch
  reference, variant by variant: `test/zoo/<model>/model.parity.ts`, with
  the variants, inputs and thresholds in `parity.manifest.ts` next to it.
  `test/parity` holds what they share: the metrics, the manifest types, the
  reference reader and `runParity`, which runs every variant and a model
  broken on purpose against the thresholds and writes the report. A model's
  test file holds only how to load the model, what to measure and how to
  break its weights.
- `pnpm test:parity` runs them in headless Chromium on the real GPU, from
  their own config, `vitest.parity.config.ts`. `pnpm test` and CI never
  run them. Run it before merging a change to kernels, routing or the zoo,
  and paste the tables from `packages/runntime/.parity/results` into the
  pull request.
- A run downloads the `modelPath` file of each variant once. With
  `RUNNTIME_PARITY_WEIGHTS_DIR` set it reads them from that folder, each at
  the path of its URL
  (`<dir>/software-mansion/runntime-<model>/resolve/main/<size>/<precision>/model.safetensors`).
  A model's other files, like its tokenizer, still come from the network.
- References come from `tools/parity`, one script per model:
  `uv run python -m runntime_parity.minilm`. It runs the released model on
  the fixed inputs on the CPU and saves the inputs, the outputs, the
  reference noise (how far the same model run in f64 is from them), the f16
  noise (the same model in `model.half()` against f64) and the library
  versions. Tests read them from `RUNNTIME_PARITY_DIR`,
  `~/.cache/runntime-parity` by default. A missing reference fails the
  test, and so does a stale one: `meta.json` has to agree with the manifest
  on the reference, the input count and the manifest's `settings`, and hold
  the f16 noise when a threshold counts in it.
- Every entry in `models.ts` needs a variant in a manifest:
  `test/parity/coverage.test.ts` fails in CI without one. A new model lands
  with its manifest, never on the pending list.
- Every threshold names its source, and each model's test also runs a
  model broken on purpose that has to fail all of them. A threshold with a
  known, unfixed difference runs as `it.fails`, with the reason in
  `knownIssue` in the manifest; removing the field turns it back into a
  plain test.
- An f32 variant's cosine gate is nine times the reference noise,
  `COSINE_WITHIN_NOISE`; an f16 variant's is nine times the f16 noise,
  `COSINE_WITHIN_F16_NOISE`, at most the methodology's 1e-3.
- A model that differs from its reference by design counts no gate in
  noise: its manifest gives each gate an explicit threshold whose source
  says why, and its reference saves an empty `noise`. Only a person
  decides that a difference is by design: an agent that finds one asks
  before relying on it, and the pull request names the difference.
- A ranking or top-1 difference counts as a miss only where the reference
  scores the items further apart than the variant's margin. Inside the
  margin it is a near-tie: the report counts it, no threshold gates it.

## Performance

- A change to kernels, `core` or the zoo is benchmarked on the models it
  touches, before and after. The pull request description carries the A/B
  report. Performance stays the same or gets better.
- Benchmarks always run on the same machine, and every run is saved to a file,
  so a slow regression over many PRs shows up.
- A change to a kernel gets a kernel A/B against `main`:
  `pnpm --filter runntime bench:ab kernels [-b <ref>] [-k matmul,reduce]`.
  It copies `src` of the commit the checkout left the base ref at to
  `.bench/base`, runs both copies in one headless Chromium page on the same
  inputs with their rounds interleaved, and prints a table, with a markdown
  copy for the pull request in `.bench/results/report.md`. A row says
  `faster` or `slower` only past the noise: both versions' interquartile
  spread, at least 3%.
- The table's last column is the largest difference between A's and B's
  outputs. Anything but 0 on a kernel the change did not mean to touch is a
  bug, or a case the GPU tests are missing.
- Cases live in `bench/kernels/<kernel>.ab.ts`, one per route the dispatch
  can pick, with shapes from the zoo models. A new route gets a case.
- Close the GPU-heavy apps before a run, and run on power. A row that flips
  between runs is noise, not a result.
