---
name: model-port
description: The order of the steps of porting a model to the zoo, from picking the reference to the Hub upload and the docs, and how the work splits into pull requests. Use when adding a model, a size or a precision to the zoo, and when planning or reviewing such a port.
---

# Porting a model

A port is the steps below, in order. Each numbered step but the third is a
pull request of its own, stacked on the one before it. Each can merge
without the next: its tests pass and `main` works with it. This file holds
the order. The rules of a step are in the skill or file it names.

## Before any code

- Pick the reference: a released model, by its repository and revision.
  Every later step compares against it, and the parity manifest names it.
- Read the license of its code and of its weights. It has to allow hosting
  a converted copy of the weights. When it is unclear, stop and ask.
- Read the reference's code and list what it runs: the ops and layers, and
  what happens before and after the model. Mark what `core` does not have,
  and what a model of the zoo already has.
- A port runs what the reference runs. No chunking, sampling or cleanup of
  its own that changes the output. Where the output differs on purpose, the
  test says why ([`testing`](../testing/SKILL.md), "Zoo").

## 1. Core

- The ops, kernels and layers the model needs and `core` lacks, in a pull
  request of their own, before the model, with their tests and the kernel
  A/B ([`testing`](../testing/SKILL.md), "Kernels" and "Performance").
  Pieces that have nothing to do with each other get one pull request each.

## 2. The model

- The model in `src/zoo/<model>` and nothing else
  ([`pr-review`](../pr-review/SKILL.md) under `src/zoo`), with its unit and
  GPU tests in `test/zoo/<model>` ([`testing`](../testing/SKILL.md), "Zoo").
- A task that has a runner gets the model in it here. A new task's runner
  is the next pull request.
- No entry in `src/zoo/models.ts` yet: an entry lands with its parity
  variant. Until then the model loads from a path the caller gives.

## 3. How fast it is

Before the model's pull request opens:

- Write the benchmark and run it on a local weights file
  ([`testing`](../testing/SKILL.md), "Model benchmark"). It is written
  once: the last step runs the same file again.
- The aim is a model faster than the other engines on the same inputs, at
  an output that passes the same check. How far that goes depends on the
  model.
- A model that is slower where it could be faster goes back to step 1: a
  kernel, a route or an epilogue in `core`, in a pull request before the
  model's, then the benchmark again.
- The model's pull request carries the result file of that run, and says
  where the model is not the fastest and why.

## 4. A new task

- The runner of a task the zoo does not have, `create<Task>()` in
  `src/zoo/tasks`, with its tests, in a pull request after the model's
  ([`pr-review`](../pr-review/SKILL.md) under `src/zoo`).

## 5. Parity and the weights

In this order:

- The reference outputs: a script in `tools/parity`, on fixed inputs
  ([`testing`](../testing/SKILL.md), "Parity").
- The parity test and its manifest in `test/zoo/<model>`, run on a local
  weights file first.
- The weights, as safetensors: the checkpoint's tensors under their own
  names, float or quantized with `tools/python`. What the model needs done
  to them happens at load, in `transformStateDict`, never in the file.
  Change a tensor there only when the model needs it to run, or when the
  benchmark shows it is faster.
- The Hub repository: its files laid out as the comment at the top of
  `src/zoo/models.ts` says, the `config.json`
  [`pr-review`](../pr-review/SKILL.md) asks for under `src/zoo`, and a
  model card that names the reference and its license. A person uploads,
  always: an agent prepares the files and says what goes where.
- The entries in `src/zoo/models.ts`, one per hosted size and precision,
  each with a variant in the manifest.
- `pnpm test:parity` on the hosted files, its tables in the pull request.

## 6. The docs

- The page of the task in `apps/docs/src/content/docs/zoo`: how to call the
  model, and its row in the table of models. A new task gets a page. Read
  `apps/docs/AGENTS.md` first.
- The live demo in `apps/docs/src/demos`, on that page. A task that has a
  demo gets the model as a choice in it.
- The row of the model in "Supported models" of the root `README.md`.

## 7. The report

- The benchmark again, whole, on the hosted weights and the commit the
  port ends on, then the report ([`testing`](../testing/SKILL.md), "Model
  benchmark").
- The numbers on the docs benchmarks page come from that result file, and
  the pull request carries the zip.

## More sizes and precisions

- Each is a pull request after the first size's parity: the files on the
  Hub and their place in `config.json`, the entries in `models.ts`, the
  variants in the manifest, the rows in the benchmark, the sizes on the docs
  page.
