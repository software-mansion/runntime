# RF-DETR Nano on runntime/core (draft example)

RF-DETR Nano object detection built on `runntime/core`, running fully on the
GPU. Video frames go in as a `GPUExternalTexture` with no copy through the
CPU. This is a working starting point for a zoo model, not one yet.

## Run

```sh
cd apps/rf-detr-nano
uv venv py/.venv && uv pip install -p py/.venv torch transformers safetensors huggingface_hub onnxruntime pillow
(cd py && ../py/.venv/bin/python convert.py)   # writes weights/rfdetr-nano.safetensors (f32, 109 MB, gitignored)
pnpm --filter runntime build
pnpm dev
```

- `http://localhost:5301/`: still images, video file or webcam. Add `?f16` for half precision.
- `http://localhost:5301/check.html`: compares with the ONNX reference in `public/ref`, writes `window.__check`.
- `http://localhost:5301/bench.html`: 10 warm-up and 100 timed `detect()` calls, writes `window.__bench`.
- `py/reference.py` regenerates `public/ref` from the ONNX export of the same model.

## Status

Measured on Apple M4 Pro with Chrome 159, `detect()` on a 640x480 GPUTexture:

| Precision | median  | dispatches |
| --------- | ------- | ---------- |
| f32       | 24.5 ms | 169        |
| f16       | 10.7 ms | 181        |

Detections on `cats.jpg` and `street.jpg` match the ONNX reference in both
precisions (f16: boxes within 0.6 px, scores within 0.007).

- **Weights:** `py/convert.py` folds layer scale into the next Linear, stacks q/k/v and bakes the window order into the position table.
- **Per frame:** four `captureFrame` stages replayed with `encodeReplay` into one command buffer, with the custom passes in between. One readback of the logits and box deltas.
- **Custom WGSL** in `src/kernels.ts`, for what `runntime/core` has no op for: preprocessing from a texture, the top-300 query selection with box refine and sine embedding, and the deformable-attention bilinear sampling.

## Left to do for a zoo model

- Move it into `packages/runntime/src/zoo` behind `createObjectDetector`, next to YOLO26.
- Host the converted weights on the Hub and register them in `models.ts`.
- Use the internal `imageToChw` in place of the custom preprocessing kernel.
- Add a parity manifest, GPU tests and the model benchmark zip, as the `testing` and `pr-review` skills describe.
- Performance: in f32 a hand-written WGSL implementation of the same model runs at 18 ms. The difference is `matmulTiledVec4` on Apple, where a matmul with no shared memory and 8x4 outputs per thread is about 1.55x faster. In f16 this example is the faster of the two.
