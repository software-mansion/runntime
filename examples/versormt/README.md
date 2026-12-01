# versorMT demo

Type text, pick two of the 10 languages, translate on your GPU. Runs the
model from this branch's `packages/runntime/src/zoo/versormt`, not from npm:
the model is not released yet.

```bash
npm install
npx vite
```

The page loads three files from `public/model/` (not in git):

- `config.json`: from the Hugging Face repo `software-mansion/versorMT-EU10`
  (private).
- `model.f16.safetensors`: that repo's `model/safetensors/fp32/model.safetensors`
  with every F32 tensor stored as F16 (89 MB).
- `tokenizer.json`: that repo's `model/tokenizer.model` converted with
  `tokenizers`' `SentencePieceUnigramTokenizer.from_spm`. It gives the same
  ids as SentencePiece on the test sentences.

It needs WebGPU. Without `shader-f16` it runs in f32 from the same file.
