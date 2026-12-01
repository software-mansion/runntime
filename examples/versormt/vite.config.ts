import { fileURLToPath } from 'node:url';
import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vite';

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  plugins: [typegpu()],
  // The model code is the workspace's runntime source, so the page takes
  // TypeGPU and the tokenizer from the same place: one copy of each.
  resolve: {
    alias: {
      typegpu: at('../../packages/runntime/node_modules/typegpu'),
      '@huggingface/tokenizers': at('../../packages/runntime/node_modules/@huggingface/tokenizers'),
    },
  },
  server: { fs: { allow: [at('../..')] } },
});
