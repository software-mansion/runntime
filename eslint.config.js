import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import prettier from 'eslint-config-prettier';
import globals from 'globals';

const noFloat16Array = {
  name: 'Float16Array',
  message:
    'React Native (Hermes) has no Float16Array. Use f16ToF32 or f32ArrayToF16Bits, which work without it.',
};
const noMessageChannel = {
  name: 'MessageChannel',
  message:
    'React Native (Hermes) has no MessageChannel. Check that it exists, as asyncCompile.ts does.',
};

export default tseslint.config(
  {
    // `ignores` must be the only key here, otherwise it stops applying globally
    ignores: [
      '**/dist/**',
      '**/node_modules/**',
      '**/.astro/**',
      '**/.bench/**',
      '**/.venv/**',
      '.claude/**',
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    languageOptions: {
      globals: { ...globals.node, ...globals.browser },
    },
    rules: {
      '@typescript-eslint/no-unused-vars': [
        'warn',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
      // only flag a destructuring pattern when every binding in it could be const
      'prefer-const': ['error', { destructuring: 'all' }],
    },
  },
  {
    files: ['packages/runntime/src/**'],
    rules: { 'no-restricted-globals': ['error', noFloat16Array, noMessageChannel] },
  },
  // each of these holds the one use of a global, behind a check that it exists
  {
    files: ['packages/runntime/src/core/weights/convert.ts'],
    rules: { 'no-restricted-globals': ['error', noMessageChannel] },
  },
  {
    files: ['packages/runntime/src/core/gpu/asyncCompile.ts'],
    rules: { 'no-restricted-globals': ['error', noFloat16Array] },
  },
  prettier, // must be last — disables formatting rules
);
