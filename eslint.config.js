import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import prettier from 'eslint-config-prettier';
import globals from 'globals';

/** Globals React Native (Hermes) lacks. `allowedIn` is the one file that may
 *  use the global, behind a check that it exists. */
const restrictedGlobals = [
  {
    name: 'Float16Array',
    message:
      'React Native (Hermes) has no Float16Array. Use f16ToF32 or f32ArrayToF16Bits, which work without it.',
    allowedIn: 'packages/runntime/src/core/weights/convert.ts',
  },
  {
    name: 'MessageChannel',
    message:
      'React Native (Hermes) has no MessageChannel. Check that it exists, as asyncCompile.ts does.',
    allowedIn: 'packages/runntime/src/core/gpu/asyncCompile.ts',
  },
];

/** A no-restricted-globals block for `files` that restricts the `restricted` globals. */
function restrictGlobals(files, restricted) {
  return {
    files,
    rules: {
      'no-restricted-globals': [
        'error',
        ...restricted.map(({ name, message }) => ({ name, message })),
      ],
    },
  };
}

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
  restrictGlobals(['packages/runntime/src/**'], restrictedGlobals),
  // A later block replaces the rule, so each allowed file lists every global but its own.
  ...restrictedGlobals.map((allowed) =>
    restrictGlobals(
      [allowed.allowedIn],
      restrictedGlobals.filter((other) => other !== allowed),
    ),
  ),
  prettier, // must be last — disables formatting rules
);
