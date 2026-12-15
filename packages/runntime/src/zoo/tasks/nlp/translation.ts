/** Translation task: text in one language in, the same text in another
 *  out. Runs versorMT-EU10, which translates between any two of 10 European
 *  languages, on the initRunntime() device. */

import {
  createResourceScope,
  defaultRoot,
  RunntimeError,
  supportsF16,
  warmUp,
} from '../../../core/internal.ts';
import {
  fetchJson,
  openWeights,
  throwIfAborted,
  type LoadOptions,
  type ModelPath,
} from '../../load.ts';
import { asLoadError, rethrowRunError } from '../../errors.ts';
import { models } from '../../models.ts';
import { splitSource } from '../../versormt/chunks.ts';
import { parseConfig } from '../../versormt/config.ts';
import { VersorMT } from '../../versormt/model.ts';
import { createVersorMTTokenizer } from '../../versormt/tokenizer.ts';
import { createTranslator } from '../../versormt/translator.ts';

/** The languages versorMT-EU10 translates between, as ISO 639-1 codes:
 *  German, Greek, English, Spanish, French, Italian, Dutch, Polish,
 *  Portuguese and Romanian. */
export type TranslationLanguage =
  'de' | 'el' | 'en' | 'es' | 'fr' | 'it' | 'nl' | 'pl' | 'pt' | 'ro';

/** The direction of one translation. */
export interface TranslateOptions {
  /** The language of the text. */
  readonly from: TranslationLanguage;
  /** The language to translate it into. */
  readonly to: TranslationLanguage;
}

/** What to load. Every field is optional; a missing one comes from
 *  models.translation.VERSORMT.EU10.DEFAULT. */
export interface TranslationModel {
  /** The safetensors checkpoint. */
  readonly modelPath?: ModelPath;
  /** The model's config.json: its sizes, languages and decoding settings. */
  readonly configPath?: string;
  /** The Hugging Face tokenizer.json. */
  readonly tokenizerPath?: string;
  /** Precision on the GPU. `f16` runs the whole model in half precision,
   *  weights and activations, for half the memory traffic. Needs a device
   *  with `shader-f16`. Default: `f16` where the device has it, `f32`
   *  elsewhere. Either loads any weight file. */
  readonly dtype?: 'f32' | 'f16';
}

export interface Translation {
  /** Text in `from` in, the same text in `to` out. A text of any length
   *  works: it is translated one sentence at a time, and its line breaks
   *  are kept. Throws INVALID_ARGUMENT for empty text, a language the model
   *  does not translate, or `from` equal to `to`. */
  translate(text: string, options: TranslateOptions): Promise<string>;
  /** Frees the weights and every GPU buffer the runner holds. */
  dispose(): void;
}

/** Loads the checkpoint, warms the GPU path once, and returns the runner. */
export async function createTranslation(
  config: TranslationModel = {},
  opts: LoadOptions = {},
): Promise<Translation> {
  const scope = createResourceScope();
  try {
    const root = defaultRoot();
    const defaults = models.translation.VERSORMT.EU10.DEFAULT;
    const {
      modelPath = defaults.modelPath,
      configPath = defaults.configPath,
      tokenizerPath = defaults.tokenizerPath,
      dtype = supportsF16() ? 'f16' : 'f32',
    } = config;

    // One cache key per file, using the whole path so files of two models
    // stay apart. Bump the version to invalidate.
    const cacheId = (path: ModelPath) =>
      typeof path === 'string' ? `versormt-v1/${path.replace(/^https?:\/\//, '')}` : undefined;
    const sd = await openWeights(modelPath, {
      ...opts,
      cacheId: opts.cacheId ?? cacheId(modelPath),
    });
    const cfg = parseConfig(await fetchJson(configPath, { ...opts, cacheId: cacheId(configPath) }));
    const tokenizer = createVersorMTTokenizer(
      await fetchJson(tokenizerPath, { ...opts, cacheId: cacheId(tokenizerPath) }),
      cfg,
    );

    throwIfAborted(opts.signal);
    const model = scope.track(new VersorMT(cfg));
    if (dtype === 'f16') model.half(root);
    await model.loadStateDict(sd, { root, onProgress: opts.onProgress });
    await model.buildOutputTable(root);
    const translator = scope.track(createTranslator(model, root));
    // The model reads at most maxLength tokens, and its translation stops
    // there too. A translation often runs longer than its source, so a
    // sentence past half of that is cut.
    const budget = Math.floor(cfg.maxLength / 2);

    // Compiles the kernels, and turns a GPU error into one load error.
    throwIfAborted(opts.signal);
    if (opts.warmUp !== false) {
      await warmUp(root.device, async () => {
        const { ids } = await translator.translate(tokenizer.encode('Hallo.'), 'de', 'en');
        return Float32Array.from(ids);
      });
    }

    let disposed = false;
    // Calls run one after another: the translator reuses its caches.
    let queue: Promise<unknown> = Promise.resolve();
    const run = async (text: string, { from, to }: TranslateOptions) => {
      let out = '';
      for (const chunk of splitSource(text, from, tokenizer.encode, budget)) {
        const { ids } = await translator.translate(chunk.ids, from, to);
        out += tokenizer.decode(ids) + chunk.after;
      }
      return out;
    };

    return {
      async translate(text, options) {
        if (disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'translation is disposed');
        if (typeof text !== 'string' || text.trim() === '') {
          throw new RunntimeError('INVALID_ARGUMENT', 'translate: text must be a non-empty string');
        }
        const from = options?.from;
        const to = options?.to;
        for (const language of [from, to]) {
          if (typeof language !== 'string' || !cfg.languages.includes(language)) {
            throw new RunntimeError(
              'INVALID_ARGUMENT',
              `translate: language must be one of ${cfg.languages.join(', ')}, got ${language}`,
            );
          }
        }
        if (from === to) {
          throw new RunntimeError('INVALID_ARGUMENT', `translate: from and to are both ${from}`);
        }
        const job = queue.then(() => run(text, options));
        queue = job.catch(() => undefined);
        return job.catch(rethrowRunError);
      },
      dispose() {
        disposed = true;
        scope.dispose();
      },
    };
  } catch (err) {
    scope.dispose();
    throw asLoadError(err, opts.signal);
  }
}
