/** Text generation task: a conversation in, the model's answer out, a token
 *  at a time. Runs Gemma 4 E2B on the initRunntime() device, greedy. */

import {
  createResourceScope,
  defaultRoot,
  RunntimeError,
  supportsF16,
  warmUp,
} from '../../../core/internal.ts';
import { asLoadError, checkpointMismatch, requireTensor, rethrowRunError } from '../../errors.ts';
import {
  fetchJson,
  openWeights,
  throwIfAborted,
  type LoadOptions,
  type ModelPath,
} from '../../load.ts';
import { GEMMA4_E2B, type Gemma4Config } from '../../gemma4/config.ts';
import { createGemma4Generator, tableRows } from '../../gemma4/generator.ts';
import { Gemma4Model } from '../../gemma4/model.ts';
import {
  createGemma4Tokenizer,
  formatGemma4Chat,
  type Gemma4Message,
} from '../../gemma4/tokenizer.ts';
import { models } from '../../models.ts';

/** One turn of a conversation. */
export type ChatMessage = Gemma4Message;

/** What to load. Every field is optional; a missing one comes from
 *  models.textGeneration.GEMMA_4.E2B.DEFAULT. */
export interface TextGeneratorModel {
  /** The safetensors checkpoint, its weights in int4. */
  readonly modelPath?: ModelPath;
  /** The Hugging Face tokenizer.json. */
  readonly tokenizerPath?: string;
  /** Precision of the activations on the GPU. `f16` needs a device with
   *  `shader-f16`. Default: `f16` where the device has it, `f32` elsewhere. */
  readonly dtype?: 'f32' | 'f16';
}

/** How one answer is generated. */
export interface GenerateOptions {
  /** Most tokens the answer has. Default 256. */
  readonly maxNewTokens?: number;
  /** Called with each piece of the answer as it is generated. */
  readonly onToken?: (text: string) => void;
  /** Stops the answer after the token being generated. The call resolves
   *  with the text so far, an empty one for a signal aborted before it. */
  readonly signal?: AbortSignal;
}

/** The runner createTextGenerator returns. */
export interface TextGenerator {
  /** Gives the model's answer to a conversation, or to a text as one user
   *  message. A system message comes first. The answer ends at the model's
   *  end of turn or after `maxNewTokens`. Throws INVALID_ARGUMENT for an
   *  empty text or conversation, a role that is not `system`, `user` or
   *  `assistant`, a system message that is not the first, two assistant
   *  messages in a row, a `maxNewTokens` that is no positive integer, an
   *  `onToken` that is no function, a conversation of more tokens than the
   *  device takes in one buffer, or more tokens with `maxNewTokens` than the
   *  model's context or the device holds. An error `onToken` throws ends
   *  the answer, and the call rejects with that error, not wrapped. */
  generate(input: string | readonly ChatMessage[], options?: GenerateOptions): Promise<string>;
  /** Frees the weights and every GPU buffer the runner holds. */
  dispose(): void;
}

/** Tokens of an answer when `maxNewTokens` is not set. */
const DEFAULT_MAX_NEW_TOKENS = 256;
/** The two tables a forward reads rows of, by their names in the file. */
const EMBED = 'model.language_model.embed_tokens.weight';
const PER_LAYER = 'model.language_model.embed_tokens_per_layer.weight';
/** The roles a message may have. */
const ROLES: readonly string[] = ['system', 'user', 'assistant'];

/** What `onToken` threw, kept apart from an error of the run. */
class CallbackError extends Error {
  constructor(override readonly cause: unknown) {
    super('onToken threw');
  }
}

const invalid = (why: string) => new RunntimeError('INVALID_ARGUMENT', `generate: ${why}`);

/** The conversation `input` stands for. */
function messagesOf(input: string | readonly ChatMessage[]): readonly ChatMessage[] {
  if (typeof input === 'string') {
    if (input.trim() === '') throw invalid('text must not be empty');
    return [{ role: 'user', content: input }];
  }
  if (!Array.isArray(input) || input.length === 0) {
    throw invalid('input must be a text or a list of messages');
  }
  input.forEach((message: unknown, i) => {
    const valid =
      typeof message === 'object' &&
      message !== null &&
      'role' in message &&
      typeof message.role === 'string' &&
      ROLES.includes(message.role) &&
      'content' in message &&
      typeof message.content === 'string' &&
      message.content.trim() !== '';
    if (!valid) {
      throw invalid(
        `message ${i} needs a role of ${ROLES.join(', ')} and a text that is not empty`,
      );
    }
  });
  input.forEach(({ role }, i) => {
    if (role === 'system' && i > 0) throw invalid('a system message must be the first');
    // The model's template joins them into one turn, which this one does not.
    if (role === 'assistant' && input[i - 1]?.role === 'assistant') {
      throw invalid(`messages ${i - 1} and ${i} are both the assistant's`);
    }
  });
  return input;
}

/** Loads the checkpoint, warms the GPU path once, and returns the runner. */
export function createTextGenerator(
  config: TextGeneratorModel = {},
  opts: LoadOptions = {},
): Promise<TextGenerator> {
  return loadTextGenerator(GEMMA4_E2B, config, opts);
}

/** createTextGenerator on a model of `cfg`: the tests load a small one. */
export async function loadTextGenerator(
  cfg: Gemma4Config,
  config: TextGeneratorModel,
  opts: LoadOptions,
): Promise<TextGenerator> {
  const scope = createResourceScope();
  try {
    const root = defaultRoot();
    const defaults = models.textGeneration.GEMMA_4.E2B.DEFAULT;
    const {
      modelPath = defaults.modelPath,
      tokenizerPath = defaults.tokenizerPath,
      dtype = supportsF16() ? 'f16' : 'f32',
    } = config;

    // One cache key per file, using the whole path so files of two models
    // stay apart. Bump the version to invalidate.
    const cacheId = (path: ModelPath) =>
      typeof path === 'string' ? `gemma4-v1/${path.replace(/^https?:\/\//, '')}` : undefined;
    const sd = await openWeights(modelPath, {
      ...opts,
      cacheId: opts.cacheId ?? cacheId(modelPath),
    });
    const tokenizer = createGemma4Tokenizer(
      await fetchJson(tokenizerPath, { ...opts, cacheId: cacheId(tokenizerPath) }),
    );

    throwIfAborted(opts.signal);
    /** A table of the file, [vocab, width]. No parameter checks the
     *  per-layer one. */
    const table = (name: string, width: number) => {
      const tensor = requireTensor(sd, name, 'gemma4 checkpoint');
      if (tensor.shape.join() !== `${cfg.vocab},${width}`) {
        throw checkpointMismatch(
          'gemma4 checkpoint',
          `'${name}' is [${tensor.shape.join(', ')}], expected [${cfg.vocab}, ${width}]`,
        );
      }
      return tensor;
    };
    let embed = table(EMBED, cfg.hidden);
    const perLayer = table(PER_LAYER, cfg.layers * cfg.pleDim);

    // The head is the table as one weight. Checked before the download.
    const headBits = embed.kind === 'quant' ? embed.bits : dtype === 'f16' ? 16 : 32;
    const headBytes = (cfg.vocab * cfg.hidden * headBits) / 8;
    const limit = root.device.limits.maxStorageBufferBindingSize;
    if (headBytes > limit) {
      const mib = (bytes: number) => `${Math.ceil(bytes / 2 ** 20)} MiB`;
      throw new RunntimeError(
        'UNSUPPORTED_DEVICE',
        `text generation binds a weight of ${mib(headBytes)}, past this device's ` +
          `maxStorageBufferBindingSize of ${mib(limit)}. Request a higher one in tgpu.init: ` +
          '{ device: { requiredLimits: { maxStorageBufferBindingSize } } }',
      );
    }

    if (embed.kind === 'quant') {
      // The head uploads the same bytes the rows are read from: one download.
      const packed = embed.packed();
      const scales = embed.scales();
      embed = { ...embed, packed: () => packed, scales: () => scales };
      sd.tensors.set(EMBED, embed);
    }
    const embedRows = await tableRows(embed);
    throwIfAborted(opts.signal);
    const tables = {
      embed: embedRows,
      perLayer: await tableRows(perLayer, Math.sqrt(cfg.pleDim)),
    };

    throwIfAborted(opts.signal);
    const model = scope.track(new Gemma4Model(cfg));
    if (dtype === 'f16') model.half(root);
    // The per-layer table is no parameter, so its bytes are added: read by
    // now, and part of the total.
    const { onProgress } = opts;
    await model.loadStateDict(sd, {
      root,
      onProgress:
        onProgress &&
        ((name, done, total) =>
          onProgress(name, done + perLayer.byteLength, total + perLayer.byteLength)),
    });
    const generator = scope.track(createGemma4Generator(model, tables, root));

    // Compiles the kernels of a prompt and of a step, and turns a GPU error
    // into one load error.
    throwIfAborted(opts.signal);
    if (opts.warmUp !== false) {
      await warmUp(root.device, async () => {
        const first = await generator.start(tokenizer.encode(formatGemma4Chat([])), 1);
        return Float32Array.of(first, await generator.next(first));
      });
    }

    // A prompt's per-layer rows upload as one buffer, and so does each rope
    // table of a context, f32 and a head wide.
    const bufferBytes = Math.min(limit, root.device.limits.maxBufferSize);
    const rowBytes = cfg.layers * cfg.pleDim * (dtype === 'f16' ? 2 : 4);
    const maxPromptTokens = Math.floor(bufferBytes / rowBytes);
    const headDim = Math.max(...Object.values(cfg.attention).map((a) => a.headDim));
    const maxPositions = Math.min(cfg.maxPositions, Math.floor(bufferBytes / (headDim * 4)));
    const HIGHER_LIMITS =
      'request a higher maxStorageBufferBindingSize and maxBufferSize in tgpu.init';

    let disposed = false;
    const live = () => {
      if (disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'text generator is disposed');
    };
    // Calls run one after another: the generator holds one context.
    let queue: Promise<unknown> = Promise.resolve();
    const run = async (
      ids: readonly number[],
      maxNewTokens: number,
      { onToken, signal }: GenerateOptions,
    ) => {
      live();
      if (signal?.aborted) return '';
      const stream = tokenizer.createStreamDecoder();
      let text = '';
      const emit = (piece: string) => {
        text += piece;
        if (piece === '' || !onToken) return;
        try {
          onToken(piece);
        } catch (cause) {
          throw new CallbackError(cause);
        }
      };
      try {
        // The last token of the answer is not fed back.
        let token = await generator.start(ids, maxNewTokens - 1);
        live();
        for (let made = 1; !tokenizer.stopIds.includes(token); made++) {
          emit(stream.push(token));
          if (made === maxNewTokens || signal?.aborted) break;
          live();
          token = await generator.next(token);
          live();
        }
      } finally {
        if (!disposed) generator.trim();
      }
      emit(stream.flush());
      return text;
    };

    return {
      async generate(input, options) {
        live();
        const ids = tokenizer.encode(formatGemma4Chat(messagesOf(input)));
        const { maxNewTokens = DEFAULT_MAX_NEW_TOKENS, onToken } = options ?? {};
        if (!Number.isInteger(maxNewTokens) || maxNewTokens < 1) {
          throw invalid(`maxNewTokens must be a positive integer, got ${maxNewTokens}`);
        }
        if (onToken !== undefined && typeof onToken !== 'function') {
          throw invalid('onToken must be a function');
        }
        if (ids.length > maxPromptTokens) {
          throw invalid(
            `a conversation of ${ids.length} tokens is past the ${maxPromptTokens} this device takes: ${HIGHER_LIMITS}`,
          );
        }
        const positions = ids.length + maxNewTokens - 1;
        if (positions > cfg.maxPositions) {
          throw invalid(
            `${ids.length} tokens and ${maxNewTokens} more do not fit the model's context of ${cfg.maxPositions}`,
          );
        }
        if (positions > maxPositions) {
          throw invalid(
            `${ids.length} tokens and ${maxNewTokens} more are past the ${maxPositions} this device takes: ${HIGHER_LIMITS}`,
          );
        }
        const job = queue.then(() => run(ids, maxNewTokens, options ?? {}));
        queue = job.catch(() => undefined);
        return job.catch((err: unknown) => {
          if (err instanceof CallbackError) throw err.cause;
          return rethrowRunError(err);
        });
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
