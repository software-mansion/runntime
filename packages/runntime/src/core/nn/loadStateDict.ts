/** Streaming state-dict loader: transform hooks, then a name check over
 *  headers alone, then per-tensor fetch, adapt, preprocess and upload. Peak
 *  host memory is one tensor's working set. */
import type { TgpuRoot } from 'typegpu';
import { uploadF16, uploadF32, uploadU32 } from '../gpu/buffers.ts';
import { RunntimeError } from '../error.ts';
import { defaultRoot } from '../gpu/context.ts';
import { inGpuErrorScopes } from '../gpu/errorScopes.ts';
import { type GpuBufferRef, materialized, type Value, type ValueMeta } from '../graph/value.ts';
import { bf16ToF16Bits, f32ArrayToF16Bits } from '../weights/convert.ts';
import {
  deriveFromTensors,
  type DerivedTensor,
  type FileSource,
  type FileTensor,
  type LazyStateDict,
} from '../weights/safetensors.ts';
import { CpuParameter, type AnyModule } from './module.ts';

/** Turns one loaded tensor into the Value its parameter holds. `shape` is
 *  the parameter's, and its dtype decides the buffer. */
export type UploadFn = (data: Float32Array | Uint32Array | Uint16Array, shape: ValueMeta) => Value;

/** Options of loadStateDict. */
export interface LoadStateDictOpts {
  /** The GPU to upload onto. Default: the initRunntime() device. */
  root?: TgpuRoot;
  /** Custom sink overriding the default GPU upload. */
  upload?: UploadFn;
  /** After each bound tensor: cumulative file bytes done / total. */
  onProgress?: (name: string, doneBytes: number, totalBytes: number) => void;
  /** Whether a tensor in the file that no parameter reads, and that no
   *  module lists in `ignoredTensors`, is an error (CHECKPOINT_MISMATCH)
   *  rather than a warning. Default false, like PyTorch's `strict=False`:
   *  the tensor is left unbound. A parameter the file lacks is always an
   *  error, as it has no value to fall back to. */
  strict?: boolean;
}

/** The default GPU upload.
 *
 *  The shape decides the buffer, not the array type, so f32 data bound for a
 *  narrower parameter converts here. That is what makes `model.half()` work
 *  against a loader that only produces f32: uploading f32 words into an f16
 *  slot would otherwise build an f32 buffer wearing an f16 label, with no error
 *  and garbage in every kernel that reads it.
 *
 *  The Value's dispose() destroys the buffer. A module's own dispose() frees
 *  the Values bound to it. */
export function gpuUpload(root: TgpuRoot): UploadFn {
  const owning = (shape: ValueMeta, buffer: GpuBufferRef) =>
    materialized(shape, buffer, () => buffer.destroy());
  return (data, shape) => {
    if (data instanceof Uint16Array) {
      if (shape.dtype !== 'f16') {
        throw new Error(`upload: halfword data needs an f16 shape, got '${shape.dtype}'`);
      }
      return owning(shape, uploadF16(root, data));
    }
    if (data instanceof Uint32Array) {
      if (shape.dtype !== 'quantW') {
        throw new Error(`upload: word data needs a quantW shape, got '${shape.dtype}'`);
      }
      return owning(shape, uploadU32(root, data));
    }
    if (shape.dtype === 'f16') {
      return owning(shape, uploadF16(root, f32ArrayToF16Bits(data).data));
    }
    if (shape.dtype !== 'f32') {
      throw new Error(`upload: cannot fill a '${shape.dtype}' parameter from f32 data`);
    }
    return owning(shape, uploadF32(root, data));
  };
}

async function materialize(name: string, t: FileTensor | DerivedTensor, want: ValueMeta['dtype']) {
  if (want === 'f16') {
    // F16 bytes are already the buffer contents; BF16 converts directly, and
    // anything else rounds down from f32.
    if (t.dtype === 'F16') return t.u16();
    if (t.dtype === 'BF16') {
      const { data, clamped } = bf16ToF16Bits(await t.u16());
      if (clamped > 0)
        console.warn(`loadStateDict: '${name}' clamped ${clamped} values to f16 range`);
      return data;
    }
    const narrow = (f32: Float32Array): Uint16Array => {
      const { data, clamped } = f32ArrayToF16Bits(f32);
      if (clamped > 0)
        console.warn(`loadStateDict: '${name}' clamped ${clamped} values to f16 range`);
      return data;
    };
    // A derived tensor's dtype is nominal: data() says what its transform
    // produced. Halfwords go straight in, f32 narrows, packed words have no
    // f16 reading. Must come after the BF16 branch: those bits reinterpreted
    // as f16 give the right magnitude with wrong values.
    if (t.kind === 'derived') {
      const data = await t.data();
      if (data instanceof Uint16Array) return data;
      if (data instanceof Float32Array) return narrow(data);
      throw new Error(`loadStateDict: '${name}' holds packed u32 words, not loadable as f16`);
    }
    return narrow(await t.f32());
  }
  if (want === 'quantW') return t.words();
  if (want === 'f32') return t.f32();
  throw new Error(`loadStateDict: '${name}' has unsupported param dtype '${want}'`);
}

const list = (names: string[]) =>
  names.slice(0, 8).join(', ') + (names.length > 8 ? ` … (+${names.length - 8})` : '');

/** Binds every parameter of `model` from `sd`, one tensor at a time, after
 *  running the model's state-dict hooks. `Module.loadStateDict` calls it.
 *  @throws RunntimeError `CHECKPOINT_MISMATCH` when the file lacks a
 *  parameter, and `EXECUTION_FAILED` on a GPU error during upload. */
export async function loadLazyStateDict(
  model: AnyModule,
  sd: LazyStateDict,
  opts: LoadStateDictOpts = {},
): Promise<void> {
  // Explicit sink, then explicit root, then the initRunntime() default. GPU uploads
  // run inside error scopes: OOM and validation errors never throw in JS, so
  // without them a failed load binds silently-zero weights.
  if (opts.upload) return bindStateDict(model, sd, opts.upload, opts);
  const root = opts.root ?? defaultRoot();
  return inGpuErrorScopes(root.device, 'weight upload', () =>
    bindStateDict(model, sd, gpuUpload(root), opts),
  );
}

async function bindStateDict(
  model: AnyModule,
  sd: LazyStateDict,
  upload: UploadFn,
  opts: LoadStateDictOpts,
): Promise<void> {
  model.transformStateDict?.(sd, '');
  const visit = (parent: AnyModule, parentPrefix: string): void => {
    for (const [name, child] of parent.namedChildren()) {
      const prefix = parentPrefix ? `${parentPrefix}.${name}` : name;
      child.transformStateDict?.(sd, prefix, parent);
      visit(child, prefix);
    }
  };
  visit(model, '');
  const hooked = new Set(sd.tensors.keys());
  const paths = new Map<AnyModule, string[]>([[model, ['']]]);
  for (const [path, module] of model.namedModules()) {
    paths.set(module, [...(paths.get(module) ?? []), path]);
  }
  for (const module of paths.keys()) module.fuseStateDict?.(sd, paths);
  if (sd.quantizedAsFloat?.length) {
    console.warn(
      'loadStateDict: quantized weights loaded as float, the quantized kernel of their layer ' +
        `cannot run their shape or group size: ${sd.quantizedAsFloat.join(', ')}`,
    );
    sd.quantizedAsFloat = undefined;
  }
  if (sd.fusedPartsDiffer?.length) {
    console.warn(
      'loadStateDict: fused layers loaded as float, their parts are not quantized alike: ' +
        sd.fusedPartsDiffer.join('; '),
    );
    sd.fusedPartsDiffer = undefined;
  }

  // The key check runs on the declared names. The parameters bound below
  // differ from them at a FusedLinear, which loads its parts' tensors as one
  // stacked weight under a key of its own. A tensor the file holds under
  // that key is one the model does not read.
  const declared = new Set([...model.namedParameters()].map(([n]) => n));
  const params = [...model.storageParameters()];
  const stacked = new Set(params.map(([n]) => n).filter((n) => !declared.has(n)));
  const missing = [...declared].filter((n) => !sd.tensors.has(n));
  const ignored = [...paths].flatMap(([module, modulePaths]) =>
    (module.ignoredTensors ?? []).flatMap((pattern) =>
      modulePaths.map((path) => ({ path, pattern })),
    ),
  );
  const isIgnored = (name: string) =>
    ignored.some(({ path, pattern }) => {
      if (path && !name.startsWith(`${path}.`)) return false;
      const own = path ? name.slice(path.length + 1) : name;
      return typeof pattern === 'string' ? own === pattern : pattern.test(own);
    });
  const unexpected = [...hooked].filter(
    (n) => (stacked.has(n) || !declared.has(n)) && !isIgnored(n),
  );
  if (missing.length || (unexpected.length && opts.strict)) {
    throw new RunntimeError(
      'CHECKPOINT_MISMATCH',
      'loadStateDict: state dict does not match model.' +
        (missing.length ? ` missing: ${list(missing)}.` : '') +
        (unexpected.length ? ` unexpected: ${list(unexpected)}.` : ''),
    );
  }
  if (unexpected.length) {
    console.warn(
      `loadStateDict: state dict has tensors the model does not read: ${list(unexpected)}.`,
    );
  }

  // Bind in file order, so each chunk is read once. Module order jumps
  // around the payload and refetches evicted chunks. A tensor sits where the
  // largest of its sources does, whatever key a hook gave it, before or
  // during the load: exporters often park the small tensors at the front of
  // the file, far from the weight they fold into. Of sources as large, the
  // first in the file counts. One read from no file tensor sits last.
  const dictOrder = new Map([...sd.tensors.keys()].map((name, i) => [name, i]));
  const fileOrder = new Map(
    params.map(([name]) => {
      const largest = sd.tensors
        .get(name)!
        .sources.reduce<FileSource | undefined>(
          (best, s) =>
            !best ||
            s.byteLength > best.byteLength ||
            (s.byteLength === best.byteLength && s.position < best.position)
              ? s
              : best,
          undefined,
        );
      return [name, largest?.position ?? Infinity];
    }),
  );
  params.sort(([a], [b]) =>
    fileOrder.get(a) === fileOrder.get(b)
      ? dictOrder.get(a)! - dictOrder.get(b)!
      : fileOrder.get(a)! - fileOrder.get(b)!,
  );

  // Unbound tensors are never read, so they do not count towards the total.
  const total = params.reduce((sum, [name]) => sum + sd.tensors.get(name)!.byteLength, 0);
  let done = 0;
  for (const [name, p] of params) {
    let t = sd.tensors.get(name)!;
    // Linear's and the convs' hooks turn a quantized weight into quantW
    // words, so a QuantTensor still here is bound to something no quantized
    // kernel reads: an embedding table, a norm, a plain parameter.
    if (t.kind === 'quant') {
      if (p.shape.dtype === 'quantW') {
        throw new RunntimeError(
          'CHECKPOINT_MISMATCH',
          `loadStateDict: '${name}' is quantized (int${t.bits}), but this quantW parameter ` +
            'takes packed words, which only its layer makes',
        );
      }
      t = deriveFromTensors(t.shape, [t], ([quant]) => quant.f32());
    }
    const numel = t.shape.reduce((a, b) => a * b, 1);
    // A quantW slot counts u32 words under logical dims. Privacy-filter's
    // pre-packed U32 file tensors count words too; anything else, like
    // Linear's packed weight, counts logical values.
    const words = p.shape.dtype === 'quantW' && t.kind === 'file' && t.dtype === 'U32';
    const expected =
      p.shape.dtype === 'quantW' && !words
        ? p.shape.dims!.reduce((a, b) => a * b, 1)
        : p.shape.elems;
    if (numel !== expected) {
      throw new RunntimeError(
        'CHECKPOINT_MISMATCH',
        `loadStateDict: '${name}' checkpoint shape [${t.shape}] (${numel} elems) != model ${JSON.stringify(p.shape.dims)} (${expected} ${words ? 'words' : 'elems'})`,
      );
    }
    if (p instanceof CpuParameter) {
      // CPU-resident. BF16 keeps its raw bits; anything else converts to f32.
      p.bindData(t.dtype === 'BF16' ? await t.u16() : await t.f32());
    } else {
      const data = await materialize(name, t, p.shape.dtype);
      p.bind(upload(p.preprocess ? p.preprocess(data) : data, p.shape));
    }
    done += t.byteLength;
    opts.onProgress?.(name, done, total);
  }
  for (const [, b] of model.namedBuffers()) {
    // A Buffer's data is computed CPU-side and always f32, and half() only
    // retyped the slot, so the narrowing happens here.
    const data = b.shape.dtype === 'f16' ? f32ArrayToF16Bits(b.data).data : b.data;
    b.bind(upload(data, b.shape));
  }
}
