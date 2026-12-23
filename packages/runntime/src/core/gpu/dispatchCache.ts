/** Caches for the two objects a kernel dispatch would otherwise allocate
 *  fresh: the small dims uniform buffer and the bind group. A camera
 *  loop dispatches on the order of 150 kernels per frame, and allocating both
 *  per dispatch is enough GPU allocation churn to outrun GC on iOS WebKit.
 *
 *  Uniforms are keyed by content, meaning schema plus field values. Dims recur,
 *  so a fixed-shape vision model converges to a fixed set and steady-state
 *  frames allocate nothing. A uniform made while an executor encodes a
 *  dispatch is that executor's, which destroys it; any other is the root's
 *  for good.
 *
 *  Bind groups are keyed by the identity of their entries, meaning the layout
 *  plus which buffers fill the slots. The BufferPool recycles the same buffers
 *  frame over frame, so those combinations recur too. The bind group cache is
 *  weak in every entry, so a buffer the program drops takes its bind groups
 *  with it. */

import type { TgpuBindGroup, TgpuRoot } from 'typegpu';

/** A node of the bind group cache. Each entry, in name order, picks the next
 *  node by its object; the node after the last entry holds the bind group. */
interface BindGroupNode {
  next: WeakMap<object, BindGroupNode>;
  bindGroup?: TgpuBindGroup;
}

/** Schema, then the values as a string, to the uniform buffer. */
type Uniforms<Buffer extends object = object> = Map<object, Map<string, Buffer>>;

interface RootCaches {
  uniforms: WeakMap<object, Map<string, object>>;
  /** Layout, then the sorted entry names, to the first node. */
  bindGroups: WeakMap<object, Map<string, BindGroupNode>>;
}

const perRoot = new WeakMap<TgpuRoot, RootCaches>();

function caches(root: TgpuRoot): RootCaches {
  let c = perRoot.get(root);
  if (c === undefined) {
    c = { uniforms: new WeakMap(), bindGroups: new WeakMap() };
    perRoot.set(root, c);
  }
  return c;
}

interface UniformBuffer {
  destroy(): void;
}

/** Most uniforms an owner holds before it destroys the ones its last call
 *  left unused. A model of a few input lengths stays under it and keeps them
 *  all; a decoder with a uniform per position does not. */
export const UNIFORM_LIMIT = 4096;

/** The uniforms an executor's dispatches made: its own to destroy. */
export interface UniformOwner {
  /** Runs the synchronous `encode` with every uniform it asks for cached
   *  here. One it asks for again after retire() is kept. */
  owning<T>(encode: () => T): T;
  /** Whether it holds more than the limit. */
  full(): boolean;
  /** Marks every uniform as retired. Call it when the handles that bind
   *  them are forgotten. */
  retire(): void;
  /** Once full, destroys the retired uniforms no encode asked for since. */
  sweep(): void;
  /** Destroys them all. A handle or bind group made with one is dead. */
  destroy(): void;
}

/** What the owner whose `owning` is running holds. */
interface Owned {
  kept: Uniforms<UniformBuffer>;
  retired: Uniforms<UniformBuffer>;
  count: number;
}
let owner: Owned | undefined;

/** An owner with no uniforms yet. */
export function uniformOwner(): UniformOwner {
  const state: Owned = { kept: new Map(), retired: new Map(), count: 0 };
  const destroyAll = (uniforms: Uniforms<UniformBuffer>) => {
    for (const bySchema of uniforms.values()) {
      for (const buf of bySchema.values()) buf.destroy();
      state.count -= bySchema.size;
    }
    uniforms.clear();
  };
  const full = () => state.count > UNIFORM_LIMIT;
  return {
    owning(encode) {
      owner = state;
      try {
        return encode();
      } finally {
        owner = undefined;
      }
    },
    full,
    retire() {
      for (const [schema, bySchema] of state.kept) {
        const retired = bySchemaOf(state.retired, schema);
        for (const [key, buf] of bySchema) retired.set(key, buf);
      }
      state.kept = new Map();
    },
    sweep() {
      if (full()) destroyAll(state.retired);
    },
    destroy() {
      destroyAll(state.retired);
      destroyAll(state.kept);
    },
  };
}

const uniformKey = (values: number | Record<string, number>) =>
  typeof values === 'number' ? String(values) : JSON.stringify(values);

function bySchemaOf<B extends object>(
  uniforms: {
    get(schema: object): Map<string, B> | undefined;
    set(s: object, m: Map<string, B>): unknown;
  },
  schema: object,
): Map<string, B> {
  let bySchema = uniforms.get(schema);
  if (bySchema === undefined) {
    bySchema = new Map();
    uniforms.set(schema, bySchema);
  }
  return bySchema;
}

/** The uniform buffer of `schema` holding `values`: the running owner's, or
 *  with no owner the root's, made on the first ask. */
export function cachedUniform(
  root: TgpuRoot,
  schema: object,
  values: number | Record<string, number>,
): object {
  const create = () =>
    (root.createBuffer as (s: object, v: unknown) => { $usage: (u: string) => UniformBuffer })(
      schema,
      values,
    ).$usage('uniform');
  const key = uniformKey(values);
  if (owner === undefined) {
    const bySchema = bySchemaOf(caches(root).uniforms, schema);
    let buf = bySchema.get(key);
    if (buf === undefined) {
      buf = create();
      bySchema.set(key, buf);
    }
    return buf;
  }
  const kept = bySchemaOf(owner.kept, schema);
  let buf = kept.get(key);
  if (buf === undefined) {
    // A retired one comes back; any other is made.
    const retired = owner.retired.get(schema);
    buf = retired?.get(key);
    if (buf === undefined) {
      buf = create();
      owner.count++;
    }
    retired?.delete(key);
    kept.set(key, buf);
  }
  return buf;
}

export function cachedBindGroup(
  root: TgpuRoot,
  layout: object,
  entries: Record<string, object>,
): TgpuBindGroup {
  const c = caches(root);
  let byLayout = c.bindGroups.get(layout);
  if (byLayout === undefined) {
    byLayout = new Map();
    c.bindGroups.set(layout, byLayout);
  }
  const names = Object.keys(entries).sort();
  const namesKey = names.join(',');
  let first = byLayout.get(namesKey);
  if (first === undefined) {
    first = { next: new WeakMap() };
    byLayout.set(namesKey, first);
  }
  let node = first;
  for (const n of names) {
    const entry = entries[n]!;
    let child = node.next.get(entry);
    if (child === undefined) {
      child = { next: new WeakMap() };
      node.next.set(entry, child);
    }
    node = child;
  }
  node.bindGroup ??= (root.createBindGroup as (l: object, e: object) => TgpuBindGroup)(
    layout,
    entries,
  );
  return node.bindGroup;
}
