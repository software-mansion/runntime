import type { TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import {
  cachedBindGroup,
  cachedUniform,
  UNIFORM_LIMIT,
  uniformOwner,
} from '../../../src/core/gpu/dispatchCache.ts';

/** A root whose createBindGroup returns a new object and counts the calls. */
function stubRoot() {
  const made: object[] = [];
  const root = {
    createBindGroup: (layout: object, entries: object) => {
      const bg = { layout, entries };
      made.push(bg);
      return bg;
    },
  } as unknown as TgpuRoot;
  return { root, made };
}

/** A root whose createBuffer returns a new buffer and counts the live ones. */
function bufferRoot() {
  const live = new Set<object>();
  const root = {
    createBuffer: () => ({
      $usage() {
        const buf = { destroy: () => live.delete(buf) };
        live.add(buf);
        return buf;
      },
    }),
  } as unknown as TgpuRoot;
  return { root, live };
}

const layoutA = {};
const layoutB = {};
const x = {};
const y = {};
const z = {};

type Call = [layout: object, entries: Record<string, object>];

describe('cachedBindGroup', () => {
  // The cache keys a bind group by its layout and which object fills each
  // named slot.
  it.each<{ name: string; first: Call; second: Call; same: boolean }>([
    {
      name: 'the same layout and entries',
      first: [layoutA, { a: x, b: y }],
      second: [layoutA, { a: x, b: y }],
      same: true,
    },
    {
      name: 'the entries in another key order',
      first: [layoutA, { a: x, b: y }],
      second: [layoutA, { b: y, a: x }],
      same: true,
    },
    {
      name: 'another object in one slot',
      first: [layoutA, { a: x, b: y }],
      second: [layoutA, { a: x, b: z }],
      same: false,
    },
    {
      name: 'the same objects in swapped slots',
      first: [layoutA, { a: x, b: y }],
      second: [layoutA, { a: y, b: x }],
      same: false,
    },
    {
      name: 'the same object under another name',
      first: [layoutA, { a: x }],
      second: [layoutA, { b: x }],
      same: false,
    },
    {
      name: 'one slot more',
      first: [layoutA, { a: x }],
      second: [layoutA, { a: x, b: y }],
      same: false,
    },
    {
      name: 'another layout',
      first: [layoutA, { a: x }],
      second: [layoutB, { a: x }],
      same: false,
    },
  ])('$name: same bind group is $same', ({ first, second, same }) => {
    const { root, made } = stubRoot();
    const one = cachedBindGroup(root, ...first);
    const two = cachedBindGroup(root, ...second);
    expect(one === two).toBe(same);
    expect(made).toHaveLength(same ? 1 : 2);
  });

  it('keeps a cache per root', () => {
    const r1 = stubRoot();
    const r2 = stubRoot();
    const one = cachedBindGroup(r1.root, layoutA, { a: x });
    expect(cachedBindGroup(r2.root, layoutA, { a: x })).not.toBe(one);
    expect(cachedBindGroup(r1.root, layoutA, { a: x })).toBe(one);
  });
});

describe('cachedUniform', () => {
  const schema = {};

  it('gives the same buffer for the same schema and values', () => {
    const { root } = bufferRoot();
    const one = cachedUniform(root, schema, { rows: 3, cols: 4 });
    expect(cachedUniform(root, schema, { rows: 3, cols: 4 })).toBe(one);
    expect(cachedUniform(root, schema, { rows: 3, cols: 5 })).not.toBe(one);
    expect(cachedUniform(root, {}, { rows: 3, cols: 4 })).not.toBe(one);
  });

  it("keeps an owner's uniforms apart from the root's and from another owner's", () => {
    const { root } = bufferRoot();
    const ofRoot = cachedUniform(root, schema, 7);
    const first = uniformOwner();
    const second = uniformOwner();
    const ofFirst = first.owning(() => cachedUniform(root, schema, 7));
    expect(ofFirst).not.toBe(ofRoot);
    expect(first.owning(() => cachedUniform(root, schema, 7))).toBe(ofFirst);
    expect(second.owning(() => cachedUniform(root, schema, 7))).not.toBe(ofFirst);
    expect(cachedUniform(root, schema, 7)).toBe(ofRoot);
  });

  it("destroys an owner's uniforms and no other", () => {
    const { root, live } = bufferRoot();
    const ofRoot = cachedUniform(root, schema, 7);
    const other = uniformOwner();
    const ofOther = other.owning(() => cachedUniform(root, schema, 7));
    const owner = uniformOwner();
    const owned = owner.owning(() => cachedUniform(root, schema, 7));
    owner.owning(() => cachedUniform(root, schema, 8));
    owner.destroy();
    expect([...live]).toEqual([ofRoot, ofOther]);
    // A destroyed one is made again.
    expect(owner.owning(() => cachedUniform(root, schema, 7))).not.toBe(owned);
  });

  it('keeps every uniform through a retire and a sweep while under the limit', () => {
    const { root, live } = bufferRoot();
    const owner = uniformOwner();
    const asked = owner.owning(() => cachedUniform(root, schema, 7));
    const left = owner.owning(() => cachedUniform(root, schema, 8));
    owner.retire();
    owner.sweep();
    expect([...live]).toEqual([asked, left]);
    expect(owner.owning(() => cachedUniform(root, schema, 8))).toBe(left);
    expect(owner.full()).toBe(false);
  });

  it('past the limit, sweeps the retired uniforms no encode asked for again', () => {
    const { root, live } = bufferRoot();
    const owner = uniformOwner();
    const made = owner.owning(() =>
      Array.from({ length: UNIFORM_LIMIT + 1 }, (_, value) => cachedUniform(root, schema, value)),
    );
    expect(owner.full()).toBe(true);
    owner.retire();
    const asked = owner.owning(() => [3, 5].map((value) => cachedUniform(root, schema, value)));
    expect(asked).toEqual([made[3], made[5]]);
    owner.sweep();
    expect([...live]).toEqual(asked);
    expect(owner.full()).toBe(false);
    // A swept one is made again.
    expect(owner.owning(() => cachedUniform(root, schema, 4))).not.toBe(made[4]);
  });

  it('past the limit, keeps the uniforms it has not retired', () => {
    const { root, live } = bufferRoot();
    const owner = uniformOwner();
    owner.owning(() => {
      for (let value = 0; value <= UNIFORM_LIMIT; value++) cachedUniform(root, schema, value);
    });
    owner.sweep();
    expect(live.size).toBe(UNIFORM_LIMIT + 1);
    owner.destroy();
    expect(live.size).toBe(0);
  });

  it('gives a uniform asked for after an encode that throws to the root', () => {
    const { root, live } = bufferRoot();
    const owner = uniformOwner();
    expect(() =>
      owner.owning(() => {
        throw new Error('encode failed');
      }),
    ).toThrow('encode failed');
    cachedUniform(root, schema, 7);
    owner.destroy();
    expect(live.size).toBe(1);
  });
});
