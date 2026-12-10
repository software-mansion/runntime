/** State-dict helpers Moonshine Streaming's hook shares with Moonshine's
 *  checkpoint layout. */

import type { LazyStateDict, LazyTensor } from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';

export const qualify = (prefix: string, name: string): string =>
  prefix ? `${prefix}.${name}` : name;

export function take(sd: LazyStateDict, name: string): LazyTensor {
  const t = sd.tensors.get(name);
  if (!t) throw checkpointMismatch('moonshine state dict', `missing tensor '${name}'`);
  sd.tensors.delete(name);
  return t;
}

export function transformDecoder(sd: LazyStateDict, prefix: string): void {
  // The LM head is the embedding weight, so the tied copy is never read.
  sd.tensors.delete(qualify(prefix, 'proj_out.weight'));
}
