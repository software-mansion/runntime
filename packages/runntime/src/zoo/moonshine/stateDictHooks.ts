/** State-dict helpers Moonshine Streaming's hook shares with Moonshine's
 *  checkpoint layout. */

import type { LazyStateDict } from '../../core/internal.ts';

const qualify = (prefix: string, name: string): string => (prefix ? `${prefix}.${name}` : name);

function transformDecoder(sd: LazyStateDict, prefix: string): void {
  // The LM head is the embedding weight, so the tied copy is never read.
  sd.tensors.delete(qualify(prefix, 'proj_out.weight'));
}
