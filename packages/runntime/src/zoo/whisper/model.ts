/** The full Whisper module tree, named like the HF checkpoint:
 *  `model.encoder` and `model.decoder` under WhisperForConditionalGeneration.
 *  One loadStateDict binds the whole checkpoint. */

import { nn } from '../../core/internal.ts';
import type { WhisperConfig } from './config.ts';
import { WhisperDecoder } from './decoder.ts';
import { WhisperEncoder } from './encoder.ts';

/** HF's WhisperModel: the encoder and decoder pair. */
export class WhisperEncoderDecoder extends nn.Module {
  readonly encoder: WhisperEncoder;
  readonly decoder: WhisperDecoder;
  constructor(cfg: WhisperConfig) {
    super();
    this.encoder = new WhisperEncoder(cfg);
    this.decoder = new WhisperDecoder(cfg);
  }
}

/** HF's WhisperForConditionalGeneration, without the tied LM head. */
export class WhisperModel extends nn.Module {
  readonly model: WhisperEncoderDecoder;
  constructor(readonly cfg: WhisperConfig) {
    super();
    this.model = new WhisperEncoderDecoder(cfg);
  }
}
