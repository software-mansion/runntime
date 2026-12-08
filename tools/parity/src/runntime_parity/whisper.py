"""Whisper reference of one size: the encoder states, the greedy tokens,
the logits of every teacher-forced step from the last prompt token on and
the text from transformers, in f32. With `int8`, on the weights of the int8
file runntime hosts, its text still the released model's. A clip longer than
the model's window has its text only, from the released model's long-form
generation.

    uv run python -m runntime_parity.whisper tiny
    uv run python -m runntime_parity.whisper base
    uv run python -m runntime_parity.whisper small
    uv run python -m runntime_parity.whisper small int8
"""

import gc
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from safetensors.numpy import load as load_tensors
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from . import librispeech
from .common import checked, save
from .moonshine import Outputs, Reference, load, noises

# The model's window: runntime transcribes a clip up to it in one piece.
MAX_SECONDS = 30
# The revision of openai/whisper-<size>, by size.
REVISIONS = {
    "tiny": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
    "base": "e37978b90ca9030d5170a5c07aadb050351a65bb",
    "small": "973afd24965f72e36ca33b3055d56a652f456b4d",
}

# The int8 file runntime hosts, by size: the released weights through
# `runntime quantize`, as the revision of the repo it is read at and its
# sha256.
HOSTED_REPO = "software-mansion/runntime-whisper"
HOSTED = {
    "tiny": (
        "50c213cf94fa6587aabdb8b32c725f45aa1a5c7c",
        "6de93d427f9c6e6983af29795286c62489a97f67b9e1c935d6aa6cf4350bf56f",
    ),
    "base": (
        "50c213cf94fa6587aabdb8b32c725f45aa1a5c7c",
        "71fdb7d3efe866e3f9ea5ba17eb7a8db7fcc5d287029819712be2dcd1d81d8f1",
    ),
    "small": (
        "3cf0eabd47ba01423f771119f768a68f20578b19",
        "a21c2f2358ff1ab83ac0087dfac515f92317d8a881ccdcd1781ecae221cb7737",
    ),
}

# One clip of each of the first speakers of a language: CLIPS of English,
# OTHER_CLIPS of each of OTHER_LANGUAGES.
CLIPS = 12
OTHER_CLIPS = 4
OTHER_LANGUAGES = ["de", "es", "fr", "pt", "pl", "it"]
# Samples of the silent clip.
SILENCE = librispeech.SAMPLE_RATE
# The joined clip is at least this long.
JOINED_SECONDS = 60
# The tokens runntime holds as constants, by the name the test reads them under.
SPECIAL = {
    "startOfTranscript": "<|startoftranscript|>",
    "endOfText": "<|endoftext|>",
    "transcribe": "<|transcribe|>",
    "noTimestamps": "<|notimestamps|>",
}
# The decoder prompt: start of transcript, the language, task, no timestamps.
PROMPT = [SPECIAL["startOfTranscript"], "<|{}|>", SPECIAL["transcribe"], SPECIAL["noTimestamps"]]


def token_id(processor: WhisperProcessor, token: str) -> int:
    """The id of `token`. Raises for a token the tokenizer does not have: it
    gives such a token the id of its unknown token."""
    tokenizer = processor.tokenizer
    found = tokenizer.convert_tokens_to_ids(token)
    if found == tokenizer.unk_token_id and token != tokenizer.unk_token:
        raise RuntimeError(f"the tokenizer has no token {token}")
    return found


def prompt_of(processor: WhisperProcessor, language: str) -> list[int]:
    """The decoder prompt of a clip in `language`."""
    return [token_id(processor, token.format(language)) for token in PROMPT]


def load_hosted(model: WhisperForConditionalGeneration, size: str) -> None:
    """Gives `model` the weights of the hosted int8 file of `size`, in the
    model's dtype. An int8 weight is its ints times the scale of their group,
    a row cut into groups of equal size."""
    revision, sha256 = HOSTED[size]
    path = hf_hub_download(HOSTED_REPO, f"{size}/int8/model.safetensors", revision=revision)
    file = load_tensors(checked(path, Path(path).read_bytes(), sha256))
    for name, parameter in model.named_parameters():
        value = file[name]
        if value.dtype == np.int8:
            scales = file[f"{name}_scale"].astype(np.float32)
            rows, groups = scales.shape
            value = (value.reshape(rows, groups, -1) * scales[..., np.newaxis]).reshape(parameter.shape)
        if value.shape != parameter.shape:
            raise RuntimeError(f"{name} is {value.shape} in the hosted file, {tuple(parameter.shape)} in transformers")
        parameter.data = torch.from_numpy(value).to(parameter.dtype)


def reference_of(size: str) -> Reference:
    """The released model of `size`."""
    return Reference(
        family=f"whisper-{size}",
        repo=f"openai/whisper-{size}",
        revision=REVISIONS[size],
        model=WhisperForConditionalGeneration,
        max_seconds=MAX_SECONDS,
    )


def model_of(size: str, hosted: bool, double: bool = False) -> WhisperForConditionalGeneration:
    """The model of `size` on the CPU in f32, or in f64 with `double`: the
    released weights, or the hosted int8 file's with `hosted`."""
    model = load(reference_of(size), double)
    if hosted:
        load_hosted(model, size)
    return model


def greedy(
    model: WhisperForConditionalGeneration,
    clip_ids: list[str],
    features: list[torch.Tensor],
    languages: list[str],
    prompts: dict[str, list[int]],
) -> list[torch.Tensor]:
    """The tokens of each clip from a greedy run in its language: the
    prompt, the text and the end of text."""
    tokens = []
    for clip_id, clip, language in zip(clip_ids, features, languages, strict=True):
        with torch.inference_mode():
            # As a dict, the sequence keeps the prompt and the end of text.
            generated = model.generate(
                input_features=clip,
                language=language,
                task="transcribe",
                return_timestamps=False,
                return_dict_in_generate=True,
            ).sequences[0]
        if generated[: len(PROMPT)].tolist() != prompts[language]:
            raise RuntimeError(f"{clip_id} starts with another prompt than {prompts[language]}")
        # runntime's token cap is the same: a clip that ends here ends there too.
        if generated[-1] != model.config.eos_token_id:
            raise RuntimeError(f"{clip_id} reaches the token cap")
        tokens.append(generated)
    return tokens


def teacher_forced(
    model: WhisperForConditionalGeneration, features: list[torch.Tensor], tokens: list[torch.Tensor]
) -> Outputs:
    """The encoder states and the logits of every step from the last prompt
    token on of each clip, the decoder fed that clip's `tokens`."""
    dtype = next(model.parameters()).dtype
    outputs = []
    with torch.inference_mode():
        for clip, ids in zip(features, tokens, strict=True):
            out = model(input_features=clip.to(dtype), decoder_input_ids=ids[None, :-1])
            outputs.append((out.encoder_last_hidden_state[0].numpy(), out.logits[0, len(PROMPT) - 1 :].numpy()))
    return outputs


def long_text(model: WhisperForConditionalGeneration, processor: WhisperProcessor, clip: NDArray[np.float32]) -> str:
    """The text of an English clip longer than the model's window, from
    long-form generation: window after window, each starting at the last
    timestamp of the one before."""
    inputs = processor(
        clip,
        sampling_rate=librispeech.SAMPLE_RATE,
        return_tensors="pt",
        truncation=False,
        padding="longest",
        return_attention_mask=True,
    )
    with torch.inference_mode():
        generated = model.generate(**inputs, language="en", task="transcribe", return_timestamps=True)[0]
    return processor.decode(generated, skip_special_tokens=True)


def allowed(model: WhisperForConditionalGeneration, outputs: Outputs) -> Outputs:
    """`outputs` with the logits of the tokens generation never picks at
    -inf: `suppress_tokens` at every step, `begin_suppress_tokens` at the
    first."""
    config = model.generation_config
    masked = []
    for states, logits in outputs:
        scores = logits.copy()
        scores[:, config.suppress_tokens] = -np.inf
        scores[0, config.begin_suppress_tokens] = -np.inf
        masked.append((states, scores))
    return masked


def main() -> None:
    size, *rest = sys.argv[1:] or [""]
    hosted = rest == ["int8"]
    if size not in REVISIONS or (rest and not hosted):
        raise SystemExit(f"usage: python -m runntime_parity.whisper {'|'.join(REVISIONS)} [int8]")
    reference = reference_of(size)
    clip_ids, clips, transcripts = librispeech.librispeech_clips(CLIPS, MAX_SECONDS)
    # The edges of one window: silence, and the longest clip that fits it.
    edges = [("silence", np.zeros(SILENCE, np.float32), ""), librispeech.longest_clip(MAX_SECONDS)]
    # Past the window: the longest clip, and clips joined into a longer one.
    long = [librispeech.longest_clip(), librispeech.joined_clip(JOINED_SECONDS)]
    for clip_id, clip, transcript in edges:
        clip_ids.append(clip_id)
        clips.append(clip)
        transcripts.append(transcript)
    languages = ["en"] * len(clips)
    for language in OTHER_LANGUAGES:
        ids, samples, more = librispeech.mls_clips(language, OTHER_CLIPS, MAX_SECONDS)
        clip_ids += ids
        clips += samples
        transcripts += more
        languages += [language] * OTHER_CLIPS
    processor = WhisperProcessor.from_pretrained(reference.repo, revision=reference.revision)
    rate = librispeech.SAMPLE_RATE
    features = [processor(clip, sampling_rate=rate, return_tensors="pt").input_features for clip in clips]
    prompts = {language: prompt_of(processor, language) for language in ["en", *OTHER_LANGUAGES]}

    def texts(tokens: list[torch.Tensor]) -> list[str]:
        return [processor.decode(ids, skip_special_tokens=True) for ids in tokens]

    # The text is the released model's for either file: the word error rate
    # of the int8 file is held to it.
    model = model_of(size, hosted=False)
    long_texts = [long_text(model, processor, clip) for _, clip, _ in long]
    released = texts(greedy(model, clip_ids, features, languages, prompts)) if hosted else None
    if hosted:
        del model
        gc.collect()
        model = model_of(size, hosted)
    generation = model.generation_config
    tokens = greedy(model, clip_ids, features, languages, prompts)
    outputs = teacher_forced(model, features, tokens)
    picks = allowed(model, outputs)
    for clip_id, ids, (_, scores) in zip(clip_ids, tokens, picks, strict=True):
        if not np.array_equal(scores.argmax(axis=1), ids[len(PROMPT) :].numpy()):
            raise RuntimeError(f"{clip_id}: teacher forcing picks other tokens than the greedy run")
    # The same weights in f64 give the reference noise.
    del model
    gc.collect()
    double = teacher_forced(model_of(size, hosted, double=True), features, tokens)
    # The same weights in f16 give the f16 noise, its outputs as f32.
    gc.collect()
    half = [
        (a.astype(np.float32), b.astype(np.float32))
        for a, b in teacher_forced(model_of(size, hosted).half(), features, tokens)
    ]

    tensors: dict[str, NDArray] = {}
    for i, (clip, ids, (states, logits)) in enumerate(zip(clips, tokens, outputs, strict=True)):
        tensors[f"samples.{i}"] = clip
        # The last prompt token, then the generated ones.
        tensors[f"tokens.{i}"] = ids[len(PROMPT) - 1 :].numpy().astype(np.int32)
        tensors[f"encoder.{i}"] = states
        tensors[f"logits.{i}"] = logits
    # A clip past the window has its samples only.
    for i, (_, clip, _) in enumerate(long, len(clips)):
        tensors[f"samples.{i}"] = clip
    settings: dict[str, str | int] = {"maxSeconds": MAX_SECONDS, "languages": " ".join(prompts)}
    save(
        f"{reference.family}-int8" if hosted else reference.family,
        {
            "clips": clip_ids + [clip_id for clip_id, _, _ in long],
            "transcripts": transcripts + [transcript for _, _, transcript in long],
            # The language of each clip, and the decoder prompt of each language.
            "clipLanguages": languages + ["en"] * len(long),
            "prompts": prompts,
            # What runntime holds as constants: the ids of the tokenizer and
            # the tokens generation never picks.
            "special": {name: token_id(processor, token) for name, token in SPECIAL.items()},
            "languages": {token[2:-2]: found for token, found in generation.lang_to_id.items()},
            "suppress": generation.suppress_tokens,
            "beginSuppress": generation.begin_suppress_tokens,
        },
        tensors,
        {
            "repo": reference.repo,
            "revision": reference.revision,
            "dtype": "f32",
            "inputs": {
                "license": "CC BY 4.0",
                "count": len(clips) + len(long),
                "en": librispeech.ATTRIBUTION,
                "other": librispeech.MLS_ATTRIBUTION,
            },
            "settings": settings | ({"hosted": HOSTED[size][0]} if hosted else {}),
            # The logit gap is between the two tokens generation may pick.
            "noise": noises(outputs, double, picks),
            "noiseF16": noises(half, double, picks),
        },
        ["torch", "transformers"],
        outputs={"texts": (released or texts(tokens)) + long_texts},
    )


if __name__ == "__main__":
    main()
