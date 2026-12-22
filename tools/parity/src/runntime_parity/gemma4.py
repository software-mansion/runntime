"""Gemma 4 E2B text reference: for each chat a greedy answer, with the
hidden state and the best scores of every step. It also saves the tokenizer
as tokenizer.json under weights/, which the test loads.

    uv run python -m runntime_parity.gemma4

The model is Google's quantization-aware trained checkpoint, the one the
hosted int4 file is made from. Its layers run in f32. The two embedding
tables stay in the checkpoint's bf16 and are read by row: in f32 they would
not fit next to the layers. The same model in f64 does not fit in memory
either, so the reference has no noise.
"""

import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

from .common import references_dir, save

REPO = "google/gemma-4-E2B-it-qat-q4_0-unquantized"
REVISION = "6befbaca7398925921802abd1f277b495b78b738"
# A folder with the checkpoint's files, in place of the Hub.
LOCAL = os.environ.get("RUNNTIME_GEMMA4_DIR")
SOURCE: dict[str, str] = (
    {"pretrained_model_name_or_path": str(Path(LOCAL))}
    if LOCAL
    else {"pretrained_model_name_or_path": REPO, "revision": REVISION}
)

# Most tokens of each greedy answer.
NEW_TOKENS = 16
# Scores kept of each step's logits, best first.
TOP_K = 20

# The river report, longer than the sliding window of 512 tokens.
REPORT = " ".join(
    f"Section {i}: the river rose by {i * 3} centimetres on day {i}, and the village moved its market "
    f"{i} streets further from the bank."
    for i in range(1, 31)
)


def user(content: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": content}]


CHATS: list[list[dict[str, str]]] = [
    user("What is the capital of France?"),
    user("Write a haiku about the sea."),
    user("List the first five prime numbers and say why 1 is not one of them."),
    user(f"Summarize the following text in one sentence.\n\n{REPORT}"),
    # The template trims a message.
    user("  Translate to Polish: The train leaves at seven in the morning.\n"),
    user("Write a Python function that reverses a string."),
    user("Explain in two sentences why the sky is blue."),
    user("Zażółć gęślą jaźń. What language is this sentence in?"),
    [
        {"role": "system", "content": "You answer in one word."},
        *user("What colour is fresh snow?"),
    ],
    [
        *user("Give me a name for a cat."),
        {"role": "assistant", "content": " Mruczek.\n"},
        *user("And one for a dog?"),
    ],
]


def load() -> tuple[torch.nn.Module, list[int]]:
    """The text model with its layers in f32 and its tables in bf16, and the
    ids that end an answer."""
    full = Gemma4ForConditionalGeneration.from_pretrained(**SOURCE, dtype=torch.bfloat16)
    text = full.model.language_model
    stop_ids = [int(i) for i in full.generation_config.eos_token_id]
    del full
    tables = {text.embed_tokens, text.embed_tokens_per_layer}
    for module in text.children():
        if module not in tables:
            module.float()
    for table in tables:
        # The rows in f32 before the scale, as a model all in f32 has them.
        table.forward = lambda ids, table=table: (
            torch.nn.functional.embedding(ids, table.weight).float() * table.scalar_embed_scale
        )
    return text.eval(), stop_ids


def reference(text: torch.nn.Module, prompts: list[torch.Tensor], stop_ids: list[int]) -> dict[str, np.ndarray]:
    """What the parity test compares, for each prompt's token ids [1, T]."""
    weight = text.embed_tokens.weight.float()

    def top_of(hidden: torch.Tensor) -> torch.return_types.topk:
        # The scores before the model's cap, which keeps their order.
        return torch.topk(hidden @ weight.T, TOP_K)

    tensors: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i, ids in enumerate(prompts):
            out = text(input_ids=ids, use_cache=True)
            # Greedy, a token at a time on the cache, up to the token that
            # ends the answer.
            hiddens = [out.last_hidden_state[0, -1].float()]
            tops = [top_of(hiddens[0])]
            while len(tops) < NEW_TOKENS and int(tops[-1].indices[0]) not in stop_ids:
                last = torch.tensor([[int(tops[-1].indices[0])]])
                out = text(input_ids=last, past_key_values=out.past_key_values, use_cache=True)
                hiddens.append(out.last_hidden_state[0, -1].float())
                tops.append(top_of(hiddens[-1]))

            tensors[f"{i}.ids"] = ids[0].numpy().astype(np.int32)
            # A row per step: the hidden state its token comes from, then its
            # best tokens and their scores, [steps, TOP_K]. The first of a
            # row is the token the step generates.
            tensors[f"{i}.hidden"] = torch.stack(hiddens).numpy()
            tensors[f"{i}.topIds"] = torch.stack([top.indices for top in tops]).numpy().astype(np.int32)
            tensors[f"{i}.topScores"] = torch.stack([top.values for top in tops]).numpy()
            print(i, ids.shape[1], tensors[f"{i}.topIds"][:, 0].tolist())
    return tensors


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(**SOURCE)
    text, stop_ids = load()
    chats = []
    prompts = []
    for messages in CHATS:
        chat = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tokenizer(chat, add_special_tokens=False, return_tensors="pt").input_ids
        prompts.append(ids)
        chats.append({"messages": messages})
    tensors = reference(text, prompts, stop_ids)
    # Each answer as a reader gets it: without the token that ends it.
    texts = [
        tokenizer.decode(
            tensors[f"{i}.topIds"][:, 0].tolist(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for i in range(len(chats))
    ]
    weights = references_dir("gemma4-e2b") / "weights"
    weights.mkdir(exist_ok=True)
    tokenizer.backend_tokenizer.save(str(weights / "tokenizer.json"))
    save(
        "gemma4-e2b",
        {"stopIds": stop_ids, "chats": chats},
        tensors,
        {
            "repo": REPO,
            "revision": REVISION,
            "dtype": "f32",
            "inputs": {"license": "MIT", "count": len(CHATS)},
            "settings": {"newTokens": NEW_TOKENS, "topK": TOP_K},
            "noise": {},
        },
        ["torch", "transformers"],
        outputs={"texts": texts},
    )


if __name__ == "__main__":
    main()
