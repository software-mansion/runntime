"""versorMT-EU10 reference: the beam-search translations of SENTENCES, three
in each language, each into another language, and for the first
TEACHER_FORCED of them the encoder output and the logits of every decoder
step, fed the reference's own translation, in f32. The same steps in f64 give
the reference noise, and in f16 the f16 noise.

The model code is not on PyPI: pass a clone of its inference repository
(gl.swmansion.com/swm-ai/versormt-eu10). The weights are the private Hugging
Face repository REPO (`hf auth login`).

    uv run python -m runntime_parity.versormt <versormt-eu10 clone>

The model is not hosted for runntime yet, so the script also writes the
files the test loads into the references folder, under weights/: the f32
checkpoint, its config, the tokenizer as tokenizer.json, and the int8 file of
tools/python's quantizer.
"""

import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from sentencepiece import sentencepiece_model_pb2
from tokenizers.implementations import SentencePieceUnigramTokenizer

from .common import cosine_noise, noise, references_dir, save

FAMILY = "versormt-eu10"
REPO = "software-mansion/versorMT-EU10"
REVISION = "40dde5e34698a3fc7637216a125aab4369c95775"
# Written for this test: everyday statements of a few lengths, by source
# language, each translated into the language next to it.
SENTENCES = [
    ("de", "en", "Der Zug nach Berlin hat heute zwanzig Minuten Verspätung."),
    ("de", "pl", "Meine Schwester arbeitet seit drei Jahren in einem Krankenhaus in München."),
    ("de", "fr", "Kannst du mir das Salz geben?"),
    ("el", "en", "Το καλοκαίρι πηγαίνουμε συχνά στη θάλασσα με τους φίλους μας."),  # noqa: RUF001  # Greek
    ("el", "it", "Ο καφές είναι πολύ ζεστός ακόμα."),  # noqa: RUF001  # Greek
    ("el", "de", "Η βιβλιοθήκη της πόλης ανοίγει στις εννέα το πρωί και κλείνει στις οκτώ το βράδυ."),  # noqa: RUF001  # Greek
    ("en", "pl", "The museum is closed on Mondays, but you can buy tickets online."),
    ("en", "el", "She forgot her umbrella at the office again."),
    ("en", "ro", "Our neighbours have planted three apple trees and a small vegetable garden behind the house."),
    ("es", "pt", "Mañana vamos a cenar en un restaurante cerca del puerto."),
    ("es", "en", "El perro duerme en el sofá todas las tardes."),
    ("es", "nl", "Necesito cambiar la batería de mi teléfono porque ya no carga bien."),
    ("fr", "de", "Le marché du samedi vend des fromages de toute la région."),
    ("fr", "es", "Il pleut depuis ce matin."),
    ("fr", "en", "Nous avons repeint la cuisine en bleu clair pendant les vacances de printemps."),
    ("it", "fr", "La pizza di questo locale è la migliore della città."),
    ("it", "pl", "Domani devo alzarmi presto per prendere il treno delle sei."),
    ("it", "en", "Ho perso le chiavi."),
    ("nl", "en", "De fietsenstalling bij het station is altijd vol op maandagochtend."),
    ("nl", "ro", "Wij drinken thee na het eten."),
    ("nl", "it", "Mijn opa vertelt graag verhalen over zijn jeugd op de boerderij."),
    ("pl", "en", "W weekend pojechaliśmy w góry i widzieliśmy piękny zachód słońca."),
    ("pl", "de", "Ten sklep jest otwarty do północy."),
    ("pl", "es", "Moja córka uczy się grać na skrzypcach od dwóch lat."),
    ("pt", "en", "A padaria da esquina faz o melhor pão da cidade."),
    ("pt", "fr", "Esqueci-me de ligar à minha mãe ontem."),
    ("pt", "nl", "O voo para Lisboa foi cancelado por causa do nevoeiro."),
    ("ro", "en", "Bunica mea face cele mai bune clătite din lume."),
    ("ro", "pt", "Autobuzul a întârziat din nou."),
    ("ro", "el", "Vara aceasta vrem să vizităm mănăstirile din nordul țării."),
]
# Sentences with their encoder output and step logits saved: a step's logits
# are 100 000 floats.
TEACHER_FORCED = 8
# The quantizer settings of the int8 file: every Linear but the experts,
# which RoutedLinear runs in float, and the 3-column router.
INT8_ARGS = ["--bits", "8", "--f16", "--exclude", "*.ff.experts.*", "--exclude", "*.router.*"]

Forced = list[tuple[NDArray[np.floating], NDArray[np.floating]]]


def teacher_forced(model, sentences: list[dict], bos: int) -> Forced:
    """Per sentence its encoder output and the logits of every step, one
    beam fed <s> and the reference's translation."""
    languages = model.languages
    out = []
    with torch.inference_mode():
        for s in sentences:
            src = torch.tensor([s["ids"]])
            pad = torch.zeros_like(src, dtype=torch.bool)
            x, y = languages.index(s["src"]), languages.index(s["tgt"])
            memory = model.encode(src, pad, x, y)
            cache = model.start_cache(memory, pad, y)
            steps = [model.step_logits(torch.tensor([[t]]), cache)[0] for t in [bos, *s["translation"]]]
            out.append((memory[0].numpy(), torch.stack(steps).numpy()))
    return out


def gap(logits: NDArray[np.floating], top: NDArray[np.intp]) -> NDArray[np.floating]:
    """How far the logit of the first token in each row of `top` is above
    the second's, per step."""
    steps = np.arange(len(logits))
    return logits[steps, top[:, 0]] - logits[steps, top[:, 1]]


def noises(reference: Forced, double: Forced) -> dict[str, float]:
    """The reference noise of each metric: the largest difference between
    the f32 and the f64 outputs over the sentences."""
    pairs = list(zip(reference, double, strict=True))
    tops = [np.argsort(-logits, axis=1)[:, :2] for _, logits in reference]
    return {
        "encoderError": max(noise(a, b) for (a, _), (b, _) in pairs),
        "encoderCosineDistance": max(cosine_noise(a.reshape(1, -1), b.reshape(1, -1)) for (a, _), (b, _) in pairs),
        "logitsError": max(noise(a, b) for (_, a), (_, b) in pairs),
        "logitsCosineDistance": max(cosine_noise(a, b) for (_, a), (_, b) in pairs),
        "logitGap": max(noise(gap(a, top), gap(b, top)) for ((_, a), (_, b)), top in zip(pairs, tops, strict=True)),
    }


def write_weights(folder: Path, out: Path) -> None:
    """The files the test loads: the f32 checkpoint and its config, the
    tokenizer as tokenizer.json and the int8 checkpoint."""
    out.mkdir(exist_ok=True)
    # from_spm imports the protobuf module under its bare name.
    sys.modules.setdefault("sentencepiece_model_pb2", sentencepiece_model_pb2)
    shutil.copyfile(folder / "model/safetensors/fp32/model.safetensors", out / "model.safetensors")
    shutil.copyfile(folder / "config.json", out / "config.json")
    SentencePieceUnigramTokenizer.from_spm(str(folder / "model/tokenizer.model")).save(str(out / "tokenizer.json"))
    tools = Path(__file__).resolve().parents[3] / "python"
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(tools),
            "runntime",
            "quantize",
            str(out / "model.safetensors"),
            str(out / "model.int8.safetensors"),
            *INT8_ARGS,
        ],
        check=True,
    )


def main() -> None:
    sys.path.insert(0, sys.argv[1])
    from src.model.pretrained import load  # noqa: PLC0415  # the reference repo's own module

    folder = Path(snapshot_download(REPO, revision=REVISION))
    model, tokenizer = load("cpu", str(folder))
    cfg = json.loads((folder / "config.json").read_text())
    bos = cfg["special_tokens"]["bos"]
    sentences = []
    for i, (src, tgt, text) in enumerate(SENTENCES):
        ids = tokenizer.encode(text)
        with torch.inference_mode():
            translation = model.beam(
                torch.tensor([ids]),
                torch.zeros(1, len(ids), dtype=torch.bool),
                cfg["languages"].index(src),
                cfg["languages"].index(tgt),
            )[0]
        sentences.append(
            {
                "src": src,
                "tgt": tgt,
                "text": text,
                "ids": ids,
                "translation": translation,
                "output": tokenizer.decode(translation),
            }
        )
        print(f"{i:2} {src}->{tgt}: {sentences[-1]['output'][:80]}")
    forced = teacher_forced(model, sentences[:TEACHER_FORCED], bos)
    # The same model in f64 gives the reference noise. Its rope stays in f32,
    # so the noise is f32 against mostly f64.
    model.double()
    model.prepare()
    double = teacher_forced(model, sentences[:TEACHER_FORCED], bos)
    del model
    gc.collect()
    # A fresh copy in f16 gives the f16 noise, its outputs as f32.
    model, _ = load("cpu", str(folder))
    model.half()
    model.prepare()
    half = [
        (a.astype(np.float32), b.astype(np.float32)) for a, b in teacher_forced(model, sentences[:TEACHER_FORCED], bos)
    ]
    del model
    gc.collect()

    tensors: dict[str, NDArray] = {}
    for i, s in enumerate(sentences):
        tensors[f"source.{i}"] = np.array(s["ids"], dtype=np.int32)
        tensors[f"translation.{i}"] = np.array(s["translation"], dtype=np.int32)
    for i, (states, logits) in enumerate(forced):
        tensors[f"encoder.{i}"] = states.astype(np.float32)
        tensors[f"logits.{i}"] = logits.astype(np.float32)
    save(
        FAMILY,
        {"sentences": [{k: s[k] for k in ("src", "tgt", "text")} for s in sentences]},
        tensors,
        {
            "repo": REPO,
            "revision": REVISION,
            "dtype": "f32",
            "inputs": {
                "source": "runntime_parity.versormt SENTENCES",
                "license": "MIT",
                "count": len(sentences),
            },
            "settings": {"teacherForced": TEACHER_FORCED, "int8": " ".join(INT8_ARGS)},
            "noise": noises(forced, double),
            "noiseF16": noises(half, double),
        },
        ["torch", "sentencepiece", "tokenizers"],
        outputs={"translations": [s["output"] for s in sentences]},
    )
    write_weights(folder, references_dir(FAMILY) / "weights")


if __name__ == "__main__":
    main()
