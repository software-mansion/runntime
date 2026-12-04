"""The speech every audio reference runs on: LibriSpeech test-clean clips
with their transcripts, and Multilingual LibriSpeech test clips for the other
languages, decoded once so the reference and the browser read the same
samples."""

import hashlib
import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray

# LibriSpeech (Panayotov et al., 2015), CC BY 4.0.
REPO = "openslr/librispeech_asr"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
FILE = "clean/test/0000.parquet"
SHA256 = "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0"
SAMPLE_RATE = 16000

ATTRIBUTION = {
    "dataset": "LibriSpeech test-clean",
    "authors": "Panayotov et al., 2015",
    "repo": REPO,
    "revision": REVISION,
    "file": {"path": FILE, "sha256": SHA256},
    "license": "CC BY 4.0",
}

# Multilingual LibriSpeech (Pratap et al., 2020), CC BY 4.0: the test file of
# each language, by the folder it is in, and its sha256.
MLS_REPO = "facebook/multilingual_librispeech"
MLS_REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
MLS_FILES = {
    "de": ("german", "2453b62d4a506015678f7f6252680621e880aac0d9038ae7bd08e4df26e7efe5"),
    "es": ("spanish", "ffc32cb4a2d015c9b812a3c1dab3b60d4ea3fd01e3c3f8c9631fd51b730c99f3"),
    "fr": ("french", "118dad8c119d13564464cc2c5d2d4ffaea4f5752f4cb50a589f502e905ede736"),
    "pt": ("portuguese", "73317666498b6889851a72bea52b116c4744691dda4c8e66b8bd98af0496ba90"),
    "pl": ("polish", "43656b9106d1e8d8c5cd0a3e2a50ef5a29bc659a3cbccf3541f0c1359255ac3b"),
    "it": ("italian", "8d77c34025a4735fe18330495cf8d36ac6bc68aa66789630ee3f532e61d771dd"),
}


def mls_file(folder: str) -> str:
    """The test file of the language in `folder`."""
    return f"{folder}/test-00000-of-00001.parquet"


MLS_ATTRIBUTION = {
    "dataset": "Multilingual LibriSpeech test",
    "authors": "Pratap et al., 2020",
    "repo": MLS_REPO,
    "revision": MLS_REVISION,
    "files": {
        language: {"path": mls_file(folder), "sha256": sha256} for language, (folder, sha256) in MLS_FILES.items()
    },
    "license": "CC BY 4.0",
}

Clips = tuple[list[str], list[NDArray[np.float32]], list[str]]


@dataclass(frozen=True)
class Source:
    """A parquet file of clips on the Hub and the column of its transcripts."""

    repo: str
    revision: str
    file: str
    sha256: str
    text: str


LIBRISPEECH = Source(REPO, REVISION, FILE, SHA256, "text")


def rows(source: Source = LIBRISPEECH) -> Iterator[dict[str, Any]]:
    """The rows of the file of `source`, in file order, once it has the
    sha256 it should."""
    path = Path(hf_hub_download(source.repo, source.file, repo_type="dataset", revision=source.revision))
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != source.sha256:
        raise RuntimeError(f"{source.file} has sha256 {digest}, expected {source.sha256}")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def samples_of(row: dict[str, Any]) -> NDArray[np.float32]:
    """The mono samples at 16 kHz of the clip in `row`."""
    samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if rate != SAMPLE_RATE or samples.ndim != 1:
        raise RuntimeError(f"{row['id']} is not mono at {SAMPLE_RATE} Hz")
    return samples


def first_clips(source: Source, count: int, max_seconds: float | None) -> Clips:
    """The first clip of each of the first `count` speakers of `source`, in
    file order: its id, its mono samples at 16 kHz, and its transcript. With
    `max_seconds`, a speaker's first clip that is no longer than that."""
    first: dict[int | str, tuple[str, NDArray[np.float32], str]] = {}
    for row in rows(source):
        if len(first) >= count:
            break
        if row["speaker_id"] in first:
            continue
        samples = samples_of(row)
        if max_seconds is None or len(samples) <= max_seconds * SAMPLE_RATE:
            first[row["speaker_id"]] = (row["id"], samples, row[source.text])
    if len(first) != count:
        raise RuntimeError(f"{source.file} has {len(first)} speakers, expected at least {count}")
    ids, clips, transcripts = zip(*first.values(), strict=True)
    return list(ids), list(clips), list(transcripts)


def librispeech_clips(count: int, max_seconds: float | None = None) -> Clips:
    """English: the clips of LibriSpeech test-clean, as `first_clips` picks
    them."""
    return first_clips(LIBRISPEECH, count, max_seconds)


def mls_clips(language: str, count: int, max_seconds: float) -> Clips:
    """`language`: the clips of its Multilingual LibriSpeech test file, as
    `first_clips` picks them."""
    folder, sha256 = MLS_FILES[language]
    return first_clips(Source(MLS_REPO, MLS_REVISION, mls_file(folder), sha256, "transcript"), count, max_seconds)


def longest_clip(max_seconds: float | None = None) -> tuple[str, NDArray[np.float32], str]:
    """The longest clip of LibriSpeech test-clean, the first of them in file
    order: its id, its samples and its transcript. With `max_seconds`, the
    longest that is no longer than that."""
    longest: tuple[str, NDArray[np.float32], str] | None = None
    for row in rows():
        samples = samples_of(row)
        fits = max_seconds is None or len(samples) <= max_seconds * SAMPLE_RATE
        if fits and (longest is None or len(samples) > len(longest[1])):
            longest = (row["id"], samples, row["text"])
    if longest is None:
        raise RuntimeError(f"{FILE} has no clip of at most {max_seconds} s")
    return longest


def joined_clip(seconds: float) -> tuple[str, NDArray[np.float32], str]:
    """The first clips of the first chapter of LibriSpeech test-clean, joined
    until they are at least `seconds` long: the first and last id, the
    samples and the transcripts joined by a space."""
    ids: list[str] = []
    clips: list[NDArray[np.float32]] = []
    transcripts: list[str] = []
    chapter = None
    for row in rows():
        chapter = row["chapter_id"] if chapter is None else chapter
        if row["chapter_id"] != chapter or sum(map(len, clips)) >= seconds * SAMPLE_RATE:
            break
        ids.append(row["id"])
        clips.append(samples_of(row))
        transcripts.append(row["text"])
    if sum(map(len, clips)) < seconds * SAMPLE_RATE:
        raise RuntimeError(f"the first chapter of {FILE} is shorter than {seconds} s")
    return f"{ids[0]}..{ids[-1]}", np.concatenate(clips), " ".join(transcripts)
