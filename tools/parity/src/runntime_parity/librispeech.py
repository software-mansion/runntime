"""The speech every audio reference runs on: LibriSpeech test-clean clips
with their transcripts, decoded once so the reference and the browser read
the same samples."""

import hashlib
import io
from collections.abc import Iterator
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


def rows() -> Iterator[dict[str, Any]]:
    """The rows of the file, in file order, once it has the sha256 it should."""
    path = Path(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION))
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{FILE} has sha256 {digest}, expected {SHA256}")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def samples_of(row: dict[str, Any]) -> NDArray[np.float32]:
    """The mono samples at 16 kHz of the clip in `row`."""
    samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if rate != SAMPLE_RATE or samples.ndim != 1:
        raise RuntimeError(f"{row['id']} is not mono at {SAMPLE_RATE} Hz")
    return samples


def librispeech_clips(
    count: int, max_seconds: float | None = None
) -> tuple[list[str], list[NDArray[np.float32]], list[str]]:
    """The first clip of each of the first `count` speakers, in file order:
    its id, its mono samples at 16 kHz, and its transcript. With
    `max_seconds`, a speaker's first clip that is no longer than that."""
    first: dict[int, tuple[str, NDArray[np.float32], str]] = {}
    for row in rows():
        if len(first) >= count:
            break
        if row["speaker_id"] in first:
            continue
        samples = samples_of(row)
        if max_seconds is None or len(samples) <= max_seconds * SAMPLE_RATE:
            first[row["speaker_id"]] = (row["id"], samples, row["text"])
    if len(first) != count:
        raise RuntimeError(f"{FILE} has {len(first)} speakers, expected at least {count}")
    ids, clips, transcripts = zip(*first.values(), strict=True)
    return list(ids), list(clips), list(transcripts)


def longest_clip(max_seconds: float | None = None) -> tuple[str, NDArray[np.float32], str]:
    """The longest clip of the file, the first of them in file order: its
    id, its samples and its transcript. With `max_seconds`, the longest that
    is no longer than that."""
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
    """The first clips of the file's first chapter, joined until they are at
    least `seconds` long: the first and last id, the samples and the
    transcripts joined by a space."""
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
