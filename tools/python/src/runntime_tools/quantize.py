"""Symmetric group-wise int8/int4 quantization of [rows, cols] weights, in the
runntime format v1 layout."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Bits = Literal[4, 8]


@dataclass(frozen=True)
class QuantizedWeight:
    """`ints` [rows, cols], one signed value per element, and `scales`
    [rows, cols / group_size], one f16 scale per group of a row."""

    ints: NDArray[np.int8]
    scales: NDArray[np.float16]


def quantize(weight: NDArray[np.float32], bits: Bits, group_size: int, full_range: bool = False) -> QuantizedWeight:
    """Quantizes each group of `group_size` values of each row to
    `int = round(w / scale)` with `scale = absmax / (2^(bits-1) - 1)`, so the
    range is symmetric and has no zero point. The ints divide by the scale
    rounded to f16, the one the file stores. An all-zero group has scale 0
    and ints 0.

    With `full_range` the ints also take the lowest value, `-2^(bits-1)`, and
    `scale = max(-min / 2^(bits-1), max / (2^(bits-1) - 1))`: the grid of a
    checkpoint trained for that range, which the symmetric one misses."""
    rows, cols = weight.shape
    largest = 2 ** (bits - 1) - 1
    groups = weight.reshape(rows, cols // group_size, group_size)
    if full_range:
        lowest = -largest - 1
        low = groups.min(axis=-1, keepdims=True) / lowest
        high = groups.max(axis=-1, keepdims=True) / largest
        # abs: an all-zero group gives -0 on the low side.
        scales = np.abs(np.maximum(low, high)).astype(np.float16)
    else:
        lowest = -largest
        scales = (np.abs(groups).max(axis=-1, keepdims=True) / largest).astype(np.float16)
    divisor = scales.astype(np.float32)
    ratio = np.divide(groups, divisor, out=np.zeros_like(groups), where=divisor != 0)
    ints = np.clip(np.rint(ratio), lowest, largest).astype(np.int8)
    return QuantizedWeight(ints.reshape(weight.shape), scales.squeeze(-1))


def dequantize(weight: QuantizedWeight) -> NDArray[np.float32]:
    """The float values the ints stand for: int * scale."""
    rows, cols = weight.ints.shape
    group_count = weight.scales.shape[1]
    groups = weight.ints.reshape(rows, group_count, cols // group_count)
    values = groups * weight.scales.astype(np.float32)[..., np.newaxis]
    return values.reshape(rows, cols)


def pack_int4(ints: NDArray[np.int8]) -> NDArray[np.uint8]:
    """Packs signed int4 values two to a byte along the last axis: the even
    index in the low nibble, each as a 4-bit two's complement."""
    nibbles = ints.astype(np.uint8) & np.uint8(0x0F)
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << np.uint8(4))
