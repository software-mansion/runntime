import numpy as np
import pytest

from runntime_tools.quantize import Bits, QuantizedWeight, dequantize, pack_int4, quantize


# Each group's absmax equals the top int, so the scale is 1 and exact in f16.
# The halves show the rounding: half to even.
@pytest.mark.parametrize(
    ("bits", "row", "ints"),
    [
        (8, [127, -63.5, 0, 1.4], [127, -64, 0, 1]),
        (4, [7, -3.5, 0, 2.5], [7, -4, 0, 2]),
    ],
)
def test_quantize_rounds_to_the_nearest_step(bits: Bits, row: list[float], ints: list[int]) -> None:
    weight = np.array([row], dtype=np.float32)
    quantized = quantize(weight, bits, group_size=4)
    np.testing.assert_array_equal(quantized.ints, [ints])
    np.testing.assert_array_equal(quantized.scales, [[1]])


def test_quantize_gives_each_group_its_own_scale() -> None:
    # Groups of 4: absmax 254 → scale 2, absmax 0 → scale 0 and ints 0.
    weight = np.array([[254, -2, 4, 0, 0, 0, 0, 0]], dtype=np.float32)
    quantized = quantize(weight, bits=8, group_size=4)
    np.testing.assert_array_equal(quantized.ints, [[127, -1, 2, 0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(quantized.scales, [[2, 0]])


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("full_range", [False, True])
def test_dequantized_values_are_within_half_a_step(bits: Bits, full_range: bool) -> None:
    weight = np.random.default_rng(0).standard_normal((16, 64)).astype(np.float32)
    quantized = quantize(weight, bits, group_size=32, full_range=full_range)
    step = np.repeat(quantized.scales.astype(np.float32), 32, axis=1)
    assert np.all(np.abs(dequantize(quantized) - weight) <= step / 2 + 1e-6)
    largest = 2 ** (bits - 1) - 1
    assert quantized.ints.min() == (-largest - 1 if full_range else -largest)


# The lowest value is one step past the symmetric range, so the scale comes
# from it: 8 / 8 and 128 / 128, where the symmetric rule gives 8 / 7 and 128 / 127.
@pytest.mark.parametrize(
    ("bits", "row", "ints"),
    [
        (8, [-128, 127, 0, 1.4], [-128, 127, 0, 1]),
        (4, [-8, 7, 0, 2.5], [-8, 7, 0, 2]),
    ],
)
def test_full_range_takes_the_lowest_int(bits: Bits, row: list[float], ints: list[int]) -> None:
    weight = np.array([row], dtype=np.float32)
    quantized = quantize(weight, bits, group_size=4, full_range=True)
    np.testing.assert_array_equal(quantized.ints, [ints])
    np.testing.assert_array_equal(quantized.scales, [[1]])
    assert quantize(weight, bits, group_size=4).scales[0, 0] > 1


def test_full_range_takes_the_scale_from_the_wider_side() -> None:
    # Groups of 4: -8 over 8 steps, 14 over 7 steps, one all positive, one all
    # negative. An all-zero group has scale 0.
    groups = [[-8, 3, 0, 0], [14, -2, 0, 0], [1, 2, 7, 0], [-1, -2, -16, 0], [0, 0, 0, 0]]
    weight = np.array(groups, dtype=np.float32).reshape(1, 20)
    quantized = quantize(weight, bits=4, group_size=4, full_range=True)
    ints = [[-8, 3, 0, 0], [7, -1, 0, 0], [1, 2, 7, 0], [0, -1, -8, 0], [0, 0, 0, 0]]
    np.testing.assert_array_equal(quantized.ints, np.array(ints).reshape(1, 20))
    np.testing.assert_array_equal(quantized.scales, [[1, 2, 1, 2, 0]])
    assert not np.signbit(quantized.scales).any()


@pytest.mark.parametrize("bits", [4, 8])
def test_full_range_keeps_a_weight_whose_groups_hold_the_lowest_int(bits: Bits) -> None:
    # Every group holds its lowest int, and the scales are exact in f16.
    rng = np.random.default_rng(0)
    lowest = -(2 ** (bits - 1))
    ints = rng.integers(lowest, -lowest, size=(16, 2, 32), dtype=np.int8)
    ints[..., 0] = lowest
    scales = rng.integers(1, 64, size=(16, 2, 1)).astype(np.float32) / 256
    weight = (ints * scales).reshape(16, 64).astype(np.float32)
    quantized = quantize(weight, bits, group_size=32, full_range=True)
    np.testing.assert_array_equal(quantized.ints, ints.reshape(16, 64))
    np.testing.assert_array_equal(dequantize(quantized), weight)
    assert np.abs(dequantize(quantize(weight, bits, group_size=32)) - weight).max() > 0


def test_dequantize_multiplies_each_int_by_its_group_scale() -> None:
    ints = np.array([[1, -2, 3, 4]], dtype=np.int8)
    scales = np.array([[0.5, 2]], dtype=np.float16)
    np.testing.assert_array_equal(dequantize(QuantizedWeight(ints, scales)), [[0.5, -1, 6, 8]])


def test_pack_int4_puts_the_even_index_in_the_low_nibble() -> None:
    # 1, -1 → 0xf1. 7, -7 → 0x97. -8, 0 → 0x08.
    ints = np.array([[1, -1, 7, -7, -8, 0]], dtype=np.int8)
    np.testing.assert_array_equal(pack_int4(ints), [[0xF1, 0x97, 0x08]])
