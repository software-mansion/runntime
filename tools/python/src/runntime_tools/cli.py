"""`runntime quantize`: writes a safetensors checkpoint in runntime's int8/int4
format v1 and prints the error of every quantized tensor. It knows the file
format only, not which layer reads a tensor: runntime fits each weight to its
layer at load."""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from runntime_tools.quantize import Bits, dequantize, pack_int4, quantize
from runntime_tools.safetensors_io import Tensor, from_array, read_checkpoint, to_float32, write_safetensors

QUANT_METADATA_KEY = "runntime.quant"
"""Header metadata key that marks a quantized file and holds its setting."""

FORMAT_VERSION = 1

FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})

DEFAULT_INCLUDE = ("*.weight",)

DEFAULT_EXCLUDE = ("*embed*", "*pos_emb*", "lm_head.*")
"""Embedding tables, and lm_head, which often shares the embedding's weights.
A cautious default, not a format rule: quantizing them is the user's call,
after comparing the model's outputs."""

F16_MAX = float(np.finfo(np.float16).max)
"""The largest finite f16. A tensor with a bigger value cannot be stored as F16."""


@dataclass(frozen=True)
class Options:
    bits: Bits
    group_size: int
    include: Sequence[str]
    exclude: Sequence[str]
    drop: Sequence[str] = ()
    float16: bool = False
    """Store the tensors that stay float as F16."""
    full_range: bool = False
    """Let the ints take the lowest value of their range too."""


def skip_reason(name: str, tensor: Tensor, options: Options) -> str | None:
    """Why `tensor` stays as stored, or None when it gets quantized."""
    if not any(fnmatchcase(name, pattern) for pattern in options.include):
        return "not matched by --include"
    excluded_by = next((pattern for pattern in options.exclude if fnmatchcase(name, pattern)), None)
    if excluded_by:
        return f"excluded by {excluded_by}"
    if tensor.dtype not in FLOAT_DTYPES:
        return f"dtype {tensor.dtype}"
    if len(tensor.shape) < 2:
        return f"{len(tensor.shape)}D, needs 2 or more dims"
    row = math.prod(tensor.shape[1:])
    if row % options.group_size:
        return f"row of {row} values not a multiple of the group size {options.group_size}"
    if options.bits == 4 and row % 2:
        return f"row of {row} values is odd, int4 packs two to a byte"
    return None


def to_float16(name: str, tensor: Tensor) -> Tensor:
    """`tensor` as F16, or unchanged when it is not F32 or BF16. Raises
    ValueError when a value is beyond the f16 range."""
    if tensor.dtype not in {"F32", "BF16"}:
        return tensor
    values = to_float32(tensor)
    if np.abs(values[np.isfinite(values)]).max(initial=0) > F16_MAX:
        raise ValueError(f"{name} has values beyond the f16 range, run without --f16")
    return from_array("F16", values.astype(np.float16))


def quantize_checkpoint(source: Path, destination: Path, options: Options) -> list[str]:
    """Quantizes the selected tensors of `source` into `destination` and
    returns one report line per tensor, in file order."""
    checkpoint = read_checkpoint(source)
    if QUANT_METADATA_KEY in checkpoint.metadata:
        raise ValueError(f"{source} is already quantized, run on the float checkpoint")
    tensors: dict[str, Tensor] = {}
    report: list[str] = []
    quantized_count = 0
    for name, tensor in checkpoint.tensors.items():
        shape = f"[{', '.join(map(str, tensor.shape))}]"
        dropped_by = next((pattern for pattern in options.drop if fnmatchcase(name, pattern)), None)
        if dropped_by:
            report.append(f"dropped    {name} {shape}: matched by {dropped_by}")
            continue
        reason = skip_reason(name, tensor, options)
        if reason:
            tensors[name] = to_float16(name, tensor) if options.float16 else tensor
            report.append(f"skipped    {name} {shape}: {reason}")
            continue
        # The format stores a weight as rows: dim 0 by everything else.
        weight = to_float32(tensor).reshape(tensor.shape[0], -1)
        quantized = quantize(weight, options.bits, options.group_size, full_range=options.full_range)
        if options.bits == 8:
            tensors[name] = from_array("I8", quantized.ints)
        else:
            tensors[name] = from_array("U8", pack_int4(quantized.ints))
        tensors[f"{name}_scale"] = from_array("F16", quantized.scales)
        quantized_count += 1
        error = np.abs(dequantize(quantized) - weight)
        stored = "" if len(tensor.shape) == 2 else f" as [{weight.shape[0]}, {weight.shape[1]}]"
        report.append(f"quantized  {name} {shape}{stored}: max error {error.max():.3g}, mean {error.mean():.3g}")
    if quantized_count == 0:
        raise ValueError("no tensor was quantized:\n" + "\n".join(report))
    # No bits or groupSize: the reader takes them from each tensor's dtype and
    # its scales' shape, which holds for any file, one setting or mixed.
    setting = {"version": FORMAT_VERSION, "scheme": "symmetric"}
    metadata = checkpoint.metadata | {QUANT_METADATA_KEY: json.dumps(setting, separators=(",", ":"))}
    write_safetensors(destination, tensors, metadata)
    return report


def group_size(value: str) -> int:
    """argparse type: a positive integer."""
    size = int(value)
    if size <= 0:
        raise argparse.ArgumentTypeError(f"{value} is not a positive integer")
    return size


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="runntime")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "quantize",
        help="quantize a safetensors checkpoint to int8 or int4",
        description="Quantizes the weights of a safetensors checkpoint to runntime's int8/int4 format.",
    )
    command.add_argument("source", type=Path, help="a .safetensors file or a Hugging Face model folder")
    command.add_argument("destination", type=Path, help="the .safetensors file to write")
    command.add_argument("--bits", type=int, choices=(4, 8), required=True)
    command.add_argument(
        "--group-size", type=group_size, default=32, help="values of a row that share one scale (default: 32)"
    )
    command.add_argument(
        "--include",
        action="append",
        metavar="GLOB",
        help=f"tensor names to quantize, repeatable, replaces the default {' '.join(DEFAULT_INCLUDE)}",
    )
    command.add_argument(
        "--exclude",
        action="append",
        metavar="GLOB",
        help=f"tensor names to keep as stored, repeatable, replaces the default {' '.join(DEFAULT_EXCLUDE)}",
    )
    command.add_argument(
        "--drop",
        action="append",
        default=[],
        metavar="GLOB",
        help="tensor names to leave out of the output, repeatable",
    )
    command.add_argument("--f16", action="store_true", help="store the tensors that stay float as F16")
    command.add_argument(
        "--full-range",
        action="store_true",
        help="use the lowest int too (-8 for int4, -128 for int8), for a checkpoint trained on that grid",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    options = Options(
        bits=args.bits,
        group_size=args.group_size,
        include=args.include or DEFAULT_INCLUDE,
        exclude=args.exclude or DEFAULT_EXCLUDE,
        drop=args.drop,
        float16=args.f16,
        full_range=args.full_range,
    )
    try:
        report = quantize_checkpoint(args.source, args.destination, options)
    except ValueError as error:
        print(f"runntime quantize: {error}", file=sys.stderr)
        return 1
    print("\n".join(report))
    return 0
