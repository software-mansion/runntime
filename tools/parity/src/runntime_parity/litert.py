"""LiteRT operators and weights shared by the MediaPipe checkpoint converters."""

from collections.abc import Callable

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from numpy.typing import NDArray

# The operators that hold weights.
WEIGHTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "PRELU", "FULLY_CONNECTED"}


def read_network(prefix: str, network: bytes) -> tuple[list[dict], Callable[[int], NDArray[np.float16]]]:
    """Return the operators and a reader for their original f16 constants."""
    # Without a delegate every constant stays readable.
    interpreter = Interpreter(
        model_content=network, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
    operators = interpreter._get_ops_details()
    # An f16 constant reaches its operator through a DEQUANTIZE.
    stored = {int(op["outputs"][0]): int(op["inputs"][0]) for op in operators if op["op_name"] == "DEQUANTIZE"}

    def constant(index: int) -> NDArray[np.float16]:
        if index not in stored:
            raise RuntimeError(f"{prefix}: expected a dequantized constant at tensor {index}")
        value = interpreter.get_tensor(stored[index])
        if value.dtype != np.float16:
            raise RuntimeError(f"{prefix}: constant {index} is {value.dtype}, expected float16")
        return value

    return operators, constant


def network_weights(prefix: str, network: bytes, layers: list[str]) -> dict[str, NDArray[np.float16]]:
    """The weights of one network in torch's layout, in operator order."""
    operators, constant = read_network(prefix, network)
    weighted = [op for op in operators if op["op_name"] in WEIGHTED]
    if len(weighted) != len(layers):
        raise RuntimeError(f"{prefix} has {len(weighted)} layers with weights, expected {len(layers)}")

    weights: dict[str, NDArray[np.float16]] = {}
    for name, op in zip(layers, weighted, strict=True):
        if not name:  # An unused head.
            continue
        kind = op["op_name"]
        weight = constant(int(op["inputs"][1]))
        if kind == "PRELU":
            # One slope per channel, stored [1, 1, channels].
            weights[f"{prefix}.{name}.weight"] = weight.reshape(-1)
            continue
        if kind == "CONV_2D":
            # [out, k, k, in]
            weight = weight.transpose(0, 3, 1, 2)
        elif kind == "DEPTHWISE_CONV_2D":
            # [1, k, k, channels]
            weight = weight.transpose(3, 0, 1, 2)
        weights[f"{prefix}.{name}.weight"] = np.ascontiguousarray(weight)
        weights[f"{prefix}.{name}.bias"] = constant(int(op["inputs"][2]))
    return weights
