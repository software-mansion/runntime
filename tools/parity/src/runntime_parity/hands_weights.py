"""MediaPipe Hands as runntime loads it: the weights of the palm detector and
of the hand landmarks detector, taken out of MediaPipe's released
hand_landmarker.task and saved as one safetensors file, under `palm.` and
`landmarks.`. The file goes into the `hands` folder of the references
directory, at the path of its URL on the Hub.

    uv run python -m runntime_parity.hands_weights

The released networks store their weights in f16, and the file keeps them
as they are. Only the layout changes, to torch's: a conv weight
`[out, in, k, k]`, a depthwise one `[channels, 1, k, k]`, a PReLU slope
`[channels]`.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from numpy.typing import NDArray
from safetensors.numpy import save_file

from .common import checked, references_dir

# MediaPipe's hand landmarker, float16, version 1: both networks in one zip.
TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
TASK_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
# The networks in the zip, by their prefix in the safetensors file.
NETWORKS = {"palm": "hand_detector.tflite", "landmarks": "hand_landmarks_detector.tflite"}
# The file's path on the Hub, under https://huggingface.co.
HUB_PATH = "software-mansion/runntime-hands/resolve/main/full/f16/model.safetensors"

# The palm detector's backbone blocks, and the blocks of each step up its
# feature pyramid.
PALM_BLOCKS = 24
PALM_UP_BLOCKS = 2
# The hand landmarks detector's blocks. The first has no conv that widens.
HAND_BLOCKS = 15


def _palm_block(prefix: str) -> list[str]:
    return [f"{prefix}.depthwise", f"{prefix}.pointwise", f"{prefix}.prelu"]


def _palm_up(step: int) -> list[str]:
    blocks = [name for block in range(PALM_UP_BLOCKS) for name in _palm_block(f"up.{step}.blocks.{block}")]
    return [f"up.{step}.conv", f"up.{step}.prelu", *blocks]


# The layers that hold weights, in the order each network runs them: the
# order of the operators in its file.
LAYERS = {
    "palm": [
        "stem.conv",
        "stem.prelu",
        *(name for block in range(PALM_BLOCKS) for name in _palm_block(f"blocks.{block}")),
        # The coarse level first: the fine one is built on it.
        *_palm_up(1),
        "heads.1.score",
        "heads.1.box",
        *_palm_up(0),
        "heads.0.score",
        "heads.0.box",
    ],
    "landmarks": [
        "stem.conv",
        "blocks.0.depthwise",
        "blocks.0.project",
        *(f"blocks.{block}.{layer}" for block in range(1, HAND_BLOCKS) for layer in ("expand", "depthwise", "project")),
        "tail.expand",
        "tail.depthwise",
        "handedness",
        "presence",
        "landmarks",
        "world_landmarks",
    ],
}

# The operators that hold weights.
WEIGHTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "PRELU", "FULLY_CONNECTED"}


def task_networks() -> dict[str, bytes]:
    """The two networks of the released task file, by prefix. Downloaded once
    into the `hands` folder of the references directory."""
    path = references_dir("hands") / "hand_landmarker.task"
    if not path.exists():
        with urllib.request.urlopen(TASK_URL) as response:
            path.write_bytes(response.read())
    with zipfile.ZipFile(io.BytesIO(checked(str(path), path.read_bytes(), TASK_SHA256))) as archive:
        return {prefix: archive.read(name) for prefix, name in NETWORKS.items()}


def network_weights(prefix: str, network: bytes) -> dict[str, NDArray[np.float16]]:
    """The weights of one network in torch's layout, named after LAYERS."""
    # Without a delegate every constant stays readable.
    interpreter = Interpreter(
        model_content=network, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
    operators = interpreter._get_ops_details()
    # An f16 constant reaches its operator through a DEQUANTIZE.
    stored = {int(op["outputs"][0]): int(op["inputs"][0]) for op in operators if op["op_name"] == "DEQUANTIZE"}
    weighted = [op for op in operators if op["op_name"] in WEIGHTED]
    if len(weighted) != len(LAYERS[prefix]):
        raise RuntimeError(f"{prefix} has {len(weighted)} layers with weights, expected {len(LAYERS[prefix])}")

    def constant(index: int) -> NDArray[np.float16]:
        value = interpreter.get_tensor(stored[index])
        if value.dtype != np.float16:
            raise RuntimeError(f"{prefix}: constant {index} is {value.dtype}, expected float16")
        return value

    weights: dict[str, NDArray[np.float16]] = {}
    for name, op in zip(LAYERS[prefix], weighted, strict=True):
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


def hands_weights() -> dict[str, NDArray[np.float16]]:
    """Every tensor of the safetensors file."""
    weights: dict[str, NDArray[np.float16]] = {}
    for prefix, network in task_networks().items():
        weights |= network_weights(prefix, network)
    return weights


def weights_dir() -> Path:
    """The folder `RUNNTIME_PARITY_WEIGHTS_DIR` points at to read the file
    before it is on the Hub."""
    return references_dir("hands") / "weights"


def main() -> None:
    path = weights_dir() / HUB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(hands_weights(), path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
