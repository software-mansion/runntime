"""BlazeFace as runntime loads it: the weights of MediaPipe's released
short-range face detector, saved as one safetensors file. The file goes into
the `blazeface` folder of the references directory, at the path of its URL on
the Hub.

    uv run python -m runntime_parity.blazeface_weights

The released network stores its weights in f16, and the file keeps them as
they are. Only the layout changes, to torch's: a conv weight
`[out, in, k, k]`, a depthwise one `[channels, 1, k, k]`.
"""

import urllib.request
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from numpy.typing import NDArray
from safetensors.numpy import save_file

from .common import checked, references_dir

# MediaPipe's short-range face detector, float16, version 1.
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
MODEL_SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"
# The file's path on the Hub, under https://huggingface.co.
HUB_PATH = "software-mansion/runntime-blazeface/resolve/main/short-range/f16/model.safetensors"

# The backbone's blocks, each a depthwise and a pointwise conv.
BLOCKS = 16

# The layers that hold weights, in the order the network runs them: the
# order of the operators in its file. The heads come last, both scores
# before both boxes.
LAYERS = [
    "stem.conv",
    *(f"blocks.{block}.{conv}" for block in range(BLOCKS) for conv in ("depthwise", "pointwise")),
    "heads.0.score",
    "heads.1.score",
    "heads.0.box",
    "heads.1.box",
]

# The operators that hold weights.
WEIGHTED = {"CONV_2D", "DEPTHWISE_CONV_2D"}


def network() -> bytes:
    """The released network. Downloaded once into the `blazeface` folder of
    the references directory."""
    path = references_dir("blazeface") / "blaze_face_short_range.tflite"
    if not path.exists():
        with urllib.request.urlopen(MODEL_URL) as response:
            path.write_bytes(response.read())
    return checked(str(path), path.read_bytes(), MODEL_SHA256)


def blazeface_weights() -> dict[str, NDArray[np.float16]]:
    """Every tensor of the safetensors file: the weights in torch's layout,
    named after LAYERS."""
    # Without a delegate every constant stays readable.
    interpreter = Interpreter(
        model_content=network(), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
    operators = interpreter._get_ops_details()
    # An f16 constant reaches its operator through a DEQUANTIZE.
    stored = {int(op["outputs"][0]): int(op["inputs"][0]) for op in operators if op["op_name"] == "DEQUANTIZE"}
    weighted = [op for op in operators if op["op_name"] in WEIGHTED]
    if len(weighted) != len(LAYERS):
        raise RuntimeError(f"the network has {len(weighted)} layers with weights, expected {len(LAYERS)}")

    def constant(index: int) -> NDArray[np.float16]:
        value = interpreter.get_tensor(stored[index])
        if value.dtype != np.float16:
            raise RuntimeError(f"constant {index} is {value.dtype}, expected float16")
        return value

    weights: dict[str, NDArray[np.float16]] = {}
    for name, op in zip(LAYERS, weighted, strict=True):
        weight = constant(int(op["inputs"][1]))
        # A conv stores [out, k, k, in], a depthwise one [1, k, k, channels].
        order = (0, 3, 1, 2) if op["op_name"] == "CONV_2D" else (3, 0, 1, 2)
        weights[f"{name}.weight"] = np.ascontiguousarray(weight.transpose(order))
        weights[f"{name}.bias"] = constant(int(op["inputs"][2]))
    return weights


def weights_dir() -> Path:
    """The folder `RUNNTIME_PARITY_WEIGHTS_DIR` points at to read the file
    before it is on the Hub."""
    return references_dir("blazeface") / "weights"


def main() -> None:
    path = weights_dir() / HUB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(blazeface_weights(), path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
