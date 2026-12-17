"""MediaPipe's face landmarks detector as runntime loads it: the weights of
the network, taken out of MediaPipe's released face_landmarker.task and
saved as one safetensors file. The file goes into the `face-landmarker`
folder of the references directory, at the path of its URL on the Hub.

    uv run python -m runntime_parity.face_landmarker_weights

The released network stores its weights in f16, and the file keeps them as
they are. Only the layout changes, to torch's: a conv weight
`[out, in, k, k]`, a depthwise one `[channels, 1, k, k]`, a PReLU slope
`[channels]`. Two things of the network are left out: the bias of every
depthwise conv, which is zero, and the head that scores a tongue out of the
mouth, which MediaPipe's graph does not read.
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

# MediaPipe's face landmarker, float16, version 1: the face detector, the
# face landmarks detector and the blendshapes network in one zip.
TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
# The face landmarks detector in the zip, and the face detector the
# reference crops its inputs with.
LANDMARKS_NETWORK = "face_landmarks_detector.tflite"
DETECTOR_NETWORK = "face_detector.tflite"
# The file's path on the Hub, under https://huggingface.co.
HUB_PATH = "software-mansion/runntime-face-landmarker/resolve/main/full/f16/model.safetensors"

# The blocks of the network: 4 at the size of the first conv's output, then
# 6 times a block that halves the size and 4 more.
BLOCKS = 4 + 6 * 5

# The layers that hold weights, in the order the network runs them: the
# order of the operators in its file. None is the head left out.
LAYERS = [
    "stem.conv",
    "stem.prelu",
    *(
        f"blocks.{block}.{layer}"
        for block in range(BLOCKS)
        for layer in ("narrow", "narrow_prelu", "depthwise", "pointwise", "prelu")
    ),
    None,
    "presence",
    "landmarks",
]

# The operators that hold weights.
WEIGHTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "PRELU"}


def task_networks() -> dict[str, bytes]:
    """The networks of the released task file, by their name in the zip.
    Downloaded once into the `face-landmarker` folder of the references
    directory."""
    path = references_dir("face-landmarker") / "face_landmarker.task"
    if not path.exists():
        with urllib.request.urlopen(TASK_URL) as response:
            path.write_bytes(response.read())
    with zipfile.ZipFile(io.BytesIO(checked(str(path), path.read_bytes(), TASK_SHA256))) as archive:
        return {name: archive.read(name) for name in (LANDMARKS_NETWORK, DETECTOR_NETWORK)}


def face_landmarker_weights() -> dict[str, NDArray[np.float16]]:
    """Every tensor of the safetensors file, in torch's layout, named after
    LAYERS."""
    # Without a delegate every constant stays readable.
    interpreter = Interpreter(
        model_content=task_networks()[LANDMARKS_NETWORK],
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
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
        if name is None:
            continue
        kind = op["op_name"]
        weight = constant(int(op["inputs"][1]))
        if kind == "PRELU":
            # One slope per channel, stored [1, 1, channels].
            weights[f"{name}.weight"] = weight.reshape(-1)
            continue
        bias = constant(int(op["inputs"][2]))
        if kind == "DEPTHWISE_CONV_2D":
            if bias.any():
                raise RuntimeError(f"{name} has a bias that is not zero")
            # [1, k, k, channels]
            weights[f"{name}.weight"] = np.ascontiguousarray(weight.transpose(3, 0, 1, 2))
            continue
        # [out, k, k, in]
        weights[f"{name}.weight"] = np.ascontiguousarray(weight.transpose(0, 3, 1, 2))
        weights[f"{name}.bias"] = bias
    return weights


def weights_dir() -> Path:
    """The folder `RUNNTIME_PARITY_WEIGHTS_DIR` points at to read the file
    before it is on the Hub."""
    return references_dir("face-landmarker") / "weights"


def main() -> None:
    path = weights_dir() / HUB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(face_landmarker_weights(), path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
