"""Convert Google's Face Landmarker float16 v1 task into one local safetensors file.

    uv run python -m runntime_parity.face_weights

Source and model card: https://huggingface.co/litert-community/MediaPipe-FaceLandmarker
"""

import io
import urllib.request
import zipfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from numpy.typing import NDArray
from safetensors.numpy import save_file

from .common import checked, references_dir
from .litert import network_weights

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DETECTOR = [
    "stem",
    *(
        f"stages.{i}.{j}.{layer}"
        for i, count in enumerate([2, 3, 6, 5])
        for j in range(count)
        for layer in ("depthwise", "pointwise")
    ),
    "fineScore",
    "coarseScore",
    "fineBox",
    "coarseBox",
]
LANDMARKS = [
    "stem",
    "prelu",
    *(f"blocks.{i}.{layer}" for i in range(34) for layer in ("reduce", "prelu", "depthwise", "expand", "activation")),
    "",  # Auxiliary output, unused by Face Landmarker.
    "presence",
    "points",
]


def task_networks() -> dict[str, bytes]:
    """The three networks from the pinned task archive."""
    path = references_dir("face") / "face_landmarker.task"
    if not path.exists():
        with urllib.request.urlopen(TASK_URL) as response:
            path.write_bytes(checked(TASK_URL, response.read(), TASK_SHA256))
    with zipfile.ZipFile(io.BytesIO(checked(str(path), path.read_bytes(), TASK_SHA256))) as archive:
        return {key: archive.read(f"face_{key}.tflite") for key in ("detector", "landmarks_detector", "blendshapes")}


def blendshape_weights(network: bytes) -> dict[str, NDArray[np.float16]]:
    """Pointwise convolutions as Linear weights, the learned token and LayerNorm gains."""
    interpreter = Interpreter(
        model_content=network, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
    ops = interpreter._get_ops_details()
    constants = {int(op["outputs"][0]): int(op["inputs"][0]) for op in ops if op["op_name"] == "DEQUANTIZE"}

    def get(index: int) -> NDArray[np.float16]:
        return interpreter.get_tensor(constants[index])

    layers = ["points", "features", *(f"blocks.{i}.{layer}" for i in range(8) for layer in ("up", "down")), "scores"]
    weights = {}
    for name, op in zip(layers, (op for op in ops if op["op_name"] == "CONV_2D"), strict=True):
        _, w, b = op["inputs"]
        weights[f"blendshapes.{name}.weight"] = get(w)[:, 0, 0, :].copy()
        weights[f"blendshapes.{name}.bias"] = get(b)
    # The token and the eight scales in this revision of the TFLite graph.
    weights["blendshapes.token"] = get(203).reshape(1, 64)
    for i, index in enumerate([230, 210, 224, 201, 240, 221, 235, 215]):
        weights[f"blendshapes.blocks.{i}.norm.weight"] = get(index)
    return weights


def main() -> None:
    networks = task_networks()
    weights = network_weights("detector", networks["detector"], DETECTOR)
    weights |= network_weights("landmarks", networks["landmarks_detector"], LANDMARKS)
    weights |= blendshape_weights(networks["blendshapes"])
    path = references_dir("face") / "model.safetensors"
    save_file(weights, path, metadata={"source": TASK_URL, "sha256": TASK_SHA256})
    print(f"saved {path}")


if __name__ == "__main__":
    main()
