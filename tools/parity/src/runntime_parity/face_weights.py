"""Convert Google's Face Landmarker float16 v1 task into one local safetensors file.

From tools/parity/src, to convert just the weights:
    uv run --no-project --python 3.12 --with ai-edge-litert==2.4.1 --with safetensors --with numpy \
        python -m runntime_parity.face_weights

For reference outputs as well, use the isolated MediaPipe environment in face.py.

Source and model card: https://huggingface.co/litert-community/MediaPipe-FaceLandmarker
"""

import io
import urllib.request
import zipfile

import numpy as np
from numpy.typing import NDArray
from safetensors.numpy import save_file

from .common import checked, references_dir
from .litert import network_weights, read_network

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
    ops, constant = read_network("blendshapes", network)
    blocks = range(8)
    layers = ["points", "features", *(f"blocks.{i}.{layer}" for i in blocks for layer in ("up", "down")), "scores"]
    weights = {}
    for name, op in zip(layers, (op for op in ops if op["op_name"] == "CONV_2D"), strict=True):
        _, w, b = op["inputs"]
        weights[f"blendshapes.{name}.weight"] = constant(w)[:, 0, 0, :].copy()
        weights[f"blendshapes.{name}.bias"] = constant(b)
    # The graph prepends the learned token to the projected landmarks.
    (concat,) = (op for op in ops if op["op_name"] == "CONCATENATION")
    weights["blendshapes.token"] = constant(concat["inputs"][0]).reshape(1, 64)
    # Each LayerNorm multiplies its inverse standard deviation by a learned gain.
    inverse_std = {op["outputs"][0] for op in ops if op["op_name"] == "RSQRT"}
    gains = (op["inputs"][1] for op in ops if op["op_name"] == "MUL" and op["inputs"][0] in inverse_std)
    for i, index in zip(blocks, gains, strict=True):
        weights[f"blendshapes.blocks.{i}.norm.weight"] = constant(index)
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
