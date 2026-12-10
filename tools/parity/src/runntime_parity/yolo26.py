"""YOLO26 reference: what the NMS-free head of the ultralytics model gives
for each image before decoding, in f32 on the CPU, and what ultralytics'
predict finds in the image. One reference per task and size. The head's
outputs come from the model as the checkpoint holds it; predict runs its
own copy with each convolution and its norm fused.

    uv run python -m runntime_parity.yolo26 detect n
    uv run python -m runntime_parity.yolo26 segment s
    uv run python -m runntime_parity.yolo26 pose m

The checkpoints are pickles of the whole model. They are loaded through
ultralytics' restricted load only: `torch.load(weights_only=True)` with its
list of model classes.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from PIL import Image
from safetensors.numpy import save_file

from .coco import ATTRIBUTION, coco_images
from .common import checked, references_dir, save

REPO = "Ultralytics/YOLO26"
REVISION = "070ac3c51435984d992ba92eb3f234daf4e4500d"
# The checkpoint of each task, by its suffix, and the classes it tells apart.
TASKS = {"detect": ("", 80), "segment": ("-seg", 80), "pose": ("-pose", 1)}
SHA256 = {
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26n-seg.pt": "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
    "yolo26s-seg.pt": "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4",
    "yolo26m-seg.pt": "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
    "yolo26n-pose.pt": "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
    "yolo26s-pose.pt": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    "yolo26m-pose.pt": "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
}

# Width and height of the model input.
SIZE = 640
# predict keeps what scores above this, at most MAX_DETECTIONS per image.
CONFIDENCE = 0.25
MAX_DETECTIONS = 300
# The image of one colour: its width, height and RGB.
UNIFORM = (640, 480, (64, 128, 192))
# The head's outputs before decoding, by their name in the reference.
OUTPUTS = {
    "boxes": "boxes",
    "scores": "scores",
    "mask_coefficient": "coefficients",
    "proto": "protos",
    "kpts": "keypoints",
}

# Where ultralytics writes its settings, removed when the process ends.
CONFIG = tempfile.TemporaryDirectory()


def load(name: str) -> Any:
    """The ultralytics model of the checkpoint `name`, loaded with
    `weights_only=True`. ultralytics is imported here, after the settings
    that keep it offline: no events sent, nothing installed, its own
    settings file in CONFIG."""
    os.environ.update(
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        YOLO_CONFIG_DIR=CONFIG.name,
        ULTRALYTICS_SAFE_LOAD="true",
    )
    from ultralytics import YOLO  # noqa: PLC0415
    from ultralytics.utils import AUTOINSTALL, SAFE_LOAD  # noqa: PLC0415
    from ultralytics.utils.events import events  # noqa: PLC0415

    if events.enabled or AUTOINSTALL:
        raise RuntimeError("ultralytics would send events or install packages")
    # Without either, ultralytics falls back to a plain pickle load.
    if not SAFE_LOAD or not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
        raise RuntimeError("ultralytics would load the checkpoint without weights_only")
    path = hf_hub_download(REPO, name, revision=REVISION)
    checked(path, Path(path).read_bytes(), SHA256[name])
    return YOLO(path)


def letterboxed(image: NDArray[np.uint8]) -> torch.Tensor:
    """The model input of a BGR image, [3, SIZE, SIZE], as predict makes it
    with `rect=False`."""
    from ultralytics.data.augment import LetterBox  # noqa: PLC0415

    boxed = LetterBox((SIZE, SIZE), auto=False, stride=32)(image=image)
    return torch.from_numpy(boxed).permute(2, 0, 1).flip(0).float().div(255)


def raw(model: torch.nn.Module, pixels: torch.Tensor) -> dict[str, NDArray]:
    """The outputs of the NMS-free head for each image, one image at a
    time, in the model's own precision."""
    pixels = pixels.to(next(model.parameters()).dtype)
    heads = [model(image[None])[1]["one2one"] for image in pixels]
    return {name: torch.cat([head[key] for head in heads]).numpy() for key, name in OUTPUTS.items() if key in heads[0]}


def runs(mask: NDArray[np.bool_]) -> list[int]:
    """A mask as run lengths, row by row: zeros first, then ones, in turn."""
    flat = mask.reshape(-1)
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.concatenate(([0], edges, [flat.size]))).tolist()
    return [0, *lengths] if flat[0] else lengths


def predictor() -> type:
    """ultralytics' segment predictor, which also keeps the mask
    coefficients of each box it returns."""
    from ultralytics.models.yolo.segment import SegmentationPredictor  # noqa: PLC0415
    from ultralytics.utils import ops  # noqa: PLC0415

    class Predictor(SegmentationPredictor):
        def construct_result(self, pred: Any, img: Any, orig_img: Any, img_path: Any, proto: Any) -> Any:
            coefficients = pred[:, 6:].clone()
            if len(pred):
                # predict drops a box whose mask at the image's size is
                # empty. The masks come from the function it picks by their
                # size.
                boxes = ops.scale_boxes(img.shape[2:], pred[:, :4].clone(), orig_img.shape)
                shape = orig_img.shape[:2]
                if len(pred) * shape[0] * shape[1] <= 1 << (25 if pred.is_cuda else 22):
                    keep = ops.process_mask_native(proto, coefficients, boxes, shape).amax((-2, -1)) > 0
                else:
                    keep = ops.process_mask_local(proto, coefficients, boxes, shape)[2]
                coefficients = coefficients[keep]
            result = super().construct_result(pred, img, orig_img, img_path, proto)
            if len(result) != len(coefficients):
                raise RuntimeError("predict keeps other boxes than the masks at the image's size give")
            result.coefficients = coefficients
            return result

    return Predictor


def detections(result: Any) -> list[dict[str, object]]:
    """What predict found in one image, in pixels of that image: boxes as
    x1, y1, x2, y2, masks at the image's size with the coefficients they
    come from, keypoints as x, y and visibility."""
    found = []
    for i, box in enumerate(result.boxes.xyxy.tolist()):
        entry = {"box": box, "score": float(result.boxes.conf[i]), "classId": int(result.boxes.cls[i])}
        if result.masks is not None:
            entry["mask"] = runs(result.masks.data[i].numpy() > 0)
            entry["coefficients"] = result.coefficients[i].tolist()
        if result.keypoints is not None:
            entry["keypoints"] = result.keypoints.data[i].tolist()
        found.append(entry)
    return found


def main() -> None:
    task, size = sys.argv[1:3]
    suffix, classes = TASKS[task]
    yolo = load(f"yolo26{size}{suffix}.pt")
    from ultralytics.utils.ops import letterbox_span  # noqa: PLC0415

    model = yolo.model
    if yolo.task != task or model.model[-1].nc != classes:
        raise RuntimeError(f"the checkpoint is for {yolo.task} with {model.model[-1].nc} classes")

    paths, images, sources = coco_images()
    width, height, colour = UNIFORM
    uniform = Image.new("RGB", (width, height), colour)
    uniform.save(references_dir("yolo26") / "uniform.png")
    paths.append("yolo26/uniform.png")
    images.append(uniform)
    sources.append({"made": f"{width}x{height}, all pixels RGB {colour}"})
    bgr = [np.ascontiguousarray(np.asarray(image)[..., ::-1]) for image in images]

    # The square input and the NMS-free head are what runntime runs. Masks
    # come at the image's size.
    segment = task == "segment"
    masks = {"retina_masks": True, "predictor": predictor()} if segment else {}
    found = [
        detections(
            yolo.predict(
                image,
                device="cpu",
                imgsz=SIZE,
                rect=False,
                nms=False,
                conf=CONFIDENCE,
                max_det=MAX_DETECTIONS,
                verbose=False,
                **masks,
            )[0]
        )
        for image in bgr
    ]

    pixels = torch.stack([letterboxed(image) for image in bgr])
    # The same for every task and size.
    save_file({"pixels": pixels.numpy()}, references_dir("yolo26") / "pixels.safetensors")
    with torch.inference_mode():
        reference = raw(model, pixels)
    save(
        f"yolo26{suffix}-{size}",
        {"images": paths},
        reference,
        {
            "repo": REPO,
            "revision": REVISION,
            "dtype": "f32",
            "inputs": ATTRIBUTION | {"count": len(images), "images": sources},
            "settings": {"size": size, "confidence": CONFIDENCE, "rect": "off", "nms": "off"}
            | ({"retinaMasks": "on"} if segment else {}),
            # No gate counts in the reference's noise.
            "noise": {},
        },
        ["torch", "ultralytics", "opencv-python-headless", "pillow"],
        # Where predict places each image in the model input, which the
        # prototypes are on: top, left, height, width.
        outputs={"detections": found}
        | ({"letterbox": [letterbox_span((SIZE, SIZE), image.shape[:2]) for image in bgr]} if segment else {}),
    )


if __name__ == "__main__":
    main()
