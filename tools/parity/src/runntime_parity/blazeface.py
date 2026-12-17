"""BlazeFace reference: the outputs of MediaPipe's released short-range face
detector, run by LiteRT in f32.

    uv run python -m runntime_parity.blazeface

The detector reads MediaPipe's own test photos of faces, then COCO images,
most of which hold no face it finds. Each is fitted into its square input
as MediaPipe fits it.

LiteRT has no f64 run. The reference noise is how far LiteRT is from the
same network written in torch and run in f64 on the converted weights of
blazeface_weights.py, and the f16 noise is that torch model in f16 against
f64. The run fails when the two disagree by more than DISAGREEMENT, so it
checks the conversion too.
"""

import hashlib
import io
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor, nn

from .blazeface_weights import BLOCKS, MODEL_URL, blazeface_weights, network
from .coco import ATTRIBUTION, coco_images
from .common import checked, cosine_noise, noise, save
from .hands import HAND_PHOTOS_SITE, SameConv, centered, litert

INPUT_SIZE = 128
# The detector's levels: the stride of each and the anchors on a cell.
LEVELS = ((8, 2), (16, 6))
# Values per anchor: a box, then 6 keypoints as x, y.
VALUES = 16
# MediaPipe's test photos of faces, from mediapipe/tasks/testdata/vision,
# each with its sha256. The first is the photo of its face detector's test.
FACE_PHOTOS = {
    "portrait.jpg": "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e",
    "portrait_rotated.jpg": "f91ca0e4f827b06e9ac037cf58d95f1f3ffbe34238119b7d47eda35456007f33",
    "portrait_small.jpg": "873a1a5e4cc86c040101362c5dea6a71cf524563b0700640175e5c3763a4246a",
    "mozart_square.jpg": "4feb4dadc5d6f853ade57b8c9d4c9a1f5ececd6469616c8e505f9a14823392b6",
}
# MediaPipe's score_clipping_thresh: raw scores are cut to it before the
# sigmoid.
SCORE_LIMIT = 100
# An anchor holds a face from this score on: MediaPipe's default
# min_detection_confidence.
CONFIDENCE = 0.5

# The most LiteRT and the torch model in f64 may disagree on an image's raw
# scores or boxes, as a share of the largest value among them: one COCO image
# gives scores near 15000, so a limit in the outputs' own unit fits no other
# image. Rounding in f32 stays ten times under it; a layer read in the wrong
# place is far over it.
DISAGREEMENT = 1e-4


class Block(nn.Module):
    def __init__(self, channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.depthwise = SameConv(channels, channels, 3, stride, groups=channels)
        self.pointwise = nn.Conv2d(channels, out_channels, 1)
        self.stride = stride
        self.added = out_channels - channels

    def forward(self, x: Tensor) -> Tensor:
        skip = F.max_pool2d(x, 2) if self.stride == 2 else x
        # New channels start from zero.
        skip = F.pad(skip, (0, 0, 0, 0, 0, self.added))
        return F.relu(skip + self.pointwise(self.depthwise(x)))


class Stem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = SameConv(3, channels, 5, 2)


class Head(nn.Module):
    def __init__(self, channels: int, anchors: int) -> None:
        super().__init__()
        self.score = nn.Conv2d(channels, anchors, 1)
        self.box = nn.Conv2d(channels, anchors * VALUES, 1)


class BlazeFace(nn.Module):
    """The short-range face detector. Input `[n, 3, 128, 128]`, RGB -1 to 1.
    Output: a raw score `[n, 896]` and VALUES box values `[n, 896, 16]` per
    anchor, in the order LiteRT gives them."""

    STEM = 24
    # Output channels and stride of each block.
    BLOCKS = (
        (24, 1),
        (28, 1),
        (32, 2),
        (36, 1),
        (42, 1),
        (48, 2),
        (56, 1),
        (64, 1),
        (72, 1),
        (80, 1),
        (88, 1),
        (96, 2),
        (96, 1),
        (96, 1),
        (96, 1),
        (96, 1),
    )
    # The block the first level's head reads. The second reads the last.
    FIRST_LEVEL_BLOCK = 10

    def __init__(self) -> None:
        super().__init__()
        assert len(self.BLOCKS) == BLOCKS
        self.stem = Stem(self.STEM)
        channels = self.STEM
        blocks: list[Block] = []
        for out_channels, stride in self.BLOCKS:
            blocks.append(Block(channels, out_channels, stride))
            channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.heads = nn.ModuleList(
            [Head(self.BLOCKS[self.FIRST_LEVEL_BLOCK][0], LEVELS[0][1]), Head(channels, LEVELS[1][1])]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = F.relu(self.stem.conv(x))
        maps: list[Tensor] = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.FIRST_LEVEL_BLOCK:
                maps.append(x)
        maps.append(x)
        count = x.shape[0]
        # A cell's anchors together, as LiteRT lists them.
        heads = list(zip(self.heads, maps, strict=True))
        scores = [head.score(level).permute(0, 2, 3, 1).reshape(count, -1) for head, level in heads]
        boxes = [head.box(level).permute(0, 2, 3, 1).reshape(count, -1, VALUES) for head, level in heads]
        return torch.cat(scores, dim=1), torch.cat(boxes, dim=1)


def torch_model() -> BlazeFace:
    """The torch model with the converted weights, in f32."""
    model = BlazeFace()
    model.load_state_dict(
        {name: torch.from_numpy(value.astype(np.float32)) for name, value in blazeface_weights().items()}
    )
    return model.eval()


def face_input(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """`image`, `[height, width, 3]`, as the detector reads it: fitted into
    the square whole, with black bars, -1 to 1, `[3, 128, 128]`, its values
    in that order in memory, as safetensors saves them. Sampled as the CPU
    path of MediaPipe's ImageToTensorCalculator samples, which gives the
    detection its face detector's test expects for portrait.jpg."""
    height, width = image.shape[:2]
    scale = INPUT_SIZE / max(height, width)
    fit = np.asarray(
        [[scale, 0, (INPUT_SIZE - width * scale) / 2], [0, scale, (INPUT_SIZE - height * scale) / 2]],
        dtype=np.float64,
    )
    square = cv2.warpAffine(
        image, fit, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    return np.ascontiguousarray((square.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))


def confidence(scores: NDArray[np.floating]) -> NDArray[np.float64]:
    """Raw scores as MediaPipe turns them into a confidence from 0 to 1: cut
    to SCORE_LIMIT, then through the sigmoid."""
    return 1 / (1 + np.exp(-np.clip(scores.astype(np.float64), -SCORE_LIMIT, SCORE_LIMIT)))


def face_photos() -> tuple[list[NDArray[np.uint8]], list[dict[str, str]]]:
    """MediaPipe's test photos of faces: their pixels, and where each comes
    from."""
    images, sources = [], []
    for name, sha256 in FACE_PHOTOS.items():
        url = f"{HAND_PHOTOS_SITE}/{name}"
        with urllib.request.urlopen(url) as response:
            jpeg = checked(url, response.read(), sha256)
        images.append(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")))
        sources.append({"url": url, "sha256": sha256})
    return images, sources


def main() -> None:
    faces, face_sources = face_photos()
    paths, images, sources = coco_images()
    photos = [*faces, *(np.asarray(image) for image in images)]
    pixels = np.stack([face_input(photo) for photo in photos])
    found = litert(network(), pixels)
    reference = {
        "scores": found["classificators"].reshape(len(pixels), -1),
        "boxes": found["regressors"].reshape(len(pixels), -1),
    }
    with_a_face = confidence(reference["scores"]).max(axis=1) >= CONFIDENCE
    if not with_a_face[: len(faces)].all():
        raise RuntimeError("a test photo of a face holds no face")

    model = torch_model()
    inputs = torch.from_numpy(pixels)
    with torch.inference_mode():
        double, half = (
            dict(zip(reference, (out.double().numpy().reshape(len(pixels), -1) for out in run), strict=True))
            for run in (model.double()(inputs.double()), model.half()(inputs.half()))
        )
    for name, values in reference.items():
        error = np.abs(values - double[name]).max(axis=1) / np.abs(values).max(axis=1)
        if error.max() > DISAGREEMENT:
            raise RuntimeError(f"LiteRT and the torch model disagree on {name} by {error.max()} of the largest value")

    save(
        "blazeface",
        {"photos": list(FACE_PHOTOS), "images": paths, "sizes": [[photo.shape[1], photo.shape[0]] for photo in photos]},
        {"pixels": pixels, **reference},
        {
            "repo": MODEL_URL,
            # The file is in no repository with revisions: its sha1 stands for one.
            "revision": hashlib.sha1(network()).hexdigest(),
            "dtype": "f32",
            "inputs": {
                "source": "MediaPipe's test photos of faces, then COCO val2017",
                "license": "Apache-2.0, CC BY 2.0",
                "count": len(pixels),
                "faces": face_sources,
                "coco": ATTRIBUTION | {"images": sources},
            },
            # The test checks that it finds a face in as many images.
            "settings": {"confidence": CONFIDENCE, "imagesWithAFace": int(with_a_face.sum())},
        }
        | {
            key: {
                "scoreCosineDistance": cosine_noise(
                    centered(run["scores"].astype(np.float64)), centered(double["scores"])
                ),
                "boxCosineDistance": cosine_noise(run["boxes"], double["boxes"]),
                "confidenceError": noise(confidence(run["scores"]), confidence(double["scores"])),
                "scoreError": noise(run["scores"], double["scores"]),
                "boxError": noise(run["boxes"], double["boxes"]),
            }
            for key, run in (("noise", reference), ("noiseF16", half))
        },
        ["ai-edge-litert", "torch", "opencv-python-headless", "pillow"],
    )


if __name__ == "__main__":
    main()
