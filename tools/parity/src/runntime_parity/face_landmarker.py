"""MediaPipe face landmarks detector reference: the outputs of the released
network, run by LiteRT in f32.

    uv run python -m runntime_parity.face_landmarker

The network reads MediaPipe's own test photos of faces, each cropped around
the face MediaPipe's face detector scores best and around that crop turned,
grown and moved as in CROPS, and the first of those crops of every COCO
image, most of which hold no face. Presence is compared on every crop,
the landmarks on the crops the reference finds a face in: without a face
they say nothing of anything, and a runner drops them.

LiteRT has no f64 run. The reference noise is how far LiteRT is from the
same network written in torch and run in f64 on the converted weights of
face_landmarker_weights.py, and the f16 noise is that torch model in f16
against f64. The run fails when the two disagree by more than DISAGREEMENT,
so it checks the conversion too.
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

from .coco import ATTRIBUTION, coco_images
from .common import checked, cosine_noise, noise, references_dir, save
from .face_landmarker_weights import (
    BLOCKS,
    DETECTOR_NETWORK,
    LANDMARKS_NETWORK,
    TASK_URL,
    face_landmarker_weights,
    task_networks,
)
from .hands import SameConv, chw, litert

FACE_SIZE = 256
LANDMARKS = 478
# The face detector's input, and its levels: the stride of each and the
# anchors on a cell.
DETECTOR_SIZE = 128
DETECTOR_LEVELS = ((8, 2), (16, 6))
# Values per anchor: a box, then 6 keypoints as x, y. The first two
# keypoints are the eyes, the left of the picture first.
DETECTOR_VALUES = 16
# MediaPipe's face_detector_graph.cc: the region around the face is the
# detector's box times this.
FACE_REGION_SCALE = 1.5

# The crops of a test photo of a face, each from the region around the
# detected face: turned by `turn` radians, its side times `grow`, moved
# `shift` of its side along its rows. The first is the region itself.
CROPS = (
    {"turn": 0.0, "grow": 1.0, "shift": 0.0},
    {"turn": 0.4, "grow": 1.0, "shift": 0.0},
    {"turn": -0.2, "grow": 1.3, "shift": 0.0},
    {"turn": 0.0, "grow": 0.9, "shift": 0.1},
)

# A crop holds a face from this presence on: MediaPipe's default
# min_face_presence_confidence.
PRESENCE = 0.5

# MediaPipe's test photos of faces, from mediapipe/tasks/testdata/vision,
# each with its sha256.
FACE_PHOTOS_SITE = "https://storage.googleapis.com/mediapipe-assets"
FACE_PHOTOS = {
    "portrait.jpg": "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e",
    "portrait_rotated.jpg": "f91ca0e4f827b06e9ac037cf58d95f1f3ffbe34238119b7d47eda35456007f33",
    "portrait_small.jpg": "873a1a5e4cc86c040101362c5dea6a71cf524563b0700640175e5c3763a4246a",
    "mozart_square.jpg": "4feb4dadc5d6f853ade57b8c9d4c9a1f5ececd6469616c8e505f9a14823392b6",
}

# The most LiteRT and the torch model in f64 may disagree, by output:
# landmarks in pixels, presence from 0 to 1. Rounding in f32 stays ten times
# under each; a layer read in the wrong place is far over it.
DISAGREEMENT = {"landmarks": 1e-2, "presence": 1e-4}


class FaceBlock(nn.Module):
    """A conv to half the output's channels, a 3x3 depthwise conv and a 1x1
    conv, added to the input. At stride 2 the first conv is 2x2 and the
    input is max-pooled for the sum."""

    def __init__(self, channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        narrowed = out_channels // 2
        self.narrow = nn.Conv2d(channels, narrowed, stride, stride)
        self.narrow_prelu = nn.PReLU(narrowed)
        self.depthwise = nn.Conv2d(narrowed, narrowed, 3, padding=1, groups=narrowed, bias=False)
        self.pointwise = nn.Conv2d(narrowed, out_channels, 1)
        self.prelu = nn.PReLU(out_channels)
        self.stride = stride
        self.added = out_channels - channels

    def forward(self, x: Tensor) -> Tensor:
        skip = F.max_pool2d(x, 2) if self.stride == 2 else x
        # New channels start from zero.
        skip = F.pad(skip, (0, 0, 0, 0, 0, self.added))
        return self.prelu(skip + self.pointwise(self.depthwise(self.narrow_prelu(self.narrow(x)))))


class FaceStem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = SameConv(3, channels, 3, 2)
        self.prelu = nn.PReLU(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.prelu(self.conv(x))


class FaceLandmarks(nn.Module):
    """The face landmarks detector. Input `[n, 3, 256, 256]`, RGB 0 to 1.
    Output: 478 landmarks as x, y, z in crop pixels, and presence."""

    # Channels of the stages, the first at half the input's size and each
    # next one at half the size before.
    STAGES = (16, 32, 64, 128, 128, 128, 128)
    # Blocks of a stage at its own size. Every stage but the first starts
    # with one more, which halves the size.
    STAGE_BLOCKS = 4
    # Width and height of the last stage's map, which each head's conv covers.
    FEATURE_SIZE = 2

    def __init__(self) -> None:
        super().__init__()
        self.stem = FaceStem(self.STAGES[0])
        blocks: list[FaceBlock] = []
        for stage, channels in enumerate(self.STAGES):
            if stage > 0:
                blocks.append(FaceBlock(self.STAGES[stage - 1], channels, 2))
            blocks.extend(FaceBlock(channels, channels, 1) for _ in range(self.STAGE_BLOCKS))
        assert len(blocks) == BLOCKS
        self.blocks = nn.Sequential(*blocks)
        self.landmarks = nn.Conv2d(self.STAGES[-1], 3 * LANDMARKS, self.FEATURE_SIZE)
        self.presence = nn.Conv2d(self.STAGES[-1], 1, self.FEATURE_SIZE)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = self.blocks(self.stem(x))
        return self.landmarks(features).flatten(1), torch.sigmoid(self.presence(features)).flatten(1)


def torch_model() -> FaceLandmarks:
    """The torch model with the converted weights, in f32."""
    model = FaceLandmarks()
    weights = {name: torch.from_numpy(value.astype(np.float32)) for name, value in face_landmarker_weights().items()}
    model.load_state_dict(weights)
    return model.eval()


def best_face(detector: bytes, image: NDArray[np.uint8]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The face MediaPipe's face detector scores best in `image`,
    `[height, width, 3]`: its box as centre x, centre y, width, height and
    its 6 keypoints `[6, 2]`, in image pixels."""
    height, width = image.shape[:2]
    # The image fitted into the detector's square whole, with black bars.
    scale = DETECTOR_SIZE / max(height, width)
    size = (round(width * scale), round(height * scale))
    square = np.zeros((DETECTOR_SIZE, DETECTOR_SIZE, 3), dtype=np.uint8)
    left, top = (DETECTOR_SIZE - size[0]) // 2, (DETECTOR_SIZE - size[1]) // 2
    square[top : top + size[1], left : left + size[0]] = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    # The detector reads -1 to 1.
    found = litert(detector, (chw(square) * 2 - 1)[None])
    best = int(found["classificators"][0].argmax())
    # The anchor's centre in the detector's input.
    anchors = [
        ((column + 0.5) * stride, (row + 0.5) * stride)
        for stride, per_cell in DETECTOR_LEVELS
        for row in range(DETECTOR_SIZE // stride)
        for column in range(DETECTOR_SIZE // stride)
        for _ in range(per_cell)
    ]
    values = found["regressors"][0][best].astype(np.float64)
    # From the detector's input to the image.
    to_image = max(height, width) / DETECTOR_SIZE
    offset = np.asarray([width, height]) / 2 - DETECTOR_SIZE / 2 * to_image
    anchor = np.asarray(anchors[best])
    center = (anchor + values[:2]) * to_image + offset
    keypoints = (anchor + values[4:].reshape(-1, 2)) * to_image + offset
    return np.concatenate([center, values[2:4] * to_image]), keypoints


def face_input(  # noqa: PLR0913
    image: NDArray[np.uint8],
    box: NDArray[np.float64],
    keypoints: NDArray[np.float64],
    *,
    turn: float = 0.0,
    grow: float = 1.0,
    shift: float = 0.0,
) -> NDArray[np.float32]:
    """The crop of `image` around the face of `box`, as the face landmarks
    detector reads it: the eyes level, 0 to 1, `[3, 256, 256]`. The crop is
    the square around the longer side of MediaPipe's region for a face its
    detector finds, as runntime crops it, then turned, grown and moved as
    CROPS says."""
    eyes = keypoints[1] - keypoints[0]
    rotation = np.arctan2(eyes[1], eyes[0]) + turn
    across = np.asarray([np.cos(rotation), np.sin(rotation)])
    down = np.asarray([-across[1], across[0]])
    side = max(box[2], box[3]) * FACE_REGION_SCALE * grow
    middle = box[:2] + across * side * shift
    # The crop's corners in the image: top left, top right, bottom left.
    corners = [
        middle - across * side / 2 - down * side / 2,
        middle + across * side / 2 - down * side / 2,
        middle - across * side / 2 + down * side / 2,
    ]
    target = [(0, 0), (FACE_SIZE, 0), (0, FACE_SIZE)]
    warp = cv2.getAffineTransform(np.asarray(corners, dtype=np.float32), np.asarray(target, dtype=np.float32))
    # Outside the image the crop repeats the image's edge: the default border
    # of MediaPipe's ImageToTensorCalculator, which the landmarks graph keeps.
    crop = cv2.warpAffine(image, warp, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return chw(crop)


def face_photos() -> tuple[list[NDArray[np.uint8]], list[dict[str, str]]]:
    """MediaPipe's test photos of faces: their pixels, and where each comes
    from."""
    images, sources = [], []
    for name, sha256 in FACE_PHOTOS.items():
        url = f"{FACE_PHOTOS_SITE}/{name}"
        with urllib.request.urlopen(url) as response:
            jpeg = checked(url, response.read(), sha256)
        images.append(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")))
        sources.append({"url": url, "sha256": sha256})
    return images, sources


def from_middle(landmarks: NDArray[np.float64]) -> NDArray[np.float64]:
    """Landmarks with x and y counted from the middle of the crop, as the
    parity test compares them."""
    shift = np.tile([FACE_SIZE / 2, FACE_SIZE / 2, 0], landmarks.shape[1] // 3)
    return landmarks - shift


def main() -> None:
    networks = task_networks()
    _, images, sources = coco_images()
    faces, face_sources = face_photos()
    detector = networks[DETECTOR_NETWORK]
    pixels = np.stack(
        [
            *(face_input(face, *best_face(detector, face), **crop) for face in faces for crop in CROPS),
            *(face_input(photo, *best_face(detector, photo)) for photo in map(np.asarray, images)),
        ]
    )

    found = litert(networks[LANDMARKS_NETWORK], pixels)
    reference = {
        "landmarks": found["Identity"].reshape(len(pixels), -1),
        # The network gives presence before the sigmoid, which MediaPipe's
        # graph applies.
        "presence": 1 / (1 + np.exp(-found["Identity_1"].reshape(len(pixels), -1))),
    }
    # The first crop of each test photo is the region around its face.
    if (reference["presence"][: len(faces) * len(CROPS) : len(CROPS)] < 0.9).any():
        raise RuntimeError("a crop of a test photo of a face holds no face")

    model = torch_model()
    inputs = torch.from_numpy(pixels)
    with torch.inference_mode():
        double = dict(zip(reference, (out.numpy() for out in model.double()(inputs.double())), strict=True))
        half = dict(zip(reference, (out.double().numpy() for out in model.half()(inputs.half())), strict=True))
    for name, limit in DISAGREEMENT.items():
        if (error := noise(reference[name], double[name])) > limit:
            raise RuntimeError(f"LiteRT and the torch model disagree on {name} by {error}, more than {limit}")

    present = reference["presence"][:, 0] >= PRESENCE
    # The file is in no repository with revisions: its sha1 stands for one.
    task = (references_dir("face-landmarker") / "face_landmarker.task").read_bytes()
    save(
        "face-landmarker",
        {"crops": len(pixels)},
        {"pixels": pixels, **{name: value.astype(np.float32) for name, value in reference.items()}},
        {
            "repo": TASK_URL,
            "revision": hashlib.sha1(task).hexdigest(),
            "dtype": "f32",
            "inputs": {
                "source": "MediaPipe's test photos of faces, then COCO val2017",
                "license": "Apache-2.0, CC BY 2.0",
                "count": len(pixels),
                "faces": face_sources,
                "coco": ATTRIBUTION | {"images": sources},
            },
        }
        | {
            key: {
                "landmarksCosineDistance": cosine_noise(
                    from_middle(run["landmarks"][present].astype(np.float64)),
                    from_middle(double["landmarks"][present]),
                ),
                "landmarksError": noise(run["landmarks"][present], double["landmarks"][present]),
                "presenceError": noise(run["presence"], double["presence"]),
            }
            for key, run in (("noise", reference), ("noiseF16", half))
        }
        # The landmark metrics are over the crops that hold a face: the test
        # checks that it compares as many.
        | {"settings": {"presence": PRESENCE, "faceCrops": int(present.sum())}},
        ["ai-edge-litert", "torch", "opencv-python-headless", "pillow"],
    )


if __name__ == "__main__":
    main()
