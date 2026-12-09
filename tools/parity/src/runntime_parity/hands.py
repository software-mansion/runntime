"""MediaPipe Hands reference: the outputs of the two released networks, run
by LiteRT in f32. One reference per network.

    uv run python -m runntime_parity.hands

The palm detector reads COCO images, fitted into its square input as
MediaPipe fits them. The hand landmarks detector reads MediaPipe's own test
photos of hands, each cropped around the hand the palm detector scores best,
and the same crop of every COCO image, most of which hold no hand. Presence
is compared on every crop, the landmarks and handedness on the crops the
reference finds a hand in: without a hand they say nothing of anything, and
the runner drops them. Handedness is measured on every crop too, as
handednessErrorEveryCrop: without a hand it sits in the middle of the
sigmoid, where a rounding of the features moves it most.

LiteRT has no f64 run. The reference noise is how far LiteRT is from the
same networks written in torch and run in f64 on the converted weights of
hands_weights.py, and the f16 noise is that torch model in f16 against f64.
The run fails when the two disagree by more than DISAGREEMENT, so it checks
the conversion too.
"""

import hashlib
import io
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from ai_edge_litert.interpreter import Interpreter
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor, nn

from .coco import ATTRIBUTION, coco_images
from .common import checked, cosine_noise, noise, references_dir, save
from .hands_weights import HAND_BLOCKS, PALM_BLOCKS, PALM_UP_BLOCKS, TASK_URL, hands_weights, task_networks

PALM_SIZE = 192
HAND_SIZE = 224
# The palm detector's levels: the stride of each and the anchors on a cell.
PALM_LEVELS = ((8, 2), (16, 6))
# Values per anchor: a box, then 7 keypoints as x, y.
PALM_VALUES = 18
# MediaPipe's hand_detector_graph.cc: the square around the hand is the
# palm's longer side times SCALE, moved SHIFT of its height along the hand.
PALM_REGION_SCALE = 2.6
PALM_REGION_SHIFT = -0.5

# A crop holds a hand from this presence on: MediaPipe's default
# min_hand_presence_confidence.
PRESENCE = 0.5

# MediaPipe's test photos of hands, from mediapipe/tasks/testdata/vision,
# each with its sha256.
HAND_PHOTOS_SITE = "https://storage.googleapis.com/mediapipe-assets"
HAND_PHOTOS = {
    "left_hands.jpg": "240c082e80128ff1ca8a83ce645e2ba4d8bc30f0967b7991cf5fa375bab489e1",
    "right_hands.jpg": "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f",
    "thumb_up.jpg": "5d673c081ab13b8a1812269ff57047066f9c33c07db5f4178089e8cb3fdc0291",
    "pointing_up.jpg": "ecf8ca2611d08fa25948a4fc10710af9120e88243a54da6356bacea17ff3e36e",
    "victory.jpg": "84cb8853e3df614e0cb5c93a25e3e2f38ea5e4f92fd428ee7d867ed3479d5764",
    "fist.jpg": "43fa1cabf3f90d574accc9a56986e2ee48638ce59fc65af1846487f73bb2ef24",
}

# The most LiteRT and the torch model in f64 may disagree, by output: raw
# palm scores, palm boxes and landmarks in pixels, world landmarks in metres,
# presence and handedness from 0 to 1. Rounding in f32 stays ten times under
# each; a layer read in the wrong place is far over it.
DISAGREEMENT = {
    "scores": 1e-2,
    "boxes": 1e-2,
    "landmarks": 1e-2,
    "worldLandmarks": 1e-5,
    "presence": 1e-4,
    "handedness": 1e-4,
}


def same_padding(x: Tensor, kernel: int, stride: int) -> Tensor:
    """`x` padded as TensorFlow's SAME pads an even input: at stride 2 one
    pixel less before the image than after it."""
    total = kernel - stride
    before = total // 2
    return F.pad(x, (before, total - before, before, total - before))


class SameConv(nn.Conv2d):
    """A conv with TensorFlow's SAME padding."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(same_padding(x, self.kernel_size[0], self.stride[0]))


class PalmBlock(nn.Module):
    def __init__(self, channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.depthwise = SameConv(channels, channels, 5, stride, groups=channels)
        self.pointwise = nn.Conv2d(channels, out_channels, 1)
        self.prelu = nn.PReLU(out_channels)
        self.stride = stride
        self.added = out_channels - channels

    def forward(self, x: Tensor) -> Tensor:
        skip = F.max_pool2d(x, 2) if self.stride == 2 else x
        # New channels start from zero.
        skip = F.pad(skip, (0, 0, 0, 0, 0, self.added))
        return self.prelu(skip + self.pointwise(self.depthwise(x)))


class PalmStem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = SameConv(3, channels, 5, 2)
        self.prelu = nn.PReLU(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.prelu(self.conv(x))


class PalmUpStep(nn.Module):
    def __init__(self, channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels, 1)
        self.prelu = nn.PReLU(out_channels)
        self.blocks = nn.Sequential(*(PalmBlock(out_channels, out_channels, 1) for _ in range(PALM_UP_BLOCKS)))

    def forward(self, coarse: Tensor, skip: Tensor) -> Tensor:
        up = F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
        return self.blocks(skip + self.prelu(self.conv(up)))


class PalmHead(nn.Module):
    def __init__(self, channels: int, anchors: int) -> None:
        super().__init__()
        self.score = nn.Conv2d(channels, anchors, 1)
        self.box = nn.Conv2d(channels, anchors * PALM_VALUES, 1)


class PalmDetector(nn.Module):
    """The palm detector. Input `[n, 3, 192, 192]`, RGB 0 to 1. Output: a raw
    score `[n, 2016]` and PALM_VALUES box values `[n, 2016, 18]` per anchor,
    in the order LiteRT gives them."""

    STAGES = (32, 64, 128, 256, 256)
    # Blocks of a stage at its own size. Every stage but the first starts
    # with one more, which halves the size.
    STAGE_BLOCKS = 4

    def __init__(self) -> None:
        super().__init__()
        self.stem = PalmStem(self.STAGES[0])
        blocks: list[PalmBlock] = []
        for stage, channels in enumerate(self.STAGES):
            if stage > 0:
                blocks.append(PalmBlock(self.STAGES[stage - 1], channels, 2))
            blocks.extend(PalmBlock(channels, channels, 1) for _ in range(self.STAGE_BLOCKS))
        assert len(blocks) == PALM_BLOCKS
        self.blocks = nn.ModuleList(blocks)
        self.up = nn.ModuleList([PalmUpStep(256, 128), PalmUpStep(256, 256)])
        self.heads = nn.ModuleList([PalmHead(128, PALM_LEVELS[0][1]), PalmHead(256, PALM_LEVELS[1][1])])

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.stem(x)
        # The last map of each stage.
        ends: list[Tensor] = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i % (self.STAGE_BLOCKS + 1) == self.STAGE_BLOCKS - 1:
                ends.append(x)
        coarse = self.up[1](x, ends[3])
        fine = self.up[0](coarse, ends[2])
        count = x.shape[0]
        # A cell's anchors together, as LiteRT lists them.
        maps = [(self.heads[0], fine), (self.heads[1], coarse)]
        scores = [head.score(level).permute(0, 2, 3, 1).reshape(count, -1) for head, level in maps]
        boxes = [head.box(level).permute(0, 2, 3, 1).reshape(count, -1, PALM_VALUES) for head, level in maps]
        return torch.cat(scores, dim=1), torch.cat(boxes, dim=1)


class InvertedResidual(nn.Module):
    def __init__(self, channels: int, expanded: int, kernel: int, stride: int, out_channels: int) -> None:
        super().__init__()
        if expanded != channels:
            self.expand = nn.Conv2d(channels, expanded, 1)
        self.depthwise = SameConv(expanded, expanded, kernel, stride, groups=expanded)
        self.project = nn.Conv2d(expanded, out_channels, 1)
        self.residual = stride == 1 and channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        wide = F.relu6(self.expand(x)) if hasattr(self, "expand") else x
        out = self.project(F.relu6(self.depthwise(wide)))
        return out + x if self.residual else out


class HandStem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = SameConv(3, channels, 3, 2)


class HandTail(nn.Module):
    def __init__(self, channels: int, features: int) -> None:
        super().__init__()
        self.expand = nn.Conv2d(channels, features, 1)
        self.depthwise = SameConv(features, features, 3, 1, groups=features)


class HandLandmarks(nn.Module):
    """The hand landmarks detector. Input `[n, 3, 224, 224]`, RGB 0 to 1.
    Output: 21 landmarks as x, y, z in crop pixels, presence, handedness and
    the landmarks in metres."""

    STEM = 24
    FEATURES = 1152
    # expanded channels, kernel, stride, output channels
    BLOCKS = (
        (24, 3, 1, 16),
        (64, 3, 2, 24),
        (144, 3, 1, 24),
        (144, 5, 2, 40),
        (240, 5, 1, 40),
        (240, 3, 2, 80),
        (480, 3, 1, 80),
        (480, 3, 1, 80),
        (480, 5, 1, 112),
        (672, 5, 1, 112),
        (672, 5, 1, 112),
        (672, 5, 2, 192),
        (1152, 5, 1, 192),
        (1152, 5, 1, 192),
        (1152, 5, 1, 192),
    )

    def __init__(self) -> None:
        super().__init__()
        assert len(self.BLOCKS) == HAND_BLOCKS
        self.stem = HandStem(self.STEM)
        channels = self.STEM
        blocks: list[InvertedResidual] = []
        for expanded, kernel, stride, out_channels in self.BLOCKS:
            blocks.append(InvertedResidual(channels, expanded, kernel, stride, out_channels))
            channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.tail = HandTail(channels, self.FEATURES)
        self.landmarks = nn.Linear(self.FEATURES, 63)
        self.presence = nn.Linear(self.FEATURES, 1)
        self.handedness = nn.Linear(self.FEATURES, 1)
        self.world_landmarks = nn.Linear(self.FEATURES, 63)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self.blocks(F.relu6(self.stem.conv(x)))
        x = F.relu6(self.tail.depthwise(F.relu6(self.tail.expand(x))))
        features = x.mean(dim=(2, 3))
        return (
            self.landmarks(features),
            torch.sigmoid(self.presence(features)),
            torch.sigmoid(self.handedness(features)),
            self.world_landmarks(features),
        )


def torch_model(prefix: str) -> nn.Module:
    """The torch model of one network with the converted weights, in f32."""
    model = PalmDetector() if prefix == "palm" else HandLandmarks()
    start = f"{prefix}."
    weights = {
        name.removeprefix(start): torch.from_numpy(value.astype(np.float32))
        for name, value in hands_weights().items()
        if name.startswith(start)
    }
    model.load_state_dict(weights)
    return model.eval()


def litert(network: bytes, pixels: NDArray[np.float32]) -> dict[str, NDArray[np.float32]]:
    """What LiteRT gives for each image of `pixels`, `[n, 3, size, size]`, by
    output name."""
    interpreter = Interpreter(model_content=network)
    interpreter.allocate_tensors()
    (entry,) = interpreter.get_input_details()
    outputs: dict[str, list[NDArray[np.float32]]] = {detail["name"]: [] for detail in interpreter.get_output_details()}
    for image in pixels:
        interpreter.set_tensor(entry["index"], image.transpose(1, 2, 0)[None])
        interpreter.invoke()
        for detail in interpreter.get_output_details():
            outputs[detail["name"]].append(interpreter.get_tensor(detail["index"])[0])
    return {name: np.stack(values) for name, values in outputs.items()}


def chw(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """`image`, `[height, width, 3]` bytes, as a model input: 0 to 1,
    `[3, height, width]`, its values in that order in memory, as safetensors
    saves them."""
    return np.ascontiguousarray((image.astype(np.float32) / 255).transpose(2, 0, 1))


def palm_input(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """`image`, `[height, width, 3]`, as the palm detector reads it: fitted
    into the square whole, with black bars, 0 to 1, `[3, 192, 192]`."""
    height, width = image.shape[:2]
    scale = PALM_SIZE / max(height, width)
    size = (round(width * scale), round(height * scale))
    fitted = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    square = np.zeros((PALM_SIZE, PALM_SIZE, 3), dtype=np.uint8)
    left, top = (PALM_SIZE - size[0]) // 2, (PALM_SIZE - size[1]) // 2
    square[top : top + size[1], left : left + size[0]] = fitted
    return chw(square)


def hand_input(
    image: NDArray[np.uint8], scores: NDArray[np.float32], boxes: NDArray[np.float32]
) -> NDArray[np.float32]:
    """The crop of `image` around the hand of the palm the detector scores
    best, as the hand landmarks detector reads it: the hand upright, 0 to 1,
    `[3, 224, 224]`. `scores` and `boxes` are the detector's for `image`."""
    best = int(scores.argmax())
    # The anchor's centre in the palm detector's input.
    anchors = [
        ((column + 0.5) * stride, (row + 0.5) * stride)
        for stride, per_cell in PALM_LEVELS
        for row in range(PALM_SIZE // stride)
        for column in range(PALM_SIZE // stride)
        for _ in range(per_cell)
    ]
    box = boxes[best].astype(np.float64)
    center = np.asarray(anchors[best]) + box[:2]
    wrist = np.asarray(anchors[best]) + box[4:6]
    middle_finger = np.asarray(anchors[best]) + box[8:10]
    along = (middle_finger - wrist) / np.linalg.norm(middle_finger - wrist)
    across = np.asarray([-along[1], along[0]])
    # From the palm detector's input to the image.
    height, width = image.shape[:2]
    to_image = max(height, width) / PALM_SIZE
    offset = np.asarray([width, height]) / 2 - PALM_SIZE / 2 * to_image
    side = max(box[2], box[3]) * PALM_REGION_SCALE * to_image
    middle = (center - along * box[3] * PALM_REGION_SHIFT) * to_image + offset
    # The crop's corners in the image: top left, top right, bottom left.
    # `along` points to the fingers, the top of the crop.
    # `across` points to the hand's right on screen, the right of the crop.
    corners = [
        middle + along * side / 2 - across * side / 2,
        middle + along * side / 2 + across * side / 2,
        middle - along * side / 2 - across * side / 2,
    ]
    target = [(0, 0), (HAND_SIZE, 0), (0, HAND_SIZE)]
    warp = cv2.getAffineTransform(np.asarray(corners, dtype=np.float32), np.asarray(target, dtype=np.float32))
    # Outside the image the crop repeats the image's edge: the default border
    # of MediaPipe's ImageToTensorCalculator, which the landmarks graph keeps.
    crop = cv2.warpAffine(image, warp, (HAND_SIZE, HAND_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return chw(crop)


def hand_photos() -> tuple[list[NDArray[np.uint8]], list[dict[str, str]]]:
    """MediaPipe's test photos of hands: their pixels, and where each comes
    from."""
    images, sources = [], []
    for name, sha256 in HAND_PHOTOS.items():
        url = f"{HAND_PHOTOS_SITE}/{name}"
        with urllib.request.urlopen(url) as response:
            jpeg = checked(url, response.read(), sha256)
        images.append(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")))
        sources.append({"url": url, "sha256": sha256})
    return images, sources


def centered(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Raw scores with each row's mean subtracted, as the parity test
    compares them."""
    return scores - scores.mean(axis=1, keepdims=True)


def from_middle(landmarks: NDArray[np.float64]) -> NDArray[np.float64]:
    """Landmarks with x and y counted from the middle of the crop, as the
    parity test compares them."""
    shift = np.tile([HAND_SIZE / 2, HAND_SIZE / 2, 0], landmarks.shape[1] // 3)
    return landmarks - shift


def runs(prefix: str, pixels: NDArray[np.float32]) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """The torch model of one network on `pixels` in f64 and in f16, each
    output `[n, values]`."""
    model = torch_model(prefix)
    inputs = torch.from_numpy(pixels)
    with torch.inference_mode():
        double = [out.numpy().reshape(len(pixels), -1) for out in model.double()(inputs.double())]
        half = [out.double().numpy().reshape(len(pixels), -1) for out in model.half()(inputs.half())]
    return double, half


def agree(reference: dict[str, NDArray[np.float32]], double: dict[str, NDArray[np.float64]]) -> None:
    """Fails when LiteRT and the torch model in f64 are further apart than
    DISAGREEMENT."""
    for name, limit in DISAGREEMENT.items():
        if name in reference and (error := noise(reference[name], double[name])) > limit:
            raise RuntimeError(f"LiteRT and the torch model disagree on {name} by {error}, more than {limit}")


def meta(inputs: dict[str, object], noises: dict[str, dict[str, float]]) -> dict[str, object]:
    # The file is in no repository with revisions: its sha1 stands for one.
    task = (references_dir("hands") / "hand_landmarker.task").read_bytes()
    return {"repo": TASK_URL, "revision": hashlib.sha1(task).hexdigest(), "dtype": "f32", "inputs": inputs} | noises


def main() -> None:
    networks = task_networks()
    paths, images, sources = coco_images()
    photos = [np.asarray(image) for image in images]
    libraries = ["ai-edge-litert", "torch", "opencv-python-headless", "pillow"]

    palm_pixels = np.stack([palm_input(photo) for photo in photos])
    palm = litert(networks["palm"], palm_pixels)
    scores = palm["Identity_1"].reshape(len(photos), -1)
    boxes = palm["Identity"].reshape(len(photos), -1)
    reference = {"scores": scores, "boxes": boxes}
    double, half = (dict(zip(reference, outputs, strict=True)) for outputs in runs("palm", palm_pixels))
    agree(reference, double)
    save(
        "hands-palm",
        {"images": paths},
        {"pixels": palm_pixels, **reference},
        meta(
            ATTRIBUTION | {"count": len(photos), "images": sources},
            {
                key: {
                    "scoreCosineDistance": cosine_noise(
                        centered(run["scores"].astype(np.float64)), centered(double["scores"])
                    ),
                    "boxCosineDistance": cosine_noise(run["boxes"], double["boxes"]),
                    "scoreError": noise(run["scores"], double["scores"]),
                    "boxError": noise(run["boxes"], double["boxes"]),
                }
                for key, run in (("noise", reference), ("noiseF16", half))
            },
        ),
        libraries,
    )

    hands, hand_sources = hand_photos()
    hand_palm = litert(networks["palm"], np.stack([palm_input(hand) for hand in hands]))
    hand_pixels = np.stack(
        [
            hand_input(image, image_scores.reshape(-1), image_boxes.reshape(-1, PALM_VALUES))
            for image, image_scores, image_boxes in [
                *zip(hands, hand_palm["Identity_1"], hand_palm["Identity"], strict=True),
                *zip(photos, palm["Identity_1"], palm["Identity"], strict=True),
            ]
        ]
    )
    found = litert(networks["landmarks"], hand_pixels)
    reference = {
        "landmarks": found["Identity"],
        "presence": found["Identity_1"],
        "handedness": found["Identity_2"],
        "worldLandmarks": found["Identity_3"],
    }
    if (reference["presence"][: len(hands)] < 0.9).any():
        raise RuntimeError("a crop of a test photo of a hand holds no hand")
    double, half = (dict(zip(reference, outputs, strict=True)) for outputs in runs("landmarks", hand_pixels))
    agree(reference, double)
    present = reference["presence"][:, 0] >= PRESENCE
    # The landmark metrics are over these crops: the test checks that it
    # compares as many.
    hand_crops = int(present.sum())
    save(
        "hands-landmarks",
        {"crops": len(hand_pixels)},
        {"pixels": hand_pixels, **reference},
        meta(
            {
                "source": "MediaPipe's test photos of hands, then COCO val2017",
                "license": "Apache-2.0, CC BY 2.0",
                "count": len(hand_pixels),
                "hands": hand_sources,
                "coco": ATTRIBUTION | {"images": sources},
            },
            {
                key: {
                    "landmarksCosineDistance": cosine_noise(
                        from_middle(run["landmarks"][present].astype(np.float64)),
                        from_middle(double["landmarks"][present]),
                    ),
                    "worldCosineDistance": cosine_noise(
                        run["worldLandmarks"][present], double["worldLandmarks"][present]
                    ),
                    "landmarksError": noise(run["landmarks"][present], double["landmarks"][present]),
                    "worldError": noise(run["worldLandmarks"][present], double["worldLandmarks"][present]),
                    "presenceError": noise(run["presence"], double["presence"]),
                    "handednessError": noise(run["handedness"][present], double["handedness"][present]),
                    "handednessErrorEveryCrop": noise(run["handedness"], double["handedness"]),
                }
                for key, run in (("noise", reference), ("noiseF16", half))
            },
        )
        | {"settings": {"presence": PRESENCE, "handCrops": hand_crops}},
        libraries,
    )


if __name__ == "__main__":
    main()
