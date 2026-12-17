"""Full-frame reference from MediaPipe's CPU Face Landmarker, in image and video modes.

From tools/parity/src, with MediaPipe isolated from the project's OpenCV dependency:
    uv run --no-project --python 3.12 --with mediapipe==1.4.0 --with ai-edge-litert --with safetensors \
        --with pillow python -m runntime_parity.face
"""

import urllib.request

import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps

from .common import checked, references_dir, save
from .face_weights import TASK_URL
from .face_weights import main as convert

PORTRAIT = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
SHA256 = "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"


def main() -> None:
    convert()
    folder = references_dir("face")
    path = folder / "portrait.jpg"
    if not path.exists():
        with urllib.request.urlopen(PORTRAIT) as response:
            path.write_bytes(checked(PORTRAIT, response.read(), SHA256))
    checked(str(path), path.read_bytes(), SHA256)
    portrait = Image.open(path).convert("RGB")
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(folder / "face_landmarker.task")),
        output_face_blendshapes=True,
    )
    points = []
    scores = []
    inputs = []
    with vision.FaceLandmarker.create_from_options(options) as model:
        for size in [(400, 500), (480, 320)]:
            # Keep the face in the upper half of the source when cutting a landscape frame.
            frame = ImageOps.fit(portrait, size, centering=(0.5, 0.1))
            for angle in [0, -15, 15, -30, 30]:
                image = frame.rotate(angle, resample=Image.Resampling.BILINEAR)
                name = f"portrait-{len(inputs)}.png"
                image.save(folder / name)
                result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(image)))
                width, height = size
                points.append([[p.x * width, p.y * height, p.z * width] for p in result.face_landmarks[0]])
                scores.append([item.score for item in result.face_blendshapes[0]])
                inputs.append(name)
    # Roll 30 degrees and back at 30 fps, lose the face, then re-enter.
    sequence = [0, 1, 3, 1, 0, -1, 2]
    options.running_mode = vision.RunningMode.VIDEO
    tracked = []
    with vision.FaceLandmarker.create_from_options(options) as model:
        for tick, index in enumerate(sequence):
            image = Image.new("RGB", (400, 500)) if index < 0 else Image.open(folder / inputs[index])
            result = model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(image)), tick * 33
            )
            if not result.face_landmarks:
                tracked.append(np.zeros((478, 2)))
            else:
                tracked.append([[p.x * image.width, p.y * image.height] for p in result.face_landmarks[0]])
    save(
        "face",
        inputs,
        {
            "landmarks": np.asarray(points, np.float32),
            "scores": np.asarray(scores, np.float32),
            "sequence": np.asarray(sequence, np.int32),
            "tracked": np.asarray(tracked, np.float32),
        },
        {
            "repo": TASK_URL,
            "revision": "b1cacb6182437086a7234a9fc77de0499d1804da",
            "dtype": "f32",
            "inputs": {"license": "MediaPipe test asset", "count": len(inputs)},
            "noise": {},
        },
        ["mediapipe", "pillow", "numpy"],
    )


if __name__ == "__main__":
    main()
