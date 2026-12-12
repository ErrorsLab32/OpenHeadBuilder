"""Local process entry point. Exchange only numeric arrays and plain JSON."""

import json
import sys
from pathlib import Path

import numpy as np


def detect(image, model):
    import mediapipe as mp
    from PIL import Image

    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model),
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    with Image.open(image) as src:
        pixels = np.ascontiguousarray(src.convert("RGB"))
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        output = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
        )
    if not output.face_landmarks:
        raise ValueError("No face detected")
    pts = [
        [p.x * pixels.shape[1], p.y * pixels.shape[0]] for p in output.face_landmarks[0]
    ]
    axis = output.facial_transformation_matrixes[0][:3, 2]
    return {
        "points": pts,
        "yaw": float(np.arctan2(-axis[0], axis[2])),
        "pitch": float(-np.arcsin(np.clip(axis[1], -1, 1))),
    }


def solve(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from openheadbuilder.solver import View, fit, visible

    with np.load(folder / "input.npz", allow_pickle=False) as data:
        base, faces, current = data["base"], data["faces"], data["current"]
        settings = json.loads(str(data["settings"]))
        views = []
        for j in range(int(data["count"])):
            vals = [data[f"{j}_{key}"] for key in View.__annotations__]
            w = View(*vals)
            w.weights[~visible(current, faces, w, w.ids)] = 0.0
            views.append(w)
        vertices, c, p = fit(base, views, **settings)
        np.savez(folder / "output.npz", v=vertices, c=c, p=p)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    try:
        if len(sys.argv) > 2:
            points = detect(*sys.argv[2:])
            (dest / "points.json").write_text(json.dumps(points), encoding="utf-8")
        else:
            solve(dest)
    except Exception as exc:  # noqa: BLE001 - report child process failures to Blender
        (dest / "error.txt").write_text(str(exc), encoding="utf-8")
        sys.exit(1)
