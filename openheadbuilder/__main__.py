"""Fit a private JSON session. The standalone CLI uses Pillow for image I/O."""

import argparse
import json
from pathlib import Path

import numpy as np

from .model import load_obj, neutral, save_obj
from .solver import View, camera_matrix, errors, fit, usable


def run(doc, root, output):
    from PIL import Image

    base, faces = load_obj(root / doc["mesh"]) if doc.get("mesh") else neutral()
    views = []
    for item in doc["views"]:
        with Image.open(root / item["image"], formats=["PNG", "JPEG", "WEBP"]) as img:
            size = img.size
            img.verify()
        pins = item["pins"]
        w = View(
            size,
            float(item["focal"]),
            np.array(item["pose"], float),
            np.array([p.get("vertex", 0) for p in pins], int),
            np.array([p["xy"] for p in pins], float).reshape(-1, 2),
            np.array(
                [p.get("weight", 1.0) if p.get("enabled", True) else 0.0 for p in pins],
                float,
            ),
            item.get("weight", 1.0),
            item.get("enabled", True),
            sides=np.array([p.get("side", 0) for p in pins], int),
        )
        if np.any((w.ids < 0) | (w.ids >= len(base))):
            raise ValueError("Vertex index outside mesh")
        w.weights[~usable(base, faces, w)] = 0.0
        views.append(w)
    result, coeff, poses = fit(
        base,
        views,
        doc.get("shape"),
        doc.get("stiffness", 1.0),
        doc.get("symmetry", 1.0),
        doc.get("locked", False),
        faces=faces,
    )
    doc["shape"] = coeff.tolist()
    for w, pose in zip(views, poses):
        w.pose = pose
    for item, w, e in zip(doc["views"], views, errors(result, views, faces)):
        active = w.active() & np.isfinite(e)
        item.update(
            pose=w.pose.tolist(),
            size=w.size,
            matrix=camera_matrix(w.pose).tolist(),
            rms=float(np.mean(e[active] ** 2) ** 0.5) if active.any() else None,
        )
        for i, (pin, err, used) in enumerate(zip(item["pins"], e, active)):
            pin.setdefault("id", i)
            pin.update(error=float(err) if np.isfinite(err) else None, used=bool(used))
    save_obj(output, result, faces)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    doc = run(
        json.loads(args.session.read_text(encoding="utf-8-sig")),
        args.session.parent,
        args.output,
    )
    print(json.dumps(doc, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
