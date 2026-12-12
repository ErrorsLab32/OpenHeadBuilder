"""Check the real command line, image formats and private session round trip."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_fit import fixture

from openheadbuilder.model import load_obj, save_obj


class CommandLine(unittest.TestCase):
    def test_roundtrip(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Standalone CLI requires Pillow")
        v, f, target, views, _ = fixture()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            save_obj(folder / "base.obj", v, f)
            doc = {"mesh": "base.obj", "views": []}
            for i, w in enumerate(views):
                image = f"view{i}." + ("jpg", "webp", "png")[i % 3]
                Image.new("RGB", w.size).save(folder / image)
                pins = [
                    {"vertex": int(j), "xy": xy.tolist()}
                    for j, xy in zip(w.ids, w.pixels)
                ]
                doc["views"].append(
                    {
                        "image": image,
                        "focal": w.focal,
                        "pose": w.pose.tolist(),
                        "pins": pins,
                    }
                )
            source = folder / "input.json"
            source.write_text(json.dumps(doc), encoding="utf-8")
            output = folder / "head.obj"
            proc = subprocess.run(
                [sys.executable, "-m", "openheadbuilder", str(source), str(output)],
                check=True,
                capture_output=True,
                text=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(len(data["views"]), 6)
            self.assertLess(max(w["rms"] for w in data["views"]), 0.5)
            vertices, triangles = load_obj(output)
            np.testing.assert_array_equal(f, triangles)
            self.assertLess(np.linalg.norm(vertices - target, axis=1).max(), 0.001)
