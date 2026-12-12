"""Tests for the anatomical asset, dynamic contours and measurement masks."""

import unittest
from collections import Counter

import numpy as np

from openheadbuilder.model import assets, basis, landmarks, neutral, validate, vertex
from openheadbuilder.solver import View, fit, predicted, usable


class Anatomy(unittest.TestCase):
    def test_asset(self):
        v, f = neutral()
        validate(v, f)
        self.assertEqual(len(v), 4284)
        self.assertEqual(len(f), 8524)
        self.assertEqual(basis(v).shape, (4284, 3, 103))
        self.assertEqual(len(set(assets()["labels"])), 103)
        np.testing.assert_array_equal(v[assets()["mirror"]], v * [-1, 1, 1])
        edges = Counter(
            tuple(sorted((a, b))) for tri in f for a, b in zip(tri, np.roll(tri, 1))
        )
        rim = [edge for edge, n in edges.items() if n == 1]
        self.assertEqual(len(rim), 42)
        np.testing.assert_allclose(v[np.unique(rim), 2], -0.165, atol=1e-6)
        anchors = landmarks(v)
        self.assertEqual(anchors[33], vertex(21))
        self.assertEqual(anchors[263], vertex(21, True))
        self.assertGreater(v[anchors[159], 2], v[anchors[145], 2])
        self.assertGreater(v[anchors[13], 2], v[anchors[14], 2])

    def test_profile_envelope(self):
        v, f = neutral()
        pose = np.array([np.pi / 2, 0, 0, 0, 0, 0.7])
        y = np.arange(166, 397, 9)
        w = View(
            (512, 512),
            1000.0,
            pose,
            np.zeros(len(y), int),
            np.column_stack((np.zeros(len(y)), y)),
            np.ones(len(y)),
            sides=-np.ones(len(y), int),
        )
        start = predicted(v, f, w)
        target = v + basis(v)[:, :, list(assets()["labels"]).index("nose-scale-depth")]
        w.pixels = predicted(target, f, w)
        self.assertTrue(np.all(usable(v, f, w)))
        self.assertTrue(np.isfinite(w.pixels).all())
        self.assertLess(w.pixels[:, 0].min(), start[:, 0].min())
        result, _, p = fit(v, [w], locked=True, faces=f)
        np.testing.assert_array_equal(p[0], pose)
        self.assertLess(
            np.linalg.norm(predicted(result, f, w) - w.pixels),
            np.linalg.norm(start - w.pixels) * 0.65,
        )

    def test_chin_excludes_neck(self):
        v, f = neutral()
        w = View(
            (512, 512),
            1000.0,
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.7]),
            np.array([0]),
            np.array([[256.0, 436.0]]),
            np.ones(1),
            sides=np.array([2]),
        )
        xy = predicted(v, f, w)
        self.assertTrue(420 < xy[0, 1] < 450)
        w.enabled = False
        self.assertFalse(usable(v, f, w).any())
