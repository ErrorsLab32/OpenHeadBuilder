"""Direct position constraints on anatomical and synthetic meshes."""

import unittest

import numpy as np

from openheadbuilder.direct import apply_handle
from openheadbuilder.model import basis, landmarks, neutral
from openheadbuilder.solver import View, fit, frame, predicted, project


class DirectPins(unittest.TestCase):
    def setUp(self):
        self.v, self.f = neutral()
        anchors = landmarks(self.v)
        ids = np.asarray([anchors[k] for k in (159, 61, 4)])
        self.w = View(
            (512, 512),
            1280.0,
            np.array([0.19, 0.07, -0.04, 0.002, -0.009, 0.8]),
            ids,
            None,
            np.ones(3),
        )
        self.w.pixels = project(self.v[ids], self.w)

    def test_drag_matches_cursor_without_moving_camera_or_remote_vertices(self):
        v, w = self.v, self.w
        pose = w.pose.copy()
        for i, j in enumerate(w.ids):
            w.pixels[i] += [3, -10]
            result, radius = apply_handle(v, self.f, w, i, 0.018)
            np.testing.assert_allclose(
                project(result[[j]], w)[0], w.pixels[i], atol=1.0e-7
            )
            self.assertAlmostEqual((result[j] - v[j]) @ frame(pose)[2], 0.0)
            dist = np.linalg.norm(v - v[j], axis=1)
            np.testing.assert_array_equal(result[dist >= radius], v[dist >= radius])
            self.assertGreater(
                np.count_nonzero(np.linalg.norm(result - v, axis=1) > 0), 1
            )
            np.testing.assert_array_equal(pose, w.pose)

    def test_support_grows_and_large_changes_are_bounded(self):
        self.w.pixels[0] += [2, 2]
        a, _ = apply_handle(self.v, self.f, self.w, 0, 0.006)
        b, _ = apply_handle(self.v, self.f, self.w, 0, 0.04)
        self.assertGreater(np.linalg.norm(b - self.v), np.linalg.norm(a - self.v))
        self.w.pixels[0] += [300, 100]
        c, r = apply_handle(self.v, self.f, self.w, 0, 0.006)
        self.assertAlmostEqual(r, 0.07)
        self.assertLessEqual(np.linalg.norm(c - self.v, axis=1).max(), 0.035001)

    def test_local_anchor_protects_the_opposite_lid(self):
        v = self.v
        w = self.w
        bottom = landmarks(v)[145]
        w.pixels[0] += [0, -3]
        unprotected, _ = apply_handle(v, self.f, w, 0, 0.03)
        self.assertGreater(np.linalg.norm(unprotected[bottom] - v[bottom]), 0.0001)
        result, _ = apply_handle(v, self.f, w, 0, 0.03, {bottom})
        np.testing.assert_array_equal(result[bottom], v[bottom])
        np.testing.assert_allclose(
            project(result[w.ids[:1]], w)[0], w.pixels[0], atol=0.00001
        )

    def test_profile_drag(self):
        w = View(
            (512, 512),
            1000.0,
            np.array([np.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.7]),
            np.array([0]),
            np.array([[120.0, 305.0]]),
            np.ones(1),
            sides=np.array([-1]),
        )
        start = predicted(self.v, self.f, w)
        w.pixels = start - [4.0, 0.0]
        result, _ = apply_handle(self.v, self.f, w, 0, 0.02)
        np.testing.assert_allclose(predicted(result, self.f, w), w.pixels, atol=0.2)
        w.pixels[0, 1] = -1000.0
        original, radius = apply_handle(self.v, self.f, w, 0, 0.02)
        self.assertIsNone(radius)
        np.testing.assert_array_equal(original, self.v)

    def test_offset_is_not_applied_twice(self):
        w = self.w
        w.pixels[0] += [-4.0, -4.0]
        v, _ = apply_handle(self.v, self.f, w, 0, 0.016)
        w.pixels = project(v[w.ids], w)
        solved, c, _ = fit(self.v, [w], locked=True, offset=v - self.v)
        np.testing.assert_allclose(solved, v, atol=1.0e-8)
        self.assertLess(np.linalg.norm(c), 1.0e-7)
        self.assertEqual(len(c), basis(v=self.v).shape[-1])
