import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from openheadbuilder.model import basis, deform, load_obj, neutral, save_obj
from openheadbuilder.solver import View, camera_matrix, errors, fit, project, visible


def fixture():
    rng = np.random.default_rng(42)
    v, f = neutral()
    modes = basis(v)
    coeff = rng.normal(0, 0.35, modes.shape[-1])
    target = deform(v, modes, coeff)
    views = []
    truth = []
    for yaw, pitch in [
        (0, 0),
        (0.72, 0.12),
        (-0.72, 0.1),
        (1.5, 0),
        (-1.5, 0),
        (0, -0.35),
    ]:
        pose = np.array([yaw, pitch, 0.02, 0.004, -0.003, 0.58])
        truth.append(pose.copy())
        ids = rng.choice(len(v), 180, replace=False)
        w = View((960, 1200), 1850.0, pose, ids, None, None)
        w.ids = ids[visible(target, f, w, ids)]
        w.pixels = project(target[w.ids], w)
        w.weights = np.ones(len(w.ids))
        w.pose += [0.045, -0.025, 0.018, 0.002, 0.003, 0.035]
        views.append(w)
    return v, f, target, views, np.array(truth)


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def setUp(self):
        import copy

        self.v, self.f, self.target, self.views, self.truth = copy.deepcopy(self.data)

    def test_six_views(self):
        v, views = self.v, self.views
        before = np.mean(np.concatenate(errors(v, views)) ** 2) ** 0.5
        result, _c, p = fit(v, views)
        for w, pose in zip(views, p):
            w.pose = pose
        after = np.mean(np.concatenate(errors(result, views)) ** 2) ** 0.5
        mm = 1000 * np.mean(np.sum((result - self.target) ** 2, axis=1)) ** 0.5
        print(f"Six views: {before:.3f} -> {after:.3f} px RMS, {mm:.3f} mm vertex RMS")
        self.assertLess(after, 0.4)
        self.assertLess(after, before * 0.05)
        self.assertLess(mm, 0.3)
        np.testing.assert_allclose(p, self.truth, atol=0.005)
        with TemporaryDirectory() as d:
            path = Path(d) / "head.obj"
            save_obj(path, result, self.f)
            v2, f2 = load_obj(path)
            np.testing.assert_allclose(v2, result, atol=1e-8)
            np.testing.assert_array_equal(f2, self.f)

    def test_conflict(self):
        self.views[0].pixels[0] += 500
        self.views[1].pixels[::4] -= 50
        self.views[1].weight = 0.2
        result, c, _p = fit(self.v, self.views)
        self.assertLess(np.linalg.norm(result - self.target, axis=1).max(), 0.004)
        self.assertLessEqual(max(abs(c)), 1.6)

    def test_disabled_and_locked(self):
        for w, p in zip(self.views, self.truth):
            w.pose = p
        self.views[0].enabled = False
        self.views[1].weights[0] = 0
        a, _, p = fit(self.v, self.views, locked=True)
        self.views[0].pixels += 900
        self.views[1].pixels[0] += 800
        b, _, _ = fit(self.v, self.views, locked=True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(p, self.truth)
        self.views[2].pixels[0] += 10
        d, _, _ = fit(self.v, self.views, locked=True)
        self.assertGreater(np.linalg.norm(d - b), 1e-6)

    def test_camera_and_occlusion(self):
        w = self.views[0]
        w.pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        np.testing.assert_allclose(camera_matrix(w.pose)[:3, 3], [0, -0.5, 0])
        ids = [self.v[:, 1].argmin(), self.v[:, 1].argmax()]
        self.assertEqual(list(visible(self.v, self.f, w, ids)), [True, False])
        w.weights[:] = 0
        with self.assertRaises(ValueError):
            fit(self.v, [w])
