"""Perspective bundle adjustment with fixed intrinsics and a robust shape prior."""

from dataclasses import dataclass

import numpy as np

from .model import ASYMMETRIC, basis, deform


@dataclass
class View:
    size: tuple
    focal: float
    pose: np.ndarray  # yaw, elevation, roll (radians), camera-plane X/Y and depth (m)
    ids: np.ndarray
    pixels: np.ndarray
    weights: np.ndarray
    weight: float = 1.0
    enabled: bool = True
    yaw_hint: float = np.nan

    def active(self):
        return (self.weights > 0) & self.enabled & (self.weight > 0)


def frame(pose):
    a, b, r = pose[:3]
    right = np.array([np.cos(a), np.sin(a), 0])
    back = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    up = np.cross(back, right)
    return np.array(
        [right * np.cos(r) + up * np.sin(r), up * np.cos(r) - right * np.sin(r), -back]
    )


def camera_matrix(pose):
    axes = frame(pose)
    matrix = np.eye(4)
    matrix[:3, :3] = axes.T * [1, 1, -1]
    matrix[:3, 3] = -axes.T @ pose[3:]
    return matrix


def project(points, view, pose=None):
    if pose is None:
        pose = view.pose
    q = points @ frame(pose).T + pose[3:]
    return np.array(view.size) * 0.5 + q[:, :2] * [view.focal, -view.focal] / q[
        :, 2:
    ].clip(0.001)


def visible(v, faces, view, ids):
    """Test depth at vertex samples against all projected triangles."""
    xy = project(v, view)
    depth = v @ frame(view.pose)[2] + view.pose[5]
    a, b, c = xy[faces].transpose(1, 0, 2)
    u, w = (b - a).T, (c - a).T
    det = u[0] * w[1] - u[1] * w[0]
    valid = abs(det) > 1e-10
    det = np.where(valid, det, 1.0)
    inv = 1 / depth[faces].clip(0.001)
    result = []
    for i in ids:
        x, y = (xy[i] - a).T
        s, t = (x * w[1] - y * w[0]) / det, (y * u[0] - x * u[1]) / det
        inside = valid & (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1.0000001)
        zinv = inv[:, 0] * (1 - s - t) + inv[:, 1] * s + inv[:, 2] * t
        result.append(
            depth[i] > 0.001 and not np.any(inside & (zinv * (depth[i] - 0.0002) > 1))
        )
    return np.array(result, dtype=bool)


def errors(v, views):
    return [np.linalg.norm(project(v[w.ids], w) - w.pixels, axis=1) for w in views]


def fit(
    base,
    views,
    initial=None,
    stiffness=1.0,
    symmetry=1.0,
    locked=False,
    camera_only=False,
    preview=False,
    modes=None,
):
    """Return new vertices, coefficients and poses. Inputs stay immutable."""
    if modes is None:
        modes = basis(base)
    k = modes.shape[-1]
    coeff = np.zeros(k) if initial is None else np.array(initial, float)
    if coeff.shape != (k,) or not np.isfinite(coeff).all():
        raise ValueError("Invalid shape")
    pose = np.array([w.pose for w in views], float)
    data = []
    for i, w in enumerate(views):
        mask = w.active()
        if not mask.any():
            continue
        idx = w.ids[mask]
        if (
            idx.min() < 0
            or idx.max() >= len(base)
            or w.focal <= 0
            or not np.isfinite(w.pixels[mask]).all()
            or not np.isfinite(pose[i]).all()
        ):
            raise ValueError("Invalid camera or landmark")
        data.append(
            (i, w, base[idx], modes[idx], w.pixels[mask], w.weights[mask] * w.weight)
        )
    if not data:
        raise ValueError("Add visible pins to an enabled reference")
    free = (
        []
        if locked
        else [i for i, w, v, m, p, q in data if len(np.unique(w.ids[w.active()])) >= 4]
    )
    if camera_only and not free:
        raise ValueError("Unlock cameras and mark at least four distinct vertices")
    penalty = np.full(k, max(stiffness, 0.001) * 16.0)
    penalty[-ASYMMETRIC:] += 25.0 * max(symmetry, 0.0)
    # Normalize camera increments to roughly comparable pixel effects.
    scale = np.array([0.1, 0.1, 0.1, 0.01, 0.01, 0.05])
    delta = 4.0
    # A soft yaw observation helps underconstrained side views.
    hints = {
        i: (float(w.yaw_hint), float(w.weight) * 2000.0 * w.size[0] / 512)
        for i, w, *_ in data
        if np.isfinite(w.yaw_hint)
    }

    def loss(c, p):
        total = np.dot(c * c, penalty)
        for i, (angle, strength) in hints.items():
            total += strength * (p[i, 0] - angle) ** 2
        for i, w, v, m, target, weight in data:
            e = project(deform(v, m, c), w, p[i]) - target
            total += (
                2
                * delta**2
                * np.dot(weight, np.sqrt(1 + (e * e).sum(1) / delta**2) - 1)
            )
        return total

    def refine(shape, cam, steps):
        nonlocal coeff, pose
        start = k if shape else 0
        blocks = {i: start + 6 * j for j, i in enumerate(free)} if cam else {}
        n = start + 6 * len(blocks)
        if not n:
            return
        damping = 0.001
        score = loss(coeff, pose)
        for _ in range(steps):
            h = np.zeros((n, n))
            g = np.zeros(n)
            if shape:
                h[:k, :k] = np.diag(penalty)
                g[:k] = penalty * coeff
            for i, w, v, m, target, weight in data:
                pts = deform(v, m, coeff)
                uv = project(pts, w, pose[i])
                res = uv - target
                wt = np.repeat(weight / np.sqrt(1 + (res * res).sum(1) / delta**2), 2)
                jac = np.zeros((res.size, n))
                if shape:
                    axes = frame(pose[i])
                    depth = (pts @ axes[2] + pose[i, 5]).clip(0.001)
                    du = (
                        axes[:2] * np.array([[w.focal], [-w.focal]])
                        - (uv - np.array(w.size) * 0.5)[:, :, None] * axes[2]
                    ) / depth[:, None, None]
                    jac[:, :k] = (du @ m).reshape(-1, k)
                if i in blocks:
                    if i in hints:
                        angle, strength = hints[i]
                        j = blocks[i]
                        h[j, j] += strength * scale[0] ** 2
                        g[j] += strength * scale[0] * (pose[i, 0] - angle)
                    for j, inc in enumerate(np.diag(scale) * 1e-5):
                        jac[:, blocks[i] + j] = (
                            (project(pts, w, pose[i] + inc) - uv) / 1e-5
                        ).ravel()
                h += jac.T @ (wt[:, None] * jac)
                g += jac.T @ (wt * res.ravel())
            step = np.linalg.solve(h + damping * np.diag(h.diagonal() + 1.0), -g)
            c = coeff.copy()
            p = pose.copy()
            if shape:
                c = np.clip(c + step[:k], -1.6, 1.6)
            for i, j in blocks.items():
                p[i] += np.clip(step[j : j + 6], -3, 3) * scale
                p[i, 5] = np.clip(p[i, 5], 0.18, 20)
            candidate = loss(c, p)
            if candidate < score:
                coeff, pose = c, p
                if score - candidate < 1e-8 * (1 + score):
                    break
                score = candidate
                damping = max(1e-7, damping * 0.3)
            else:
                damping *= 8
                if damping > 1e5:
                    break

    if preview:
        refine(not camera_only, True, 2)
    else:
        refine(False, True, 20)
        if not camera_only:
            refine(True, False, 10)
            refine(False, True, 8)
            refine(True, True, 25)
    return deform(base, modes, coeff), coeff, pose
