"""Perspective bundle adjustment with fixed intrinsics and a robust shape prior."""

from dataclasses import dataclass

import numpy as np

from .model import ASYMMETRIC, assets, basis, deform, vertex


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
    sides: np.ndarray | None = None
    prior: tuple = (np.nan, np.nan, np.nan)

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


def sides(w):
    if w.sides is None:
        return np.zeros(len(w.ids), dtype=int)
    return np.asarray(w.sides, dtype=int)


def usable(v, faces, w):
    keep = w.active()
    fixed = keep & (sides(w) == 0)
    if fixed.any():
        keep[fixed] = visible(v, faces, w, w.ids[fixed])
    return keep


def outline(v, faces, w, pose):
    """Intersect the triangle envelope with scan lines at marked photo pixels.

    Return pin, endpoints, perspective-correct fraction and normal projector.
    Side -1/+1 selects left/right, -2/+2 selects top/bottom.
    """
    s = sides(w)
    pins = np.flatnonzero((s != 0) & w.active())
    if not len(pins):
        return
    xy = project(v, w, pose)
    depth = v @ frame(pose)[2] + pose[5]
    # Only boundary or front/back transition edges can form the outer contour.
    a, b, c = xy[faces].transpose(1, 0, 2)
    facing = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    front = faces[facing]
    if not len(front):
        return
    edges = np.vstack((front[:, [0, 1]], front[:, [1, 2]], front[:, [2, 0]]))
    key = np.minimum(*edges.T) * len(v) + np.maximum(*edges.T)
    _, indices, counts = np.unique(key, return_index=True, return_counts=True)
    i, j = edges[indices[counts == 1]].T
    for pin in pins:
        axis = abs(s[pin]) - 1
        if axis not in (0, 1):
            raise ValueError("Invalid contour direction")
        scan = 1 - axis
        t = w.pixels[pin, scan]
        start, end = xy[i, scan], xy[j, scan]
        hit = np.flatnonzero((start <= t) != (end <= t))
        if s[pin] == 2:
            # At the chin, the neck continues below the mandibular silhouette.
            centre = (v[i[hit]] + v[j[hit]]) * 0.5
            hit = hit[(centre[:, 1] < -0.034) & (centre[:, 2] < -0.080)]
        if not len(hit):
            continue
        frac = (t - start[hit]) / (end[hit] - start[hit])
        loc = xy[i[hit], axis] * (1 - frac) + xy[j[hit], axis] * frac
        best = np.argmax(loc * s[pin])
        h = hit[best]
        l, r = i[h], j[h]
        u = frac[best]
        beta = u * depth[l] / ((1 - u) * depth[r] + u * depth[l])
        dx, dy = xy[r] - xy[l]
        normal = np.array([-dy, dx]) / np.hypot(dx, dy)
        yield pin, l, r, beta, np.outer(normal, normal)


def predicted(v, faces, w):
    result = project(v[w.ids], w)
    result[sides(w) != 0] = np.nan
    for pin, l, r, beta, _ in outline(v, faces, w, w.pose):
        result[pin] = project((v[l] * (1 - beta) + v[r] * beta)[None], w)[0]
    return result


def errors(v, views, faces=None):
    if faces is None and any(sides(w).any() for w in views):
        faces = assets()["faces"]
    return [np.linalg.norm(predicted(v, faces, w) - w.pixels, axis=1) for w in views]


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
    faces=None,
    offset=None,
):
    """Return new vertices, coefficients and poses. Inputs stay immutable."""
    if modes is None:
        modes = basis(base)
    reference = base
    if offset is not None:
        if np.shape(offset) != base.shape or not np.isfinite(offset).all():
            raise ValueError("Invalid manual correction")
        base = base + offset
    k = modes.shape[-1]
    coeff = np.zeros(k) if initial is None else np.array(initial, float)
    if coeff.shape != (k,) or not np.isfinite(coeff).all():
        raise ValueError("Invalid shape")
    pose = np.array([w.pose for w in views], float)
    if faces is None and any(sides(w).any() for w in views):
        faces = assets()["faces"]
        if len(base) != len(assets()["base"]):
            raise ValueError("Custom contours require faces")

    def constraints(with_outline):
        data = []
        current = deform(base, modes, coeff) if with_outline else None
        for i, w in enumerate(views):
            fixed = w.active() & (sides(w) == 0)
            idx = w.ids[fixed]
            if (
                (len(idx) and (idx.min() < 0 or idx.max() >= len(base)))
                or w.focal <= 0
                or not np.isfinite(w.pixels[w.active()]).all()
                or not np.isfinite(pose[i]).all()
            ):
                raise ValueError("Invalid camera or landmark")
            if len(idx):
                data.append(
                    (
                        i,
                        w,
                        base[idx],
                        modes[idx],
                        w.pixels[fixed],
                        w.weights[fixed] * w.weight,
                        None,
                    )
                )
            if with_outline:
                matches = list(outline(current, faces, w, pose[i]))
                if matches:
                    pin, l, r, beta, normals = map(np.asarray, zip(*matches))
                    t = beta[:, None]
                    v = (1 - t) * base[l] + t * base[r]
                    m = (1 - t[:, :, None]) * modes[l] + t[:, :, None] * modes[r]
                    data.append(
                        (i, w, v, m, w.pixels[pin], w.weights[pin] * w.weight, normals)
                    )
        return data

    contours = any(np.any(w.active() & (sides(w) != 0)) for w in views)
    data = constraints(False)
    free = (
        []
        if locked
        else [
            i
            for i, w, *_ in data
            if len(np.unique(w.ids[w.active() & (sides(w) == 0)])) >= 4
        ]
    )
    if not data and not contours:
        raise ValueError("Add visible pins to an enabled reference")
    if camera_only and not free:
        raise ValueError("Unlock cameras and mark at least four distinct vertices")
    penalty = np.full(k, max(stiffness, 0.001) * 16.0)
    penalty[-ASYMMETRIC:] += 25.0 * max(symmetry, 0.0)
    prior_matrix = np.diag(penalty)
    labels = assets()["labels"]
    if k == len(labels) and not preview:
        # Keep extreme combinations of correlated macro and lip targets in check.
        for j, label in enumerate(labels):
            if label in (
                "head-age",
                "chin-height",
                "chin-jaw-drop",
                "eyebrows-trans-forward",
            ):
                prior_matrix[j, j] *= 5
            if label.startswith("mouth-") and not label.startswith("mouth-scale"):
                prior_matrix[j, j] *= 2.5
        if base.shape == assets()["base"].shape and np.allclose(
            reference, assets()["base"], atol=1e-6
        ):
            # Preserve local rim separation, including the hidden labial surface.
            for mirror in (False, True):
                for top, bottom in (
                    (474, 493),
                    (472, 517),
                    (470, 481),
                    (469, 475),
                    (522, 534),
                    (515, 518),
                    (521, 540),
                    (537, 520),
                ):
                    a, b = vertex(top, mirror), vertex(bottom, mirror)
                    diff = modes[a] - modes[b]
                    prior_matrix += 2.5e7 * (diff.T @ diff)
    # Normalize camera increments to roughly comparable pixel effects.
    scale = np.array([0.1, 0.1, 0.1, 0.01, 0.01, 0.05])
    delta = 4.0
    # A soft yaw observation helps underconstrained side views.
    hints = {
        i: (float(w.yaw_hint), float(w.weight) * 2000.0 * w.size[0] / 512)
        for i, w, *_ in data
        if np.isfinite(w.yaw_hint)
    }

    priors = {
        i: (np.asarray(w.prior), float(w.weight) * 12000 * w.size[0] / 512)
        for i, w, *_ in data
        if np.isfinite(w.prior).all()
    }

    def loss(c, p):
        total = c @ prior_matrix @ c
        for i, (angles, strength) in priors.items():
            total += strength * np.sum((p[i, :3] - angles) ** 2)
        for i, (angle, strength) in hints.items():
            total += strength * (p[i, 0] - angle) ** 2
        for i, w, v, m, target, weight, projector in data:
            e = project(deform(v, m, c), w, p[i]) - target
            if projector is not None:
                e = (projector @ e[:, :, None])[:, :, 0]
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
                h[:k, :k] = prior_matrix
                g[:k] = prior_matrix @ coeff
            for i, (angles, strength) in priors.items():
                if i in blocks:
                    j = blocks[i]
                    h[j : j + 3, j : j + 3] += np.diag(strength * scale[:3] ** 2)
                    g[j : j + 3] += strength * scale[:3] * (pose[i, :3] - angles)
            for i, w, v, m, target, weight, projector in data:
                pts = deform(v, m, coeff)
                uv = project(pts, w, pose[i])
                res = uv - target
                if projector is not None:
                    res = (projector @ res[:, :, None])[:, :, 0]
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
                    if i in hints and projector is None:
                        angle, strength = hints[i]
                        j = blocks[i]
                        h[j, j] += strength * scale[0] ** 2
                        g[j] += strength * scale[0] * (pose[i, 0] - angle)
                    for j, inc in enumerate(np.diag(scale) * 1e-5):
                        jac[:, blocks[i] + j] = (
                            (project(pts, w, pose[i] + inc) - uv) / 1e-5
                        ).ravel()
                if projector is not None:
                    jac = (projector @ jac.reshape(-1, 2, n)).reshape(-1, n)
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

    if preview and contours:
        data = constraints(True)
    if preview:
        refine(not camera_only, True, 2)
    else:
        if data:
            refine(False, True, 20)
        if contours:
            for _ in range(5):
                data = constraints(True)
                if not data:
                    raise ValueError("No contour crosses a marked scan line")
                refine(not camera_only, True, 5)
            return deform(base, modes, coeff), coeff, pose
        if not camera_only:
            refine(True, False, 10)
            refine(False, True, 8)
            refine(True, True, 25)
    return deform(base, modes, coeff), coeff, pose
