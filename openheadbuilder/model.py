"""Original procedural neutral surface, in metres. X right, Y back, Z up."""

from itertools import pairwise

import numpy as np


def neutral(rows=64, cols=96):
    t, a = np.meshgrid(
        np.linspace(-np.pi / 2, np.pi / 2, rows + 1)[1:-1],
        np.arange(cols) * 2 * np.pi / cols,
        indexing="ij",
    )
    z = 0.118 * np.sin(t)
    width = np.interp(
        z,
        [-0.118, -0.09, -0.045, 0, 0.065, 0.118],
        [0.058, 0.078, 0.073, 0.080, 0.086, 0.08],
    )
    x = width * np.cos(t) * np.sin(a)
    c = np.cos(a)
    y = -0.097 * np.cos(t) * c + 0.010 + 0.012 * (1 - c) / 2

    # Flatten the face plane and articulate the brow, sockets, nose, lips and chin.
    def g(cx, cz, sx, sz):
        return np.exp(-(((abs(x) - cx) / sx) ** 2) - ((z - cz) / sz) ** 2)

    relief = (
        0.009 * g(0.04, -0.015, 0.026, 0.057)
        + 0.008 * g(0.030, 0.021, 0.029, 0.010)
        - 0.009 * g(0.031, 0.004, 0.016, 0.009)
        + 0.014 * g(0, 0.000, 0.010, 0.030)
        + 0.024 * g(0, -0.021, 0.013, 0.012)
        + 0.009 * g(0.013, -0.024, 0.007, 0.006)
        + 0.013 * g(0, -0.052, 0.032, 0.027)
        + 0.005 * g(0.006, -0.047, 0.017, 0.004)
        + 0.005 * g(0, -0.056, 0.022, 0.005)
        - 0.003 * g(0, -0.051, 0.022, 0.0025)
        + 0.024 * g(0, -0.089, 0.032, 0.025)
        + 0.006 * g(0.043, -0.021, 0.018, 0.016)
    )
    y -= relief * np.clip(2 * c, 0, 1)
    ear = np.exp(-(((y - 0.009) / 0.014) ** 2) - ((z + 0.014) / 0.030) ** 2)
    x += np.sign(x) * (0.017 * ear - 0.008 * ear**5)
    v = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    n = len(v)
    v = np.vstack((v, [0, 0.013, -0.118], [0, 0.013, 0.118]))
    faces = []
    for i in range(n):
        j = i - i % cols + (i + 1) % cols
        if i < cols:
            faces.append((n, j, i))
        if i + cols < n:
            faces.extend(((i, j, j + cols), (i, j + cols, i + cols)))
        else:
            faces.append((i, j, n + 1))
    return v, np.asarray(faces, dtype=int)


def basis(v):
    """Fixed smooth modes, followed by unilateral difference modes."""
    x, y, z = v.T
    front = np.clip(-y / 0.045, 0, 1)

    def g(cx, cz, sx, sz):
        return np.exp(-(((abs(x) - cx) / sx) ** 2) - ((z - cz) / sz) ** 2) * front

    def field(w, axis):
        return w[:, None] * np.eye(3)[axis] * 0.006

    side = np.tanh(x / 0.02)
    eye = g(0.031, 0.004, 0.02, 0.014)
    jaw = np.exp(-(((z + 0.075) / 0.031) ** 2))
    lip = g(0, -0.052, 0.027, 0.014)
    cheek = g(0.045, -0.022, 0.026, 0.024)
    nose = g(0, -0.018, 0.016, 0.022)
    return np.stack(
        [
            field(nose, 1),
            field(nose, 2),
            field(nose * x / 0.012, 0),
            field(eye * side, 0),
            field(eye, 1),
            field(eye, 2),
            field(lip, 1),
            field(lip * x / 0.022, 0),
            field(lip, 2),
            field(jaw * side, 0),
            field(g(0, -0.09, 0.035, 0.025), 1),
            field(cheek, 1),
            field(cheek * side, 0),
            field(g(0, 0.05, 0.07, 0.029), 1),
            field(x / 0.08 * np.clip((z + 0.04) / 0.08, 0, 1), 0),
            field(np.clip(y / 0.10, 0, 1), 1),
            field(x / 0.08 * jaw, 1),
            field(eye * side, 2),
            field(lip * side, 2),
            field(nose, 0),
            field(cheek * side, 1),
        ],
        axis=2,
    )


ASYMMETRIC = 5


def deform(base, modes, weights):
    return base + modes @ weights


def load_obj(path):
    vertices, faces = [], []
    with open(path, encoding="utf-8-sig") as src:
        for line in src:
            parts = line.partition("#")[0].split()
            if parts[:1] == ["v"]:
                vertices.append(list(map(float, parts[1:4])))
            if parts[:1] == ["f"]:
                idx = [int(p.split("/")[0]) for p in parts[1:]]
                idx = [i - 1 if i > 0 else len(vertices) + i for i in idx]
                faces.extend((idx[0], a, b) for a, b in pairwise(idx[1:]))
    v, f = np.asarray(vertices), np.asarray(faces, dtype=int)
    validate(v, f)
    return v, f


def validate(v, f):
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Invalid vertices or triangles")
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    if np.min(np.linalg.norm(normals, axis=1)) < 1e-12:
        raise ValueError("Degenerate triangle")
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("Inconsistent winding or non-manifold edge")
    if np.sum(a * normals) <= 0:
        raise ValueError("Check outward normals and origin")


def save_obj(path, v, f):
    validate(v, f)
    with open(path, "w", encoding="ascii") as out:
        out.write("# OpenHeadBuilder, metres, Z up\n")
        np.savetxt(out, v, fmt="v %.9f %.9f %.9f")
        np.savetxt(out, f + 1, fmt="f %d %d %d")
