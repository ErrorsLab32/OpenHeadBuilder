"""Anatomical head and neck derived from CC0 MPFB HM08 assets, in metres."""

from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def assets():
    with np.load(Path(__file__).with_name("hm08.npz"), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


ASYMMETRIC = sum(str(n).startswith("asym-") for n in assets()["labels"])
K = len(assets()["labels"])


def neutral():
    return assets()["base"].astype(float), assets()["faces"].astype(int)


def basis(v):
    ref = assets()["base"]
    modes = np.moveaxis(assets()["modes"], 0, -1)
    if len(v) == len(ref) and np.allclose(v, ref, atol=0.000001):
        return modes
    # Inverse-distance transfer for an aligned custom base with different indices.
    out = np.empty((len(v), 3, K), dtype=np.float32)
    for i in range(0, len(v), 96):
        distances = np.sum((v[i : i + 96, None] - ref) ** 2, axis=2)
        idx = np.argpartition(distances, 3, axis=1)[:, :4]
        w = 1 / (np.take_along_axis(distances, idx, axis=1) + 1e-10)
        out[i : i + 96] = np.einsum(
            "ab,abcd->acd", w / w.sum(1, keepdims=True), modes[idx]
        )
    return out


def vertex(source_id, mirror=False):
    a = assets()
    i = int(np.searchsorted(a["ids"], source_id))
    if i >= len(a["ids"]) or a["ids"][i] != source_id:
        raise ValueError(f"Unknown HM08 head vertex {source_id}")
    return int(a["mirror"][i]) if mirror else i


def landmarks(base):
    """Face Landmarker indices mapped to stable, uncut HM08 vertex IDs."""
    middle = {
        10: 244,
        168: 132,
        6: 134,
        197: 131,
        195: 164,
        5: 201,
        4: 297,
        1: 307,
        2: 343,
        0: 455,
        13: 474,
        14: 493,
        17: 496,
        18: 491,
        200: 733,
        152: 5296,
    }
    paired = [
        (33, 263, 21),
        (133, 362, 66),
        (159, 386, 1),
        (145, 374, 44),
        (160, 387, 6),
        (158, 385, 54),
        (144, 373, 36),
        (153, 380, 47),
        (70, 300, 5261),
        (105, 334, 232),
        (107, 336, 208),
        (98, 327, 322),
        (64, 294, 336),
        (49, 279, 339),
        (129, 358, 5055),
        (61, 291, 3736),
        (37, 267, 356),
        (39, 269, 409),
        (40, 270, 410),
        (84, 314, 489),
        (181, 405, 483),
        (91, 321, 510),
        (234, 454, 5236),
        (93, 323, 269),
        (132, 361, 5092),
        (172, 397, 5241),
        (149, 378, 5226),
    ]
    lut = {j: vertex(i) for j, i in middle.items()}
    for left, right, i in paired:
        lut[left] = vertex(i)
        lut[right] = vertex(i, True)
    ref = assets()["base"]
    if len(base) != len(ref) or not np.allclose(base, ref, atol=1e-6):
        return {
            j: int(np.linalg.norm(base - ref[i], axis=1).argmin())
            for j, i in lut.items()
        }
    return lut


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
