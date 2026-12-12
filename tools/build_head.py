"""Compile CC0 HM08 geometry and paired MPFB targets from a verified archive."""

import collections
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

REVISION = "3dd4b202ab5c2f1ac47e391d89302e0258ca3803"
SHA256 = "a08f0e1ef45ef47d3321e6ad20dff68cc2bd9a84097d563270d585af9d0ce2ac"
archive = Path(sys.argv[1])
if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
    raise ValueError("Unexpected MPFB archive")
z = zipfile.ZipFile(archive)
root = "mpfb2-" + REVISION + "/"
prefix = root + "src/mpfb/data/"
files = [n[len(prefix) :] for n in z.namelist() if n.startswith(prefix)]


def data(n):
    return z.read(prefix + n).decode()


def target(n):
    return gzip.decompress(z.read(prefix + "targets/" + n + ".target.gz")).decode()


obj = data("3dobjs/base.obj").splitlines()

groups = json.loads(data("mesh_metadata/basemesh_vertex_groups.json"))
V = np.array([list(map(float, l.split()[1:4])) for l in obj if l.startswith("v ")])


def morph(n):
    d = np.zeros_like(V)
    if not target(n).strip():
        return d
    a = np.loadtxt(target(n).splitlines())
    d[a[:, 0].astype(int)] = a[:, 1:]
    return d


def macro(sex):
    return sum(
        morph("macrodetails/" + name + "-" + sex + "-young")
        for name in ("african", "asian", "caucasian")
    ) / 3 + morph(
        "macrodetails/universal-" + sex + "-young-averagemuscle-averageweight"
    )


F = V + macro("female")


def group(n):
    return np.concatenate([np.arange(i, j + 1) for i, j in groups[n]])


quads = []
mode = None
for l in obj:
    if l.startswith("g "):
        mode = l.split()[1]
    if mode == "body" and l.startswith("f "):
        face = [int(p.split("/")[0]) - 1 for p in l.split()[1:]]
        if F[face, 1].min() > 5.03:
            quads.append(face)


def loops(quads):
    edges = collections.Counter(
        tuple(sorted((i, j))) for q in quads for i, j in zip(q, q[1:] + q[:1])
    )
    boundary = [e for e, count in edges.items() if count == 1]
    cycles = []
    while boundary:
        loop = list(boundary.pop())
        while loop[-1] != loop[0]:
            find = next((e for e in boundary if loop[-1] in e), None)
            if not find:
                break
            boundary.remove(find)
            loop.append(sum(find) - loop[-1])
        cycles.append(loop[:-1])
    return cycles


# Follow a complete HM08 neck edge loop, then flood from the crown.
ring = [809, 805]
while True:
    adjacent = [q for q in quads if ring[-1] in q]
    blocked = {i for q in adjacent if ring[-2] in q for i in q}
    candidates = [q[(q.index(ring[-1]) + 1) % 4] for q in adjacent]
    (nxt,) = [j for j in candidates if j not in blocked]
    if nxt == ring[0]:
        break
    if nxt in ring:
        raise ValueError("Invalid neck loop")
    ring.append(nxt)
neighbors = collections.defaultdict(set)
for q in quads:
    for a, b in zip(q, q[1:] + q[:1]):
        neighbors[a].add(b)
        neighbors[b].add(a)
seen = set(ring)
todo = [881]
while todo:
    i = todo.pop()
    if i not in seen:
        seen.add(i)
        todo.extend(neighbors[i] - seen)
quads = [q for q in quads if set(q) <= seen]
ids = np.unique(quads)
(boundary,) = loops(quads)
assert set(boundary) == set(ring)
Q = np.searchsorted(ids, np.array(quads))
faces = np.vstack((Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]))


def aligned(v):
    eye = v[group("joint-l-eye")].mean(0)
    # Centre at eye level, scale once to a fixed crown-to-chin dimension.
    arr = (v[ids] - [0, eye[1], (v[962, 2] + v[297, 2]) * 0.5])[:, [0, 2, 1]] * [
        1,
        -1,
        1,
    ]
    arr *= 0.226 / (arr[:, 2].max() - arr[np.searchsorted(ids, 5296), 2])
    arr[np.searchsorted(ids, boundary), 2] = -0.165
    return arr


female = aligned(F)
male = aligned(V + macro("male"))
base = 0.65 * female + 0.35 * male
modes = {"adult-build": (male - female) * 0.35}
names = {p[8:-10] for p in files if p.endswith(".target.gz")}


def add(name, delta, limit):
    move = delta[ids][:, [0, 2, 1]] * [0.1, -0.1, 0.1]
    move[np.searchsorted(ids, boundary), 2] = 0
    peak = np.linalg.norm(move, axis=1).max()
    if peak > 1e-6:
        modes[name] = move * min(0.50, limit / peak)


for category in (
    "head",
    "forehead",
    "chin",
    "cheek",
    "eyebrows",
    "nose",
    "mouth",
    "eyes",
    "ears",
    "neck",
):
    for path in sorted(names):
        if not path.startswith(category + "/") or "/r-" in path:
            continue
        stem, sign = path.rsplit("-", 1)
        other = {
            "incr": "decr",
            "up": "down",
            "out": "in",
            "forward": "backward",
            "convex": "concave",
            "uncompress": "compress",
        }.get(sign)
        if not other or stem + "-" + other not in names:
            continue
        if category == "head" and ("trans" in path or "angle" in path):
            continue
        if category == "neck" and (
            "measure" in path or "trans" in path or "vert" in path
        ):
            continue
        if category in ("mouth", "nose") and path.endswith("trans-out"):
            continue

        def half(n, sign=sign, other=other):
            return (morph(n + "-" + sign) - morph(n + "-" + other)) * 0.5

        delta = half(stem)
        if "/l-" in path:
            delta += half(stem.replace("/l-", "/r-"))
        label = stem.split("/")[-1].removeprefix("l-")
        if "-trans" in label:
            label += "-" + sign
        if label in modes:
            label += "-" + sign
        add(
            label,
            delta,
            0.006 if category in ("head", "neck", "chin", "cheek") else 0.0035,
        )
for pair in ("eye-2", "eye-6", "nose-1", "mouth-1", "jaw-1", "ear-1", "cheek-1"):
    path = "asym/asym-" + pair
    add("asym-" + pair, (morph(path + "-l") - morph(path + "-r")) * 0.5, 0.002)
mirror = np.arange(len(V))
for line in data("mesh_metadata/hm08.mirror").splitlines():
    a, b = map(int, line.split()[:2])
    mirror[a] = b
    mirror[b] = a
out = Path(__file__).resolve().parents[1] / "openheadbuilder"
(out / "CC0.txt").write_bytes(z.read(root + "LICENSE.ASSETS.md"))
np.savez_compressed(
    out / "hm08.npz",
    base=base.astype("<f4"),
    faces=faces.astype("<i4"),
    ids=ids.astype("<i4"),
    mirror=np.searchsorted(ids, mirror[ids]).astype("<i4"),
    modes=np.stack(list(modes.values())).astype("<f4"),
    labels=list(modes),
)
print(len(ids), len(faces), len(modes), list(modes))
