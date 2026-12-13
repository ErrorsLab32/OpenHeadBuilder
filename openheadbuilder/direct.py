"""Direct position constraints on the current face in camera space."""

import numpy as np

from .solver import frame, outline, project


def anchor(vertices, faces, view, index):
    """Use a vertex or the interpolated visible outline at the pointer's scan line."""
    if view.sides is None or not view.sides[index]:
        return vertices[view.ids[index]]
    from dataclasses import replace

    one = replace(
        view,
        ids=view.ids[index : index + 1],
        pixels=view.pixels[index : index + 1],
        weights=view.weights[index : index + 1],
        sides=view.sides[index : index + 1],
    )
    match = next(outline(vertices, faces, one, view.pose), None)
    if match is None:
        return None
    _, a, b, u, _ = match
    return (1 - u) * vertices[a] + u * vertices[b]


def pull(vertices, center, view, target, radius, protected=()):
    """Map a target pixel to the plane through center at fixed camera depth.

    The compact cubic falloff has a peak gradient of 1.5 / radius.
    Widen the footprint for long strokes to keep the displacement gradient
    below one. This limits folding without clipping a normal drag.
    """
    axes = frame(view.pose)
    depth = float(axes[2] @ center + view.pose[5])
    if depth <= 0.001 or view.focal <= 0 or radius <= 0:
        raise ValueError("Check camera depth, focal length and radius")
    pixels = np.asarray(target, float) - project(center[None], view)[0]
    delta = (pixels * [1, -1] * (depth / view.focal)) @ axes[:2]
    distance = np.linalg.norm(delta)
    if not np.isfinite(distance):
        raise ValueError("Invalid local edit")
    # Limit gross misalignment when a camera preset changes.
    if distance > 0.035:
        delta *= 0.035 / distance
        distance = 0.035
    extent = max(radius, 2.0 * distance)
    t = np.minimum(np.linalg.norm(vertices - center, axis=1) / extent, 1.0)
    # Take the smaller of the original brush and each protected handle's
    # complementary falloff. Limit the slope even for almost coincident pins.
    for index in protected:
        pivot = vertices[index]
        gap = np.linalg.norm(center - pivot)
        if not 1e-8 < gap < 2 * extent:
            continue
        closeness = (gap - np.linalg.norm(vertices - pivot, axis=1)) / max(
            gap, 2 * distance
        )
        t = np.maximum(t, closeness)
    effect = (1 - t) ** 2 * (1 + 2 * t)
    return vertices + effect[:, None] * delta, extent


def apply_handle(vertices, faces, view, index, radius, protected=()):
    """Drag one handle. Refresh the moving contour during a silhouette edit."""
    side = view.sides is not None and view.sides[index] != 0
    result = vertices
    extent = radius
    for _ in range(3 if side else 1):
        center = anchor(result, faces, view, index)
        if center is None:
            return (vertices, None)
        shift = view.pixels[index] - project(center[None], view)[0]
        if np.linalg.norm(shift) < 0.001:
            break
        result, actual = pull(
            result, center, view, view.pixels[index], radius, protected
        )
        extent = max(extent, actual)
        if actual >= 0.07:
            break
    return result, extent
