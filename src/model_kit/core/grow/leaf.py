"""One leaf's shape: the triangles of its blade and petiole, and the area of its outline.

The grower (`buds`) places leaves with these before there is a skeleton, and `mesh` and `cards` read
the same shape from a finished one.
"""

from __future__ import annotations

import numpy as np

from model_kit.core.grow.shape import PETIOLE_FLAT_EPS, UP


def polygon_area(outline: np.ndarray) -> float:
    """The area of a flat outline (K, 2)."""
    x, y = outline[:, 0], outline[:, 1]
    # Plain sums, not np.dot: BLAS sums a dot in an order that depends on the machine.
    return 0.5 * abs(float((x * np.roll(y, -1)).sum() - (y * np.roll(x, -1)).sum()))


def leaf_triangles(node, base, mid, across, normal, length, *, outline, fold, blade_centre,
                   petiole_tip, petiole_width, lite: bool) -> np.ndarray:
    """Triangles of m leaves given as arrays (`node`, `base`, `mid`, `across`, `normal`: (m, 3);
    `length`: (m,)) and the skeleton's mesh settings, blades first then petioles:
    (m * per_leaf, 3, 3). `_leaf_batch` reads the arrays from a skeleton; the grower calls this
    before its skeleton exists, to keep leaves out of the soil (`buds._leaves`)."""
    node, base = np.asarray(node, dtype=float), np.asarray(base, dtype=float)
    mid, across = np.asarray(mid, dtype=float), np.asarray(across, dtype=float)
    normal = np.asarray(normal, dtype=float)
    outline, blade_centre = np.asarray(outline, dtype=float), np.asarray(blade_centre, dtype=float)
    k = len(outline)
    length = np.asarray(length, dtype=float)[:, None]  # (m, 1)
    x, y = outline[:, 0], outline[:, 1]
    rim_local = np.stack([x, y, fold * np.abs(x)], axis=1)  # (k, 3): across, along, up
    local = np.concatenate([rim_local, blade_centre[None]])  # centre last

    def place(local_pts):
        # (m, p, 3) = base + across * x L + mid * y L + normal * z L
        return (
            base[:, None, :]
            + across[:, None, :] * local_pts[None, :, 0, None] * length[:, :, None]
            + mid[:, None, :] * local_pts[None, :, 1, None] * length[:, :, None]
            + normal[:, None, :] * local_pts[None, :, 2, None] * length[:, :, None]
        )

    verts = place(local)  # (m, k + 1, 3)
    rim, centre = verts[:, :k], verts[:, k]
    blade = np.stack(
        [np.broadcast_to(centre[:, None], rim.shape), rim, np.roll(rim, -1, axis=1)], axis=2
    )  # (m, k, 3, 3)
    if lite:
        return blade.reshape(-1, 3, 3)
    a = node
    b = base + mid * (petiole_tip * length)
    d = b - a
    side = np.cross(d, UP)
    flat = np.sqrt((side * side).sum(axis=1)) > PETIOLE_FLAT_EPS
    side_len = np.maximum(np.linalg.norm(side, axis=1), PETIOLE_FLAT_EPS)
    side = np.where(flat[:, None], side / side_len[:, None], across)
    side = side * petiole_width
    q0, q1, q2, q3 = a - side, a + side, b + side, b - side
    quad = np.stack([np.stack([q0, q1, q2], axis=1), np.stack([q0, q2, q3], axis=1)], axis=1)
    # Face the same way as the blade.
    face = np.cross(q1 - q0, q2 - q1)
    flip = (face * normal).sum(axis=1) < 0.0
    quad[flip] = quad[flip][:, :, ::-1]
    return np.concatenate([blade, quad], axis=1).reshape(-1, 3, 3)
