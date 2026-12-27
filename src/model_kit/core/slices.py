"""Rings round a bending joint: the line on a part's skin where the joint's blend is at one level.

Think of a salami bent like a sausage: a slice shows how thick it is there. A limb that bends keeps
its thickness, so the slices of a bent limb should look like the slices of the straight one.
`core.checks.bend_quality` compares them.

A joint has two sides: the bones above it (the parent side) and the bones from it down (the child
side). Each vertex of a part carries a weight, the share of its motion that comes from the child
side: 0 on the parent side, 1 on the child side, between them across the blend band, where linear
blend skinning mixes the two motions.

A ring (`find_rings`) is the line on the skin where the child-side weight is `k / (n + 1)`. It is found
once, on the rest shell, and kept as the mesh edges it crosses and how far along each. Weights and
faces never change, so the same edges give the same band of skin in every pose, whatever the pose
does to the limb's direction, and a pinch shrinks it. A flat plane would be the wrong cut for a sharp bend or an L-shaped joint: at a
135 degree knee it cuts the limb along its length, and at an ankle it cuts the shin lengthwise. A
ring's area is that of the loop's shadow on its own mean plane (Newell's vector area), which is
the area of a flat ring. Where a level is crossed more than once (a sleeve has an outer and an inner
wall), the ring nearest the joint at rest is kept, and no pose changes the choice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model_kit.core.errors import Unmeasurable


@dataclass(frozen=True)
class Slice:
    """One ring: its weight level (`offset`), the `area` it holds and its `perimeter`."""

    offset: float
    area: float
    perimeter: float


@dataclass(frozen=True, eq=False)
class Ring:
    """One ring of a mesh: point k lies the share `t[k]` of the way from vertex `a[k]` to `b[k]`."""

    level: float
    a: np.ndarray  # (K,) vertex ids
    b: np.ndarray  # (K,)
    t: np.ndarray  # (K,)

    def on(self, verts: np.ndarray) -> np.ndarray:
        """The ring's points, a closed (K, 3) polyline, with the mesh's vertices at `verts`."""
        start = np.asarray(verts, dtype=float)[self.a]
        return start + self.t[:, None] * (np.asarray(verts, dtype=float)[self.b] - start)

    def measure(self, verts: np.ndarray) -> Slice:
        """The ring's size with the mesh's vertices at `verts`. The area is Newell's, that of the
        loop's shadow on its own mean plane."""
        loop = self.on(verts)
        ahead = np.roll(loop, -1, axis=0)
        return Slice(self.level, 0.5 * float(np.linalg.norm(np.cross(loop, ahead).sum(axis=0))),
                     float(np.linalg.norm(ahead - loop, axis=1).sum()))


def crossing_triangles(weights, level: float) -> np.ndarray:
    """(T,) whether the weight crosses `level` on each triangle (`weights` is (T, 3)). A corner at the
    level counts as over it. A triangle with a NaN corner takes no part."""
    weights = np.asarray(weights, dtype=float)
    above = weights - level >= 0
    return ~np.isnan(weights).any(axis=1) & above.any(axis=1) & ~above.all(axis=1)


def _segments(verts: np.ndarray, faces: np.ndarray, weight: np.ndarray, level: float) -> Ring:
    """Where the weight crosses `level` on each triangle, as points two by two: a segment each. Each
    edge is taken from its lexicographically smaller end, so two triangles that share an edge get
    the same bits."""
    s = weight - level
    faces = faces[crossing_triangles(weight[faces], level)]
    up = s[faces] >= 0
    lone = np.where((up.sum(axis=1) == 1)[:, None], up, ~up).argmax(axis=1)
    rows = np.arange(len(faces))
    a = np.repeat(faces[rows, lone], 2)
    b = np.stack([faces[rows, (lone + step) % 3] for step in (1, 2)], axis=1).reshape(-1)
    diff = verts[a] - verts[b]
    swap = diff[np.arange(len(a)), (diff != 0).argmax(axis=1)] > 0
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    # an end at the level is the crossing itself, to the bit, whichever triangle asks
    a, b = np.where(s[b] == 0, b, a), np.where(s[b] == 0, a, b)
    return Ring(level, a, b, s[a] / (s[a] - s[b]))


def _loops(points: np.ndarray) -> list[list[int]]:
    """The closed polylines that the segments (points two by two) chain into, each as rows of
    `points`. Points are matched by exact coordinates: a mesh split along a seam holds one twice. A
    chain that does not close is left out."""
    keys = [tuple(p) for p in points.tolist()]
    row: dict[tuple, int] = {}
    ends: dict[tuple, list[tuple]] = {}
    for k in range(0, len(keys), 2):
        ka, kb = keys[k], keys[k + 1]
        if ka == kb:  # a triangle with one corner at the level cuts to a point, not a segment
            continue
        row.setdefault(ka, k)
        row.setdefault(kb, k + 1)
        ends.setdefault(ka, []).append(kb)
        ends.setdefault(kb, []).append(ka)
    left = {k: list(v) for k, v in ends.items()}
    loops = []
    for start in ends:
        while left[start]:
            chain = [start]
            here = start
            closed = False
            while left[here]:
                nxt = left[here].pop()
                left[nxt].remove(here)
                if nxt == start:
                    closed = True
                    break
                chain.append(nxt)
                here = nxt
            if closed and len(chain) >= 3:
                loops.append([row[k] for k in chain])
    return loops


def find_ring(verts, faces, weight, bone_head, level: float) -> Ring:
    """The ring at `level` of a mesh at rest: the closed outline of equal child-side weight nearest
    the joint. `weight` (V,) holds the child-side weight of every vertex; a NaN vertex takes no part
    (it belongs to a bone tree the joint is not in). Raises `Unmeasurable` when the weight never
    crosses the level in a closed line."""
    verts, weight = np.asarray(verts, dtype=float), np.asarray(weight, dtype=float)
    cuts = _segments(verts, np.asarray(faces, dtype=np.intp), weight, level)
    points = cuts.on(verts)
    loops = _loops(points)
    if not loops:
        raise Unmeasurable(f"no closed outline where the weight is {level:.3f}")
    head = np.asarray(bone_head, dtype=float)
    rows = min(loops, key=lambda lp: float(np.linalg.norm(points[lp].mean(axis=0) - head)))
    return Ring(level, cuts.a[rows], cuts.b[rows], cuts.t[rows])


def find_rings(verts, faces, weight, bone_head, n: int) -> list[Ring]:
    """The `n` rings at the weights k / (n + 1), k = 1..n, of a mesh at rest."""
    return [find_ring(verts, faces, weight, bone_head, k / (n + 1)) for k in range(1, n + 1)]
