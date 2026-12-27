"""The islands of a light map: which edges of a part are seams, which triangles form one island, and
how a reader takes the light on each side of a seam.

The bake lays the islands by these rules and the light map checks judge them by the same ones, so
an edge the bake calls smooth is never one the check calls a seam. The reasons for the numbers are
in the `seam-jump` check's own docstring (`core.checks.seam_jump`).
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np

from model_kit.core.bake_data import BakeData, area2
from model_kit.core.joined import root_of
from model_kit.core.tolerances import FLOAT32_EPS

ALONG = (0.1, 0.3, 0.5, 0.7, 0.9)  # where on the edge each side is sampled: 5 points
# Texels: the nearer read's depths, tried nearest first; the other read is at twice the depth. A
# bilinear read's taps lie within one texel of its point on each axis, so a read sqrt(2) = 1.41
# texels inside a straight edge at any angle has all 4 taps on the edge's inner side: 1.5 is the
# first step past it. Quarter-texel steps keep the extrapolation short where the island allows.
INSETS = (0.5, 0.75, 1.0, 1.25, 1.5)
WELD = 1e-6  # corners within this fraction of the part's extent are one corner
SAME_UV = 1e-3  # texels: a shared corner's UV that differs by less is the same place
# The decimals the glTF exporter rounds each normal component to (io_scene_gltf2's
# ROUNDING_DIGIT); test/blender/test_bake_unwrap.py checks the installed exporter agrees.
NORMAL_DIGITS = 4
# Two exported normals of one true normal differ by up to this (unit vectors, Euclidean): each is
# within sqrt(3) / 2 x 10^-NORMAL_DIGITS of the true normal (see the `seam-jump` check's docstring).
SAME_NORMAL = math.sqrt(3.0) * 10.0 ** -NORMAL_DIGITS
LANDINGS = 24  # `least_readable_width`: landings of an edge's start per axis, within one texel
WIDTH_STEP = 0.01  # texels: `least_readable_width` is given to this


def normal_noise(corners: np.ndarray) -> np.ndarray:
    """(n,) for faces (n, k, 3), given by their k corners as stored (float32, the mesh's own
    frame): the most each face's unit normal can tilt because its corners are float32.

    Each coordinate is within `FLOAT32_EPS / 2 x |x|` of its true value, so a corner is within
    `e = sqrt(3) / 2 x FLOAT32_EPS x m` of its true place, `m` the face's largest coordinate magnitude.
    Moving one corner by `e` across the face tilts its normal by about `e / L` (radians, and the
    unit normal moves by as much), `L` the smallest distance between two of the face's corners
    (a triangle's shortest edge; a polygon's diagonals count too); the k corners at worst add, so
    the bound is `k x e / L`. A face far from its mesh's origin, or a tiny one, gets a large bound:
    the same float32 step is a larger share of a short edge. A triangle cut from a polygon has no
    more corners, no larger coordinate and no shorter `L` than the polygon (its edges are distances
    between the polygon's corners), so its bound is never larger than its polygon's."""
    corners = np.asarray(corners, dtype=np.float64)
    k = corners.shape[1]
    gaps = [np.linalg.norm(corners[:, i] - corners[:, j], axis=1)
            for i in range(k) for j in range(i + 1, k)]
    shortest = np.min(gaps, axis=0)
    m = np.abs(corners).max(axis=(1, 2))
    e = math.sqrt(3.0) / 2.0 * FLOAT32_EPS * m
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(shortest > 0.0, k * e / shortest, np.inf)


def same_normal(a: np.ndarray, b: np.ndarray, noise_a: float = 0.0, noise_b: float = 0.0) -> bool:
    """Whether unit normals `a` and `b`, as the glTF exporter writes them, are one surface: they
    differ by no more than the exporter's own rounding (`SAME_NORMAL`) plus how far float32
    corners can tilt each face's normal (`noise_a`, `noise_b`, from `normal_noise`). The bake's
    unwrap joins its smooth regions by this same rule."""
    gap = float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))
    return gap <= SAME_NORMAL + noise_a + noise_b


@dataclasses.dataclass(frozen=True)
class Seam:
    """One seam edge of a part. `tri` are the two triangles' indices; `uv` is each side's three
    corners as (a, b, third) in texels, a and b being the edge's ends; `at` the edge's two ends in
    the world; `island` each side's island; `bend` the larger distance between the two sides'
    unit normals at the edge's two ends, 0 where they are one normal (`same_normal`): the corner
    bend, the least bend the seam has (`Reads.bends` takes the picture's too)."""

    tri: tuple[int, int]
    uv: np.ndarray  # (2, 3, 2) texels
    at: np.ndarray  # (2, 3) world
    island: tuple[int, int] = (0, 0)
    bend: float = 0.0
    noise: float = 0.0  # the two sides' triangles' `normal_noise`, summed
    # (2, 3) the two sides' unit normals at the end the corner bend was taken from
    normals: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((2, 3)))

    @property
    def flat(self) -> bool:
        """Whether the two sides carry one normal at both ends (`same_normal`)."""
        return self.bend == 0.0


def part_seams(bake: BakeData, part: str) -> tuple[list[Seam], np.ndarray]:
    """The seam edges of `part`, triangle by triangle, and each triangle's island (-1 for a
    triangle with no lightmap area)."""
    pos, nrm, uv = bake.positions[part], bake.normals[part], bake.uv[part] * bake.size
    stored = bake.stored.get(part)  # the corners as the .glb holds them (float32, own frame)
    noise = normal_noise(stored) if stored is not None else np.zeros(len(uv))
    live = area2(uv) != 0.0
    extent = float(np.ptp(pos.reshape(-1, 3), axis=0).max()) if len(pos) else 0.0
    keys = np.round(pos / (WELD * extent if extent > 0.0 else 1.0)).astype(np.int64)
    edges: dict[tuple, list[tuple[int, int, int]]] = {}
    for t in np.nonzero(live)[0]:
        for a in range(3):
            b = (a + 1) % 3
            ka, kb = tuple(keys[t, a]), tuple(keys[t, b])
            edges.setdefault((min(ka, kb), max(ka, kb)), []).append((int(t), a, b))
    parent = list(range(len(uv)))
    found = []
    for (low, _high), sides in edges.items():
        if len(sides) != 2:
            continue
        (t1, a1, b1), (t2, a2, b2) = sides
        # side 2's corners, in side 1's order (a is the corner at `low` on both sides)
        if tuple(keys[t1, a1]) != low:
            a1, b1 = b1, a1
        if tuple(keys[t2, a2]) != low:
            a2, b2 = b2, a2
        gap = max(np.abs(uv[t1, a1] - uv[t2, a2]).max(), np.abs(uv[t1, b1] - uv[t2, b2]).max())
        if gap <= SAME_UV:  # one island: the UV runs on across the edge
            parent[root_of(parent, t1)] = root_of(parent, t2)
            continue
        ends = ((nrm[t1, a1], nrm[t2, a2]), (nrm[t1, b1], nrm[t2, b2]))
        gaps = [float(np.linalg.norm(n1 - n2)) for n1, n2 in ends]
        pair = np.array(ends[int(np.argmax(gaps))])
        bend = 0.0 if all(same_normal(n1, n2, noise[t1], noise[t2]) for n1, n2 in ends) else max(
            gaps)
        sides_uv = np.array([[uv[t1, a1], uv[t1, b1], uv[t1, 3 - a1 - b1]],
                             [uv[t2, a2], uv[t2, b2], uv[t2, 3 - a2 - b2]]])
        found.append(((t1, t2), sides_uv, np.array([pos[t1, a1], pos[t1, b1]]), bend,
                      float(noise[t1] + noise[t2]), pair))
    roots = np.array([root_of(parent, t) for t in range(len(uv))], dtype=np.int64)
    _, island = np.unique(roots, return_inverse=True)
    island = np.where(live, island, -1)
    out = [Seam(tri, sides_uv, at, (int(island[tri[0]]), int(island[tri[1]])), bend, both, pair)
           for tri, sides_uv, at, bend, both, pair in found]
    return out, island


def tap_ids(points: np.ndarray, size: int) -> np.ndarray:
    """(..., 4) the flat ids of the 4 texels a bilinear read of each point (..., 2) takes; -1 for a
    tap outside the picture."""
    x0 = np.floor(points[..., 0] - 0.5).astype(np.int64)
    y0 = np.floor(points[..., 1] - 0.5).astype(np.int64)
    out = []
    for dy in (0, 1):
        for dx in (0, 1):
            x, y = x0 + dx, y0 + dy
            inside = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            out.append(np.where(inside, y * size + x, -1))
    return np.stack(out, axis=-1)


def read_points(seam: Seam) -> np.ndarray:
    """Every read point the check may take on both sides: (2, D, 2, 5, 2) texels, indexed (side,
    depth in INSETS, near/far, along, x/y); near is at the depth inside the triangle, far at twice
    it."""
    t = np.array(ALONG)[:, None]
    out = []
    for a, b, third in seam.uv:
        edge = b - a
        perp = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        if perp @ (third - a) < 0.0:
            perp = -perp
        out.append([[a + edge * t + k * d * perp for k in (1.0, 2.0)] for d in INSETS])
    return np.array(out)


@functools.lru_cache(maxsize=1)
def least_readable_width() -> float:
    """The least width in texels, to `WIDTH_STEP` (rounded up), of a straight axis-aligned island
    in which the check can read a long-side edge at every landing of a `LANDINGS` x `LANDINGS`
    grid of landings (the edge's start, at each fraction of a texel on both axes).

    It replays the check's own read rule: the seam is built as one edge along x with its island
    on the +y side, `read_points` gives the read points and `tap_ids` the texels each read takes,
    so a change to `INSETS` or `ALONG` changes the answer. The island is the band 0 <= y - edge
    <= W, unbounded along x; a tap counts when its texel centre lies in the band (the edge
    counts). A point counts at the first depth whose near and far reads both count; the edge is
    readable when any point counts. So at one landing the least W is the smallest, over the
    (point, depth) pairs whose taps all lie on the island's side of the edge, of the farthest tap
    from the edge; the answer is the worst landing's. The edge is 1 texel long: along x the band
    has no limit, so the length does not change the answer for an axis-aligned edge (measured by
    running this search with edges 0.5, 1, 3 and 25 texels long: 2.96 each time). Cached: one call takes about a tenth of a second.
    """
    pad = math.ceil(2.0 * max(INSETS)) + 1  # whole texels of room, so no tap leaves the picture
    size = 2 * pad + 4
    worst = 0.0
    for gx in range(LANDINGS):
        for gy in range(LANDINGS):
            a = np.array([pad + gx / LANDINGS, pad + gy / LANDINGS])
            b, third = a + (1.0, 0.0), a + (0.0, 1.0)
            seam = Seam((0, 0), np.array([[a, b, third]] * 2), np.zeros((2, 3)))
            taps = tap_ids(read_points(seam)[0], size)  # (D, 2, 5, 4)
            across = (taps // size + 0.5) - a[1]  # each tap texel's centre, across from the edge
            reach = across.max(axis=(1, 3))  # (D, 5): the farthest tap of either read
            inside = (across >= 0.0).all(axis=(1, 3))  # (D, 5): every tap on the island's side
            worst = max(worst, float(np.where(inside, reach, np.inf).min()))
    return math.ceil(round(worst / WIDTH_STEP, 9)) * WIDTH_STEP
