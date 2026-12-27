"""The maths of laying a thin lightmap island as a straight strip (pure numpy, no Blender).

An island narrower than `seam-jump` can read (`islands.least_readable_width`) has no tap inside
it. The bake lays such an island as a strip `strip_texels()` wide. This module holds the numbers
and the plane geometry; the mesh walk that uses them lives in `blender/`.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Collection

import numpy as np

from model_kit.core import islands
from model_kit.core.joined import root_of
from model_kit.core.tolerances import FLOAT32_EPS


def strip_texels() -> float:
    """The width, in texels, a strip needs: `islands.least_readable_width()` rounded up to the
    next whole step of `islands.INSETS` (a quarter texel today), the step the check reads in."""
    step = islands.INSETS[1] - islands.INSETS[0]
    return math.ceil(round(islands.least_readable_width() / step, 9)) * step


def noise_height(magnitude):
    """The height under which a triangle stored in float32 has no area beyond the noise of its own
    coordinates, for corners whose largest coordinate magnitude, in the frame they are stored in,
    is `magnitude` (a number or an array).

    A stored coordinate x is within `FLOAT32_EPS / 2 x |x|` of the value it stands for (IEEE 754
    round to nearest; `FLOAT32_EPS`), so a corner is within `e = sqrt(3) / 2 x FLOAT32_EPS x m`
    of its place, the same `e` as `islands.normal_noise`. A corner's height over the line
    through the other two then moves by up to `e` from its own rounding and up to `e` from the
    line's (each point of the segment between two corners moves no more than they do): `2 e`.
    A triangle whose height over its longest edge is at most this may be one whose true corners
    lie on one line."""
    return math.sqrt(3.0) * FLOAT32_EPS * np.asarray(magnitude, dtype=float)


def flat_triangles(corners: np.ndarray) -> np.ndarray:
    """(n,) for triangles (n, 3, 3), given by their corners as stored (float32, the mesh's own
    frame): whether each has no area beyond the float noise of its own corners. Its height over its
    longest edge is at most `noise_height` of its largest coordinate magnitude; a triangle with
    no edge length at all is flat too."""
    corners = np.asarray(corners, dtype=np.float64)
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    longest = edges.max(axis=1)
    double_area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                          corners[:, 2] - corners[:, 0]), axis=1)
    line = noise_height(np.abs(corners).max(axis=(1, 2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        height = np.where(longest > 0.0, double_area / longest, 0.0)
    return height <= line


def mend_flat(tris: list, points: np.ndarray, segments: Collection[tuple[int, int]] = ()
              ) -> tuple[list[list[int]], set[tuple[int, int]], int, int, int]:
    """A triangulation `tris` (lists of 3 indices into `points` (n, 3), the corners as the mesh
    will store them) with no flat triangle (`flat_triangles`) where one can be mended, and its
    segment edges. Returns (triangles, segments, turned, dropped, left).

    `segments` are the edges (index pairs, either order) that part one region from another: the
    triangles on their two sides are never joined across them. The returned set (pairs sorted
    low, high) holds the edges no region may join across after the mend.

    A flat triangle a b c, b between a and c on its longest edge a c:
    - when a triangle a c x of real area lies across a c, the two become a b x and b c x. They
      cover the same region exactly (b lies on a c, so the four corners bound a c x with b on its
      side), and the turn is made only when neither new triangle is flat ("turned"). A segment
      a c is gone after the turn; the line it drew now runs a b c, so a b and b c take its role:
      the regions it parted stay parted;
    - when no triangle lies across a c, a c is on the outline, which a b and b c also run along:
      the triangle covers nothing and is left out ("dropped"). A neighbour across a b or b c still
      has its side; the outline is the same line, through b.
    Each turn or drop leaves one flat triangle fewer, so the pass ends. A flat triangle whose
    neighbour across a c is flat too, or whose turn would leave a flat one, stays ("left"). It
    has no area to join two pieces by: its short edges a b and b c join the set, so the pieces
    beside them stay parted, and a c leaves it, so the triangle joins the side a turn would have
    given it to. That side is the same line, so no outline runs along it twice.
    Orientation is not kept: the caller sets each triangle's side."""
    points = np.asarray(points, dtype=np.float64)
    tris = [list(t) for t in tris]
    parts = {(min(a, b), max(a, b)) for a, b in segments}

    def flat(t) -> bool:
        return bool(flat_triangles(points[np.array(t)][None])[0])

    turned = dropped = 0
    progress = True
    while progress:
        progress = False
        for i, t in enumerate(tris):
            if t is None or not flat(t):
                continue
            k = max(range(3), key=lambda e: float(np.linalg.norm(points[t[e]] - points[t[e - 1]])))
            a, c, b = t[k - 1], t[k], t[k - 2]  # the longest edge t[k-1] t[k]; b the third corner
            j = next((j for j, s in enumerate(tris)
                      if j != i and s is not None and a in s and c in s), None)
            if j is None:
                tris[i] = None
                dropped += 1
                progress = True
                continue
            x = next(v for v in tris[j] if v != a and v != c)
            if flat(tris[j]) or flat([a, b, x]) or flat([b, c, x]):
                continue
            tris[i], tris[j] = [a, b, x], [b, c, x]
            if (min(a, c), max(a, c)) in parts:
                parts.discard((min(a, c), max(a, c)))
                parts |= {(min(a, b), max(a, b)), (min(b, c), max(b, c))}
            turned += 1
            progress = True
    kept = [t for t in tris if t is not None]
    left = [t for t in kept if flat(t)]
    thin = set()
    for t in left:
        k = max(range(3), key=lambda e, t=t: float(np.linalg.norm(points[t[e]] - points[t[e - 1]])))
        thin |= {(min(t[k - 2], t[k - 1]), max(t[k - 2], t[k - 1])),
                 (min(t[k], t[k - 2]), max(t[k], t[k - 2]))}
        parts.discard((min(t[k - 1], t[k]), max(t[k - 1], t[k])))
    return kept, parts | thin, turned, dropped, len(left)


def mean_width(area: float, perimeter: float) -> float:
    """The mean width of a region: `2 * area / perimeter` (a long rectangle of width w has area
    w L and perimeter 2 (w + L), so this tends to w as L grows)."""
    return 2.0 * area / perimeter


def lay_band(side_a: np.ndarray, side_b: np.ndarray, length: float,
             width: float) -> tuple[np.ndarray, np.ndarray]:
    """The points of a band's two long sides laid on a `length` by `width` rectangle.

    `side_a` and `side_b` are each an (n, 2) or (n, 3) array of that side's points in order along
    the band, both from the same end (their coordinates only give distances). Each point goes to
    its share of its own side's polyline length: side_a on the line y = 0, side_b on y = `width`,
    x = share x `length`. Both sides thus span the same x, 0 to `length` (the rectangle's two
    sides have one length, though the sides' own lengths differ). A side of zero length puts all
    its points at x = 0. Returns (n_a, 2) and (n_b, 2)."""
    out = []
    for side, y in ((side_a, 0.0), (side_b, width)):
        side = np.asarray(side, dtype=float)
        steps = np.linalg.norm(np.diff(side, axis=0), axis=1)
        total = steps.sum()
        along = np.concatenate([[0.0], np.cumsum(steps)])
        share = along / total if total > 0.0 else np.zeros(len(side))
        out.append(np.stack([share * length, np.full(len(side), y)], axis=1))
    return out[0], out[1]


def relax(count: int, edges: np.ndarray, fixed: dict[int, np.ndarray]) -> np.ndarray:
    """(count, 2) the points of a graph of `count` nodes joined by `edges` (m, 2), the nodes in
    `fixed` (index to a 2-vector) held, every other node at the mean of its neighbours: Tutte's
    embedding with uniform weights (the solution of the graph Laplacian's equations, which
    keeps a planar graph with a convex fixed outline free of folds). A free node with no edge to
    anything fixed, through any path, makes the system singular and raises `LinAlgError`."""
    out = np.zeros((count, 2))
    held = np.zeros(count, dtype=bool)
    for i, p in fixed.items():
        out[i] = p
        held[i] = True
    free = np.nonzero(~held)[0]
    if not len(free):
        return out
    slot = np.full(count, -1, dtype=np.int64)
    slot[free] = np.arange(len(free))
    lap = np.zeros((len(free), len(free)))
    rhs = np.zeros((len(free), 2))
    for a, b in np.asarray(edges, dtype=np.int64):
        for me, other in ((a, b), (b, a)):
            if held[me]:
                continue
            lap[slot[me], slot[me]] += 1.0
            if held[other]:
                rhs[slot[me]] += out[other]
            else:
                lap[slot[me], slot[other]] -= 1.0
    out[free] = np.linalg.solve(lap, rhs)
    return out


def convex_hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of (n, 2) points, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts)

    def half(seq):
        chain: list[tuple[float, float]] = []
        for p in seq:
            while len(chain) >= 2 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                       - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])
                                       ) <= 0.0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def hull_extents(uv: np.ndarray) -> tuple[float, float]:
    """(narrow, across) the extent of the points `uv` (n, 2) along their narrowest direction (the
    least width of the convex hull: `stretch`'s direction), and along the perpendicular to it.
    Both are 0 for a set with no area."""
    hull = convex_hull(np.asarray(uv, dtype=float))
    if len(hull) < 3:
        return 0.0, 0.0
    edge = np.roll(hull, -1, axis=0) - hull
    normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1) / np.linalg.norm(edge, axis=1)[:, None]
    extent = np.ptp(hull @ normal.T, axis=0)
    best = int(extent.argmin())
    along = np.array([normal[best, 1], -normal[best, 0]])
    return float(extent[best]), float(np.ptp(hull @ along))


def hull_frame(uv: np.ndarray) -> np.ndarray | None:
    """(2, 2) the rows `along` and `across` of the points' hull frame: `across` the narrowest
    direction (the least width of the convex hull, a hull edge's normal), `along` perpendicular
    to it. None for a set with no area."""
    hull = convex_hull(np.asarray(uv, dtype=float))
    if len(hull) < 3:
        return None
    edge = np.roll(hull, -1, axis=0) - hull
    normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1) / np.linalg.norm(edge, axis=1)[:, None]
    best = int(np.ptp(hull @ normal.T, axis=0).argmin())
    return np.array([[normal[best, 1], -normal[best, 0]], normal[best]])


def square(uv: np.ndarray, side: float) -> np.ndarray | None:
    """(n, 2) the points `uv` mapped so they are `side` along and `side` across their hull frame
    (`hull_frame`), about the middle of those extents; None for a set with no area.

    The map is affine (a scale along each of two perpendicular directions), so no triangle of the
    set folds over another or turns over: a laid island stays an island."""
    uv = np.asarray(uv, dtype=float)
    frame = hull_frame(uv)
    if frame is None:
        return None
    at = uv @ frame.T
    lo, hi = at.min(axis=0), at.max(axis=0)
    if (hi - lo <= 0.0).any():
        return None
    mid = (lo + hi) / 2.0
    return mid @ frame + ((at - mid) * (side / (hi - lo))) @ frame


def stretch(uv: np.ndarray, width: float) -> np.ndarray:
    """(n, 2) the points `uv` scaled across their narrowest direction until that extent is
    `width`, about their mean; the extent along the perpendicular is unchanged.

    The narrowest direction is the one with the least extent (the least width of the convex
    hull, which a hull edge's normal gives). A set already `width` or wider is returned as it is:
    this stretches and never squeezes. A set with no extent at all has no direction and is also
    returned as it is."""
    uv = np.asarray(uv, dtype=float)
    hull = convex_hull(uv)
    if len(hull) < 3:
        return uv.copy()
    edge = np.roll(hull, -1, axis=0) - hull
    normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1) / np.linalg.norm(edge, axis=1)[:, None]
    extent = np.ptp(hull @ normal.T, axis=0)
    best = int(extent.argmin())
    if extent[best] <= 0.0 or extent[best] >= width:
        return uv.copy()
    centre = uv.mean(axis=0)
    rel = uv - centre
    return centre + rel + np.outer(rel @ normal[best] * (width / extent[best] - 1.0), normal[best])


def unroll(points: np.ndarray, verts: np.ndarray, polygons: list[np.ndarray],
           cut: Collection[tuple[int, int]] = ()) -> np.ndarray | None:
    """Lay a region flat polygon by polygon, each at its true shape: (n, 2) for its `n` corners,
    or None when it cannot be laid.

    `verts` holds each corner's vertex (an index into `points`), `polygons` each polygon's corners
    in order (indices into `verts`, no vertex twice), and `cut` the edges (vertex pairs, low
    first) it opens along. Only the points `verts` names are read. The widest polygon is laid
    first, in its own plane; each next one is turned about an edge it shares with one already
    laid, the longest such edge first (where float32 corners leave a polygon a hair off its plane,
    a short edge's direction is the least exact). The turn is read from that edge in the two polygons' own
    planes, not from where its corners were laid: a corner's rounding over a short edge's length
    would turn each polygon by more than the one before it, and a flat sheet of 45,000 triangles
    with needles was laid folded. A corner two polygons share across an edge that is not cut is
    laid once. A polygon of no area is laid on its own line, and one turned about an edge of no
    length is not turned.

    None for two polygons that run an edge they share the same way, one wound against the other
    (each is laid by its own winding, so both would lie on one side of the edge, on top of each
    other, with no area negative), and for polygons that are not one piece joined over edges not
    cut (a corner would get no place).

    A region whose every inner vertex has angles that sum to a full turn (a flat face, a
    cylinder, a cone cut open) has no Gauss curvature, so it lies flat with no stretch whatever
    the shapes of its polygons (Gauss, Disquisitiones generales circa superficies curvas, 1827),
    and needs no solver for that. On any other region the last polygon round a vertex does not
    close and is laid stretched or folded: the caller judges the result."""
    parent = np.arange(len(verts))

    # edge -> (polygon, its corner at the low vertex, at the high one, whether it runs low to high)
    sides: dict[tuple[int, int], list[tuple[int, int, int, bool]]] = {}
    slot = np.zeros(len(verts), dtype=np.int64)  # each corner's place in its polygon
    for p, corners in enumerate(polygons):
        slot[corners] = np.arange(len(corners))
        for i, j in zip(corners, np.roll(corners, -1), strict=True):
            a, b = int(verts[i]), int(verts[j])
            sides.setdefault((min(a, b), max(a, b)), []).append(
                (p, int(i), int(j), True) if a < b else (p, int(j), int(i), False))
    # each polygon's neighbours: the edge, the neighbour, this polygon's corners on the edge and
    # the neighbour's
    joined: list[list[tuple]] = [[] for _ in polygons]
    for edge, users in sides.items():
        if len(users) == 2 and edge not in cut:
            (p, i, j, forward), (q, k, m, back) = users
            if forward == back:
                return None
            parent[root_of(parent, i)], parent[root_of(parent, j)] = root_of(parent, k), root_of(parent, m)
            joined[p].append((edge, q, (i, j), (k, m)))
            joined[q].append((edge, p, (k, m), (i, j)))
    at = np.array([root_of(parent, i) for i in range(len(verts))])
    points = np.asarray(points)[verts].astype(np.float64)  # by corner: the region's points only

    def unit(x: np.ndarray) -> np.ndarray:
        length = np.linalg.norm(x)
        return x / length if length > 0.0 else x

    def flat(corners: np.ndarray) -> np.ndarray:
        """The polygon's corners as complex numbers in its own plane, wound anticlockwise."""
        q = points[corners]
        q = q - q.mean(axis=0)
        normal = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
        e = np.roll(q, -1, axis=0) - q
        u = unit(e[int(np.argmax((e * e).sum(axis=1)))])
        return q @ u + 1j * (q @ unit(np.cross(normal, u)))

    laid = np.full(len(verts), np.nan, dtype=complex)  # by `at`
    done = np.zeros(len(polygons), dtype=bool)
    heap: list[tuple] = []  # (-length, polygon, edge, its direction as laid, polygon's corners)

    def lay(p: int, own: np.ndarray, turn: complex, about: complex, to: complex) -> None:
        corners = polygons[p]
        place = (own - about) * turn + to
        new = np.isnan(laid[at[corners]])
        laid[at[corners][new]] = place[new]
        done[p] = True
        for edge, q, (i, j), there in joined[p]:
            if not done[q]:
                length = float(np.linalg.norm(points[j] - points[i]))
                heapq.heappush(heap, (-length, q, edge, turn * (own[slot[j]] - own[slot[i]]),
                                      there))

    first = max(range(len(polygons)),
                key=lambda p: float(np.ptp(points[polygons[p]], axis=0).max()))
    lay(first, flat(polygons[first]), 1.0, 0.0, 0.0)
    while heap:
        _, p, _, heading, (i, j) = heapq.heappop(heap)
        if done[p]:
            continue
        own = flat(polygons[p])
        u, v = own[slot[i]], own[slot[j]]
        turn = heading * np.conj(v - u)  # 0 when the edge has no length
        lay(p, own, turn / abs(turn) if turn else 1.0, (u + v) / 2,
            (laid[at[i]] + laid[at[j]]) / 2)
    if not done.all():
        return None
    out = laid[at]
    return np.stack([out.real, out.imag], axis=1)


def merge_collinear(segs: list, tol: float) -> list:
    """Join segments that lie on one line (within `tol`) and touch or overlap into one, so a long
    straight outline made of many cells is one segment. Each segment takes the first later one it
    can join, then looks again from the start with its new ends."""
    segs = [(np.array(p, float), np.array(q, float)) for p, q in segs
            if np.linalg.norm(np.array(q) - np.array(p)) > tol]
    if not segs:
        return []
    starts, ends = (np.array(side) for side in zip(*segs, strict=True))
    open_ = np.ones(len(segs), dtype=bool)  # False once a segment is part of an earlier one
    # The array test only leaves out what is clearly off the line: its products round otherwise
    # than those of `joined`, which decides.
    wide = tol * (1.0 + 1e-6) + 1e-12 * float(max(np.abs(starts).max(), np.abs(ends).max()))

    def off(x, p, d):
        return np.linalg.norm((x - p) - ((x - p) @ d) * d)

    def joined(i, j):
        """Segment i grown to take in segment j, or None when they are not one."""
        p, r, s = starts[i], starts[j], ends[j]
        d = ends[i] - p
        length = np.linalg.norm(d)
        d = d / length
        if off(r, p, d) > tol or off(s, p, d) > tol:
            return None
        tr, ts = sorted(((r - p) @ d, (s - p) @ d))
        if tr > length + tol or ts < -tol:
            return None  # on the line but apart
        return p + min(0.0, tr) * d, p + max(length, ts) * d

    for i in range(len(segs)):
        while open_[i]:
            d = ends[i] - starts[i]
            d = d / np.linalg.norm(d)
            later = np.nonzero(open_[i + 1:])[0] + i + 1
            near = np.ones(len(later), dtype=bool)
            for side in (starts, ends):
                x = side[later] - starts[i]
                near &= np.linalg.norm(x - (x @ d)[:, None] * d, axis=1) <= wide
            for j in later[near]:
                grown = joined(i, j)
                if grown is not None:
                    starts[i], ends[i] = grown
                    open_[j] = False
                    break
            else:
                break
    return [(p, q) for p, q in zip(starts[open_], ends[open_], strict=True)]
