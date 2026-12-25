"""The bake's strip layout: a thin lightmap island is laid as a straight strip.

`seam-jump` reads the light on both sides of an edge two islands share, with 4 bilinear taps that
must lie inside the island (`seam_jump.least_readable_width`). An island narrower than that has
no tap inside it, so its seams cannot be read. The 6 mm side of a panel is such an island: at the
usual density it is a tenth of a texel wide. `lay_strips` re-lays every thin island as a strip
`strips.strip_texels()` shipped texels wide. The pure maths is in `model_kit.core.strips`; this
module walks the meshes. It imports nothing from `bake_render`, which runs `main` when imported;
`unwrap` passes it what it needs, after the islands are scaled to the density and before they are
packed. Units: the pixels of `unwrap`, at twice the shipped size (the narrow side is `2 * texels`).

An island is the seen polygons of one stand-in joined through edges whose two ends have the same
lightmap UV on both sides. Which islands are thin: the mean width `2 A / P` is the first, cheap
test: for a convex island the largest inscribed circle's diameter is at least the mean width
(2r >= 2A/P), so an island whose mean width is above the strip width cannot be thin. The screen
is looser than that: it leaves out only an island whose mean width is twice the strip width or
more, and passes every other island on. An island is thin when twice the largest inscribed
circle's radius is under the strip width. That is the width a tap needs, and it holds for a ring
(whose mean width a hole would skew).

How a thin island is laid, in order:

    band        the island is a disk (one boundary loop, Euler characteristic 1) whose outline has
                4 corners, found by rounding each outline node's turn (pi less the sum of the
                island's own 3D corner angles there) to a multiple of 90 degrees; a reflex turn
                cancels the nearest convex corner. The 4 corners split the outline into two long
                sides and two ends. `strips.lay_band` puts side A on y = 0 and side B on y = W,
                each point at its share of its own side's length, along a length that is the mean
                of the two sides' lengths times the density; the nodes inside are solved by
                `strips.relax`. W is the strip width, or the island's true width when that is
                wider. A band is refused (and the island goes on to the stretch rule) when its sides
                are shorter than its ends, shorter than the strip width, twisted (the two sides do
                not start from the same end), solved with no way to hold a free node, or when a
                polygon comes out folded.
    stretched   an island that is no band is scaled across its narrowest direction until its
                inscribed width reaches the strip width (`strips.stretch`, the target found in a bracket
                that closes on the strip width). Its length is not changed.
    widened     an island that no stretch within its bound (its own length plus the strip
                width) widens enough: laid on a square of side its length plus the strip width
                in its hull's frame (`strips.square`), an affine map, so it neither folds nor
                grows past the bound. A speck with no width beyond the float noise of its own
                corners (`flat_island`) is laid as one point instead, as an unseen polygon is,
                and takes no light.
    not laid    an island with more than two boundary loops (a frame with holes), a ring that did
                not open, an island with no area or no outline, and a thin island that no stretch
                widens and whose hull is no narrower than the strip (a thin cross), or that has
                no area in the light map's plane. Each is left as the unwrap made it, its lengths
                unchanged, and named, with its part, in the report. (`strips.stretch` returns a
                set whose points lie on one line unchanged; such an island has no area, so it is
                here and never reaches `stretch`.)

A ring (two boundary loops) is cut open here, along the shortest 3D path between its loops
(`ring_cut`), and laid as a band. The unwrap's own tube cut does not serve: it runs on a flat ring
too, but a flat ring unfolds to itself, so both sides of the cut land on one place in the
lightmap and the island reaches this module with its two loops (the washer fixture: 64 polygons,
one cut edge, 2 loops).

No polygon is flattened to a line. A side that curves has ear triangles, three neighbours on one
side; laid straight they would lie on one line and take no area. Each inner node of a side is
therefore bent into a parabola `BOW_PX` high (`bow_chain`), so no three nodes of a side are on one
line, on the side the side's own turns bulge to, so each ear keeps the orientation it has in 3D. A band
whose bowed layout folds (a side that turns both ways, so one bow suits only some of its ears) is
no band: it goes on to the stretch rule, and is never laid with ears on a line.
(Moving each node by its own height above its neighbours' chord would not do: on an even curve all
the heights are equal, the nodes move together, and stay on one line.)

Choices the maths leaves open: a node's identity is its corner's connection through shared edges,
not its position; the strip's length is the mean of its two sides' lengths (a bent strip's outer
side is longer than its inner, and a rectangle has one length); an island that the two width
measures disagree on follows the inscribed width.
"""

import heapq
import math

import numpy as np

from model_kit.core import strips
from model_kit.core.checks import seam_jump

THICK_GRID = 8  # points of `thickness`' grid across an island's mean width
THICK_POINTS = 4e5  # the most grid points `thickness` tries; the step grows until it fits
THICK_CHUNK = 4000  # grid points `thickness` tests at a time
THICK_EXACT = 1e-9  # the pattern search's last step as a share of the grid's, and the least gain
# Pixels at the doubled size: `seam-jump`'s own tolerance for two corners being one place
# (`SAME_UV`, in shipped texels).
SAME_PX = 2.0 * seam_jump.SAME_UV
# The height of the parabola `bow_chain` bends a side into: no corner a seam read pairs moves far
# enough to stop being the same place.
BOW_PX = SAME_PX


def components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(count,) a label for each of `count` items, equal exactly when two items are joined through
    the pairs `a[i] - b[i]` (hooking and pointer jumping)."""
    label = np.arange(count)
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    while len(a):
        la, lb = label[a], label[b]
        if (la == lb).all():
            break
        low = np.minimum(la, lb)
        np.minimum.at(label, la, low)
        np.minimum.at(label, lb, low)
        while True:
            jumped = label[label]
            if (jumped == label).all():
                break
            label = jumped
    return label


def signed_area(q: np.ndarray) -> float:
    """The shoelace area of the polygon `q` (n, 2), signed (counter-clockwise is positive)."""
    return 0.5 * (float(np.dot(q[:, 0], np.roll(q[:, 1], -1)))
                  - float(np.dot(q[:, 1], np.roll(q[:, 0], -1))))


def clearance(q: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """(n,) how far each point of `q` (n, 2) is from the nearest outline segment
    `seg_a[i] - seg_b[i]`, or -1 for a point outside the region the segments bound (even-odd
    rule, so holes count)."""
    x, y = q[:, 0:1], q[:, 1:2]
    crosses = (seg_a[None, :, 1] > y) != (seg_b[None, :, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = (seg_b[None, :, 0] - seg_a[None, :, 0]) * (y - seg_a[None, :, 1]) / (
            seg_b[None, :, 1] - seg_a[None, :, 1]) + seg_a[None, :, 0]
    inside = ((crosses & (x < at)).sum(axis=1) % 2) == 1
    out = np.full(len(q), -1.0)
    x, y = x[inside], y[inside]  # only a point inside has a distance to read
    if not len(x):
        return out
    ex, ey = seg_b[:, 0] - seg_a[:, 0], seg_b[:, 1] - seg_a[:, 1]
    dx, dy = x - seg_a[None, :, 0], y - seg_a[None, :, 1]
    t = np.clip((dx * ex + dy * ey) / np.maximum(ex ** 2 + ey ** 2, 1e-30), 0.0, 1.0)
    dx -= t * ex
    dy -= t * ey
    out[inside] = np.sqrt((dx * dx + dy * dy).min(axis=1))
    return out


def thickness(seg_a: np.ndarray, seg_b: np.ndarray, mean_w: float) -> float:
    """Twice the radius of the largest circle inside the region the outline segments
    `seg_a[i] - seg_b[i]` (m, 2) bound (even-odd rule, so holes count). The best point of a grid
    of step `mean_w / THICK_GRID` (the step grows until the grid has at most `THICK_POINTS`
    points) is then moved by pattern search, halving its step until it is under `THICK_EXACT` of
    the grid's, so the answer follows the region continuously and does not jump with where the grid
    falls. 0 for a region with no grid point inside it."""
    lo = np.minimum(seg_a, seg_b).min(axis=0)
    hi = np.maximum(seg_a, seg_b).max(axis=0)
    step = max(mean_w / THICK_GRID, 1e-6)
    while ((hi - lo) / step + 1).prod() > THICK_POINTS:
        step *= 1.5
    xs = np.arange(lo[0] + step / 2, hi[0], step)
    ys = np.arange(lo[1] + step / 2, hi[1], step)
    if not len(xs) or not len(ys):
        return 0.0
    gx, gy = np.meshgrid(xs, ys)
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    best, at = 0.0, None
    for i in range(0, len(grid), THICK_CHUNK):
        near = clearance(grid[i:i + THICK_CHUNK], seg_a, seg_b)
        k = int(near.argmax())
        if near[k] > best:
            best, at = float(near[k]), grid[i + k]
    if at is None:
        return 0.0
    moves = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])
    while step > THICK_EXACT * max(mean_w / THICK_GRID, 1e-6):
        around = clearance(at + step * moves, seg_a, seg_b)
        k = int(around.argmax())
        if around[k] > best * (1.0 + THICK_EXACT):  # a move along a ridge gains nothing
            best, at = float(around[k]), at + step * moves[k]
        else:
            step /= 2.0
    return 2.0 * best


class Mesh:
    """What `lay_strips` reads of one stand-in: its corners in world space, each loop's vertex and
    polygon, and the loops after and before it round its polygon."""

    def __init__(self, stand, loop_poly: np.ndarray):
        me = stand.data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        world = np.array(stand.matrix_world)
        local = co.reshape(-1, 3)
        self.co = local @ world[:3, :3].T + world[:3, 3]
        # each corner's float noise line (`strips.noise_height`), from its coordinates as the mesh
        # stores them, carried into world units by the transform's largest stretch
        self.noise = strips.noise_height(np.abs(local).max(axis=1)) * float(
            np.linalg.norm(world[:3, :3], 2))
        self.verts = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", self.verts)
        self.poly = loop_poly
        self.count = np.bincount(loop_poly, minlength=len(me.polygons))
        self.start = np.cumsum(self.count) - self.count
        loops = np.arange(len(self.verts))
        self.after = loops + 1
        self.before = loops - 1
        last = self.start + self.count - 1
        self.after[last] = self.start
        self.before[self.start] = last


def joined_edges(mesh: Mesh, loops: np.ndarray, px: np.ndarray) -> tuple:
    """The edges of the seen `loops` that the lightmap UV runs on across: an edge two polygons
    share, with the same UV at both its ends on both sides (to `SAME_PX`). An edge with one side,
    three or more, or two sides that differ in UV, is not joined (an island's outline).

    Returns (joined, one, two, corners): `joined` (L,) is true for the loops of joined edges; `one`
    and `two` (m,) are the two loops of each joined edge; `corners` (m, 2, 2) pair, for each joined
    edge, the loops that are one corner of the island, as the edge's two sides see it (at the
    edge's lower vertex, then its higher)."""
    va, vb = mesh.verts[loops], mesh.verts[mesh.after[loops]]
    key = np.minimum(va, vb) * (len(mesh.co) + 1) + np.maximum(va, vb)
    order = np.argsort(key, kind="stable")
    _, first, counts = np.unique(key[order], return_index=True, return_counts=True)
    first = first[(counts == 2) & (va[order[first]] != vb[order[first]])]
    one, two = loops[order[first]], loops[order[first + 1]]
    ends = []
    for edge_loop in (one, two):
        low = mesh.verts[edge_loop] < mesh.verts[mesh.after[edge_loop]]
        ends.append((np.where(low, edge_loop, mesh.after[edge_loop]),
                     np.where(low, mesh.after[edge_loop], edge_loop)))
    same = ((np.abs(px[ends[0][0]] - px[ends[1][0]]).max(axis=1) < SAME_PX)
            & (np.abs(px[ends[0][1]] - px[ends[1][1]]).max(axis=1) < SAME_PX))
    joined = np.zeros(len(mesh.verts), dtype=bool)
    joined[one[same]] = True
    joined[two[same]] = True
    corners = np.stack([np.stack([ends[0][k][same], ends[1][k][same]], axis=1) for k in (0, 1)],
                       axis=1)
    return joined, one[same], two[same], corners


def find_islands(mesh: Mesh, seen: np.ndarray, px: np.ndarray, width: float) -> tuple:
    """The islands of the seen polygons that may be thin, and the ones with no outline or area.

    Returns (candidates, empty): `candidates` is a list of polygon-index arrays, one per island
    whose mean width `2 A / P` is under twice `width` (a convex island at or over that is wide: its
    inscribed width is at least its mean width); `empty` is a list of polygon counts, one per
    island with no area or no outline."""
    seen_loops = np.nonzero(seen[mesh.poly])[0]
    joined, one, two, _ = joined_edges(mesh, seen_loops, px)
    polygons = components(len(mesh.count), mesh.poly[one], mesh.poly[two])
    cross = px[:, 0] * px[mesh.after, 1] - px[:, 1] * px[mesh.after, 0]
    per_poly = np.abs(0.5 * np.add.reduceat(cross, mesh.start))
    seen_polys = np.nonzero(seen)[0]
    label = polygons[seen_polys]
    area = np.bincount(label, per_poly[seen_polys], minlength=len(mesh.count))
    outline = seen_loops[~joined[seen_loops]]
    reach = np.linalg.norm(px[mesh.after[outline]] - px[outline], axis=1)
    perimeter = np.bincount(polygons[mesh.poly[outline]], reach, minlength=len(mesh.count))
    roots = np.unique(label)
    flat = (area[roots] <= 0.0) | (perimeter[roots] <= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = 2.0 * area[roots] / perimeter[roots]
    order = np.argsort(label, kind="stable")
    grouped = np.split(seen_polys[order], np.nonzero(np.diff(label[order]))[0] + 1)
    members = dict(zip(roots.tolist(), grouped, strict=True))
    thin = roots[~flat & (mean < 2.0 * width)]
    return [members[r] for r in thin.tolist()], [len(members[r]) for r in roots[flat].tolist()]


def lay_strips(targets: list, stand: dict, pixels: dict, loop_polys: dict,
               texels: float) -> dict[str, dict]:
    """Re-lay each thin island of each target as a strip `texels` shipped texels wide.

    `targets` are (object, seen flags, pixels per unit) as `unwrap` builds them; `stand` maps an
    object's name to its stand-in (the mesh whose loops are the object's, with the lightmap UV
    the islands were made on); `pixels` maps it to its loops' UV in pixels at twice the shipped
    size, rewritten in place for each island laid; `loop_polys` maps it to each loop's polygon.
    Returns, per object name, `{"bands": n, "stretched": n, "widened": n, "flat": n, "not_laid":
    [what]}`."""
    width = 2.0 * texels
    out = {}
    for ob, flags, ppu in targets:
        report = {"bands": 0, "stretched": 0, "widened": 0, "flat": 0, "not_laid": []}
        out[ob.name] = report
        mesh = Mesh(stand[ob.name], loop_polys[ob.name])
        px = pixels[ob.name]
        candidates, empty = find_islands(mesh, flags, px, width)
        report["not_laid"] += [f"{ob.name}: an island of {n} polygons has no area or no outline"
                               for n in empty]
        for polys in candidates:
            kind, why = lay_island(mesh, np.sort(polys), px, ppu, width)
            if kind == "not laid":
                report["not_laid"].append(f"{ob.name}: an island of {len(polys)} polygons {why}")
            elif kind != "wide":
                report[kind] += 1
    return out


def outline_cycles(first: np.ndarray, last: np.ndarray) -> list[list[int]] | None:
    """The closed loops that the directed outline edges `first[i] -> last[i]` form, each a list of
    nodes in order; None when a node starts two edges (a pinched outline) or an edge leads nowhere."""
    nxt = {}
    for a, b in zip(first.tolist(), last.tolist(), strict=True):
        if a in nxt:
            return None
        nxt[a] = b
    todo = set(nxt)
    cycles = []
    while todo:
        start = todo.pop()
        cycle = [start]
        at = nxt[start]
        while at != start:
            if at not in todo:
                return None
            todo.discard(at)
            cycle.append(at)
            at = nxt[at]
        cycles.append(cycle)
    return cycles


class Island:
    """One island's nodes and edges. A node is a corner of the island: the loops that meet at one
    point through the edges `corners` pair (the joined edges the UV runs on across). `slot` gives
    each loop (of `loops`, in order) its node, `uv` and `vert` give each node's pixels and mesh
    vertex, `edges` are the unique node pairs, and `first` and `last` are the directed outline
    edges: the loops whose edge is not in `joined`."""

    def __init__(self, mesh: Mesh, loops: np.ndarray, px: np.ndarray, joined: np.ndarray,
                 corners: np.ndarray):
        corners = corners.reshape(-1, 2)
        node = components(len(loops), np.searchsorted(loops, corners[:, 0]),
                          np.searchsorted(loops, corners[:, 1]))
        labels, self.slot = np.unique(node, return_inverse=True)
        self.size = len(labels)
        self.vert = np.zeros(self.size, dtype=np.int64)
        self.vert[self.slot] = mesh.verts[loops]
        self.uv = np.zeros((self.size, 2))
        self.uv[self.slot] = px[loops]
        self.next_slot = self.slot[np.searchsorted(loops, mesh.after[loops])]
        edges = np.unique(np.sort(np.stack([self.slot, self.next_slot], axis=1), axis=1), axis=0)
        self.edges = edges[edges[:, 0] != edges[:, 1]]
        out = ~joined[loops]
        self.first, self.last = self.slot[out], self.next_slot[out]


def ring_cut(mesh: Mesh, island: Island, loops: np.ndarray, one: np.ndarray, two: np.ndarray,
             cycles: list[list[int]]) -> np.ndarray | None:
    """Which joined edges (indices into `one` and `two`) to cut to open a ring: the shortest path,
    in 3D, along joined edges from the nodes of one outline loop to the nodes of the other. None
    when no path joins them."""
    here = np.searchsorted(loops, one)
    ends = np.stack([island.slot[here], island.next_slot[here]], axis=1)
    reach: dict[int, list[tuple[int, float, int]]] = {}
    for i, (a, b) in enumerate(ends.tolist()):
        gap = float(np.linalg.norm(mesh.co[island.vert[a]] - mesh.co[island.vert[b]]))
        reach.setdefault(a, []).append((b, gap, i))
        reach.setdefault(b, []).append((a, gap, i))
    goal = set(cycles[1])
    best = {n: 0.0 for n in cycles[0]}
    back: dict[int, tuple[int, int]] = {}
    heap = [(0.0, n) for n in cycles[0]]
    heapq.heapify(heap)
    while heap:
        dist, at = heapq.heappop(heap)
        if dist > best[at]:
            continue
        if at in goal:
            path = []
            while at in back:
                at, edge = back[at]
                path.append(edge)
            return np.array(path, dtype=np.int64)
        for to, gap, edge in reach.get(at, ()):
            if to not in best or dist + gap < best[to]:
                best[to] = dist + gap
                back[to] = (at, edge)
                heapq.heappush(heap, (dist + gap, to))
    return None


def lay_island(mesh: Mesh, polys: np.ndarray, px: np.ndarray, ppu: float,
               width: float) -> tuple[str, str]:
    """Lay one island if it is thin, writing its loops' UV into `px`. Returns (kind, why): kind is
    "bands", "stretched", "widened", "flat" or "not laid" (then `why` says what is wrong), or
    "wide" for an island that is not thin and is left as it is.

    An island with two outline loops is a ring (a washer's face). The unwrap's tube cut runs on a
    flat ring too, but a flat ring unfolds to itself, so both sides of the cut land on one place and
    the island arrives with its two loops: it is cut open here, along the shortest path between its
    loops (`ring_cut`), and laid as a band. More than two loops (a frame with holes) is not laid.
    A thin island that is no band is stretched, widened or not laid: see
    `stretch_island`. A not laid island's pixels are not touched."""
    loops = np.concatenate([np.arange(mesh.start[p], mesh.start[p] + mesh.count[p])
                            for p in polys])
    joined, one, two, corners = joined_edges(mesh, loops, px)
    island = Island(mesh, loops, px, joined, corners)
    seg_a, seg_b = island.uv[island.first], island.uv[island.last]
    area = sum(abs(signed_area(px[mesh.start[p]:mesh.start[p] + mesh.count[p]])) for p in polys)
    mean = 2.0 * area / float(np.linalg.norm(seg_b - seg_a, axis=1).sum())
    thick = thickness(seg_a, seg_b, mean)
    if thick >= width:
        return "wide", ""
    cycles = outline_cycles(island.first, island.last)
    if cycles is not None and len(cycles) > 2:
        return "not laid", f"has {len(cycles)} boundary loops"
    if cycles is not None and len(cycles) == 2:
        cut = ring_cut(mesh, island, loops, one, two, cycles)
        if cut is None:
            return "not laid", "is a ring with no path across it to cut"
        keep = np.setdiff1d(np.arange(len(one)), cut)
        opened = joined.copy()
        opened[one[cut]] = opened[two[cut]] = False
        island = Island(mesh, loops, px, opened, corners[keep])
        cycles = outline_cycles(island.first, island.last)
        if cycles is None or len(cycles) != 1:
            return "not laid", "is a ring that did not open when cut"
    new = None
    if cycles is not None and island.size - len(island.edges) + len(polys) == 1 and len(
            cycles[0]) >= 4:
        new = lay_as_band(mesh, polys, loops, island, cycles[0], ppu, width)
    kind = "bands"
    if new is None:
        new, kind = stretch_island(island.uv, width, thick, mean, island.first, island.last,
                                   flat=flat_island(mesh, polys, island))
        if new is None:  # `kind` then says how big the island's hull is
            return "not laid", f"is thin, is no band, and cannot be widened (its hull is {kind})"
    px[loops] = (new - new.mean(axis=0) + island.uv.mean(axis=0))[island.slot]
    return kind, ""


def flat_island(mesh: Mesh, polys: np.ndarray, island: Island) -> bool:
    """Whether the island has no width beyond the float noise of its own corners: four times its
    3D area over its 3D outline length, which bounds its inscribed width (and is that width for a
    triangle), is at most the largest `noise_height` line of its corners. It is measured in 3D,
    not in the unwrap's pixels, because the lightmap UV carries float noise of its own."""
    area = 0.0
    for p in polys:
        q = mesh.co[mesh.verts[mesh.start[p]:mesh.start[p] + mesh.count[p]]]
        area += 0.5 * float(np.linalg.norm(np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)))
    outline = float(np.linalg.norm(mesh.co[island.vert[island.last]]
                                   - mesh.co[island.vert[island.first]], axis=1).sum())
    if outline <= 0.0:
        return True
    return 4.0 * area / outline <= float(mesh.noise[island.vert].max())


def stretch_island(uv: np.ndarray, width: float, thick: float, mean: float, first: np.ndarray,
                   last: np.ndarray, flat: bool = False) -> tuple[np.ndarray | None, str]:
    """(uv, kind) the island's nodes `uv` stretched across their narrowest direction until the
    inscribed width (`thickness`) reaches `width`: "stretched", laid at the least target known to
    reach it.

    The bound. No island is laid longer, in any direction, than its own length at the density
    (the long extent of its convex hull, `L`) plus the strip `width`. The stretch may try a target
    past `L + width` to bracket the width, but lays the island only at a target within it, so a
    stretch that was within the bound lands where it always did. An island that no such target widens enough (a speck, a thin triangle far
    shorter than the strip, a long curve whose band folded) is laid on a square of side
    `L + width` in its hull's frame (`strips.square`): "widened", when its hull is narrower than
    `width` (a hull wide already, as a thin cross's, gains no width from a square, and the island
    is named: (None, the hull's size)). The map is affine, so the island neither folds nor
    overlaps itself, and the square is the bound itself. For a triangle the side gives a width
    that follows from the geometry: a triangle's least width is its height over its longest
    edge, whose ends are the extremes along the hull frame, so on the square that edge spans the
    side and every height is at least side / sqrt(2). `seam-jump` reads an edge whose island holds
    its least readable width beyond it (half of `width` in shipped texels, `width` here on the
    doubled grid), so every edge of a laid triangle is read when `L` is at least
    (sqrt(2) - 1) of `width`; a shorter one is laid at the bound and its unread edges are named
    by the check. A rule that scaled the island whole by `width` over its inscribed width grew a
    thin triangle along its length too: one 20.9 by 0.8 mm at 64 texels per metre was laid 1630
    by 1092 px and doubled its light map's side. A set with no area in the light map's plane has
    no frame: (None, why).

    A speck that is `flat` (`flat_island`: no width beyond the float noise of its corners) is laid
    as one point ("flat"), as an unseen polygon is: it takes no room and no texel of light. A
    surface of no area draws no pixel on screen, so no light of it is ever seen; the checks read
    a triangle whose lightmap corners are one point as unseen."""
    # The width reached (`thickness`) rises with the target and levels off: for a thin triangle it
    # tends to the island's length, never past it. A try in proportion to the width reached stops
    # short on such a curve, and a secant can jump when two tries read nearly the same. So the
    # target is held in a bracket: `short` (a target known to fall under the width) and `enough`
    # (one known to reach it), and no try falls outside the two. Until `enough` exists the target
    # doubles. The factor does not change which islands are stretched (swept over 222 thin
    # triangles, factors 1.5, 2, 3 and 4 gave the same kind for each) but the final width moves
    # with it, inside the noise of `thickness` (about 1% at its grid): the bisection closes on the
    # first bracket the noise allows, and the factor sets which that is (the overshoot differed by
    # more than 0.1% on 11 to 36 of them). The island is laid at `enough`, the least target known
    # to reach.
    # Every pass ends the loop or makes progress: before `enough` exists a pass either breaks (the
    # read did not rise by `tol`) or doubles the target, and the read is under `across`, so only
    # finitely many passes can each add `tol` of the read; after, a pass either returns or halves
    # the bracket, which ends at 2 `tol` of the width. A read or a target that is not finite ends
    # the loop as a stall does, so a NaN cannot keep it going.
    tol = 1e-3
    low, high = width * (1.0 - tol), width * (1.0 + tol)
    narrow, across = strips.hull_extents(uv)
    bound = across + width  # the island's own length at the density plus the strip
    short = enough = None
    target = width
    while across >= low and np.isfinite(target):  # a hull extent bounds the inscribed width
        more = strips.stretch(uv, target)
        reached = thickness(more[first], more[last], mean)
        if not np.isfinite(reached):
            break
        if reached >= low:
            enough = (target, more)
            if reached <= high or short is None:  # in the tolerance, or no target is smaller
                if target <= bound:
                    return more, "stretched"
                break  # it reaches only past the bound
        else:
            # Widening no longer widens: the island is out of reach. This ends the doubling,
            # because the width reached is under `across` and each try must add `tol` of itself.
            if enough is None and short is not None and reached <= short[1] * (1.0 + tol):
                break
            short = (target, reached)
        if enough is None:
            target *= 2.0
        elif enough[0] - short[0] <= 2.0 * tol * width:
            # The bracket is as narrow as the tolerance tells apart. This ends the bisection: it
            # halves each try. The width reached grows no faster than the target, so `enough` is
            # then no more than `tol` over the width.
            if enough[0] <= bound:
                return enough[1], "stretched"
            break  # it reaches only past the bound
        else:
            target = 0.5 * (short[0] + enough[0])
    if flat:
        return np.repeat(uv.mean(axis=0)[None], len(uv), axis=0), "flat"
    if narrow >= width:  # its hull is wide already: a square widens no arm of it
        return None, f"{narrow:.1f} by {across:.1f} px, the strip {width:.1f}"
    laid = strips.square(uv, bound)
    if laid is None:
        return None, f"{narrow:.1f} by {across:.1f} px, with no area in the light map's plane"
    return laid, "widened"


def find_corners(turn: np.ndarray, points: np.ndarray) -> list[int]:
    """The 4 outline positions (sorted, one twice for a pointed end) where the outline turns.

    Each node counts `round(turn / 90 degrees)` corners, 0, 1 or 2 (a pointed end counts 2). A
    reflex node (a negative count, a bend's inside) cancels the convex corner nearest it in 3D (the
    same bend's outside, across the band's width). When the counts sum to 4 they are the corners;
    otherwise the 4 nodes that turn most."""
    mult = np.clip(np.round(turn / (np.pi / 2)), -2, 2).astype(int)
    for i in np.nonzero(mult < 0)[0]:
        while mult[i] < 0:
            convex = np.nonzero(mult > 0)[0]
            if not len(convex):
                break
            near = convex[np.argmin(np.linalg.norm(points[convex] - points[i], axis=1))]
            mult[near] -= 1
            mult[i] += 1
    mult = np.maximum(mult, 0)
    if mult.sum() == 4:
        return sorted(i for i in range(len(turn)) for _ in range(mult[i]))
    return sorted(np.argsort(-turn)[:4].tolist())


def lay_as_band(mesh: Mesh, polys: np.ndarray, loops: np.ndarray, island: Island,
                cycle: list[int], ppu: float, width: float) -> np.ndarray | None:
    """(size, 2) the island's nodes laid as a band, or None when it is no band (see the module
    docstring). `cycle` is the outline's nodes in order, the island on the left of its
    direction."""
    slot, next_slot, edges, size = island.slot, island.next_slot, island.edges, island.size
    where = mesh.co[island.vert]
    here = mesh.co[mesh.verts[loops]]
    ahead = mesh.co[mesh.verts[mesh.after[loops]]]
    behind = mesh.co[mesh.verts[mesh.before[loops]]]
    owner = np.searchsorted(polys, mesh.poly[loops])
    area_vec = np.zeros((len(polys), 3))
    np.add.at(area_vec, owner, np.cross(here, ahead))
    reach = np.linalg.norm(area_vec, axis=1)
    if (reach <= 0.0).any():
        return None
    normal = area_vec / reach[:, None]
    area3 = float(reach.sum() / 2.0)
    side_in, side_out = ahead - here, behind - here
    angle = np.arctan2(np.einsum("ij,ij->i", np.cross(side_in, side_out), normal[owner]),
                       np.einsum("ij,ij->i", side_in, side_out)) % (2.0 * np.pi)
    turn = np.pi - np.bincount(slot, angle, minlength=size)[cycle]
    corners = find_corners(turn, where[cycle])
    chains = []
    for k in range(4):
        i0, i1 = corners[k], corners[(k + 1) % 4]
        chains.append([cycle[(i0 + s) % len(cycle)] for s in range((i1 - i0) % len(cycle) + 1)])

    def length(chain: list[int]) -> float:
        return float(np.linalg.norm(np.diff(where[chain], axis=0), axis=1).sum())

    lens = [length(c) for c in chains]
    if lens[0] + lens[2] > lens[1] + lens[3]:
        chains, lens = chains[1:] + chains[:1], lens[1:] + lens[:1]
    end_one, side_a, end_two, side_b_cycle = chains
    side_b = side_b_cycle[::-1]  # end one's two corners are side b's first and side a's first
    long_a, long_b = lens[1], lens[3]
    if len(side_a) < 2 or len(side_b) < 2 or min(long_a, long_b) < max(lens[0], lens[2]):
        return None
    if min(long_a, long_b) * ppu < width:
        return None
    a0, a1, b0, b1 = where[side_a[0]], where[side_a[-1]], where[side_b[0]], where[side_b[-1]]
    if (np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1)
            > np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0)):
        return None  # twisted: the sides start from opposite ends
    mean_side = (long_a + long_b) / 2.0
    strip_w = max(width, area3 / mean_side * ppu)
    span = mean_side * ppu
    flat = np.full((size, 2), np.nan)
    flat[side_a], flat[side_b] = strips.lay_band(where[side_a], where[side_b], span, strip_w)
    for chain, x in ((end_one, 0.0), (end_two, span)):
        if len(chain) == 1:
            flat[chain[0]] = (x, strip_w / 2.0)  # a pointed end: its tip in the end's middle
            continue
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(where[chain], axis=0),
                                                                axis=1))])
        share = along / along[-1] if along[-1] > 0.0 else np.zeros(len(chain))
        start, stop = flat[chain[0]].copy(), flat[chain[-1]].copy()
        flat[chain[1:-1]] = start + (stop - start) * share[1:-1, None]
    # the chains follow the outline's direction, so the laid outline has the island's winding
    if np.isnan(flat[cycle]).any() or signed_area(flat[cycle]) <= 0.0:
        return None
    turn_at = dict(zip(cycle, turn.tolist(), strict=True))
    laid = flat.copy()
    for chain in (side_a, end_two, side_b_cycle, end_one):
        bow_chain(laid, flat, chain, turn_at)
    fixed = {n: laid[n] for n in cycle}
    try:
        laid = strips.relax(size, edges, fixed)
    except np.linalg.LinAlgError:
        return None
    # polygons: each loop's node, signed area per polygon, all positive in the island's winding
    cross = laid[slot, 0] * laid[next_slot, 1] - laid[slot, 1] * laid[next_slot, 0]
    signed = 0.5 * np.add.reduceat(cross, np.cumsum(mesh.count[polys]) - mesh.count[polys])
    if (signed < -1e-9 * strip_w * span).any():
        return None  # a polygon folded: no band (laid flat, its ear triangles would be lines)
    return laid


def bow_chain(laid: np.ndarray, flat: np.ndarray, chain: list[int],
              turn_at: dict[int, float]) -> None:
    """Bend a laid chain (in outline order) into a shallow parabola, in `laid`, so no three of its
    nodes are on one line: `BOW_PX` high in the middle, none at the ends. The nodes' places along
    the chain are read from `flat`, where none has moved. The bow goes outward (to the right of the
    outline's direction, which keeps the island on its left) when the chain's own turns add up to a
    convex side, and inward when they add up to a concave one, so the ear triangles keep the
    orientation they have in 3D."""
    if len(chain) < 3:
        return
    start, stop = flat[chain[0]], flat[chain[-1]]
    line = stop - start
    run = float(line @ line)
    if run <= 0.0:
        return
    outward = np.array([line[1], -line[0]]) / math.sqrt(run)
    sign = 1.0 if sum(turn_at[n] for n in chain[1:-1]) >= 0.0 else -1.0
    for n in chain[1:-1]:
        along = float((flat[n] - start) @ line) / run
        laid[n] = flat[n] + sign * BOW_PX * 4.0 * along * (1.0 - along) * outward
