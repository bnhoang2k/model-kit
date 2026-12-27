"""Whether two parts are in contact, and how deep they share space: the one home of that reading.

Not a check. The checks that ask read it here and keep only what they compare it with.

A round part is built from flat facets, and each facet lies off the curve it stands for by up to
its sagitta. The mesh does not say whether a wall of twelve facets is a coarse cylinder or a prism,
so the caller chooses which it takes the facets for, by the function it calls:

- **For the curve: `measure`** (crossings, take-apart). They look for a part sunk past half its
  thickness, a limit far over the facets' own error, so two surfaces that cross by no more than
  that error are let go as contact.
- **As drawn: `exit_as_drawn` (bearing's sink rule) and `depth_as_drawn` (clearance's seated
  plug).** They judge by the contact length, which the facets' error can be over, and an excuse
  would hide a real fault of that size. They excuse nothing. So a cap, a ring or a sleeve that fits
  a faceted round post exactly reads as deep as it must be pulled to come off.

The mesh does not say, but the record can. Where both parts are declared turned (`PartKind.turned`),
their meshes bear it out and they share one axis, `fit_of` gives their exact fit (`_turned.Fit`).
Bearing and clearance ask it about a finding they have, and drop the finding when the true rounds
share no space, or when the true seat lies wholly on its host. The answer is yes or no: a finding
that stays keeps the depth it was read with. Any other pair (a part declared by another shape, a
turned part that was cut or bent, two axes) has no fit. Check that such a contact is meant, and
give it an allow line with that reason.

`made_of` makes a piece's parts ready for `measure`. `settle` reads the opposite: how far a moved part
must go to touch its host again.

What `measure` reads:

Shared space is the shortest move that separates the two parts (`geom.shortest_exit`, the
penetration depth of collision detection). The points are the surface samples of each part that
lie inside the other (spaced a quarter of the sampled part's thickness at its centre). A way is one
of 26 fixed directions (`geom.DEPTH_WAYS`: the 3 axes, 6 face diagonals and 4 body diagonals, both
ways). Along a way, one part moves by t and the other by t the opposite way; t is the furthest any
sample must go to leave the part it is in. The depth is the least t over the ways. So a fret sunk
into a tilted board reads its depth under the board's top, and not the run of the region it shares
along the board. A rod through a plate reads at least the plate's thickness. The thickness of a
part is `geom.local_thickness` (the cited shape diameter, a cone of rays) at the sample nearest
the middle of the shared region, and `geom.thinner_thickness` reads the thinner of the two there.
Flush contact (a foot on a deck) shares no space; a pair whose points all leave along one common
way is read as flush before any ray is cast.

A curved surface is built from flat facets, and each facet lies off the curve it stands for by up
to its sagitta (`edges.face_sagittas`: the largest sagitta of the face's smooth edges, under the
style's crease angle). Two parts that meet on one curve, faceted differently (a shade's hole of
114 sides round a pole of 28), therefore cross each other by up to the sum of their sagittas all
the way round, and a ring round a pole has no short way out: the shortest move that frees it is
the pull-off, not the sliver. So a pair is contact, and shares nothing, when every shared sample
lies no deeper under the other surface than its facet band (`TIE_DISTANCE` plus the sagitta of
the other part's nearest face plus that of the sample's own face), on a face that does not look
the same way as that nearest face, and the band is under the pair's limit:

- Same way: the two faces' normals lie within the crease angle of each other, so the faces read
  as one smooth surface. Touching solids meet face to face; two faces that look the same way put
  both parts on one side of the surface (a box dropped onto its twin), so they share the space
  behind it however close the faces lie. A sample on an edge of its part (a ring's rim) may read
  the face that turns away from the contact; that face turns past the crease angle, so it is not
  the same way.
- The limit guards against a coarse facet excusing a real embed: an excused pair has no sample
  deeper than the limit, so no part sunk more than halfway is ever excused.

A flat face has no sagitta, so for boxes the band is `TIE_DISTANCE` alone: points that lie on the
other surface to float noise. A style with no `crease_deg` cannot say which edges are smooth or
which faces look the same way: nothing is excused. A sample on the rim of its part, where the end
meets the wall, reads the one of the two faces that comes first, so the verdict of a pair flush at
that rim can turn on the triangle order.

A pair whose surfaces never meet is skipped before any sampling: no corner of either part inside
the other and no triangle of one cutting a triangle of the other.

A part's samples are made once and kept for all its pairs. A part whose whole surface would pass
the kit's sample cap (`geom.check_sample_budget`; a hung cloth 1.5 mm thick and 2.4 m long) is
sampled for each pair alone, on its triangles whose box meets the other part's box. `measure` keeps
only the samples in that box, so it reads the same samples either way. The cap then applies to
the pair: a pair over it is an `Unmeasured` line, and the part's other pairs are still measured.

Depth needs closed meshes: parity says what is inside, and a ray from the surface says how thick.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from model_kit.core import memo
from model_kit.core.bvh import START_PAIRS, Sunk
from model_kit.core.checks import pieces
from model_kit.core.checks._turned import Fit, fit
from model_kit.core.checks.pieces import PartMesh, PieceView
from model_kit.core.edges import face_sagittas
from model_kit.core.errors import TooManySamples, Unmeasurable
from model_kit.core.geom import (
    DEPTH_WAYS,
    TIE_DISTANCE,
    Exit,
    Nearest,
    SurfaceIndex,
    exits,
    is_closed,
    lapped_shells,
    lattice_bound,
    local_thickness,
    shortest_exit,
    signed_volume,
    surface_area,
    surface_samples,
    thinner_thickness,
    tri_tri_cut,
    unique_rows,
)
from model_kit.core.tolerances import (
    CROSS_OF_PART_THICKNESS,
    CROSS_SAMPLE_OF_THICKNESS,
    MAX_SURFACE_SAMPLES,
    WELD_OF_PIECE_SIZE,
)

# CHOICE: how many times float noise `under_skin` goes in: past 1, so rounding cannot put a sample
# back on the surface, and few, so the depth read is right to a hair.
SKIN_OF_NOISE = 4.0

# CHOICE: how many faces of each part `depth_as_drawn` tries a way straight out of, besides the 26.
# A box has 6; a finely faceted round would otherwise add a way for each facet.
FACE_WAYS = 12


@dataclass(frozen=True, eq=False)
class Facets:
    """How far each face of a part may lie from the curve it stands for (`sagitta`, (N,) per row
    of the part's triangles, `edges.face_sagittas`), and the style's crease angle it was read at,
    which also says when two faces look the same way."""
    sagitta: np.ndarray
    crease_deg: float


def facets_of(tris: np.ndarray, weld: float, crease_deg: float | None) -> Facets | None:
    """The part's `Facets`, or None when the style names no crease angle."""
    if crease_deg is None:
        return None
    return Facets(face_sagittas(tris, weld, crease_deg), crease_deg)


class Solid:
    """A closed part ready to be measured: its surface, how thick it is at its centre (which sets
    how finely its surface is sampled: a resolution, never a limit), its `facets` (each face's
    sagitta and the crease angle they were read at; None when the style names no crease angle)
    and, made once and kept, an index, samples and corners.

    `moved` gives the same part shifted. It shares the unshifted part's index and samples (a
    query asks the index about the point shifted back), so a sweep of many shares builds nothing
    new per share.
    """

    def __init__(self, tris: np.ndarray, thickness: float, root: Solid | None = None,
                 shift: np.ndarray | None = None, facets: Facets | None = None,
                 name: str = "the part") -> None:
        self.tris = tris
        self.thickness = thickness
        self._root = self if root is None else root
        self.facets = self._root.facets if root is not None else facets
        self.name = self._root.name if root is not None else name
        self.shift = np.zeros(3) if shift is None else shift
        self.lo, self.hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
        self._made: dict[str, np.ndarray | SurfaceIndex | bool] = {}

    @property
    def spacing(self) -> float:
        return CROSS_SAMPLE_OF_THICKNESS * self.thickness

    @property
    def sample_estimate(self) -> float:
        """About how many surface samples the part has: its area over the spacing squared. It
        ranks cost between parts and is never compared with a limit."""
        return surface_area(self._root.tris) / self.spacing ** 2

    def moved(self, by: np.ndarray) -> Solid:
        return Solid(self.tris + by, self.thickness, self._root, self.shift + by)

    def samples_in(self, other: Solid) -> np.ndarray:
        """The part's surface samples that lie in `other`'s box. The cached `whole` is tested
        first: a part whose whole surface is under the kit's cap is sampled once and the samples
        are kept for every pair. A larger part (a hung cloth) is sampled for this pair only, by
        `_near`; the cap then applies to those samples, and `TooManySamples` leaves the pair
        unmeasured."""
        if self.whole:
            return _in_box(self.samples, other)
        return _near(self, other)

    def _root_made(self, key: str):
        made = self._root._made
        if key not in made:
            root = self._root
            made[key] = {
                "index": lambda: SurfaceIndex(root.tris),
                "samples": lambda: surface_samples(root.tris, root.spacing),
                "corners": lambda: np.unique(root.tris.reshape(-1, 3), axis=0),
            }[key]()
        return made[key]

    @property
    def whole(self) -> bool:
        """True when the whole surface's samples stay under the kit's cap, so `samples` never
        raises and `samples_in` takes them from the whole surface."""
        made, root = self._root._made, self._root
        if "whole" not in made:
            made["whole"] = lattice_bound(root.tris, root.spacing) <= MAX_SURFACE_SAMPLES
        return made["whole"]

    @property
    def samples(self) -> np.ndarray:
        return self._root_made("samples") + self.shift

    @property
    def corners(self) -> np.ndarray:
        return self._root_made("corners") + self.shift

    def contains(self, points: np.ndarray) -> np.ndarray:
        """True for each point that lies inside the part."""
        return self._root_made("index").inside(points - self.shift)

    def nearest(self, points: np.ndarray) -> Nearest:
        """The nearest point of the part's surface to each point, with its face's normal."""
        near = self._root_made("index").closest(points - self.shift)
        return near._replace(point=near.point + self.shift)

    def sunk(self, points: np.ndarray) -> Sunk:
        """What `contains` says of each point, how deep the deepest inside one lies, and which of
        those lie on the part's surface to float noise, with the normal there."""
        return self._root_made("index").sunk(points - self.shift, TIE_DISTANCE)

    def along(self, points: np.ndarray, way: np.ndarray) -> np.ndarray:
        """How far each point goes along the unit direction `way` before it meets the part's
        surface (`geom.exits`), inf where it meets nothing."""
        return self._root_made("index").along(points - self.shift, way)

    @property
    def lapped(self) -> bool:
        """Whether closed shells of the part overlap or nest, so that some of its faces are buried in
        its own stuff (`geom.SurfaceIndex.lapped`)."""
        return self._root_made("index").lapped is not None

    @property
    def index(self) -> SurfaceIndex:
        if "own" not in self._made:
            self._made["own"] = SurfaceIndex(self.tris)
        return self._made["own"]


def place_corners(tris: np.ndarray, to_world: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """The triangles with each distinct corner placed once. Placed row by row, one corner that
    several triangles share can round to several, and a closed part then reads as open
    (`geom.is_closed` matches exact corners)."""
    corners, ids = unique_rows(tris.reshape(-1, 3), return_inverse=True)
    return to_world(corners)[ids.reshape(-1)].reshape(-1, 3, 3)


def _reading(solid: Solid) -> str:
    """The part's centre and the thickness read there, which set its spacing."""
    at = ", ".join(f"{c:.3g}" for c in pieces.centroid(solid.tris))
    return f"its thickness at its centre ({at}) reads {solid.thickness:.3g}"


def _meeting(x: Solid, y: Solid) -> np.ndarray:
    """`x`'s triangles, unmoved, whose box meets `y`'s box grown by one spacing (for float
    rounding: a sample lies on its triangle to within it)."""
    root, pad = x._root, x._root.spacing
    lo, hi = y.lo - x.shift - pad, y.hi - x.shift + pad
    return root.tris[((root.tris.max(axis=1) >= lo) & (root.tris.min(axis=1) <= hi)).all(axis=1)]


def fits(x: Solid, y: Solid) -> bool:
    """True when `_near(x, y)` stays under the kit's cap (`geom.lattice_bound`)."""
    return lattice_bound(_meeting(x, y), x.spacing) <= MAX_SURFACE_SAMPLES


def _near(x: Solid, y: Solid) -> np.ndarray:
    """`x`'s surface samples in `y`'s box, made only on `_meeting(x, y)`. Each sample lies on the
    triangle it was made on, and a triangle's lattice does not depend on the other triangles, so
    this is the set `_in_box` keeps of the whole surface's samples, in the same order. Raises
    `TooManySamples` when those triangles' samples would pass the kit's cap."""
    try:
        points = surface_samples(_meeting(x, y), x.spacing)
    except TooManySamples as e:
        raise TooManySamples(e.points, e.spacing, e.cap,
                             lead=f"{x.name}: {_reading(x)}, and in {y.name}'s box ",
                             note="its triangles there are large for a part this thin, or its "
                                  "centre reads a thin spot or the thin wall of a hollow") from e
    return _in_box(points + x.shift, y)


def measurable(a: Solid, b: Solid) -> bool:
    """True when `measure(a, b)` is sure to stay under the kit's cap. It is a sufficient test: a
    part whose whole surface is under the cap is sampled whole, and any other on its triangles
    that meet the other part's box (`fits`). Read from the parts' triangles alone, before any
    point is made."""
    return all(x.whole or fits(x, y) for x, y in ((a, b), (b, a)))


def solid_of(tris: np.ndarray, facets: Facets | None = None, name: str = "the part") -> Solid:
    """The part ready to measure. Its thickness is `geom.local_thickness` at its own centre; the
    samples of its surface are spaced from it. `facets` is `facets_of` the part; with None no
    pair of it is read as contact on its facets. That centre thickness is not the thinner thickness
    at the overlap of a pair (`measure` reads that), so a thin place away from the centre is
    sampled no finer. Raises `ValueError` for an open mesh, or one with no
    thickness at its centre; the message reads as the reason in a coverage line. The whole part's
    samples are not capped here: crossings caps those of a pair (`Solid.samples_in`), and
    take-apart those of each pair at each share of a sweep, on the part moved there. `name` names the part in a pair's line."""
    if not is_closed(tris):
        raise ValueError("open part")
    centre = pieces.centroid(tris)
    try:
        thickness = local_thickness(tris, centre)
    except ValueError as e:
        raise ValueError("no thickness at its centre") from e
    if not thickness > 0.0:
        raise ValueError("no thickness at its centre")
    return Solid(tris, thickness, facets=facets, name=name)


class Cross(NamedTuple):
    depth: float  # how far the two parts share space (0 for none)
    limit: float  # what that may be: CROSS_OF_PART_THICKNESS x the thinner part's thickness
    thickness: float  # that thinner thickness
    resolution: float = 0.0  # the finer sample spacing of the two parts: what a depth can miss by

    def beyond(self, rest: float = 0.0) -> bool:
        """True when the depth is over the limit by more than float noise and, for a pair that
        shared `rest` already, deeper than that by more than the samples can tell apart. A part
        that reaches exactly half the thickness is at the limit and not over it, whichever way
        the last bit of the sum rounds."""
        deeper = rest <= 0.0 or self.depth > rest + self.resolution
        return self.depth > self.limit + TIE_DISTANCE and deeper

    @property
    def over(self) -> bool:
        return self.beyond()


def _in_box(points: np.ndarray, other: Solid) -> np.ndarray:
    return points[((points >= other.lo) & (points <= other.hi)).all(axis=1)]


def _touch(a: Solid, b: Solid) -> bool:
    """False when the surfaces of the two parts never meet: no corner of either inside the other
    and no triangle of one cutting a triangle of the other. Then they share no space."""
    for x, y in ((a, b), (b, a)):
        corners = _in_box(x.corners, y)
        if len(corners) and y.contains(corners).any():
            return True
    return tri_tri_cut(a.index, b.index) > 0.0


def _all_leave(sides: Sequence[Exit]) -> bool:
    """True when one way takes every point of every side out at once: the pair is flush, and
    `shortest_exit` would read 0 for it."""
    return bool(np.logical_and.reduce([side.leaves.all(axis=0) for side in sides]).any())


def _facet_band(sides: Sequence[tuple[Solid, Solid, np.ndarray]],
                nears: Sequence[Nearest | None]) -> np.ndarray | None:
    """Each shared sample's facet band, both sides in order, when the two surfaces meet on the
    curve they both stand for; else None (the module's docstring). The band is `TIE_DISTANCE`
    plus the sagitta of the other part's nearest face plus that of the sample's own face. They
    meet when every shared sample lies no deeper than its band under the other surface, on a
    face that does not look the same way as the other's nearest face. None too when either part
    has no `facets`."""
    live = [(x, y, held, near) for (x, y, held), near in zip(sides, nears, strict=True)
            if near is not None]
    if any(x.facets is None or y.facets is None for x, y, _, _ in live):
        return None
    if any(y.lapped for _, y, _, _ in live):  # the nearest face may be buried, and no surface
        return None
    # A sample deeper than its band under the sample's coarsest face is deeper under its own, so
    # that sample decides before any face of its own part is searched for.
    if any((near.dist > TIE_DISTANCE + y.facets.sagitta[near.face] + x.facets.sagitta.max()).any()
           for x, y, _, near in live):
        return None
    bands = []
    for x, y, held, near in live:
        own = x.nearest(held)
        band = TIE_DISTANCE + y.facets.sagitta[near.face] + x.facets.sagitta[own.face]
        same_way = (np.einsum("ij,ij->i", own.normal, near.normal)
                    > np.cos(np.radians(x.facets.crease_deg)))
        if not ((near.dist <= band) & ~same_way).all():
            return None
        bands.append(band)
    return np.concatenate(bands)


class _Held(NamedTuple):
    """The samples of one part inside the other (`_held`)."""

    points: np.ndarray  # (M, 3)
    deepest: float  # the largest distance of one to the other part's surface (0 for none)
    on: np.ndarray  # (M,) True for one inside by no more than float noise
    normal: np.ndarray  # (M, 3) the other part's normal where it lies, read for those `on` it
    near: Nearest | None  # the other part's nearest surface, when each sample was searched


def _held(x: Solid, y: Solid) -> _Held:
    """`x`'s samples inside `y`. The way out needs the depth of the deepest alone, and the normals
    at those on the surface, so many samples are read together (`Solid.sunk`) and a few one by
    one."""
    points = x.samples_in(y)
    if len(points) > START_PAIRS:
        inside, deepest, touching, there = y.sunk(points)
        on, normal = np.zeros(len(points), dtype=bool), np.zeros((len(points), 3))
        on[touching], normal[touching] = True, there
        return _Held(points[inside], float(deepest), on[inside], normal[inside], None)
    if len(points):
        points = points[y.contains(points)]
    if not len(points):
        return _Held(points, 0.0, np.zeros(0, dtype=bool), np.zeros((0, 3)), None)
    near = y.nearest(points)
    return _Held(points, float(near.dist.max()), near.dist <= TIE_DISTANCE, near.normal, near)


def _past_any_band(x: Solid, y: Solid, deepest: float) -> bool:
    """True when `x`'s deepest sample in `y` lies deeper than every facet band of the two parts, so
    `_facet_band` would answer None, whichever faces the sample lies between."""
    return (x.facets is None or y.facets is None
            or deepest > TIE_DISTANCE + y.facets.sagitta.max() + x.facets.sagitta.max())


def measure(a: Solid, b: Solid) -> Cross:
    """How far the two parts share space, and the limit for that. A depth within float noise is
    flush contact and shares nothing, and so is a pair whose every shared sample lies within its
    facet band, when that band is under the limit (the module's docstring). The band is tried
    after the flush shortcut, and a pair whose thickness cannot be read is not excused by it.
    Raises `Unmeasurable` when no direction takes the parts out of each other, or when the
    thinner part's thickness cannot be read at the middle of the shared region."""
    if (a.lo > b.hi).any() or (b.lo > a.hi).any() or not _touch(a, b):
        return Cross(0.0, 0.0, 0.0)
    ways = DEPTH_WAYS
    pairs = ((a, b), (b, a))
    both = [_held(x, y) for x, y in pairs]
    points = np.concatenate([held.points for held in both])
    if not len(points):
        return Cross(0.0, 0.0, 0.0)
    # x moves by t along a way and y by t along its reverse, one way for both: x's points leave y
    # along `ways`, and y's points leave x along `-ways`.
    exits = []
    for (_, y), held, sign in zip(pairs, both, (1.0, -1.0), strict=True):
        if not len(held.points):
            continue
        dirs = sign * ways
        # A point inside by no more than float noise lies on the other part's surface, and it
        # leaves at once along a way that looks out of it (one the surface's normal faces).
        leaves = held.on[:, None] & (held.normal @ dirs.T > 0.0)
        if y.lapped and held.on.any():  # it may lie on a wall buried in the part's own stuff
            rows = np.flatnonzero(held.on)
            for k, way in enumerate(dirs):
                leaves[rows, k] &= ~y.contains(held.points[rows] + 2.0 * TIE_DISTANCE * way)
        exits.append(Exit(y.tris, held.points, dirs, leaves, y.along, y.lapped))
    if _all_leave(exits):
        return Cross(0.0, 0.0, 0.0)
    middle = points[np.linalg.norm(points - points.mean(axis=0), axis=1).argmin()]
    # The facet band comes before the exit: a ring round a pole has no short way out.
    thickness = band = None
    if not any(held.near is None and len(held.points) and _past_any_band(x, y, held.deepest)
               for (x, y), held in zip(pairs, both, strict=True)):
        band = _facet_band([(x, y, held.points) for (x, y), held in zip(pairs, both, strict=True)],
                           [held.near or y.nearest(held.points) if len(held.points) else None
                            for (_, y), held in zip(pairs, both, strict=True)])
    if band is not None:
        try:
            thickness = thinner_thickness(a.tris, b.tris, middle)
        except Unmeasurable:
            pass  # not excused; the exit below still reads a depth within float noise as flush
        else:
            if band.max() < CROSS_OF_PART_THICKNESS * thickness:
                return Cross(0.0, 0.0, 0.0)
    reach = max(2.0 * max(held.deepest for held in both), min(a.spacing, b.spacing))
    depth = shortest_exit(exits, reach)
    if not np.isfinite(depth):
        raise Unmeasurable("no direction takes the parts out of each other")
    if not depth > TIE_DISTANCE:
        return Cross(0.0, 0.0, 0.0)
    if thickness is None:
        thickness = thinner_thickness(a.tris, b.tris, middle)
    return Cross(depth, CROSS_OF_PART_THICKNESS * thickness, thickness,
                 min(a.spacing, b.spacing))


def at_rest(read: Callable[[Solid, Solid], Cross], a: Solid, b: Solid) -> Cross:
    """`read(a, b)` (the caller's `measure`) for two parts where they stand, read once per gate run
    for the same two Solids in the same order. Crossings and take-apart both read a piece's pairs at
    rest. An answer that could not be read is kept too, and raised again."""
    def answer() -> Cross | Unmeasurable:
        try:
            return read(a, b)
        except Unmeasurable as err:
            return err

    got = memo.cached("contact.at_rest", (id(a), id(b)), answer, hold=(a, b))
    if isinstance(got, Unmeasurable):
        raise got.with_traceback(None)
    return got


def exit_as_drawn(host: np.ndarray, points: np.ndarray, depth: np.ndarray, into: np.ndarray,
                  n: np.ndarray, noise: float, touch: float) -> float:
    """How far a part has gone into its host, both as their facets are drawn, from its `points`
    inside the host's triangles `host`: the shortest move that takes them all out (the penetration
    depth of collision detection), over the moves along the contact direction `n` and along the 26
    ways of `measure`. Along each, the way out is the furthest any point must go to leave the host
    (`geom.exits`). So a fret sunk into a board's top and hanging over its end reads its depth below
    the top, not its run along the board. `depth` is how far each point lies inside and `into` its
    contact normal, into the host; the search starts at twice the deepest point, or `touch`."""
    ways = np.vstack([-n, DEPTH_WAYS])
    # A point inside the host by no more than float noise lies on its surface, and it leaves at
    # once along a way out through the face it lies on (one that looks out of the host there).
    leaves = (depth <= noise)[:, None] & (-into @ ways.T > 0.0)
    index = SurfaceIndex(host) if lapped_shells(host) is not None else None
    side = Exit(host, points, ways, leaves, index and index.along, index is not None)
    return shortest_exit([side], max(2.0 * float(depth.max()), touch))


def under_skin(tris: np.ndarray, noise: float) -> np.ndarray:
    """The part's triangles just inside its own surface: each drawn in from its edges and moved
    in along its normal by `SKIN_OF_NOISE` times the float `noise`. A sample of these lies in the
    part's stuff and never on its surface. So a face that lies on the other part is out of it, and
    a wall the two parts share, each filling the same side of it, is in both."""
    across = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    double = np.linalg.norm(across, axis=1)
    tris, across, double = (x[double > 0.0] for x in (tris, across, double))
    if not len(tris):
        return tris
    skin = SKIN_OF_NOISE * noise
    longest = np.linalg.norm(np.roll(tris, -1, axis=1) - tris, axis=2).max(axis=1)
    # The centre of a triangle is a third of its least height from the nearest edge.
    share = np.minimum(0.5, 3.0 * skin * longest / double)[:, None, None]
    normal = (across / double[:, None])[:, None] * (1.0 if signed_volume(tris) > 0.0 else -1.0)
    return tris + share * (tris.mean(axis=1, keepdims=True) - tris) - skin * normal


class Side(NamedTuple):
    """One of the two parts `depth_as_drawn` reads."""

    tris: np.ndarray  # (N, 3, 3) the part's triangles
    index: SurfaceIndex  # of the same triangles
    closed: bool  # an open part holds nothing: only its points inside the other count
    points: np.ndarray  # (M, 3) samples of `under_skin`

    @property
    def lo(self) -> np.ndarray:
        return self.tris.min(axis=(0, 1))

    @property
    def hi(self) -> np.ndarray:
        return self.tris.max(axis=(0, 1))


def depth_as_drawn(sides: Sequence[Side]) -> float:
    """How far one part has gone into another, both as their facets are drawn (0 when they share no
    space): the shortest move that takes them apart, the penetration depth of collision detection.
    The `sides` are the two parts.

    Along a way, take the line through a point that lies in both parts. The first part must move
    until its stuff behind the point has passed the end of the other's stuff ahead of it. The
    furthest any line asks is the move, and the least over the ways is the depth. Reading the
    whole line, and not the point alone, makes up for most of the samples' spacing. But nothing looks
    whether the parts are apart after the move. So where the shared space is thinner than the spacing,
    as of a thin blade through a thin lid, few points or none lie in it, and the depth can read far
    short, down to 0: a plug that is sunk can pass. Two parts that press on each other
    all round, a peg a hair too big for its hole, come apart only along the hole, so their depth is the
    hole's. The ways are
    `geom.DEPTH_WAYS` and straight out of the largest faces near the other part (`_face_ways`),
    because a turned plug comes out along its own axis.

    Only `points` in both parts count, and those lie just under the skin of the part they are taken
    from (`under_skin`). So a plug that touches a floor and a wall is not sunk, one pressed a hair into
    both leaves by that hair, and one that fills a hole-less block of its own section is found."""
    first, second = sides
    both = []
    for held, holder in ((first, second), (second, first)):
        if not holder.closed or not len(held.points):
            continue
        points = held.points[((held.points >= holder.lo) & (held.points <= holder.hi)).all(axis=1)]
        points = points[holder.index.inside(points)]
        both.append(points[held.index.inside(points)] if held.closed else points)
    points = np.concatenate(both) if both else np.zeros((0, 3))
    if not len(points):
        return 0.0
    ways = np.vstack([DEPTH_WAYS, _face_ways(first, second), -_face_ways(second, first)])

    def asked(at: np.ndarray, way: np.ndarray) -> float:
        behind, ahead = (side.index.along(at, d) if side.closed else np.zeros(len(at))
                         for side, d in ((first, -way), (second, way)))
        return float((behind + ahead).max())

    # A few points show which ways lose: a way asks no less than any one of its points does.
    reach = points @ DEPTH_WAYS.T
    few = points[np.unique(reach.argmax(axis=0))]
    least = np.array([asked(few, way) for way in ways])
    best = np.inf
    for k in np.argsort(least, kind="stable"):
        if least[k] >= best:
            break
        best = min(best, asked(points, ways[k]))
    return best


def _face_ways(side: Side, other: Side) -> np.ndarray:
    """The ways straight into the part from its largest flat faces whose box meets the other
    part's, at most `FACE_WAYS`: moving along one takes that face straight back out."""
    near = ((side.tris.min(axis=1) <= other.hi) & (side.tris.max(axis=1) >= other.lo)).all(axis=1)
    tris = side.tris[near]
    across = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    double = np.linalg.norm(across, axis=1)
    across, double = across[double > 0.0], double[double > 0.0]
    if not len(across):
        return np.zeros((0, 3))
    normal = across / double[:, None]
    _, first, face = np.unique(np.round(normal, 6), axis=0, return_index=True, return_inverse=True)
    size = np.bincount(face.reshape(-1), weights=double)
    return -normal[first[np.argsort(-size, kind="stable")[:FACE_WAYS]]]


def fit_of(a: np.ndarray, b: np.ndarray, declared: bool, crease_deg: float | None, noise: float
           ) -> Fit | None:
    """The exact fit of two parts' triangles, in one frame, as the rounds they stand for. None when
    they are not both `declared` turned, when the style names no crease angle, or when the meshes
    are not two rounds about one axis (`_turned.fit`)."""
    if not declared or crease_deg is None:
        return None
    return fit(a, b, crease_deg, noise)


@dataclass(frozen=True)
class Made:
    """A piece's measurable solid parts, and why the others are not."""
    parts: list[PartMesh]  # solid parts with triangles that `solid_of` took
    solids: dict[str, Solid]
    skipped: dict[str, str]  # part name -> why it cannot be measured


def _part_made(tris: np.ndarray, weld: float, crease: float | None, name: str
               ) -> tuple[Solid | None, str | None]:
    """`(solid, None)` for a measurable part, `(None, why)` for one `solid_of` refuses."""
    facets = facets_of(tris, weld, crease)
    try:
        return solid_of(tris, facets, name), None
    except ValueError as e:
        return None, str(e)


def made_of(view: PieceView, crease: float | None) -> Made:
    """The piece's measurable solid parts. `crease` is the style's crease angle, which says which
    edges are smooth for each face's sagitta (`facets_of`); with None no pair is read as contact
    on its facets. Each part is made once per gate run (`memo`), keyed on its array's identity, its
    name (a Solid carries it), the weld and the crease; a Solid depends on nothing else, so the runs that share it agree."""
    parts, solids, skipped = [], {}, {}
    weld = WELD_OF_PIECE_SIZE * view.size
    for part in view.solids():
        if len(part.tris) == 0:
            continue
        solid, why = memo.cached(
            "contact.part", (id(part.tris), part.name, weld, crease),
            lambda tris=part.tris, name=part.name: _part_made(tris, weld, crease, name),
            hold=(part.tris,))
        if why is not None:
            skipped[part.name] = why
        else:
            solids[part.name] = solid
            parts.append(part)
    return Made(parts, solids, skipped)


def settle(part: np.ndarray, host: np.ndarray, slide: np.ndarray, resting: bool
           ) -> np.ndarray | None:
    """The slide, then the move along y that brings the part back onto its host, as gravity
    would: down for a rest, up for a hang, or back out where the slide took it into the host. So
    a crowned part slid over a crowned host drops until it touches again. None when no part of
    the slid part lies over (a hang: under) the host.

    The gap is read along vertical lines: from beyond both, the first host face met on the line
    through each part vertex, and the first part face met on the line through each host vertex.
    The least of those gaps is the move. An edge of one passing an edge of the other between
    vertices can lie nearer, so the part may end inside its host by that much."""
    up = np.array([0.0, 1.0, 0.0]) if resting else np.array([0.0, -1.0, 0.0])
    moved = part + slide
    pv, hv = np.unique(moved.reshape(-1, 3), axis=0), np.unique(host.reshape(-1, 3), axis=0)
    level = np.concatenate([pv @ up, hv @ up])
    top = 2.0 * level.max() - level.min()  # past both, by their whole height
    bottom = 2.0 * level.min() - level.max()
    under = top - exits(host, pv + (top - pv @ up)[:, None] * up, -up[None])[:, 0]
    over = bottom + exits(moved, hv + (bottom - hv @ up)[:, None] * up, up[None])[:, 0]
    gap = np.concatenate([pv @ up - under, over - hv @ up])
    gap = gap[np.isfinite(gap)]
    if not len(gap):
        return None
    return slide - float(gap.min()) * up
