"""Check clearance, layout clearance: two separate pieces placed side by side keep a gap a finger fits
through, or they are joined.

A gap narrower than a finger can be neither reached into nor seen as a gap; it reads as jammed.
The number is `MIN_GAP_M` (ISO 13854's minimum gap for a finger), in real metres, times the
style's `units_per_metre`. The standard's scope is crushing between moving machine parts; this kit
borrows only its body-part size.

In every layout, for every pair of placements, two items:

- **gap** `<layout> <a> x <b>` (ids sorted). A pair with no `on`, `rests_on` or `against`
  between them, in either direction, fails when the nearest distance between their solid parts, at their placed
  transforms, is under the minimum gap. Touching or crossing is distance 0. A part wholly inside
  a closed part of the other piece is an overlap too, though no surfaces cross.
  A gap is a gap only where nothing fills it. When one piece reaches the other through a chain of
  `rests_on` (a chair on a rug, the rug on the floor), a near place between them is left out when
  it is filled: the straight line from it to its nearest point on the other piece runs through a
  closed solid of a placement strictly between them in that chain (never one of the pair itself),
  or one end of the line lies within the contact length of the piece on top of such a solid (the
  piece stands on it there, or the floor meets its edge, as at a foot flush with a rug's edge). A
  line that runs along a face or an edge of a filler lies in it; one that only touches it at a
  point does not. A near place is a point of one solid of the pair, with its nearest point on a
  solid of the other, under the minimum gap apart; each island of a part is a solid of its own, so
  a post or beam that is a second shell of the floor's part is a place as a post of its own part is.
  A post welded into the floor's one mesh is one too: each island is parted at the height of the
  lowest point of the piece's solid, along the way up of what the piece stands on, and each
  connected run of it that rises beside the piece is a solid of its own. A face rises beside the
  piece when it reaches above that height and does not look up more than sideways
  (`BEARING_WALL_COSINE`, 45 degrees). So a floor that climbs gently past a rug stays one
  floor. The price: a slope of under 45 degrees that starts beside a low piece is not read as a
  place of its own, and goes unread where the filled floor under the piece is nearer. The search cuts the
  triangles of the piece on top in four until no side is longer than its contact length, and takes
  the corners of the other piece's triangles too. It drops a triangle that lies too far from the
  other piece to hold a place nearer than the best found, and a triangle whose places are all
  filled, each by a proof: all of it lies within the contact length of a filler; or its three
  corners' nearest points lie in one flat region of the other piece (the coplanar triangles around
  them, to the region's border edges), straight under them, every other part of the island lies
  farther than the farthest corner from the region's plane, and the three lines run in a filler
  together, as they do when they cross one triangle of it or cross its flat region. The search
  stops when its best is within a contact length of the true gap, which nothing can beat. So a
  flat base on a flat rug costs the same however the rug is cut, a woven one costs work along its
  triangles near the gap, and a filler's triangles far from the lines are not tested. A place is
  found by the corners of the cut triangles, so it is read within a contact length: the gap read
  can be larger than the least gap by at most that, and an unfilled strip narrower than it can be
  missed. Every other near place is judged as before, so a foot that overhangs the rug's edge, or
  a leg beside a wall, is still found. The search is capped at `MAX_SURFACE_SAMPLES` triangles: a
  pair over it is read from the best place found when that is under the minimum gap (the line says
  that a nearer place may lie past the cap), and is `Unmeasured` otherwise; the gate goes on. A
  pair that touches or crosses is never excused: nothing lies between. The piece on top
  needs a `view` to tell a place from a gap; without one the pair is `Unmeasured`, though a pair
  that touches or crosses is still a finding. A pair joined by `rests_on` or `against` is a meant
  contact as a whole: the placement it names is judged by the two items below, not as a gap pair,
  so a wall that a chair names in `against` is not also held a finger away from it.
- **rests on** `<layout> <a> rests on <b>`. A placement with `rests_on` must touch its host: the
  nearest distance between their solid parts is at most the resting piece's contact length
  (`sight.contact_length`). Its host must lie under it, and touch it nowhere else.
- **against** `<layout> <a> against <b>`. A placement's `against` names the further contacts it
  has by design: a second support, the wall it is fixed to, a neighbour it stands flush with.
  Each must touch by the same rule as `rests_on`, on one side: under the piece or beside it. A
  meant contact that does not touch is a finding, and a contact that is not named stays a gap pair.

The side a meant contact lies on is read from the faces, because a contact force only pushes: it
points along the normal of the face it acts on, and never holds like glue (Baraff's notes, the
source `bearing` cites). So a host carries a piece only by a face that looks up:

- **carried** (rule of the `rests on` item): where the two share space, and over the pieces of the
  resting piece's surface that lie on the host (`_faces.faces_overlap`), some face of the host looks
  up more than sideways (`BEARING_WALL_COSINE`), or the pushes of several add up to one that does
  (`_push_up`): the two walls of a groove, or a steep slope and the upright wall that keeps the piece
  on it. Each touching face is weighed by its own size, so small feet far apart carry a table. A
  piece that touches only a wall, the underside of its host, or an edge is not carried.
- **other side** (rule of both items): the pair also touches where a single name does not say so. A
  host that carries the piece and also touches it from the side, from below, or on a seat steeper
  than 45 degrees has two contacts with it, and the layout says both: it is named in `rests_on` and in
  `against`, or, when something else holds the piece, twice in `against`. The pair must then touch
  both ways; one of them missing is a finding of the `against` rule. That a face within 45 degrees of
  level is under a piece and a steeper one beside it is the kit's split, not the source's: a bar in a
  60 degree groove, or a cup nested in a cup, is a sound hold that is named in both fields. A face at
  45 degrees exactly is under the piece.

A piece is seldom placed exactly, and a sunk piece is held as its exact twin is. So one question finds
a touch on another side, of a piece that only touches and of one that is sunk (`_beside`): raised out
of what lies under it, does the piece still touch there a face of the host that does not look up? A
chair back pressed into a wall does; the rounded edge of a board under a crate falls clear. The lift
(`_lift`) is the depth the piece is sunk there, and its contact length over the cosine of 45 degrees
more.

What lies under it is read at each place where the two share space, on its own (`_ways_out`): the host
there is parted from the piece by the shortest way out, and the face that way leads through is the one
that pushes. This reading is the kit's own, not the source's. So one leg sunk 9 mm, a skirting pressed
1 mm and a plate just touching are three places with three answers, and no depth is given to the piece
as a whole. The ways tried are up, down and the eight level ones of `geom.DEPTH_DIRECTIONS`, each at the
middle of the stretch both hold. Up through a face within 45 degrees of level has the host under the
piece. That face pushes the piece up, but for a steep side of the piece that only runs past it (a leg
pressed into the edge of a low platform): it is pushed along its own normal, unless the side ends there,
as at the point of a foot. Two places have no host under them whatever way is shortest: one where the
piece has gone right through its host further than it is wide there (a post through a board), and one
where the host comes out through the piece's top (a beam through a rug).

How deep the piece is sunk is said, not judged, but for a seated plug (below): a line of coverage gives the depth of a resting pair,
the longest way up at a place that holds it, when it is over the contact length, and one for each
`against` pair says that its depth is not measured. When the two cross and a part of them is open (an
edge held by an odd number of triangles), it has no inside, and a pair whose side hangs on that is
`Unmeasured`. A piece sunk deeper than its strip of bearing is wide reads as beside that strip, for
sideways is then the shorter way out, and a side of it that reaches less far down past its host than
the piece is sunk is not found beside it. An `against` named by the lower piece of a pair reads the upper
one as beside it.

A placement joined by `on` is measured by the receiver check, and its `rests_on` and `against`
pairs by the two items above; none with its `on` host is a gap pair.

A plug seated in a socket is the one contact between two unjoined pieces that is meant. A
connector end that names a layout and a host placement seats the cable piece's plug part (the
end's `plug` record) and every part resting `on` it (the blades), in the part of the host the
mount names (the mount's `part` record). Only those pairs of parts are not judged; every other
pair of the two placements is, so a plug against the host's other parts, or the lamp's base against
the strip, still fails. An end with no one placement of the cable's piece in the layout seats
nothing. An end with no `plug`, a mount with no `part`, a mount whose `part` is no solid with
geometry (a printed or cable part, or one the scene has no triangles for), or a plug with no solid
part with geometry, excuses nothing and says so in a plain line: the parts are never guessed from
the geometry.

A seated plug excuses contact, not penetration. The depth of each excused pair is the shortest move
that takes the two parts apart (`_contact.depth_as_drawn`), read on closed parts. Faces that only
touch have none. A depth over the contact length (the shorter of the two pieces' lengths) is a
finding of the pair: a plug sunk into, or driven through, the part its socket sits on. It is judged as well when the layout names the two placements in `rests_on` or `against`:
that makes their contact a meant one, and says nothing of a plug driven in. It is then a rule of
the pair's first item (`rests on` before `against`). A blade in a cut bore shares none. The facets are read as they are drawn, so a round plug
that fits its socket exactly can read as sunk by slivers between facets that do not line up. When
both parts are declared turned (shape `lathe`) and their meshes are full rounds about one axis as
placed, the finding is dropped if the true rounds share no space (`_turned`). Otherwise check that
such a fit is meant, and give it an allow line with that reason. The gap rule has no such case: two
unjoined pieces that fit exactly do touch. An open part of an excused pair
holds no sample of the other, so the pair is also `Unmeasured`. The gap and the depth are two rules of
one item, each reported on its own.

Solid parts are the parts of role `solid` or `skip_outline` (printed parts are not solids); parts
of shape `cable` are left out, because a lead runs where it must. A pair is measured with a box
prefilter and `geom.surface_gap`, which is exact up to the limit.

Not applicable, said in a plain line: a placement of a `branching` piece (tree crowns interleave
by nature), a placement of a piece with no solid part, and a layout with fewer than two pieces to
compare. A placement of an assembly piece the scene has no geometry for is `Unmeasured`. So is a
resting pair, or a plug seated in a socket, with a piece that declares no `view`: it has no contact
length.

Plants, per layout and kind of pair, one unit on the nearest such pair by the gap between the
placements' boxes (read from the geometry alone; the pair's own verdict is never asked for). A gap
unit tries to move each of the pair's placements in turn toward the other until the gap is half the
minimum; for a pair held apart by a chain the move is toward the nearest corner whose line to the
other piece nothing fills, at any distance. A chain pair with no such corner (a carpet under the
whole of it) moves what lies between the two out of the box they fill, so that the bare gap is left;
when no corner of the two is within the minimum gap of the other the pair was never close, there is
no gap to plant, and a plain line says so. A chain pair has its plants run once by the plants
themselves, only to see that the search fits the cap: a pair none of whose moves can be measured is
`Unmeasured` on its own line and is passed over for the next nearest pair. A rests-on unit lifts the
resting placement `CALIBRATION_FAIL` times its touch limit off its host, then by its own height as
well, then over the host's highest point; an against unit moves the placement along the one axis
that clears its contact's box soonest, until the boxes lie `CALIBRATION_FAIL` times its touch limit
apart. The plants of the sides raise the piece clear over its host and add to the host's mesh what
it would touch: a wall at its +x end and nothing under it (carried), that wall and a ledge under it
(other side), or, for a host named for two contacts, the ledge alone (against). The wall and ledge
of the other side are added to the part of the host that the most parts of the piece are not seated
in, for a plug and its socket are not judged; with every part seated the rule is not applicable. A
gap unit whose pair already lies closer than half the minimum has no move to make; the gate skips it
when the real run reports the pair, and stops the run when it does not. A depth unit, on the nearest
pair with a seated plug whose depth is judged, moves the plug (the part alone, not its piece) toward
the middle of its host part, by `CALIBRATION_FAIL` times the limit and then onto it. A hollow host
part may still hold the plug and share nothing with it, so the unit has a dummy: two cubes on one
centre in place of the two parts. The plants never call the depth test. A rule with no such pair in
any layout is not applicable. The check measures layouts and no body, so it reads no rig and no
clip.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations

import numpy as np

from model_kit.core import kinds as recipe_kinds
from model_kit.core.checks._contact import (
    Side,
    depth_as_drawn,
    fit_of,
    place_corners,
    under_skin,
)
from model_kit.core.checks._faces import faces_overlap, has_face, patch_extent, wide
from model_kit.core.checks.pieces import (
    DUMMY_SIDE,
    PieceView,
    box_mesh,
    centroid,
    family,
    measured_pieces,
    placements_of,
    with_geometry,
    with_piece_copy,
)
from model_kit.core.errors import Unmeasurable
from model_kit.core.geom import (
    DEPTH_DIRECTIONS,
    NO_DIRECTION,
    PAIR_BLOCK,
    PARALLEL_SHARE,
    Nearest,
    SurfaceIndex,
    contact_faces,
    has_inside,
    heights_over,
    is_closed,
    ray_hits,
    shells,
    signed_volume,
    stays_near,
    surface_gap,
    surface_samples,
    tri_tri_cut,
    unique_rows,
)
from model_kit.core.manifest import Layout, LayoutPlacement
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured
from model_kit.core.scene import PieceGeom, SceneCtx, part_key, piece_key
from model_kit.core.tolerances import (
    BEARING_WALL_COSINE,
    CALIBRATION_FAIL,
    MAX_SURFACE_SAMPLES,
    MIN_GAP_M,
    WELD_OF_PIECE_SIZE,
)

NAME = "clearance"
# The most triangles of the search `_unfilled_gap` runs at once: a memory bound (a step takes
# about 6 KB a triangle, measured), never a limit a piece is judged by.
CHUNK = 8192
CANNOT_PLANT = "no move of it can be measured within the kit's cap"
NEVER_CLOSE = "no corner of the two is within the minimum gap of the other, so there is no gap to plant"
# Its rules: an unjoined pair is too near; a resting piece is off its host; a piece is off what it
# stands against, or does not touch it on a side its record names; nothing of its host carries a
# resting piece; a held piece touches on a side its record does not name; a seated plug sinks too
# deep. The two meant contacts are also a pair's `joint`.
GAP, RESTS, AGAINST, SUNK = "gap", "rests on", "against", "plug depth"
CARRIED, SIDE = "carried", "other side"
UP = np.array([0.0, 1.0, 0.0])  # a layout's frame is y up
# The ways a sunk place is read along: up, four level ones of the kit's fixed ways, then the opposite
# of each.
WAYS = np.vstack([UP, DEPTH_DIRECTIONS[np.abs(DEPTH_DIRECTIONS[:, 1]) < NO_DIRECTION]])
WAYS = np.vstack([WAYS, -WAYS])
ALL_SEATED = "every part of the two is a plug or its socket, which this rule does not judge"
ALL_JOINED = "every pair is joined"  # why a layout has no pair to judge
KINDS = frozenset({"assembly"})
PRINCIPLE = ("Two separate pieces placed side by side keep a gap a finger fits through, or they "
             "are joined; and what a piece rests on lies under it, because a contact only pushes.")
SOURCE = (
    "ISO 13854:2017, the minimum gap for a finger, 25 mm: the scope is from the standard's sample "
    "pages (https://cdn.standards.iteh.ai/samples/66459/46ce3b47790e4526802912dbbd921354/"
    "ISO-13854-2017.pdf), the finger row via BG ETEM's EN ISO 13854 sheet "
    "(https://medien.bgetem.de/medienportal/artikel/UzA0NC1F/@@download/download). The standard "
    "covers crushing between moving machine parts; this kit borrows only its body-part size. "
    "The side of a held contact: Baraff, 'An Introduction to Physically Based Modeling: Rigid Body "
    "Simulation II, Nonpenetration Constraints', SIGGRAPH '97 Course Notes, "
    "https://www.cs.cmu.edu/~baraff/sigcourse/notesd2.pdf: section 9 (page D50), a contact force "
    "acts along the contact's normal and can push but never act like glue, and equation 8-3 (page "
    "D42), a contact whose bodies move apart disappears. The split at 45 degrees between a face "
    "under a piece and one beside it is this kit's decision, not the notes'.")


# --- a placement's solids, in the layout's frame ----------------------------------------------


@dataclass(eq=False)
class _Solid:
    tris: np.ndarray  # (N, 3, 3) in the layout's frame
    name: str = ""  # the part's name in its piece
    # Whether the part is a closed mesh, read on its piece-frame triangles: `is_closed` matches
    # corners by exact coordinates, and a turn into the layout's frame rounds them apart.
    closed: bool = False
    # One triangle of each island of the part (its connected surfaces), read on the piece-frame
    # triangles for the same reason. None: take the first triangle (a hand-made solid).
    islands: np.ndarray | None = None
    # The island of each triangle (read the same way): the search takes the nearest point of each
    # island alone. None: one island.
    shell: np.ndarray | None = None
    # The piece-frame triangles of the part and the map to the layout's frame, for `flat`.
    local: np.ndarray | None = None
    to_world: Callable | None = None
    _rests: dict = field(default_factory=dict, init=False, repr=False)
    turned: bool = False  # the part is declared turned (`PartKind.turned`)
    # Whether the part has an inside: closed, or closed boxes set edge to edge (`has_inside`).
    solid: bool = False

    def __post_init__(self) -> None:
        points = self.tris.reshape(-1, 3)
        self.lo, self.hi = points.min(axis=0), points.max(axis=0)

    @cached_property
    def tri_lo(self) -> np.ndarray:
        return self.tris.min(axis=1)

    @cached_property
    def tri_hi(self) -> np.ndarray:
        return self.tris.max(axis=1)

    @cached_property
    def flat(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The flat regions of the part (`_flat`): the plane of each triangle, the border edges of
        the regions as segments, and the plane and triangle of each edge. Read on the piece-frame
        triangles when the part came from a piece, for the same reason as `islands`."""
        if self.local is None:
            return _flat(self.tris)
        plane, edges, edge_plane, edge_tri = _flat(self.local)
        return plane, self.to_world(edges), edge_plane, edge_tri

    @property
    def planes(self) -> np.ndarray:
        return self.flat[0]

    @property
    def edges(self) -> np.ndarray:
        return self.flat[1]

    @property
    def edge_plane(self) -> np.ndarray:
        return self.flat[2]

    @cached_property
    def edge_shell(self) -> np.ndarray:
        """The island of each border edge: the island of the triangle that holds it."""
        return self.shell[self.flat[3]]

    @cached_property
    def plane_eq(self) -> tuple[np.ndarray, np.ndarray]:
        """The unit normal and offset (`n . x = d`) of each plane number, from one triangle of it."""
        first = np.unique(self.planes, return_index=True)[1]
        a = self.tris[first, 0]
        normal = np.cross(self.tris[first, 1] - a, self.tris[first, 2] - a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1), NO_DIRECTION * NO_DIRECTION)[:, None]
        n, d = np.zeros((self.planes.max() + 1, 3)), np.zeros(self.planes.max() + 1)
        n[self.planes[first]], d[self.planes[first]] = normal, np.einsum("nk,nk->n", normal, a)
        return n, d

    @cached_property
    def parts(self) -> list[_Solid]:
        """The part's islands, each a solid of its own. A place is the nearest point on one
        island: a post that is a second shell of a floor's part is a place of its own, as one that
        is a part of its own is. `parted` does the same for a post welded into the floor's mesh."""
        if self.shell is None or self.shell.max() == 0:
            return [self]
        plane, edges, edge_plane, edge_tri = self.flat
        parts = []
        for k in range(self.shell.max() + 1):
            rows = self.shell == k
            part = _Solid(self.tris[rows], self.name, self.closed,
                          local=None if self.local is None else self.local[rows],
                          to_world=self.to_world)
            keep = self.edge_shell == k
            part.__dict__["flat"] = (plane[rows], edges[keep], edge_plane[keep],
                                     (np.cumsum(rows) - 1)[edge_tri[keep]])
            parts.append(part)
        return parts

    def parted(self, base: float, up: np.ndarray) -> list[_Solid]:
        """The part's islands (`parts`), each parted at the height `base` along `up` of a piece's
        lowest point: every connected run of the triangles that rise beside the piece is a solid
        of its own, and the rest is one. No triangle is lost, so the nearest point of the island is
        the nearest point of one of them, and a post welded into the floor's mesh is a place even
        where the floor is nearer. A triangle rises beside the piece when it reaches above `base`
        and does not look up more than sideways. A floor that climbs gently past a rug so stays
        whole however it is cut, or its foot, level with the rug's own floor, would be a place too;
        the level top of a post adds nothing its sides do not. An open part has no outer side, so a
        face of it that looks down is read as one that looks up."""
        out = []
        for part in self.parts:
            height = part.tris @ up - base
            looks = part.outward @ up
            steep = (looks if part.closed else np.abs(looks)) <= BEARING_WALL_COSINE
            above = steep & (height.max(axis=1) > NO_DIRECTION)
            if above.all() or not above.any():
                out.append(part)
                continue
            local = part.tris if part.local is None else part.local
            run = np.full(len(above), -1)
            run[above] = _islands(local[above])[1]
            for k in range(-1, run.max() + 1):
                rows = run == k
                out.append(_Solid(part.tris[rows], part.name, part.closed,
                                  local=None if part.local is None else local[rows],
                                  to_world=part.to_world))
        return out

    def _outside(self, group: int) -> list[SurfaceIndex]:
        """The triangles outside one plane, in indexes of at most `CHUNK` triangles each: the
        distance to the set is the least of the indexes', whatever the chunking."""
        if group not in self._rests:
            rows = np.nonzero(self.planes != group)[0]
            self._rests[group] = [SurfaceIndex(self.tris[rows[at:at + CHUNK]])
                                  for at in range(0, len(rows), CHUNK)]
        return self._rests[group]

    def farther(self, groups: np.ndarray, centre: np.ndarray, radius: np.ndarray,
                bound: np.ndarray) -> np.ndarray:
        """Whether every triangle outside each plane in `groups` lies more than `bound` from every
        point within `radius` of `centre` (one row each)."""
        out = np.zeros(len(groups), dtype=bool)
        for g in np.unique(groups):
            rows = groups == g
            near = np.min([c.closest(centre[rows]).dist for c in self._outside(g)] or
                          [np.full(int(rows.sum()), np.inf)], axis=0)
            out[rows] = near - radius[rows] > bound[rows]
        return out

    @cached_property
    def index(self) -> SurfaceIndex:
        return SurfaceIndex(self.tris)

    @cached_property
    def air(self) -> np.ndarray:
        """The unit normal of each triangle as it is wound: away from the stuff of the part."""
        e1, e2 = self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0]
        normal = np.cross(e1, e2)
        return normal / np.maximum(np.linalg.norm(normal, axis=1), NO_DIRECTION * NO_DIRECTION)[:, None]

    @cached_property
    def outward(self) -> np.ndarray:
        """The unit normal of each triangle, outward when the part is closed."""
        return self.air if signed_volume(self.tris) >= 0.0 else -self.air

    @cached_property
    def looks_up(self) -> np.ndarray:
        """Which triangles look up within 45 degrees, as they are wound."""
        return self.air[:, 1] >= BEARING_WALL_COSINE - NO_DIRECTION

    @cached_property
    def sides(self) -> tuple[SurfaceIndex, np.ndarray] | None:
        """The triangles steeper than 45 degrees, and for each how low the connected run of them that it
        is in goes: a side of the part, and where that side ends. None when there are none."""
        rows = np.abs(self.air[:, 1]) < BEARING_WALL_COSINE - NO_DIRECTION
        if not rows.any():
            return None
        run = _islands((self.tris if self.local is None else self.local)[rows])[1]
        low = np.full(run.max() + 1, np.inf)
        np.minimum.at(low, run, self.tri_lo[rows, 1])
        return SurfaceIndex(self.tris[rows]), low[run]

    @cached_property
    def _shells(self) -> list[tuple[SurfaceIndex, int]]:
        """Each island with 1, or -1 for one whose faces look in: a hollow, or the walls of a room."""
        if self.shell is None or self.shell.max() == 0:
            return [(self.index, 1 if signed_volume(self.tris) >= 0.0 else -1)]
        return [(SurfaceIndex(tris), 1 if signed_volume(tris) >= 0.0 else -1)
                for tris in (self.tris[self.shell == k] for k in range(self.shell.max() + 1))]

    def holds(self, points: np.ndarray) -> np.ndarray:
        """Whether each point lies in the stuff of a solid part. Two islands that overlap hold what
        either does. A room of one shell, whose faces look in, is solid all round its air."""
        wound = np.full(len(points), int(signed_volume(self.tris) < 0.0))
        for index, way in self._shells:
            wound += way * index.inside(points)
        return wound > 0

    @cached_property
    def probes(self) -> np.ndarray:
        """One corner of every island of the part. With no surface of the other part within reach,
        an island lies wholly inside the other's mesh or wholly outside it, so one corner of it
        says which; a part of a hundred boxes is probed on all hundred."""
        rows = np.zeros(1, dtype=int) if self.islands is None else self.islands
        return self.tris[rows, 0]

    def samples(self, spacing: float, noise: float) -> np.ndarray:
        """`surface_samples` of the part `under_skin` at `spacing`, made once for each pair of
        numbers: `_shared_depth` asks for the same part's samples once for each part it is seated
        with. Read-only."""
        cache = self.__dict__.setdefault("_samples", {})
        if (spacing, noise) not in cache:
            points = surface_samples(under_skin(self.tris, noise), spacing)
            points.flags.writeable = False  # shared by every caller: a write raises
            cache[spacing, noise] = points
        return cache[spacing, noise]


@dataclass(eq=False)
class _Body:
    """One placement's solid parts. At least one part."""

    solids: list[_Solid]

    def __post_init__(self) -> None:
        self.lo = np.min([s.lo for s in self.solids], axis=0)
        self.hi = np.max([s.hi for s in self.solids], axis=0)


def _index(tris: np.ndarray) -> SurfaceIndex | None:
    return SurfaceIndex(tris) if len(tris) else None


def _flat(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The flat regions of a mesh: a number for each triangle, the triangles of one plane (the
    two halves of a floor's top face) sharing it, to `NO_DIRECTION`; the border edges of the
    regions of one plane, as segments, an edge being one that fewer or more than two triangles of
    the plane hold, corners matched by exact coordinates; the plane of each border edge and the
    row of one triangle that holds it. A degenerate triangle has the number of no plane."""
    a = tris[:, 0]
    normal = np.cross(tris[:, 1] - a, tris[:, 2] - a)
    unit = normal / np.maximum(np.linalg.norm(normal, axis=1), NO_DIRECTION * NO_DIRECTION)[:, None]
    unit *= np.where(unit[np.arange(len(unit)), np.abs(unit).argmax(axis=1)] < 0, -1.0, 1.0)[:, None]
    key = np.round(np.column_stack([unit, np.einsum("nk,nk->n", unit, a)]) / NO_DIRECTION)
    plane = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
    points, ids = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    corner = ids.reshape(-1, 3)
    ends = np.stack([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]], axis=1).reshape(-1, 2)
    row = np.repeat(np.arange(len(tris)), 3)
    edge = np.column_stack([plane[row], ends.min(axis=1), ends.max(axis=1)])
    _, first, count = np.unique(edge, axis=0, return_index=True, return_counts=True)
    border = first[count != 2]
    return plane, points[ends[border]], plane[row[border]], row[border]


def _islands(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One triangle row of each island of a mesh, and the island of each triangle: the triangles
    that share corners (matched by exact coordinates, as `is_closed` does) are one island."""
    _, ids = unique_rows(tris.reshape(-1, 3), return_inverse=True)
    faces = ids.reshape(-1, 3)
    found = [rows for _, rows in shells(faces, np.zeros(faces.max() + 1, dtype=int))]
    shell = np.zeros(len(tris), dtype=int)
    for k, rows in enumerate(found):
        shell[rows] = k
    return np.array([rows[0] for rows in found]), shell


def _body(view: PieceView, p: LayoutPlacement) -> _Body | None:
    """The placement's solid parts that have triangles and are not cables, or None with none."""
    placed = p.placement()
    solids = [_Solid(place_corners(part.tris, placed.to_world), part.name, is_closed(part.tris),
                     *_islands(part.tris), part.tris, placed.to_world, turned=part.turned,
                     solid=has_inside(part.tris))
              for part in view.solids()
              if not part.bends and len(part.tris)]
    return _Body(solids) if solids else None


def _nested(x: _Solid, y: _Solid) -> bool:
    """Whether one part lies inside the other's closed mesh, with no surface crossing."""
    return any(b.closed and b.index.inside(a.probes).any() for a, b in ((x, y), (y, x)))


Seated = frozenset[tuple[str, str]]
"""(part of the first body, part of the second) pairs a seated plug excuses."""


def _gap(a: _Body, b: _Body, within: float, seated: Seated = frozenset()) -> float:
    """The nearest distance between the two bodies' solids: 0 when they touch, cross or nest.
    Exact when at most `within`; a larger answer is only some value over `within`. A pair of parts
    in `seated` (a plug in its socket) is not measured."""
    best = float("inf")
    for x in a.solids:
        for y in b.solids:
            if (x.name, y.name) in seated:
                continue
            if (x.lo - within > y.hi).any() or (y.lo - within > x.hi).any():
                continue
            gap = surface_gap(x.index, y.index, within)
            boxes_meet = bool((x.lo <= y.hi).all() and (y.lo <= x.hi).all())
            if gap == 0.0 or (boxes_meet and _nested(x, y)):
                return 0.0
            best = min(best, gap)
    return best


@dataclass(frozen=True)
class _Shared:
    """What two bodies share space at, place by place (`_shared`)."""

    top: np.ndarray  # (K,) how high the host's top goes at each place that has the host under it
    depth: np.ndarray  # (K,) how far up the piece must go there to stand on that top
    pushes: np.ndarray  # (M, 3) the normal of the face that pushes the piece at each place, 0 for none


def _reach(solids: list[_Solid], points: np.ndarray, way: np.ndarray, noise: float) -> np.ndarray:
    """How far each point goes on along the unit `way` in the stuff of these parts together: from part
    to part where they meet, to float `noise`. 0 for a point that none holds.

    A line out of a closed part meets it somewhere. One that passes over the edge two small triangles
    share can slip between them by float rounding, and is then read a hair to either side; only round the
    air of a room of one shell does the stuff go on for ever."""
    far, todo = np.zeros(len(points)), np.arange(len(points))
    while len(todo):
        at, step = points[todo] + (far[todo] + noise)[:, None] * way, np.zeros(len(todo))
        for s in solids:
            rest = np.nonzero(step == 0.0)[0]
            held = rest[s.holds(at[rest])]
            step[held] = s.index.along(at[held], way) + noise
            lost = held[np.isinf(step[held])]
            if len(lost):
                near = np.stack([s.index.along(at[lost] + side * noise * np.roll(way, 1), way)
                                 for side in (1.0, -1.0)])
                step[lost] = np.where(np.isinf(near).all(axis=0), np.inf,
                                      np.where(np.isinf(near), 0.0, near).max(axis=0) + noise)
        far[todo] += step
        todo = todo[(step > 0.0) & np.isfinite(step)]
    return far


def _overlaps(x: _Solid, y: _Solid, noise: float) -> Iterator[tuple[np.ndarray, ...]]:
    """Where an underside of `x` lies lower than a top of `y`: for each pair of their triangles, over the
    outline the two share seen from above, the normal of the underside turned to look up, (K, 3); the
    middle of the outline on the underside, (K, 3); how far over that the top lies, and how far at most
    over the outline; and how high the top goes. An outline no wider than float `noise` is a side of one
    in the plane of a side of the other: nothing is shared."""
    if not ((x.lo < y.hi).all() and (y.lo < x.hi).all()):
        return
    pairs = 0
    for at, count, height in heights_over(x.tris[x.air[:, 1] < -NO_DIRECTION],
                                          y.tris[y.air[:, 1] > NO_DIRECTION]):
        pairs += len(at)
        if pairs > MAX_SURFACE_SAMPLES:
            raise Unmeasurable(f"what the two share is read from more than the kit's cap of "
                               f"{MAX_SURFACE_SAMPLES:.3g} pairs of triangles")
        used = np.arange(at.shape[1]) < count[:, None]
        at, height = np.where(used[..., None], at, at[:, :1]), np.where(used, height, 0.0)
        fan = at[:, 1:] - at[:, :1]
        area = 0.5 * np.cross(fan[:, :-1], fan[:, 1:]).sum(axis=1)  # along the underside's normal
        area *= np.sign(area[:, 1:2])
        most = height.max(axis=1)
        across = np.linalg.norm(np.ptp(at[..., [0, 2]], axis=1), axis=1)
        keep = (area[:, 1] > noise * across) & (most > noise)
        at, area, height, count = at[keep], area[keep], height[keep], count[keep, None]
        yield (area / np.linalg.norm(area, axis=1)[:, None],
               (at * used[keep, :, None]).sum(axis=1) / count,
               height.sum(axis=1) / count[:, 0], most[keep], (at[..., 1] + height).max(axis=1))


def _shared(a: _Body, b: _Body, noise: float) -> _Shared:
    """The places where the solid parts of the two share space, each read on its own (`_ways_out`):
    whether the host is under the piece `a` there, how deep the piece is in it, and which face pushes
    the piece.

    Every line up through shared space enters it by an underside of `a` and leaves it by a top of `b`,
    so the pairs of those faces that lie over each other (`_overlaps`) name every place. Where that
    underside is within 45 degrees of level, and no face of the host but tops lies nearer to that top
    than the piece is deep, up is the shortest way out, and no line is followed."""
    ours, theirs = ([s for s in body.solids if s.solid] for body in (a, b))
    found = [row for x in ours for y in theirs for row in _overlaps(x, y, noise)]
    if not found:
        return _Shared(np.zeros(0), np.zeros(0), np.zeros((0, 3)))
    own, middle, height, depth, top = (np.concatenate(g) for g in zip(*found, strict=True))
    out = any(tri_tri_cut(x.tris[x.looks_up], y.index) > 0.0 for x in ours for y in theirs
              if x.looks_up.any())
    others = _index(np.concatenate([y.tris[~y.looks_up] for y in theirs]))
    under = (own[:, 1] >= BEARING_WALL_COSINE - NO_DIRECTION) & (not out)
    if others is not None and not out:
        under &= others.closest(middle + height[:, None] * UP).dist >= height
    rest, push = np.nonzero(~under)[0], np.where(under[:, None], UP, own)
    for start in range(0, len(rest), CHUNK):
        rows = rest[start:start + CHUNK]
        under[rows], far, push[rows] = _ways_out(
            ours, theirs, own[rows], middle[rows], height[rows], out, noise)
        depth[rows] = np.maximum(far, depth[rows])
    return _Shared(top[under], depth[under], push)


def _ways_out(ours: list[_Solid], theirs: list[_Solid], own: np.ndarray, foot: np.ndarray,
              height: np.ndarray, out: bool, noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each place on its own: the line up from `foot`, on an underside of the piece whose normal turned
    up is `own`, to a top of the host `height` over it. (Whether the host is under the piece there, how
    far up is out, and the unit normal of the face that pushes the piece, 0 where none is known.) A
    place where air lies between is none.

    To be out of the host along a line, the piece goes as far as the host goes on ahead of a point that
    both hold, and as far as the piece reaches back behind it. Each of `WAYS` is read at the middle of
    the stretch both hold: its top end can lie in another face's place, as in the ceiling that a
    cabinet pressed into the wall meets too. Where up is the shortest and leads through a face within
    45 degrees of level, the host is under the piece.

    That face then pushes the piece up. But a side of the piece steeper than 45 degrees that only runs
    past the top, as a leg does pressed into the edge of a low platform, is pushed along its own
    normal: the top holds it up only where the side ends (`_side_low`), no deeper than the next way out
    is long.

    Two places have no host under them whatever way is shortest: where the piece has gone right through
    its host, further than the piece is wide there (a post through a board), and where the host has
    come `out` through a top of the piece (a beam through a rug)."""
    under, far, push = np.zeros(len(foot), dtype=bool), np.zeros(len(foot)), np.zeros_like(foot)
    over = _reach(ours, foot, UP, noise)  # of the piece, and of the host from its top down
    back = _reach(theirs, foot + height[:, None] * UP, -UP, noise)
    low, high = np.maximum(height - back, 0.0), np.minimum(height, over)
    met = np.nonzero(high - low > noise)[0]
    point = foot[met] + ((low + high) / 2)[met, None] * UP
    host_on, piece_on = (np.stack([_reach(s, point, way, noise) for way in WAYS], axis=1)
                         for s in (theirs, ours))
    half, each = len(WAYS) // 2, np.arange(len(met))
    piece_back = np.roll(piece_on, half, axis=1)
    away = host_on + piece_back
    way = 1 + away[:, 1:].argmin(axis=1)
    other = away[each, way]
    way[away[:, 0] <= other + noise] = 0
    face = _normal_at(theirs, point + host_on[each, way][:, None] * WAYS[way])
    looks_up = face[:, 1] >= BEARING_WALL_COSINE - NO_DIRECTION
    wide = (piece_on + piece_back)[:, 1:half].min(axis=1)
    through = (piece_on[:, half] - host_on[:, half] > wide) | (
        out & (piece_on[:, 0] < host_on[:, 0] - noise))
    holds = (way == 0) & looks_up & ~through
    ends = (own[met, 1] >= BEARING_WALL_COSINE - NO_DIRECTION) | (
        foot[met, 1] + height[met] - _side_low(ours, foot[met]) <= other)
    push[met] = np.where((holds & ends)[:, None], UP, np.where(holds[:, None], own[met], np.where(
        looks_up[:, None], 0.0, face)))
    under[met], far[met] = holds, away[:, 0]
    return under, far, push


def _side_low(solids: list[_Solid], points: np.ndarray) -> np.ndarray:
    """How low the side of these parts nearest to each point goes (`_Solid.sides`), inf with none."""
    near, low = np.full(len(points), np.inf), np.full(len(points), np.inf)
    for s in solids:
        if s.sides is not None:
            got = s.sides[0].closest(points)
            low = np.where(got.dist < near, s.sides[1][got.face], low)
            near = np.minimum(near, got.dist)
    return low


def _normal_at(solids: list[_Solid], points: np.ndarray) -> np.ndarray:
    """The normal of the face of these parts nearest to each point."""
    near = [s.index.closest(points) for s in solids]
    part = np.argmin([n.dist for n in near], axis=0)
    out = np.zeros((len(points), 3))
    for k, (s, n) in enumerate(zip(solids, near, strict=True)):
        out[part == k] = s.air[n.face[part == k]]
    return out


def _lift(shared: _Shared, points: np.ndarray, touch: float, noise: float) -> np.ndarray:
    """How far to raise the piece to part it from what lies under it, asked at each of these points of
    it: the most it is sunk in a top that goes as high as the point, to `touch`, and `touch` over the
    cosine of 45 degrees more, which takes it `touch` off a face within 45 degrees of level. A top
    lower than the point has not to do with a touch there: a pole deep in the floor lifts no plate off
    the kerb beside it."""
    order = np.argsort(-shared.top)
    most = np.concatenate([[0.0], np.maximum.accumulate(shared.depth[order])])
    return most[np.searchsorted(-shared.top[order], touch - points[:, 1], side="right")] \
        + (touch + noise) / BEARING_WALL_COSINE


def _open_cut(a: _Body, b: _Body, touch: float) -> bool:
    """Whether a part of `a` cuts a face of `b` that lies more level than upright, each reaching
    more than `touch` past the other, and one of the two parts is open: it has no inside, so
    `_shared` cannot say what holds the piece there. A cut in an upright face alone is a touch from
    the side, whatever is open."""
    for y in b.solids:
        level = np.abs(y.air[:, 1]) > BEARING_WALL_COSINE
        for x in a.solids:
            if (x.solid and y.solid) or not level.any() or (x.lo > y.hi).any() \
                    or (y.lo > x.hi).any():
                continue
            if tri_tri_cut(x.index, y.tris[level], graze=touch) > 0.0:
                return True
    return False


def _both_sides(solid: _Solid) -> np.ndarray:
    """The part's triangles; an open part's a second time facing the other way, for it has no
    outer side."""
    tris = solid.tris
    return tris if solid.solid else np.concatenate([tris, tris[:, ::-1]])


def _carried(a: _Body, b: _Body, touch: float, noise: float, shared: _Shared) -> bool:
    """Whether `b` holds `a` up: the pushes of the faces between them add up to one within 45 degrees
    of straight up (`_push_up`), as those of a level top do, of the two walls of a groove, or of a
    steep slope and the upright wall that keeps the piece on it. The faces are those of the places
    where the two share space (`_shared`), and those that `a`'s surface lies on (`faces_overlap`,
    bearing's reading). A touch along a line only, of no area on `b` past float `noise`, holds nothing,
    and a slant of no more than `noise` across the whole patch is none. Each touching face is weighed
    by its own size, never by how far apart they lie: the four feet of a table are small. A steep side
    of the piece on a face that looks up is read as in `_ways_out`: it stands on that face where it
    ends, as at the point of a foot, and beside the round edge of a slab it goes on down and is pushed
    along its own normal."""
    if _push_up(shared.pushes) >= BEARING_WALL_COSINE - NO_DIRECTION:
        return True
    normals, corners, owns = [np.zeros((0, 3))], [np.zeros((0, 8, 3))], [np.zeros((0, 3))]
    for x in a.solids:
        for y in b.solids:
            if (x.lo - touch > y.hi).any() or (y.lo - touch > x.hi).any():
                continue
            ours, theirs = _both_sides(x), _both_sides(y)
            on_a, on_b = contact_faces(ours, theirs, touch, touch)
            if on_a.any():
                _, normal, patch, own = faces_overlap(ours[on_a], theirs[on_b], touch, touch, noise)
                normals.append(normal)
                corners.append(patch)
                owns.append(own)
    normal, patch, own = (np.concatenate(g) for g in (normals, corners, owns))
    slant = noise / max(patch_extent(patch), noise) if len(patch) else 0.0
    level = normal[:, 1] >= BEARING_WALL_COSINE - slant
    flat = own[:, 1] <= NO_DIRECTION - BEARING_WALL_COSINE
    if has_face(patch[level & flat], noise):
        return True
    some = wide(patch, noise)
    normal, own, level, middle = normal[some], own[some], level[some], np.nanmean(patch[some], axis=1)
    if (middle[level, 1] - _side_low(a.solids, middle[level]) <= touch).any():
        return True
    normal = np.where(level[:, None], -own, normal)
    normal[np.abs(normal[:, 1]) <= slant, 1] = 0.0
    return _push_up(np.concatenate([normal, shared.pushes])) >= BEARING_WALL_COSINE - slant


def _push_up(normals: np.ndarray) -> float:
    """How near to straight up faces with these unit normals can push together: the cosine of the
    least angle between up and a sum of the normals, each taken 0 or more times. A contact pushes
    along its normal and never pulls, so that is every push the faces can give. 0 when none of them
    looks up.

    The sum nearest to up is found as non-negative least squares are (Lawson and Hanson's active
    set): take in the normal that brings the sum nearer fastest, solve again over those in use, and
    stop when none does. Three normals span the space, so the ones in use are never more than that
    and every choice among them is tried."""
    used, near = np.zeros((0, 3)), np.zeros(3)
    if not (normals[:, 1] > 0.0).any():
        return 0.0
    while True:
        gain = normals @ (UP - near)
        used = np.concatenate([used, normals[[int(gain.argmax())]]])
        best, left = None, np.linalg.norm(UP - near)
        for size in range(1, min(len(used), 3) + 1):
            for rows in map(list, combinations(range(len(used)), size)):
                share = np.linalg.lstsq(used[rows].T, UP, rcond=None)[0]
                got = share @ used[rows]
                if (share >= 0.0).all() and np.linalg.norm(UP - got) < left - NO_DIRECTION:
                    best, left, near = rows, np.linalg.norm(UP - got), got
        if best is None:
            return float(np.linalg.norm(near))
        used = used[best]


def _beside(a: _Body, b: _Body, touch: float, noise: float, shared: _Shared,
            seated: Seated = frozenset()) -> bool:
    """Whether `a` touches `b` on a face that does not hold it up, asked in one way of a piece that
    only touches and of one that is sunk: raised out of what lies under it (`_lift`), does it still
    touch there a face of `b` that does not look up? That lift takes the piece `touch` off a face
    within 45 degrees of level, and out of all that a softened edge of it falls away to; along an
    upright face, a steep one or one that looks down it stays as near as it was. What only lies over
    the piece, and is neared by the lift, is no touch."""
    def raised(points: np.ndarray) -> np.ndarray:
        return (_lift(shared, points, touch, noise) + unread)[:, None] * UP

    for x in a.solids:
        for y in b.solids:
            if (x.name, y.name) in seated or (x.lo - touch > y.hi).any() \
                    or (y.lo - touch > x.hi).any():
                continue
            # a face of a solid part that looks up is let go by the lift, or holds the piece up
            faces = _index(y.tris[~y.looks_up] if y.solid else y.tris)
            # how deep the piece is sunk in an open part is not read; over `touch` `_open_cut` says so
            unread = 0.0 if x.solid and y.solid else touch
            if faces is not None and (stays_near(x.index, faces, raised, touch)
                                      or _stays_in(x.index, y, faces, raised, touch)
                                      or _stays_in(faces, x, x.index, lambda at: -raised(at), touch)):
                return True
    return False


def _stays_in(corners: SurfaceIndex, solid: _Solid, faces: SurfaceIndex, move: Callable,
              within: float) -> bool:
    """Whether a corner of `corners` that lies in the stuff of `solid` still does once it is moved, or
    lies `within` of `faces`: what `stays_near` cannot ask of a surface deep in the other."""
    if not solid.solid:
        return False
    at = unique_rows(corners.tris.reshape(-1, 3))
    at = at[((at > solid.lo) & (at < solid.hi)).all(axis=1)]
    at = at[solid.holds(at)] if len(at) else at
    at = at + move(at)
    return bool(len(at)) and bool(solid.holds(at).any() or (faces.closest(at).dist <= within).any())


def _shared_depth(x: _Solid, y: _Solid, spacing: float, noise: float) -> float:
    """How far one part has gone into the other (0 when they share no space), read by
    `_contact.depth_as_drawn` from samples `spacing` apart, just under the skin of each part by more
    than the float `noise`. A part that is not closed holds no sample of the other."""
    if (x.lo > y.hi).any() or (y.lo > x.hi).any() or not (x.closed or y.closed):
        return 0.0
    return depth_as_drawn([Side(s.tris, s.index, s.closed, s.samples(spacing, noise)) for s in (x, y)])


def _meeting(filler: _Solid, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The rows of the filler's triangles whose boxes meet the box of these lines."""
    if not len(start):
        return np.zeros(0, dtype=int)
    lo = np.minimum(start, end).min(axis=0) - NO_DIRECTION
    hi = np.maximum(start, end).max(axis=0) + NO_DIRECTION
    return np.nonzero((filler.tri_hi >= lo).all(axis=1) & (filler.tri_lo <= hi).all(axis=1))[0]


def _through(filler: _Solid, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Whether each straight line from `start[i]` to `end[i]` lies in the filler's closed mesh
    (its surface and what it holds) for a stretch of positive length. Cut at every crossing of the
    surface, each piece of a line lies wholly in or wholly out, so the piece's middle says which.
    A line that runs along a face or an edge of the filler is in it. A line that only touches the
    filler at a point (it grazes an edge, or starts or ends on the surface and runs outside) is
    not."""
    through = np.zeros(len(start), dtype=bool)
    left = np.linalg.norm(end - start, axis=1)
    unit = (end - start) / np.maximum(left, NO_DIRECTION)[:, None]
    at = start.copy()
    meets = ((np.minimum(start, end) <= filler.hi + NO_DIRECTION).all(axis=1)
             & (np.maximum(start, end) >= filler.lo - NO_DIRECTION).all(axis=1))
    todo = np.nonzero(meets & (left > NO_DIRECTION))[0]
    local = filler.tris[_meeting(filler, start[todo], end[todo])]
    while len(todo):
        # to the next crossing, inf for none: only a triangle that meets the lines' own box can
        reach = ray_hits(local, at[todo], unit[todo]) if len(local) else np.full(len(todo), np.inf)
        step = np.minimum(reach, left[todo])
        middle = at[todo] + unit[todo] * (step / 2)[:, None]
        held = filler.index.inside(middle)
        skin = np.nonzero(~held & (middle >= filler.lo - NO_DIRECTION).all(axis=1)
                          & (middle <= filler.hi + NO_DIRECTION).all(axis=1))[0]
        held[skin] = filler.index.closest(middle[skin]).dist <= NO_DIRECTION  # on the surface
        through[todo] = held & (step > NO_DIRECTION)
        more = (reach < left[todo]) & ~through[todo]
        todo, step = todo[more], step[more]
        at[todo] += unit[todo] * step[:, None]
        left[todo] -= step
    return through


def _filled(start: np.ndarray, end: np.ndarray, fillers: Collection[_Solid],
            spacing: float = 0.0) -> np.ndarray:
    """Whether each place, the line from `start[i]` to `end[i]`, is filled: it runs through a
    filler (`_through`), or one end of it lies within `spacing` of a filler, where the pieces
    stand on it, or the floor meets its edge."""
    filled = np.zeros(len(start), dtype=bool)
    for filler in fillers:
        rest = np.nonzero(~filled)[0]
        filled[rest] = _through(filler, start[rest], end[rest])
        for ends in (start, end):
            on = ends[rest]
            near = np.nonzero(~filled[rest] & (on >= filler.lo - spacing).all(axis=1)
                              & (on <= filler.hi + spacing).all(axis=1))[0]
            filled[rest[near]] = filler.index.closest(on[near]).dist <= spacing
    return filled


def _near(mover: _Body, other: _Body, seated: Seated = frozenset(),
          fillers: Collection[_Solid] = (),
          spacing: float = 0.0) -> tuple[float, np.ndarray, np.ndarray]:
    """The nearest vertex of either body to a solid of the other, as `(distance, point on the
    mover, point on the other)`. It is the gap itself for facing flat sides and an upper bound on
    the gap otherwise. With fillers, a vertex is passed over when its place is filled (`_filled`).
    With none left the distance is infinite."""
    best = (float("inf"), np.zeros(3), np.zeros(3))
    for x in mover.solids:
        for y in other.solids:
            if (x.name, y.name) in seated:
                continue
            ours, theirs = (np.unique(s.tris.reshape(-1, 3), axis=0) for s in (x, y))
            to_y, to_x = y.index.closest(ours), x.index.closest(theirs)
            for dist, mine, there in ((to_y.dist, ours, to_y.point),
                                      (to_x.dist, to_x.point, theirs)):
                if fillers:
                    dist = np.where(_filled(mine, there, fillers, spacing), np.inf, dist)
                i = int(dist.argmin())
                if dist[i] < best[0]:
                    best = (float(dist[i]), mine[i], there[i])
    return best


def _hits(filler: _Solid, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """For each segment `start[i]` to `end[i]` and each triangle of the closed filler that meets
    the segments' joint box: -1 when the segment does not cross the triangle, else twice the
    triangle's plane plus 1 when the segment goes into the filler there. A segment crosses a
    triangle, edges included, going into the filler with length left to go, or coming out of it
    with length behind: it then has a stretch in the filler, as the segment along a flush side face
    of a rug does from the rug's top edge. Returns the matrix and the rows of the triangles."""
    meet = _meeting(filler, start, end)
    tris, normal = filler.tris[meet], filler.outward[meet]
    a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    along = end - start
    length = np.linalg.norm(along, axis=1)
    unit = along / np.maximum(length, NO_DIRECTION)[:, None]
    scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    out = np.full((len(start), len(tris)), -1, dtype=np.int64)
    if not len(tris):
        return out
    step = max(1, PAIR_BLOCK // len(tris))
    for at in range(0, len(start), step):
        rows = slice(at, at + step)
        pvec = np.cross(unit[rows, None, :], e2[None])
        det = np.einsum("tk,mtk->mt", e1, pvec)
        live = np.abs(det) > PARALLEL_SHARE * scale
        inv = 1.0 / np.where(live, det, 1.0)
        tvec = start[rows, None, :] - a[None]
        qvec = np.cross(tvec, e1[None])
        u = np.einsum("mtk,mtk->mt", tvec, pvec) * inv
        v = np.einsum("mk,mtk->mt", unit[rows], qvec) * inv
        t = np.einsum("tk,mtk->mt", e2, qvec) * inv
        entering = np.einsum("mk,tk->mt", unit[rows], normal) < 0.0
        long = length[rows, None]
        hit = (live & (u >= -NO_DIRECTION) & (v >= -NO_DIRECTION)
               & (u + v <= 1.0 + NO_DIRECTION)
               & np.where(entering, (t >= 0.0) & (t < long - NO_DIRECTION),
                          (t > NO_DIRECTION) & (t <= long)))
        out[rows] = np.where(hit, 2 * filler.planes[meet][None] + entering, -1)
    return out


def _meets2d(tri: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Whether each closed triangle `tri` (R, 3, 2) meets each segment `seg` (E, 2, 2), as an (R, E)
    matrix. A touch counts, and so does a doubt within `NO_DIRECTION` squared: the answer errs
    toward meeting."""
    tol = NO_DIRECTION * NO_DIRECTION
    tri, p, q = tri[:, None], seg[None, :, 0], seg[None, :, 1]

    def turn(o, u, v):  # which side of the line o -> u the point v lies on: -1, 0 (doubt), 1
        c = (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) \
            - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0])
        return np.where(np.abs(c) <= tol, 0, np.sign(c))

    corners = [tri[:, :, k] for k in range(3)]
    meets = np.zeros(np.broadcast_shapes(tri.shape[:2], p.shape[:2]), dtype=bool)
    for x in (p, q):  # an end of the segment inside the triangle
        sides = [turn(corners[k], corners[(k + 1) % 3], x) for k in range(3)]
        meets |= ((np.minimum.reduce(sides) >= 0) | (np.maximum.reduce(sides) <= 0))
    for k in range(3):  # or the segment crossing an edge of it
        u, v = corners[k], corners[(k + 1) % 3]
        meets |= (turn(u, v, p) * turn(u, v, q) <= 0) & (turn(p, q, u) * turn(p, q, v) <= 0)
    return meets


def _touches(solid: _Solid, plane: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Whether each triangle `tri[i]` (N, 3, 3), lying in the plane `plane[i]` of the solid, meets
    a border edge of that plane's flat regions. A triangle that touches none lies wholly in the
    region of one of its points, or wholly out of it, being connected."""
    out = np.zeros(len(tri), dtype=bool)
    for g in np.unique(plane):
        edges = solid.edges[solid.edge_plane == g]
        if not len(edges):
            continue
        rows = np.nonzero(plane == g)[0]
        axes = [k for k in range(3) if k != int(np.abs(solid.plane_eq[0][g]).argmax())]
        step = max(1, PAIR_BLOCK // len(edges))
        for at in range(0, len(rows), step):
            part = rows[at:at + step]
            out[part] = _meets2d(tri[part][:, :, axes], edges[:, :, axes]).any(axis=1)
    return out


def _facing(tris: np.ndarray, near, solid: _Solid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For triangles, with `near` the nearest point on a mesh `solid` of each of their three
    corners: the rows whose corners all have their nearest face in one plane, each straight above
    it (the lines are parallel to its normal), all on one side of it, with the three nearest
    points forming a triangle that touches no border of the plane's flat regions, so that it lies
    wholly in them; the farthest corner's distance from the plane; and the plane."""
    rows = len(tris)
    plane = solid.planes[near.face].reshape(rows, 3)
    line = (near.point - tris.reshape(-1, 3)).reshape(rows, 3, 3)
    normal = near.normal.reshape(rows, 3, 3)
    height = -np.einsum("rck,rck->rc", line, normal)  # above the face's plane
    one = (plane[:, 0] == plane[:, 1]) & (plane[:, 1] == plane[:, 2])
    real = np.linalg.norm(normal, axis=2).min(axis=1) > 0.5  # a degenerate face has no plane
    straight = (np.linalg.norm(np.cross(line, normal), axis=2) <= NO_DIRECTION).all(axis=1)
    side = (height >= -NO_DIRECTION).all(axis=1) | (height <= NO_DIRECTION).all(axis=1)
    ok = one & real & straight & side
    face = near.face.reshape(rows, 3)
    idx = np.nonzero(ok & ~((face[:, 0] == face[:, 1]) & (face[:, 1] == face[:, 2])))[0]
    ok[idx] = ~_touches(solid, plane[idx, 0], near.point.reshape(rows, 3, 3)[idx])
    return ok, np.abs(height).max(axis=1), plane[:, 0]


def _stands(tris: np.ndarray, fillers: Collection[_Solid], spacing: float) -> np.ndarray:
    """Which triangles lie wholly within `spacing` of a filler, so that every place that starts on
    one has an end the filler holds (`_filled`). The corners of such a triangle each have their
    nearest point in one flat region of the filler, straight under them, within `spacing`: the
    distance to that region's plane is affine over the triangle, and the nearest point of each of
    its points is no farther than the point under it, so no point of it is farther than a
    corner."""
    done = np.zeros(len(tris), dtype=bool)
    for filler in fillers:
        rest = np.nonzero(~done & (tris.min(axis=1) <= filler.hi + spacing).all(axis=1)
                          & (tris.max(axis=1) >= filler.lo - spacing).all(axis=1))[0]
        if not len(rest):
            continue
        ok, far, _ = _facing(tris[rest], filler.index.closest(tris[rest].reshape(-1, 3)), filler)
        done[rest[ok & (far <= spacing)]] = True
    return done


def _runs_in(filler: _Solid, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """For each row of three parallel lines `start[r, k]` to `end[r, k]`, whether every line
    between them has a stretch in the filler. The three lines cross triangles of one plane of the
    filler, all going in or all coming out (`_hits`); the points where the lines between them cross
    that plane are those of the three, moved by an affine map, so they form a triangle (the three
    crossings); and when it touches no border of the plane's flat regions, it lies wholly in them
    (as the one crossed lies in one), and so does every crossing. The height at which a line meets
    the plane, like its length, is affine, so the stretch has length left or behind at each."""
    done = np.zeros(len(start), dtype=bool)
    block = max(1, PAIR_BLOCK // max(1, len(filler.tris) * 3))
    for at in range(0, len(start), block):
        rows = np.arange(at, min(at + block, len(start)))
        s, e = start[rows].reshape(-1, 3), end[rows].reshape(-1, 3)
        key = _hits(filler, s, e).reshape(len(rows), 3, -1)
        done[rows[(key >= 0).all(axis=1).any(axis=1)]] = True  # one triangle crossed by all three
        row, tri = np.nonzero(key[:, 0] >= 0)
        pairs = np.unique(np.column_stack([row, key[row, 0, tri]]), axis=0)
        if not len(pairs):
            continue
        row, kind = pairs[:, 0], pairs[:, 1]
        both = ((key[row, 1] == kind[:, None]).any(axis=1)
                & (key[row, 2] == kind[:, None]).any(axis=1))
        row, kind = row[both], kind[both]
        if not len(row):
            continue
        n, d = (v[kind // 2] for v in filler.plane_eq)
        a, b = start[rows][row], end[rows][row]
        unit = (b - a) / np.maximum(np.linalg.norm(b - a, axis=2), NO_DIRECTION)[..., None]
        reach = (d[:, None] - np.einsum("pk,pck->pc", n, a)) / np.einsum("pk,pck->pc", n, unit)
        crossing = a + unit * reach[..., None]
        clear = ~_touches(filler, kind // 2, crossing)
        done[rows[row[clear]]] = True
    return done


def _settled(tris: np.ndarray, near, y: _Solid, fillers: Collection[_Solid]) -> np.ndarray:
    """Which triangles have every place filled: a proof, not a sample. `near` holds the nearest
    point on `y` of each corner. Three things must hold, and each is tested.

    The nearest point of every point of the triangle is straight under it in one flat region of
    `y`: the corners' nearest points lie in one plane with the lines parallel to its normal, and
    form a triangle wholly in the plane's flat regions (`_facing`), so by an affine map so do those
    of the points between; and the part of `y` outside the plane lies farther from the triangle's
    centre, less its radius, than the farthest corner is from the plane (`_Solid.farther`), so no
    other part of `y` is nearer to any point of it. The triangles that lie in the plane are never
    nearer than the plane itself.

    All the lines then run straight to the plane, and when they run in a filler together
    (`_runs_in`), so do the lines between."""
    rows = len(tris)
    ok, far, plane = _facing(tris, near, y)
    idx = np.nonzero(ok)[0]
    done = np.zeros(rows, dtype=bool)
    if not len(idx):
        return done
    centre = tris[idx].mean(axis=1)
    radius = np.linalg.norm(tris[idx] - centre[:, None], axis=2).max(axis=1)
    idx = idx[y.farther(plane[idx], centre, radius, far[idx])]
    if not len(idx):
        return done
    start, end = tris[idx], near.point.reshape(rows, 3, 3)[idx]
    for filler in fillers:
        rest = np.nonzero(~done[idx])[0]
        if not len(rest):
            break
        done[idx[rest]] = _runs_in(filler, start[rest], end[rest])
    return done


def _split(tris: np.ndarray) -> np.ndarray:
    """Each triangle cut into four by its edges' midpoints."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return np.concatenate([np.stack(t, axis=1)
                           for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])


def _ordered(tris: np.ndarray, cell: float) -> np.ndarray:
    """The triangles in order of the `cell`-sized box their centre lies in, so that a run of them
    lies close together and its lines meet few triangles of a filler."""
    if len(tris) < 2:
        return tris
    cells = np.floor(tris.mean(axis=1) / cell).astype(np.int64)
    return tris[np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))]


def _refine(tris: np.ndarray, y: _Solid, reach: float, spacing: float,
            fillers: Collection[_Solid]) -> tuple[np.ndarray, float]:
    """One step of the search on `tris`, triangles of one piece, against the solid `y` of the
    other: the triangles still to cut, and the least distance, under `reach`, of an unfilled
    corner (infinite for none). A triangle is dropped when it lies `reach` or more from `y` (the
    box of `y` and the triangle's centre, less its radius, each bound the distance from below),
    when every place on it is filled (`_stands`, `_settled`), or when no side is longer than
    `spacing`."""
    apart = np.maximum(0.0, np.maximum(tris.min(axis=1) - y.hi, y.lo - tris.max(axis=1)))
    tris = tris[np.linalg.norm(apart, axis=1) < reach]
    if not len(tris):
        return tris, float("inf")
    centre = tris.mean(axis=1)
    radius = np.linalg.norm(tris - centre[:, None], axis=2).max(axis=1)
    tris = tris[y.index.closest(centre).dist - radius < reach]
    if not len(tris):
        return tris, float("inf")
    near = y.index.closest(tris.reshape(-1, 3))
    whole = _stands(tris, fillers, spacing)
    rest = np.nonzero(~whole)[0]
    corner = (3 * rest[:, None] + np.arange(3)).ravel()
    whole[rest] = _settled(tris[rest], Nearest(*(v[corner] for v in near)), y, fillers)
    keep = np.repeat(~whole, 3)
    tris, corners = tris[~whole], tris[~whole].reshape(-1, 3)
    dist, point = near.dist[keep], near.point[keep]
    under = np.nonzero(dist < reach)[0]
    free = ~_filled(corners[under], point[under], fillers, spacing)
    found = float(dist[under][free].min()) if free.any() else float("inf")
    sides = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
    return tris[sides > spacing], found


def _unfilled_gap(a: _Body, b: _Body, limit: float, spacing: float,
                  fillers: Collection[_Solid], seated: Seated = frozenset(),
                  exact: float = 0.0, up: np.ndarray = UP) -> tuple[float, bool]:
    """The nearest distance between the two bodies at a place that nothing fills, infinite for
    none, and whether the search ran to its end. `a` is the piece on top, `exact` the true gap
    between the bodies (`_gap`), which no place can beat, and `up` the way up of what `a` stands
    on. A place is a point of one solid with its nearest point on a solid of the other body, under
    `limit` apart. It is filled when its line runs through a filler or either end is within
    `spacing` of one (`_filled`).

    The places searched: every corner of every triangle of `a`'s solids within `limit` of the
    other, each triangle cut in four until its longest side is at most `spacing`, and dropped when
    it lies too far from the other solid to hold a place nearer than the best so far, or when every
    place on it is filled (`_stands`, `_settled`); and the corners of `b`'s triangles. Each island
    of a part of `b` is searched alone, parted at the height of the solid's lowest point
    (`_Solid.parted`), so a post is a place of its own whether it is a second shell of a floor's
    part or welded into the floor's mesh. A slope of the floor that looks up more than sideways
    and starts beside the piece is not parted from it: it goes unread where the floor under the
    piece is nearer. A point of `a`'s surface lies within one `spacing` of a corner searched, and
    the distance to the other solid changes at most as fast as the point moves, so the gap read
    against each of these solids is larger than the least by at most `spacing`
    where the places around it are unfilled too; an unfilled strip narrower than `spacing` can be
    missed. The search stops when the best is within `spacing` of `exact`. When
    the triangles examined pass the kit's cap it returns the best, not known to be the least, if
    that is under `limit` (that place is real), and raises `Unmeasurable` otherwise."""
    best, spent = float("inf"), 0
    solids = [(surface_gap(x.index, y.index, limit), x, y) for x in a.solids for z in b.solids
              if (x.name, z.name) not in seated
              for y in z.parted(float((x.tris @ up).min()), up)
              if not ((x.lo - limit > y.hi).any() or (y.lo - limit > x.hi).any())]
    for gap, x, y in sorted(solids, key=lambda s: s[0]):  # the nearest first: it prunes the rest
        if gap >= limit:
            break
        tris = _ordered(x.tris[((x.tri_lo <= y.hi + limit)
                                & (x.tri_hi >= y.lo - limit)).all(axis=1)], limit)
        while len(tris):
            spent += len(tris)
            if spent > MAX_SURFACE_SAMPLES:
                if best < limit:
                    return best, False
                raise Unmeasurable(f"the places of the pair, found by cutting triangles until "
                                   f"a side is at most {spacing:.3g}, pass the kit's cap of "
                                   f"{MAX_SURFACE_SAMPLES:.3g} triangles")
            cut = []
            for at in range(0, len(tris), CHUNK):
                kept, found = _refine(tris[at:at + CHUNK], y, min(limit, best - spacing / 2),
                                      spacing, fillers)
                best = min(best, found)
                if best <= exact + spacing:
                    return best, True
                cut.append(kept)
            tris = _ordered(_split(np.concatenate(cut)), limit)
        corners = np.unique(y.tris.reshape(-1, 3), axis=0)
        corners = corners[((corners >= x.lo - limit) & (corners <= x.hi + limit)).all(axis=1)]
        if len(corners):
            near = x.index.closest(corners)
            under = np.nonzero(near.dist < min(limit, best))[0]
            free = ~_filled(corners[under], near.point[under], fillers, spacing)
            if free.any():
                best = min(best, float(near.dist[under][free].min()))
                if best <= exact + spacing:
                    return best, True
    return best, True


# --- the items of a layout --------------------------------------------------------------------


@dataclass(frozen=True)
class _Pair:
    layout: Layout
    a: LayoutPlacement  # for a meant contact, the placement that names it; for a gap pair held
    # apart by a chain, the one on top
    b: LayoutPlacement
    joint: str = ""  # "rests on" or "against" for a meant contact, "" for a gap pair
    between: tuple[LayoutPlacement, ...] = ()  # a gap pair's chain of `rests_on`, `a` to `b`:
    # the placements strictly between them (a rug between a chair and the floor)

    @property
    def meant(self) -> bool:
        """Whether the pair is a declared contact that must touch, not a gap pair."""
        return bool(self.joint)

    @property
    def both(self) -> bool:
        """Whether the pair's host is named for two contacts, under the piece and beside it:
        in `rests_on` and `against`, or twice in `against`."""
        named = self.a.against.count(self.b.id)
        return named == 2 or (named == 1 and self.a.rests_on == self.b.id)

    @property
    def first(self) -> bool:
        """Whether this is the first item of its two placements: the one their seated plug is
        judged on. A host named in `rests_on` and `against` has two items."""
        return not (self.joint == AGAINST and self.a.rests_on == self.b.id)

    @property
    def by_length(self) -> bool:
        """Whether the pair's rule reads the contact length of `a`'s piece: a meant contact
        touches within it, and near places of a gap pair held apart by a chain lie that far
        apart."""
        return bool(self.joint or self.between)

    @property
    def item(self) -> str:
        if self.meant:
            return f"{self.layout.name} {self.a.id} {self.joint} {self.b.id}"
        first, second = sorted((self.a.id, self.b.id))
        return f"{self.layout.name} {first} x {second}"


def _on(a: LayoutPlacement, b: LayoutPlacement) -> bool:
    return a.on is not None and a.on.piece == b.id


def _joint(a: LayoutPlacement, b: LayoutPlacement) -> str:
    """How `a` names `b` as a meant contact: "rests on", "against", or "" for neither."""
    if a.rests_on == b.id:
        return "rests on"
    return "against" if b.id in a.against else ""


def _gap_pair(layout: Layout, a: LayoutPlacement, b: LayoutPlacement) -> _Pair:
    """An unjoined pair. When one reaches the other through a chain of `rests_on` (a chair on a
    rug, the rug on the floor), that one goes first and `between` holds the placements between."""
    for top, bottom in ((a, b), (b, a)):
        between, held = [], top
        while held.rests_on is not None and held.rests_on != bottom.id:
            held = layout.placements[held.rests_on]
            between.append(held)
        if held.rests_on == bottom.id:
            return _Pair(layout, top, bottom, between=tuple(between))
    return _Pair(layout, a, b)


def _held_pairs(layout: Layout, a: LayoutPlacement, b: LayoutPlacement, joint: str
                ) -> Iterator[_Pair]:
    """The meant contacts `a` names with `b`: two when it rests on `b` and is against it too."""
    yield _Pair(layout, a, b, joint)
    if joint == RESTS and b.id in a.against:
        yield _Pair(layout, a, b, AGAINST)


def _pairs(layout: Layout, ids: Collection[str]) -> Iterator[_Pair]:
    """Every pair of these placements: the meant contacts (`rests_on` before `against`, the naming
    placement first), an unjoined pair, and not a pair joined by `on` (the receiver's)."""
    placed = [layout.placements[i] for i in ids]
    for n, a in enumerate(placed):
        for b in placed[n + 1:]:
            ab, ba = _joint(a, b), _joint(b, a)
            if ab == "rests on" or (ab and ba != "rests on"):
                yield from _held_pairs(layout, a, b, ab)
            elif ba:
                yield from _held_pairs(layout, b, a, ba)
            elif not (_on(a, b) or _on(b, a)):
                yield _gap_pair(layout, a, b)


def _joins(layout: Layout, p: LayoutPlacement) -> int:
    """How many placements of the layout `p` is joined to, by `on`, `rests_on` or `against`."""
    return sum(1 for q in layout.placements.values() if q is not p
               and (_on(p, q) or _on(q, p) or _joint(p, q) or _joint(q, p)))


def _moved(ctx: SceneCtx, layout: Layout, p: LayoutPlacement, delta: np.ndarray) -> SceneCtx:
    position = tuple(float(v) for v in np.asarray(p.position, dtype=float) + delta)
    moved = dataclasses.replace(p, position=position)
    layout = dataclasses.replace(layout, placements={**layout.placements, p.id: moved})
    return dataclasses.replace(ctx, layouts={**ctx.layouts, layout.name: layout})


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return None if n < NO_DIRECTION else v / n


class _Scan:
    """One scene's layouts: which placements it can measure, and their bodies on demand."""

    def __init__(self, ctx: SceneCtx) -> None:
        self.ctx = ctx
        self.views: dict[str, PieceView] = {v.key: v for v in measured_pieces(ctx, KINDS)}
        self._bodies: dict[tuple[str, str], _Body | None] = {}
        self.lost: dict[str, str] = {}  # item -> why it could not be read: `Unmeasured`
        self.sinks: dict[str, float] = {}  # a resting pair's item -> how deep it is sunk
        self._read = False  # whether every pair has been judged once
        self._faults: dict[str, str | None] = {}  # item -> what `_near_fault` read, kept
        self.dry: dict[int, _Scan] = {}  # a planted scene (by id) -> its scan, run by the plants
        self.unplanted: dict[str, str] = {}  # item -> why no plant of it can be measured
        self._units: list[PlantUnit] | None = None

    @property
    def limit(self) -> float:
        return MIN_GAP_M * self.ctx.style.units_per_metre

    def view(self, p: LayoutPlacement) -> PieceView | None:
        return self.views.get(piece_key(p.pack, p.piece))

    def body(self, layout: Layout, p: LayoutPlacement) -> _Body | None:
        key = (layout.name, p.id)
        if key not in self._bodies:
            view = self.view(p)
            self._bodies[key] = None if view is None else _body(view, p)
        return self._bodies[key]

    def seated(self, layout: Layout, p: LayoutPlacement, q: LayoutPlacement) -> Seated:
        """The (part of p, part of q) pairs a connector seats between the two placements, in
        either direction: a connector of p's piece whose end names this layout and q, or the
        reverse. Empty when no end does."""
        pairs = set(self._seats(layout, p, q)[0])
        pairs |= {(mine, theirs) for theirs, mine in self._seats(layout, q, p)[0]}
        return frozenset(pairs)

    def unseated(self, layout: Layout, p: LayoutPlacement, q: LayoutPlacement) -> list[str]:
        """Why a connector end that plugs one of the two into the other seats nothing: the
        records it needs (`End.plug`, `Mount.part`) are missing. Empty when none is."""
        return self._seats(layout, p, q)[1] + self._seats(layout, q, p)[1]

    def _seats(self, layout: Layout, cable: LayoutPlacement, host: LayoutPlacement
               ) -> tuple[set[tuple[str, str]], list[str]]:
        """((plug part of `cable`'s piece, part of `host`'s piece its mount names) for each end
        of a connector of `cable`'s piece that plugs into a mount of `host`, why an end seats
        nothing). The plug is the end's `plug` and every part resting on it; the host part is
        the mount's `part`. An end or mount that names none seats nothing and is said so; it is
        never guessed from the geometry. The cable's piece must have one placement in the layout,
        as `connectors` reads it; else nothing is seated."""
        cview, hview = self.view(cable), self.view(host)
        if cview is None or hview is None:
            return set(), []
        if len(placements_of(layout, cable.pack, cable.piece)) != 1:
            return set(), []
        seats: set[tuple[str, str]] = set()
        said: list[str] = []
        for conn in cview.piece.connectors:
            for end in conn.ends:
                if end.host.is_self or end.layout != layout.name or end.host.piece != host.id:
                    continue
                mount = next((m for m in hview.piece.mounts if m.id == end.host.id), None)
                if mount is None:
                    continue
                where = f"{cview.key} {conn.id} into {hview.key} {mount.id}"
                if end.plug is None:
                    said.append(f"{where}: the end names no plug")
                elif mount.part is None:
                    said.append(f"{where}: the mount names no host part")
                else:
                    mine, theirs = (self._solid_names(layout, p) for p in (cable, host))
                    plug = {p.name for p in family(cview.parts, end.plug)} & mine
                    if mount.part not in theirs:
                        said.append(f"{where}: the mount's part {mount.part} is no solid with "
                                    f"geometry")
                    elif not plug:
                        said.append(f"{where}: the end's plug {end.plug} is no solid with "
                                    f"geometry")
                    else:
                        seats |= {(name, mount.part) for name in plug}
        return seats, said

    def _solid_names(self, layout: Layout, p: LayoutPlacement) -> set[str]:
        """The names of the placement's solid parts that have triangles (see `_body`)."""
        body = self.body(layout, p)
        return set() if body is None else {s.name for s in body.solids}

    def touch(self, p: LayoutPlacement) -> float | None:
        """The placement's piece's contact length, None when the piece declares no view."""
        return self.view(p).contact

    def unjudged(self, pair: _Pair) -> str | None:
        """Why the rule of this pair cannot be read, or None when it can. A meant contact needs the
        naming piece's contact length; a pair that a seated plug excuses needs the shorter of its
        two pieces' lengths to bound how far the plug sinks (its gap rule does not); a gap pair
        held apart by a chain needs the top piece's, which sets how far apart its near places
        lie, though a chain pair that touches or crosses is a finding without it."""
        if pair.meant:
            needed = [pair.a]
        elif self.seated(pair.layout, pair.a, pair.b):
            needed = [pair.a, pair.b]
        elif pair.between:
            needed = [pair.a]
        else:
            return None
        return self._no_length(needed)

    def _no_length(self, needed: Collection[LayoutPlacement]) -> str | None:
        """Why the contact length of one of these placements cannot be read, None when all can."""
        if any(self.touch(p) is None for p in needed):
            return "a piece declares no view, so it has no contact length"
        return None

    def depth_unread(self, pair: _Pair) -> str | None:
        """Why how deep the pair's seated plug sinks cannot be judged, or None when it can. The
        bound is the shorter of the two pieces' contact lengths, so both must have one, whichever
        of the two a meant contact reads."""
        return self._no_length((pair.a, pair.b))

    def measurable(self, layout: Layout) -> list[str]:
        """The ids of the placements with a solid to measure, in the layout's order."""
        return [i for i, p in layout.placements.items() if self.body(layout, p) is not None]

    def findings(self, only: Collection[str] | None) -> list[Finding]:
        found: list[Finding] = []
        self._read |= only is None
        for layout in self.ctx.layouts.values():
            ids = [i for i, p in layout.placements.items() if self.view(p) is not None]
            for pair in _pairs(layout, ids):
                if only is not None and pair.item not in only:
                    continue
                a, b = self.body(layout, pair.a), self.body(layout, pair.b)
                if a is None or b is None or (pair.meant and self.unjudged(pair)):
                    continue
                found += self._read_pair(pair, a, b)
        return found

    def _read_pair(self, pair: _Pair, a: _Body, b: _Body) -> list[Finding]:
        """The pair's findings, one for each rule it fails. The gap's reading is kept. A pair whose
        gap or meant contact cannot be read is kept in `lost`, and its plug is still judged."""
        if pair.meant:
            faults = []
            try:
                faults.append(self._held_fault(pair, a, b))
            except Unmeasurable as err:
                self.lost[pair.item] = str(err)
        else:
            faults = []
            try:
                if pair.item not in self._faults:
                    self._faults[pair.item] = self._near_fault(pair, a, b)
                faults.append((self._faults[pair.item], GAP))
            except Unmeasurable as err:
                self.lost[pair.item] = str(err)
        faults.append((self._sunk(pair), SUNK))
        return [Finding(NAME, pair.item, detail, rule) for detail, rule in faults
                if detail is not None]

    def _held_fault(self, pair: _Pair, a: _Body, b: _Body) -> tuple[str | None, str]:
        """What is wrong with a meant contact, and the rule that says so: it does not touch, or it
        touches on a side its record does not name. `rests_on` names what carries the piece;
        `against` names one contact more. A host that lies under the piece and touches it
        elsewhere too is named for both (`_Pair.both`)."""
        touch, gap = self.touch(pair.a), _gap(a, b, self.touch(pair.a))
        ka, kb = piece_key(pair.a.pack, pair.a.piece), piece_key(pair.b.pack, pair.b.piece)
        if gap > touch:
            far = _gap(a, b, _near(a, b)[0])  # the vertex distance is an upper bound
            return (f"{ka} {pair.joint} {kb} but is {far:.4f} off it (it must touch within "
                    f"{touch:.4f})"), pair.joint
        noise = WELD_OF_PIECE_SIZE * self.view(pair.a).size
        shared = _shared(a, b, noise)
        under = _carried(a, b, touch, noise, shared)
        beside = _beside(a, b, touch, noise, shared, self.seated(pair.layout, pair.a, pair.b))
        rests = pair.joint == RESTS
        if rests:
            sunk = float(shared.depth.max(initial=0.0))
            self.sinks[pair.item] = sunk if sunk > touch else 0.0
        if (not under or (beside and not (rests and pair.both))) and gap == 0.0 \
                and _open_cut(a, b, touch):
            raise Unmeasurable("the two cross and a part of them is open, so which side they touch "
                               "on cannot be read")
        if rests and not under:
            return (f"{ka} rests on {kb} but no face of it carries {ka}: they touch only from the "
                    f"side, from below, along an edge or on slopes steeper than 45 degrees whose "
                    f"pushes do not add up to one nearer to up, so nothing holds it up. Name what it "
                    f"stands on; a piece fixed to {pair.b.id} goes `on` a mount of it"), CARRIED
        if pair.both:
            if rests or (under and beside):
                return None, pair.joint
            return (f"{ka} against {kb} touches it only {'under' if under else 'beside'} it: the "
                    f"layout names two contacts with {pair.b.id}, one that carries it and one on "
                    f"another side"), AGAINST
        if not (under and beside):
            return None, SIDE
        if rests:
            return (f"{ka} rests on {kb} and also touches it from the side or from below, or on a "
                    f"seat steeper than 45 degrees (raised off its support it still touches "
                    f"within {touch:.4f}): move it clear, or name {pair.b.id} in `against` too "
                    f"when that touch is meant"), SIDE
        return (f"{ka} against {kb} touches it on two sides, under it and beside it, and `against` "
                f"names one contact: move it clear of one, or, when both are meant, name "
                f"{pair.b.id} in `rests_on` and `against`, or twice in `against` when something "
                f"else holds it"), SIDE

    def _near_fault(self, pair: _Pair, a: _Body, b: _Body) -> str | None:
        """An unjoined pair closer than the minimum gap, its seated plug left out."""
        ka, kb = piece_key(pair.a.pack, pair.a.piece), piece_key(pair.b.pack, pair.b.piece)
        limit = self.limit
        if (a.lo - limit > b.hi).any() or (b.lo - limit > a.hi).any():
            return None
        seated = self.seated(pair.layout, pair.a, pair.b)
        gap, whole = _gap(a, b, limit, seated), True
        if pair.between and 0.0 < gap < limit:
            if self.unjudged(pair):
                return None  # a place is told from a gap by the contact length: `Unmeasured`
            gap, whole = _unfilled_gap(a, b, limit, self.touch(pair.a), self._fillers(pair),
                                       seated, gap, self._up(pair))
        if gap >= limit:
            return None
        said = "touch or overlap" if gap == 0.0 else f"are {gap:.4f} apart"
        if not whole:
            said += " at a place found, a nearer one may lie past the search's cap"
        return (f"{ka} and {kb} {said}: unjoined pieces keep at least {limit:.4f} "
                f"({MIN_GAP_M} m)")

    def _depths(self, pair: _Pair, seated: Seated
                ) -> tuple[list[tuple[float, str, str]], list[str]]:
        """`([(depth, part of a, part of b)], [why])`: how deep each excused pair of parts shares
        space (`_shared_depth`), and which of the parts is open."""
        of_a, of_b = ({s.name: s for s in self.body(pair.layout, p).solids}
                      for p in (pair.a, pair.b))
        touch = min(self.touch(pair.a), self.touch(pair.b))
        noise = WELD_OF_PIECE_SIZE * min(self.view(pair.a).size, self.view(pair.b).size)

        def depth(x: _Solid, y: _Solid) -> float:
            """The depth as drawn; 0 when it is a finding and the true rounds share no space."""
            drawn = _shared_depth(x, y, touch, noise)
            if drawn > touch:
                fit = fit_of(x.tris, y.tris, x.turned and y.turned, self.ctx.style.crease_deg, noise)
                if fit is not None and fit.apart():
                    return 0.0
            return drawn

        depths = [(depth(of_a[x], of_b[y]), x, y) for x, y in sorted(seated)]
        lost = [f"{s.name} open part" for x, y in sorted(seated) for s in (of_a[x], of_b[y])
                if not s.closed]
        return depths, list(dict.fromkeys(lost))

    def _sunk(self, pair: _Pair) -> str | None:
        """A seated plug excuses contact, not penetration, and so does a meant contact: a pair of
        parts it seats that shares more space than the contact length is a fault. A blade in its
        cut bore shares none."""
        seated = self.seated(pair.layout, pair.a, pair.b)
        if not seated or not pair.first or self.depth_unread(pair):
            return None
        touch = min(self.touch(pair.a), self.touch(pair.b))
        worst = max(self._depths(pair, seated)[0], default=(0.0, "", ""))
        if worst[0] <= touch:
            return None
        ka, kb = piece_key(pair.a.pack, pair.a.piece), piece_key(pair.b.pack, pair.b.piece)
        return (f"{ka} {worst[1]} and {kb} {worst[2]} share {worst[0]:.4f} of depth: a seated "
                f"plug may touch its socket's part, not sink into it (limit {touch:.4f})")

    # --- plants ---

    def plants(self) -> list[PlantUnit]:
        if self._units is None:
            self._units = self._built()
        return self._units

    def all_joined(self, layout: Layout) -> bool:
        """Whether the layout has pieces to compare and joins every pair of them."""
        ids = self.measurable(layout)
        return len(ids) > 1 and not list(_pairs(layout, ids))

    def _built(self) -> list[PlantUnit]:
        units: list[PlantUnit] = []
        held: set[str] = set()  # the rules some layout has a pair for
        for layout in self.ctx.layouts.values():
            pairs = self._plantable(layout)
            plugged = [p for p in pairs if p.first and not self.depth_unread(p)
                       and self.seated(layout, p.a, p.b)]
            for rule, kind, make in (
                    (GAP, [p for p in pairs if not p.meant], self._gap_unit),
                    (RESTS, [p for p in pairs if p.joint == RESTS], self._lift_unit),
                    (AGAINST, [p for p in pairs if p.joint == AGAINST and not p.both],
                     self._clear_unit),
                    (AGAINST, [p for p in pairs if p.joint == AGAINST and p.both],
                     self._ledge_unit),
                    (CARRIED, [p for p in pairs if p.joint == RESTS], self._hung_unit),
                    (SIDE, [p for p in pairs if p.joint == RESTS and not p.both],
                     self._walled_unit),
                    (SIDE, [p for p in pairs if p.joint == AGAINST and not p.both],
                     self._walled_unit),
                    (SUNK, plugged, self._sunk_unit)):
                for pair in self._nearest_first(kind):
                    held.add(rule)
                    units.append(self._measurable(make(pair), pair))
                    if not units[-1].not_applicable:
                        break
        if not units:
            # No pair is planted. A layout whose pairs are all joined has nothing to plant; any other
            # reason (a pair that cannot be measured) is an `Unmeasured` line of the coverage.
            return [PlantUnit(layout.name, (), not_applicable=ALL_JOINED, rules=Clearance.rules)
                    for layout in self.ctx.layouts.values() if self.all_joined(layout)]
        return units + [PlantUnit(f"{rule} rule", (), not_applicable=why, rules=(rule,))
                        for rule, why in ((GAP, ALL_JOINED),
                                          (RESTS, "no piece rests on another in a pair it judges"),
                                          (AGAINST, "no piece is against another in a pair it judges"),
                                          (CARRIED, "no piece rests on another in a pair it judges"),
                                          (SIDE, "no piece names a host once in a pair it judges"),
                                          (SUNK, "no connector seats a plug in a pair it judges"))
                        if rule not in held]

    def _measurable(self, unit: PlantUnit, pair: _Pair) -> PlantUnit:
        """A pair held apart by a chain has its plants run here, in the gate's order, only to see
        that the search fits the kit's cap (the verdict is kept for the gate's own run of it): a
        plant that cannot be measured would stop the gate. The gate takes the first plant caught
        and stops, so the later ones are left unrun. A pair none of whose plants can be measured
        has no plant, and the next nearest pair is planted instead."""
        if not pair.between or not unit.candidates or unit.rule != GAP:
            return unit
        kept = []
        for at, plant in enumerate(unit.candidates):
            scan = _Scan(plant.ctx)
            found = scan.findings(plant.scope)
            self.dry[id(plant.ctx)] = scan
            if pair.item in scan.lost:
                continue
            kept.append(plant)
            if any(f.item == plant.item and f.rule == plant.rule for f in found):
                kept += unit.candidates[at + 1:]
                break
        if kept:
            return PlantUnit(unit.item, tuple(kept))
        self.unplanted[pair.item] = CANNOT_PLANT
        return PlantUnit(unit.item, (), CANNOT_PLANT, rules=(unit.rule,))

    def _plantable(self, layout: Layout) -> list[_Pair]:
        """The layout's pairs whose rule can be read."""
        return [p for p in _pairs(layout, self.measurable(layout))
                if not (p.by_length and self.unjudged(p)) and p.item not in self.lost]

    def _up(self, pair: _Pair) -> np.ndarray:
        """The way up of the placement that carries the pair's piece on top: of the three axes of
        its frame, either way round, the one nearest straight up. A room and a rug tilted together
        so read as level ones do."""
        placed = pair.between[0].placement()
        axes = placed.to_world(np.eye(3)) - placed.to_world(np.zeros((1, 3)))
        axis = axes[int(np.abs(axes @ UP).argmax())]
        return axis if axis @ UP > 0.0 else -axis

    def _fillers(self, pair: _Pair) -> list[_Solid]:
        """The closed solids of the placements between the pair's two, in its chain of `rests_on`.
        A part that is not closed has no inside to run through."""
        bodies = (self.body(pair.layout, p) for p in pair.between)
        return [s for body in bodies if body is not None for s in body.solids if s.closed]

    def _nearest_first(self, pairs: list[_Pair]) -> list[_Pair]:
        def apart(p: _Pair) -> float:
            a, b = self.body(p.layout, p.a), self.body(p.layout, p.b)
            return float(np.linalg.norm(np.maximum(0.0, np.maximum(a.lo - b.hi, b.lo - a.hi))))
        return sorted(pairs, key=apart)

    def _gap_unit(self, pair: _Pair) -> PlantUnit:
        """Move a placement of the pair toward the other, to half the minimum gap: the less joined
        one first, then the other. A pair held apart by a chain moves toward the nearest place
        that nothing fills; for one whose every place is filled, what lies between them moves away
        instead (`_bare_unit`)."""
        a, b = pair.a, pair.b
        first, second = (a, b) if _joins(pair.layout, a) < _joins(pair.layout, b) else (b, a)
        target = self.limit / CALIBRATION_FAIL
        fillers = self._fillers(pair)
        candidates, found = [], False
        for mover, other in ((first, second), (second, first)):
            dist, mine, theirs = _near(self.body(pair.layout, mover),
                                       self.body(pair.layout, other),
                                       self.seated(pair.layout, mover, other), fillers,
                                       self.touch(a))
            toward = _unit(theirs - mine)
            found |= dist < float("inf")
            if toward is not None and dist > target:
                planted = _moved(self.ctx, pair.layout, mover, toward * (dist - target))
                candidates.append(Plant(f"moved to half the gap: {pair.item}", pair.item,
                                        planted, rule=GAP))
        if pair.between and not found:
            return self._bare_unit(pair)
        return PlantUnit(pair.item, tuple(candidates), rules=() if candidates else (GAP,))

    def _bare_unit(self, pair: _Pair) -> PlantUnit:
        """For a pair whose every place is filled: move what lies between them out of the box the
        two fill, so that the bare gap is all that is left. It needs a corner of the two within the
        minimum gap of the other (the gap itself is never read here); a pair with none was never
        close, and nothing is planted."""
        a, b = self.body(pair.layout, pair.a), self.body(pair.layout, pair.b)
        if _near(a, b, self.seated(pair.layout, pair.a, pair.b))[0] >= self.limit:
            return PlantUnit(pair.item, (), NEVER_CLOSE, rules=(GAP,))
        out = float(max(a.hi[0], b.hi[0])) + self.limit
        ctx = self.ctx
        for filler in pair.between:
            body = self.body(pair.layout, filler)
            if body is not None:
                here = ctx.layouts[pair.layout.name]
                ctx = _moved(ctx, here, here.placements[filler.id],
                             np.array([out - float(body.lo[0]), 0.0, 0.0]))
        return PlantUnit(pair.item, (Plant(f"what lies between moved away: {pair.item}",
                                           pair.item, ctx, rule=GAP),))

    def _lift_unit(self, pair: _Pair) -> PlantUnit:
        """Lift the resting placement off its host: twice the touch limit, then, if it still
        reaches the host, by its own height as well, then over the host's highest point (a piece
        that also stands against a wall of its host touches it at every height below)."""
        body, host = self.body(pair.layout, pair.a), self.body(pair.layout, pair.b)
        base = CALIBRATION_FAIL * self.touch(pair.a)
        return PlantUnit(pair.item, tuple(
            Plant(f"lifted off its host: {pair.item}", pair.item,
                  _moved(self.ctx, pair.layout, pair.a, np.array([0.0, lift, 0.0])), rule=RESTS)
            for lift in (base, base + float(body.hi[1] - body.lo[1]),
                         base + float(host.hi[1] - body.lo[1]))))

    def _clear_unit(self, pair: _Pair) -> PlantUnit:
        """Move the placement that names a meant contact clear of it: along the one axis
        direction that parts the two boxes in the shortest move, until they lie `CALIBRATION_FAIL`
        times its touch limit apart. Boxes that far apart hold no touch, so the move is read from
        the boxes alone. A wall in a shell piece holds the shell's whole box, so the move is long;
        the item it plants is the same."""
        a, b = self.body(pair.layout, pair.a), self.body(pair.layout, pair.b)
        base = CALIBRATION_FAIL * self.touch(pair.a)
        moves = [(float(b.hi[k] - a.lo[k]) + base, k, 1.0) for k in range(3)]
        moves += [(float(a.hi[k] - b.lo[k]) + base, k, -1.0) for k in range(3)]
        length, axis, sign = min(moves)
        delta = np.zeros(3)
        delta[axis] = sign * length
        return PlantUnit(pair.item, (Plant(f"moved clear of its contact: {pair.item}", pair.item,
                                           _moved(self.ctx, pair.layout, pair.a, delta), rule=AGAINST),))

    def _built_on(self, pair: _Pair, *, ledge: bool, wall: bool, part: _Solid | None = None,
                  end: float | None = None) -> SceneCtx:
        """The scene with the pair's piece raised clear over its host, and a ledge flush with its
        underside, a wall whose face stands at the x `end` (the piece's own +x end), or both, added
        to the mesh of the host's `part` (its first solid), as a wall modelled with its floor is.
        The two share no edge, so a closed mesh stays closed. Only this placement of the host
        changes: it takes a copy of its piece, for another placement of that piece (two stacked
        crates) must stay as it is."""
        a, b = self.body(pair.layout, pair.a), self.body(pair.layout, pair.b)
        side = DUMMY_SIDE * self.touch(pair.a)
        up = float(b.hi[1] - a.lo[1]) + 2 * side
        lo, hi = a.lo + up * UP, a.hi + up * UP
        boxes = []
        if ledge:
            boxes.append((lo - side * UP, np.array([hi[0], lo[1], hi[2]])))
        if wall:
            face = hi[0] if end is None else end
            boxes.append((np.array([face, lo[1] - side / 2, lo[2]]),
                          np.array([face + side, hi[1] + side, hi[2]])))
        view, back = self.view(pair.b), pair.b.placement().to_piece
        parts = dict(self.ctx.pieces[view.key].parts)
        built = (part or b.solids[0]).name
        parts[built] = np.concatenate([
            parts[built], *(place_corners(box_mesh(*box), back) for box in boxes)])
        name, ctx = with_piece_copy(_moved(self.ctx, pair.layout, pair.a, up * UP), pair.b.pack,
                                    view.piece)
        layout = ctx.layouts[pair.layout.name]
        host = dataclasses.replace(layout.placements[pair.b.id], piece=name)
        layout = dataclasses.replace(layout, placements={**layout.placements, host.id: host})
        return dataclasses.replace(
            ctx, layouts={**ctx.layouts, layout.name: layout},
            pieces={**ctx.pieces, piece_key(host.pack, name): PieceGeom(name, parts)})

    def _hung_unit(self, pair: _Pair) -> PlantUnit:
        """The piece held by a wall of its host alone: it touches its host, and nothing is under
        it."""
        return PlantUnit(pair.item, (Plant(f"held by a wall alone: {pair.item}", pair.item,
                                           self._built_on(pair, ledge=False, wall=True),
                                           rule=CARRIED),))

    def _ledge_unit(self, pair: _Pair) -> PlantUnit:
        """For a host named for two contacts: a ledge of it under the piece, and none beside."""
        return PlantUnit(pair.item, (Plant(f"only a ledge of its host under it: {pair.item}",
                                           pair.item, self._built_on(pair, ledge=True, wall=False),
                                           rule=AGAINST),))

    def _walled_unit(self, pair: _Pair) -> PlantUnit:
        """For a host named for one contact: a ledge of it under the piece and a wall beside. A plug
        and the part it is seated in are not judged, so the wall is added to a part of the host that
        some part of the piece is not seated in, and stands at the +x end of those parts."""
        a, b = self.body(pair.layout, pair.a), self.body(pair.layout, pair.b)
        seated = self.seated(pair.layout, pair.a, pair.b)
        free = [(y, [x for x in a.solids if (x.name, y.name) not in seated]) for y in b.solids]
        part, judged = max(free, key=lambda f: len(f[1]))  # the first of the host's with the most
        if not judged:
            return PlantUnit(pair.item, (), ALL_SEATED, rules=(SIDE,))
        planted = self._built_on(pair, ledge=True, wall=True, part=part,
                                 end=max(float(x.hi[0]) for x in judged))
        return PlantUnit(pair.item, (Plant(f"a wall of its host beside it: {pair.item}", pair.item,
                                           planted, rule=SIDE),))

    def _sunk_unit(self, pair: _Pair) -> PlantUnit:
        """Move the plug toward the middle of its host part by twice the limit, then onto it; the
        dummy puts a cube of `DUMMY_SIDE` limits in place of the host part and one of half that side in
        its middle in place of the plug: well inside the host however the pieces are turned."""
        cable, host, seats = pair.a, pair.b, self._seats(pair.layout, pair.a, pair.b)[0]
        if not seats:
            cable, host, seats = pair.b, pair.a, self._seats(pair.layout, pair.b, pair.a)[0]
        names = min(seats)
        views = self.view(cable), self.view(host)
        plug, socket = (next(p.tris for p in view.parts if p.name == name)
                        for view, name in zip(views, names, strict=True))
        touch = min(self.touch(cable), self.touch(host))
        middle = centroid(socket)
        there = cable.placement().to_piece(host.placement().to_world(middle))
        way = there - centroid(plug)
        apart = float(np.linalg.norm(way))

        def planted(label: str, ctx: SceneCtx) -> Plant:
            return Plant(f"{label}: {pair.item}", pair.item, ctx, rule=SUNK)

        def with_part(ctx: SceneCtx, view: PieceView, name: str, tris: np.ndarray) -> SceneCtx:
            return with_geometry(ctx, view, dict(ctx.pieces[view.key].parts) | {name: tris})

        near = min(CALIBRATION_FAIL * touch / apart, 1.0) if apart > NO_DIRECTION else 1.0
        half = 0.5 * DUMMY_SIDE * touch
        cubes = with_part(self.ctx, views[0], names[0], box_mesh(there - half / 2, there + half / 2))
        cubes = with_part(cubes, views[1], names[1], box_mesh(middle - half, middle + half))
        return PlantUnit(pair.item, tuple(
            planted(f"plug sunk by {share:.3g} of the way", with_part(
                self.ctx, views[0], names[0], plug + way * share))
            for share in dict.fromkeys((near, 1.0))), dummy=planted("plug and socket cubes", cubes))

    # --- coverage ---

    def coverage(self) -> list[str]:
        if not self.ctx.layouts:
            return [f"{NAME}: not applicable (no layout): nothing to measure"]
        if not self._read:
            self.findings(None)  # the pairs it could not read, and how deep each piece is sunk
        if any(p.between for layout in self.ctx.layouts.values() for p in self._plantable(layout)):
            self.plants()  # the pairs that no plant can measure
        lines: list[str] = []
        for layout in self.ctx.layouts.values():
            lines += self._layout_lines(layout)
        return lines

    def _layout_lines(self, layout: Layout) -> list[str]:
        lines: list[str] = []
        if not layout.placements:
            return [f"{NAME}: not applicable (no placements): {layout.name}"]
        for pid, p in layout.placements.items():
            piece = self.ctx.packs[p.pack].pieces[p.piece]
            if piece.recipe.kind not in KINDS:
                continue  # `skipped_kinds` names the piece
            if self.view(p) is None:
                lines.append(Unmeasured(f"{NAME}: skipped (no geometry): {layout.name} {pid}"))
            elif self.body(layout, p) is None:
                lines.append(f"{NAME}: not applicable (no solid part): {layout.name} {pid}")
        ids = self.measurable(layout)
        for pair in _pairs(layout, ids):
            if pair.joint and (back := _joint(pair.b, pair.a)):
                lines.append(f"{NAME}: {pair.item}: {pair.b.id} also names {pair.a.id} ({back}), and "
                             "only the contact in this item is judged: name it on one of the two")
            seated = self.seated(layout, pair.a, pair.b)
            but = ", but for its seated plug" if seated else ""
            if pair.joint == AGAINST:
                lines.append(f"{NAME}: {pair.item}: only the touch and its side are judged, not "
                             f"how deep the two sink into each other{but}")
            if self.sinks.get(pair.item):
                lines.append(f"{NAME}: {pair.item}: it is sunk {self.sinks[pair.item]:.4f} into "
                             f"its host, which is said and not judged{but}")
            if seated:
                first, second = sorted((pair.a.id, pair.b.id))
                lines.append(f"{NAME}: {layout.name} {first} x {second}: a connector seats a plug "
                             f"in its socket, so these part pairs are not judged: "
                             f"{', '.join(f'{x} with {y}' for x, y in sorted(seated))}")
            for why in self.unseated(layout, pair.a, pair.b):
                lines.append(f"{NAME}: {pair.item}: no contact is "
                             f"excused, a connector end cannot say which parts seat: {why}")
            if (why := self.unjudged(pair)) is not None:
                lines.append(Unmeasured(f"{NAME}: skipped ({why}): {pair.item}"))
            elif pair.item in self.lost:
                lines.append(Unmeasured(f"{NAME}: skipped ({self.lost[pair.item]}): {pair.item}"))
            elif pair.item in self.unplanted:
                lines.append(Unmeasured(f"{NAME}: skipped ({self.unplanted[pair.item]}): "
                                        f"{pair.item}"))
            if not seated or not pair.first:
                continue
            if (unread := self.depth_unread(pair)) is not None:
                if why is None:
                    lines.append(Unmeasured(f"{NAME}: skipped (how deep the seated plug sits "
                                            f"cannot be read: {unread}): {pair.item}"))
            else:
                lines += [Unmeasured(f"{NAME}: skipped (how deep the seated plug sits cannot be "
                                     f"read: {lost}): {pair.item}")
                          for lost in self._depths(pair, seated)[1]]
        if len(ids) < 2:
            lines.append(f"{NAME}: not applicable (fewer than two pieces to compare): "
                         f"{layout.name}")
        elif self.all_joined(layout):
            lines.append(f"{NAME}: not applicable ({ALL_JOINED}): {layout.name}")
        return lines


class Clearance:
    name = NAME
    kinds: frozenset[str] = KINDS
    principle = PRINCIPLE
    source = SOURCE
    rules = (GAP, RESTS, AGAINST, CARRIED, SIDE, SUNK)

    def __init__(self) -> None:
        self._seen: _Scan | None = None

    def _scan(self, ctx: SceneCtx) -> _Scan:
        """The scan of this scene, kept so that the run, the coverage and the plants share the
        bodies, and the plants know which pairs the run left unmeasured."""
        if self._seen is not None:
            if self._seen.ctx is ctx:
                return self._seen
            dry = self._seen.dry.get(id(ctx))  # a planted scene the plants have already run
            if dry is not None and dry.ctx is ctx:
                return dry
        self._seen = _Scan(ctx)
        return self._seen

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return self._scan(ctx).plants()

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return self._scan(ctx).findings(only)

    def measured(self, ctx: SceneCtx) -> set[str]:
        """The solid parts (not cables) with triangles of each piece that a layout places beside
        another measurable piece: the parts a pair can be judged on."""
        scan = _Scan(ctx)
        keys: set[str] = set()
        for layout in ctx.layouts.values():
            ids = scan.measurable(layout)
            if len(ids) < 2:
                continue
            for pid in ids:
                view = scan.view(layout.placements[pid])
                keys |= {part_key(view.pack, view.name, p.name) for p in view.solids()
                         if not p.bends and len(p.tris)}
        return keys

    def coverage(self, ctx: SceneCtx) -> list[str]:
        lines = list(recipe_kinds.skipped_kinds(ctx, NAME, self.kinds))
        return lines + self._scan(ctx).coverage()
