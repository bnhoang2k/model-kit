"""Check bearing: a part is held the way an ordinary assembly holds it.

Five rules, over each piece of a kind in `kinds` (assembly), in the piece's frame (y up). A
part printed on a surface (role `eyes` or `decal`) is left out of all five. A part or host with
no triangles is left out too (floaters reports it).

Contact. The faces of two parts are in contact (`geom.contact_faces`) when they lie within the
touch distance (the piece's contact length, `sight.contact_length`), look at each other, and
each lies in front of the other, allowing a part to sit into its host by `CROSS_OF_PART_THICKNESS`
times the thinner of the two parts' thickness (`geom.thinner_thickness`): the depth crossings
fails at, so a part crossings accepts keeps its contact. The thickness is read once per part-host
pair, at the centroid of the part's faces nearest the host (those within the touch distance of the
nearest one). Where it cannot be read (an open or unsound mesh) the part's rest and seat rules
are `Unmeasured` and the run goes on. Faces that look away from each other, such as the opposite
sides of a flush cap and post, are not in contact.

1. **Rest or hang** (statics). A part with an `on` host that is not a fastener rests on, or
   hangs from, the host's contact patch. The patch is where the part touches: of each part face
   in contact, the piece that lies over a host face it looks at, inside that face's prism and
   between the allowed sink behind its plane and the touch distance in front of it
   (`contact_overlap`). The pieces are read by clipping one plane face with the other, the prism
   to float noise (`WELD_OF_PIECE_SIZE` times the piece size) with the corners past an edge put
   back on it, so a flat seat's patch ends at the host's edge to float noise, and a crowned
   part's where its gap opens to the touch distance: a dome on a flat face touches a small patch.
   A host face counts at the area of the part that touches it, never at its whole area (Baraff's
   contact, as in rules 3 and 5): a host's side face that a rounded edge of the part only reaches
   weighs what that edge touches. The patch is read as a whole: its host normals weighted by
   those areas. Looking up more than 45 degrees from sideways is a rest, down a hang; anything
   else (a patch that faces sideways, or that faces up and down in equal measure, as a pocket or
   a clamp does) holds the part by something other than gravity and prints a not-applicable
   line. A contact along a line or at a point (its area, as it lies on the host's faces, no more
   than float noise times its own extent) is a support polygon with no width, judged like any
   other. A part's height over a face is left out of that area, so the edge of an eased corner,
   just past a host's side, is a line. Its normals are not averaged: at a host's edge the top and
   the side both touch the line, and their mean lies on the 45 degree line. If a touched host face
   looks up it is a rest, else if one looks down a hang. Where neither does and no piece, nor run
   of joined pieces, is wider than float noise on the host, the part meets its host by an edge
   alone: just past the edge of the face it should lie on, or along an upright edge. The faces are
   then read again, each as far past its edges as a contact may be off it (the touch distance); the
   edge of an upward face in that reach (else a downward one, else the upright edge itself, as a
   rest) is the support, and the finding says "by an edge alone". An edge reading never passes:
   with the centre of mass inside the outline its edges span (a board short of both supports) it
   prints a not-applicable line that says so. A side contact wider than float noise, however small
   and however finely its faces are cut, may be a joint and stays not applicable, unless an edge
   made all of it: a host's side that leans away from a part past its top edge (a tapered leg, a
   chamfer) lies within the touch distance over a strip as wide as the part's offset. When every
   point of the patch is in reach of the upward (else downward) faces read past their edges, and no
   side of the host and face of the part lie on each other, the part is judged on that edge, and
   again never passed by it. A ball, a
   cylinder on its side and a crowned cushion on a flat face touch within the touch distance over
   an area and are read as a patch. A rest is stable when
   the part's centre of mass (`geom.centre_of_mass`), projected to y 0, lies inside the convex
   hull of the patch's pieces on upward host faces (the support polygon), past float noise; a
   hang, when it also lies under the lowest point of those on downward faces. Else the item
   `<pack>:<piece> <part> tips off <host>` (rest) or `... swings off <host>` (hang). Not
   applicable to a part of a bonded row (`Listed.held`) and to every part of a rigged piece,
   where a joint carries each part.
2. **Fastener engagement.** A `fastener` part with an `on` host. Its axis is the principal axis
   of its vertices: the one whose eigenvalue lies furthest from the other two (the long axis of
   a bolt, the short axis of a disc head). Its diameter is twice the median wall radius about the
   axis, taken over the faces that look more outward than along the axis, each at the mean
   distance of its corners from the axis, weighted by area, so a head, few faces, does not move
   it. (The corners of a faceted round shank lie on its circumcircle, the radius of the round
   bolt it stands for; the distance of a face's plane from the axis would read low by a factor
   of cos(pi/N) for N sides. A shank of box section reads at its corners too: the round hole it
   must clear, so about 1.41 times its width for a square one. That is a stricter reading, stated
   and not tuned.) The engagement is the length of
   the axis, between the part's extremes, that the host surrounds: of `ENGAGE_SAMPLES` points
   along it, those inside the host's solid, or from which `ENGAGE_RAYS` rays at right angles to
   the axis all meet the host within the shank radius plus the touch distance (a bore closed
   round the shank, which `geom.inside` misses, and not a cavity wider than that). Under
   `ENGAGE_OF_DIAMETER` times the diameter, the item is `<pack>:<piece> <part> engages <host> <mm>
   mm` (the engagement). A fastener with no `on` host cannot be measured and is `Unmeasured`.
3. **Full-face seating.** A part with an `on` host. Its contact points (Baraff's model, below)
   give the contact direction; the part's contact faces within 45 degrees of it
   (`BEARING_WALL_COSINE`) bear, and the direction is refined to their own mean normal by area,
   then to the plane of the part's seat corners (its contact corners nearest the host: four or
   more, spread over a plane, all in it to float noise) when that plane agrees with it within 45
   degrees. So a host edge or bevel in reach cannot tilt a flat seat, and a side contact (an end
   face against a pocket wall) cannot stand in for the seat. Contact faces that look opposite ways
   are held between surfaces. The contact plane is the mean plane of the part's seat faces that
   look that way. The host's outline is the surface the seat bears on: the faces the seat meets
   (Baraff's contact, the separation 0 to float noise, or the nearest within float noise of the
   least gap) that turn from the seat by less than the style's crease angle (`Style.crease_deg`),
   and every face joined to them across an edge turned less than that angle, so that the facets
   of a curve (a lathed base, a radiused board) are one surface and a bevel or edge turned more
   ends it; holes inside it are counted in (a point is inside when rays from it in the plane meet
   the outline all round). The seat is cut to the outline's extent in the plane, padded by the
   touch distance, and read where it lies at the outline's level (along the outline's own normal,
   its extent padded by the touch distance and float noise): a point there more than float noise
   (`WELD_OF_PIECE_SIZE` times the piece size) outside the outline is an overhang, the item
   `<pack>:<piece> <part> overhangs <host>`; a point climbing away from the host rests on nothing
   and is not read. A seat with no point read is `Unmeasured`, never a pass; so is every seat in a
   style with no crease angle. Not applicable to a part on a rigged piece whose bones differ from
   its host's (a joint carries it).
4. **Retainer touches.** A part with `retains` lies within float noise of each part it retains
   (`geom.surface_gap`): real contact. Else the item
   `<pack>:<piece> <part> off <retained>`.

5. **Sinks into** (non-penetration). A part with an `on` host that is not a fastener, in a row held
   `rests` (not `bonded`; a bond may be set into its host, and a designed embed is an allowlist
   line with a reason), lies on its host's surface: no point of it is inside the host deeper than
   the contact length. Its contact points are read from a window of the touch distance plus the
   sink, crossings' limit (a part pushed past the touch distance has no face within it of the
   host, so the narrow contact loses it, and rules 1 and 3 then read "no face bears"): the two
   limits meet with no gap. Its depth is the penetration depth of its points inside the host, the
   shortest move that takes them all out, over the contact direction and crossings' 13
   directions both ways (`_contact.exit_as_drawn`). Over the contact length the item is
   `<pack>:<piece> <part> sinks into <host> <mm> mm`. It is judged by depth and not by the up/down
   test of rule 1, so a part on a patch that faces sideways is judged too. A part sunk past
   crossings' limit is crossings' finding too, and this rule never passes it. Not applicable to a
   part on a rigged piece whose bones differ from its host's.

Rules 3 and 5 read the facets as they are drawn. The mesh cannot say whether twelve sides are a
coarse round or a prism, so no facet is excused: a cap as wide as the circle its post stands for
overhangs the post's flats, and a ring or a sleeve that fits a round post exactly crosses it by the
facets and can read as sunk by the way it must be pulled to come off. The record can say: when the
part and its host are both declared turned (shape `lathe`) and their meshes are full rounds about
one axis, a finding is dropped where the true rounds do not have the fault at all: rule 5's when
they share no space, rule 3's when the seat's round lies wholly on the round it bears on
(`_turned`). Every other finding stays as it was read. Check that such a contact is meant, and give
it an allow line with that reason.

A part with `rests_on` (two or more supports, a tabletop on its legs) is held by all of them
together. Rule 1 reads its centre of mass over the support polygon, the convex hull of its patch's
upward pieces on every support (https://en.wikipedia.org/wiki/Support_polygon); the item is
`<pack>:<piece> <part> tips off <s1>, <s2>, ...`, naming every support in `rests_on` order, touched
or not. Rule 3 is not applicable (no single surface holds its whole seat). Rule 5 runs once per
support, with `sinks into <support>`. A bonded row skips rules 1 and 5. A support with no geometry
raises, as an `on` host does. The rest and sink plants run on the smallest such part, built
from the geometry and the manifest as the one-host plants are.

A part clamped between its `on` host and a part that retains it is held by the clamp, not by
gravity or its seat alone. It is clamped when all three hold (`clamps_of`): the two touch it from
opposite sides, the mean host normals of their patches (`contact_overlap`, by area) within 45
degrees of opposite (`BEARING_WALL_COSINE`); the retainer's own chain of `on` hosts reaches the
host without passing through the part, and every link of it is held to the part it is on by more
than gravity (a row held `bonded`, or a fastener that engages its host by rule 2) and touches it,
so the load the retainer takes goes back to the host; and the two patches overlap, seen along the
host patch's normal, by more than float noise times the overlap's own extent (rule 1's reading of
no area). A contact along a line has no area by that reading, so it never clamps. The clamp is
then judged in place of rules 1 and 3: their lines read not applicable and name the host, the
retainer and the area of the overlap; rules 2, 4 and 5 still run. If one of the three fails,
nothing clamps it and the plain rules judge it. A clamped part has no rest or seat plant. The
retainer's plant is only a move after which the clamp is gone (`_unclamps`), so the plain rules
judge the part on the planted copy; for a clamp that outlives every move the unit has its dummy alone,
and the gate says so.

The kit assumes a clamp holds enough preload and friction, and measures neither. The 45 degree
limit stands in for friction. A turning moment on a clamped part (its weight far out on an arm)
is carried by that preload, and no rule checks it.

Contact points (rules 3 and 5). Baraff's contact model: a contact is a point of one body on a face
of the other, and its normal is that face's outward normal; the bodies are apart there by the
normal's dot with the gap (eq. 9-1), negative when they interpenetrate. The part's faces in the
wide contact (the touch distance plus the sink) and those with a corner inside the host are
sampled `CROSS_SAMPLE_OF_THICKNESS` times the thinner part's thickness apart, each sample an equal
share of the part's surface. A sample's normal is that of the host face it lies square off, or is
inside; where the host meets it with an edge or corner, the part's own. A sample inside the host
or within the touch distance of it is in contact. The contact direction is the mean of the
contact normals, refined once to those within 45 degrees of it: a host face counts at the area of
the part that touches it, never at its whole area, and a tall side face of the part counts only
where it touches.

Lengths are in model units and convert to millimetres through the style's `units_per_metre`.
An `on` host or retained part that has no geometry in the scene raises, as floaters does. A part
whose centre of mass or axis cannot be measured (not a closed solid) makes the run `partial`
(`Unmeasured`). A rule that does not apply prints a not-applicable line. A piece with no `view` has
no contact length: every rule reads `Unmeasured` for it and it is judged on nothing.

Plants, one unit per rule per piece where the rule applies, built from the geometry alone (a
part's contact patch, centre of mass, axis, seat and outline; never a rule's verdict). Each unit
takes the smallest part the rule can judge and moves it: slide a resting or hanging part past its
hosts' own extent until its centre of mass is `CALIBRATION_FAIL` touches past it (at most half the
part's own extent, so that a narrow part keeps some contact), then lower it until it touches its
host again (raise it, for a hang), as a crowned part slid over a crowned host falls back onto it
(`_contact.settle`); a slide past the patch's edge alone would tip nothing where the patch slides with the
part, as a dome's does on a flat host; pull a fastener clear of its host
along its axis, both ways, so that it holds 0.0 mm (the item names that engagement); slide a
mounted part (a fastener's head too) along its seat until the seat face overhangs the host's
outline by `CALIBRATION_FAIL` touches, or by half, a tenth or a fiftieth of the seat's own extent
when that is less (a long slide takes a bolt's head clear of the seat); move a retainer clear of
what it retains by `CALIBRATION_FAIL` touches; push a resting part into its host along its
contact direction to `CALIBRATION_FAIL` touches deep, or to `SINK_PLANT_OF_CROSS` times the depth
crossings fails at of the thinner extent of the part and its host when that is less (the item
names the depth it puts the part at; a seat with a small gap goes that gap further). The gate
skips a unit whose part already fails.

Rule 1 is three rules to the gate (`Finding.rule`), as one item cannot tell them apart: a resting part
tips, a hanging part swings, and a hanging part whose centre of mass lies inside the outline hangs
above its patch (its plant gives the part a weight of twice its volume over its host). A
rule that no part of the scene is judged by has a not-applicable unit: the reason is the coverage line
of the parts it left out, or that nothing hangs, rests or has a host.

A real seat can cancel a move: a block slid along the wall that holds it still bears on it. So each
unit carries a dummy, tried only when no move is caught: boxes added beside the piece, with the same
rule's fault built in (a block whose centre of mass lies past its slab, a plate under a slab with a
heavier block over it, a pin clear of its host, a seat wider than its host, a retainer off what it
retains, a block sunk into its slab). The dummy is judged by the same rule, contact length, crease angle and units, so a blind rule misses it too. What
it does not prove is that the rule reads that part's own seat, and the gate says so.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np

from model_kit.core import edges, geom, memo
from model_kit.core.checks import pieces
from model_kit.core.checks._contact import Fit, exit_as_drawn, fit_of, settle
from model_kit.core.checks._piece_key import view_identity
from model_kit.core.checks.pieces import PartMesh, PieceView, item_of
from model_kit.core.errors import ManifestError, TooManySamples, Unmeasurable
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import (
    BEARING_WALL_COSINE,
    CALIBRATION_FAIL,
    CALIBRATION_PASS,
    CROSS_OF_PART_THICKNESS,
    CROSS_SAMPLE_OF_THICKNESS,
    ENGAGE_OF_DIAMETER,
    ENGAGE_RAYS,
    ENGAGE_SAMPLES,
    SINK_PLANT_OF_CROSS,
    WELD_OF_PIECE_SIZE,
)

NAME = "bearing"
Y = 1  # the up axis in the piece frame (glTF)

PRINCIPLE = ("A part stays where it is put by ordinary assembly mechanics: its weight lies over "
             "its support, its fastener sits in what it fastens for about its own diameter, its "
             "seat bears on its host over the whole seat, a retainer touches what it retains, and "
             "a resting part lies on its host's surface and does not sink into it.")
SOURCE = (
    "Rule 1: a body rests stably when its centre of mass projects inside the support polygon, the "
    "convex hull of its contact (statics); Prevost, Whiting, Lefebvre and Sorkine-Hornung, 'Make "
    "It Stand: Balancing Shapes for 3D Fabrication', ACM Trans. Graph. 32(4), SIGGRAPH 2013, "
    "https://doi.org/10.1145/2461912.2461957 (the support polygon as the hull of contact is "
    "stated in Prevost et al. 2016, "
    "https://cs.dartmouth.edu/~wjarosz/publications/prevost16balancing.pdf, which this "
    "rule follows; the 2013 text is not quoted here). "
    "Rule 2: Nord-Lock, 'The Experts: Thread engagement in a tapped hole' (2015), "
    "approximately 1 times the nominal diameter in steel, "
    "https://www.nord-lock.com/insights/bolting-tips/2015/the-experts-thread-engagement-in-a-tapped-hole/, "
    "with the physics in NASA RP-1228 Fastener Design Manual (Barrett, 1990), 'Calculating "
    "Pullout Load for Threaded Hole', https://ntrs.nasa.gov/api/citations/19900009424/downloads/19900009424.pdf "
    "(a design call of this kit, which has no material field). "
    "Rule 3: a loaded face bears wholly on the surface under it, as a bearing plate does on its "
    "support; ACI 318-19 section 22.8, Bearing, treats the loaded area as lying within the "
    "supporting area, but is not quoted here. No other source is known for the full-face "
    "reading. "
    "Rule 4: a retainer holds a part only through contact, as form closure needs contacts "
    "(Bicchi, 'On the closure properties of robotic grasping', Int. J. Robotics Research 14(4), "
    "1995, https://www.centropiaggio.unipi.it/sites/default/files/grasp-IJRR95.pdf; the paper "
    "is not quoted here). "
    "Rule 5, and the contact points of rules 3 and 5: rigid bodies in contact do not "
    "interpenetrate, and a resting body bears on the surface under it: Baraff, 'An Introduction "
    "to Physically Based Modeling: Rigid Body Simulation II, Nonpenetration Constraints', "
    "SIGGRAPH '97 Course Notes, section 6 (problems of nonpenetration constraints), section 8 "
    "(Colliding Contact: for a vertex/face contact the contact normal is the outward "
    "unit normal of the contact face (page D40), and for an edge/edge contact it is the cross "
    "product of the two edges (page D41)) and section 9 (Resting Contact, page D50, eq. 9-1: "
    "the separation d = n . (pa - pb) at each contact point, negative where the bodies "
    "interpenetrate), "
    "https://www.cs.cmu.edu/~baraff/sigcourse/notesd2.pdf (the 1997 and 2001 editions of the "
    "course notes 'Physically Based Modeling: Rigid Body Simulation'). "
    "The depth of a part in its host is the penetration depth of collision detection, the "
    "shortest move that separates them, read over a stated set of directions as crossings reads "
    "shared space (`geom.DEPTH_DIRECTIONS`). Rule 3's smooth surface is the style's own crease "
    "angle (`dials.edges.crease_deg`, with its `crease_why`): under it two faces shade as one "
    "surface, so the faceting of a curve is not an edge of the host. "
    "Clamped parts: a planar grasp by two point contacts with friction is force closure if and "
    "only if the segment between them points out of one friction cone and into the other; "
    "V.-D. Nguyen, 'Constructing "
    "force-closure grasps', IEEE ICRA 1986, pp. 1368-1373, and Int. J. Robotics Research 7(3), "
    "1988, as stated by Jabalameli, Ettehadi and Behal, 'Edge-Based Recognition of Novel Objects "
    "for Robotic Grasping', section II, https://arxiv.org/abs/1802.08753 (Nguyen's text is not "
    "quoted here). That statement is for planar grasps and for contacts with friction; the "
    "kit's clamp is two patches in 3D. The kit assumes enough preload and friction and measures "
    "neither: the 45 degree limit on the patches' normals stands in for the friction cones, and "
    "a turning moment on a clamped part is carried by that preload, which no rule checks. "
    "The 45 degree split between up, down and sideways (`BEARING_WALL_COSINE`, rules 1 to 3 and "
    "the clamp) has no source; it is a design call of this kit.")

REST, FASTENER, SEAT, RETAINER, SINK = "rest", "fastener", "seat", "retainer", "sink"
# What a finding names (`Finding.rule`): rule 1 finds three faults, each other rule one.
TIPS, SWINGS, ABOVE = "tips", "swings", "hangs above"
RULES = (TIPS, SWINGS, ABOVE, FASTENER, SEAT, RETAINER, SINK)

# --- small geometry -------------------------------------------------------------------------


def areas(tris: np.ndarray) -> np.ndarray:
    """The area of each triangle, (N,)."""
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]),
                                axis=1)


def normals(tris: np.ndarray) -> np.ndarray:
    """Unit face normals by winding, (N, 3); a zero-area face has none (zeros)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(length > 0.0, n / np.where(length > 0.0, length, 1.0), 0.0)


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def hull_2d(points: np.ndarray) -> np.ndarray:
    """The convex hull of (N, 2) points, counter-clockwise, (H, 2). Fewer than three corners, or
    all on a line, give the distinct extreme points (H < 3)."""
    pts = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(pts) < 3:
        return pts

    def half(seq):
        out: list[np.ndarray] = []
        for q in seq:
            while len(out) >= 2 and _cross2(out[-1] - out[-2], q - out[-2]) <= 0.0:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def depth_in(hull: np.ndarray, point: np.ndarray) -> float:
    """How far inside a counter-clockwise hull a point lies: its distance to the nearest edge,
    negative when outside. A hull of fewer than three corners (a line or a point) has no inside:
    minus the distance to it."""
    if len(hull) < 3:
        along = hull[-1] - hull[0]
        t = (point - hull[0]) @ along / max(float(along @ along), geom.NO_DIRECTION ** 2)
        return -float(np.linalg.norm(point - hull[0] - np.clip(t, 0.0, 1.0) * along))
    worst = math.inf
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length > 0.0:
            worst = min(worst, _cross2(edge, point - a) / length)
    return worst


def _sample_points(tris: np.ndarray, step: float) -> np.ndarray:
    """Points along every edge of the triangles, (M, 3), no further than `step` apart.

    A region that sticks out of an outline has a boundary point out of it too (a path from the
    outside point to far away crosses the boundary outside the outline), so the edges that only
    one triangle uses are enough, and cost the perimeter and not the area.
    """
    if len(tris) == 0:
        return np.zeros((0, 3))
    start = tris.reshape(-1, 3)
    end = np.roll(tris, -1, axis=1).reshape(-1, 3)
    grid = np.round(np.stack([start, end], axis=1) / geom.NO_DIRECTION).astype(np.int64).tolist()
    keys = [tuple(sorted((tuple(a), tuple(b)))) for a, b in grid]
    count = Counter(keys)
    keep = np.array([count[k] == 1 for k in keys], dtype=bool)
    start, end = start[keep], end[keep]
    if len(start) == 0:
        return np.zeros((0, 3))
    cuts = np.maximum(1, np.ceil(np.linalg.norm(end - start, axis=1) / step)).astype(int)
    edge = np.repeat(np.arange(len(start)), cuts + 1)
    first = np.cumsum(cuts + 1) - (cuts + 1)
    t = (np.arange(len(edge)) - first[edge]) / cuts[edge]
    return start[edge] + t[:, None] * (end[edge] - start[edge])


# --- one piece, measured --------------------------------------------------------------------


@dataclass
class Entry:
    """What one rule found for one part: a finding, a pass, or why it could not be judged."""

    rule: str
    part: str
    status: str  # "pass", "fail", "na" or "unmeasured"; "ready" before the rule is judged
    finding: Finding | None = None
    note: str = ""  # the reason, for "na" and "unmeasured"
    plan: dict = field(default_factory=dict)  # the geometry the rule reads, and a plant moves


class _Piece:
    """A piece ready to measure: the view, its touch distance and its length scale."""

    def __init__(self, ctx: SceneCtx, view: PieceView) -> None:
        if view.contact is None:
            raise ValueError(f"{view.key}: no contact length without a view")
        self.view = view
        self.touch = view.contact
        self.noise = WELD_OF_PIECE_SIZE * view.size
        self.rigged = view.piece.rig is not None
        self.held = {row.id: row.held for row in view.piece.listed}
        self._indexes: dict[str, geom.SurfaceIndex] = {}
        self.sinks: dict[tuple[str, str], float] = {}  # `_sink` per (part, host) pair
        self.touches: dict[tuple[str, str], _Touch] = {}  # `_touch` per (part, host) pair
        self.crease = ctx.style.crease_deg  # the style's crease angle, or None
        self._joins: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.mm = 1000.0 / ctx.style.units_per_metre
        self.records = {p.name: p for p in view.piece.parts}
        self.by_name = {p.name: p for p in view.parts}

    def host_of(self, part: PartMesh) -> PartMesh:
        host = self.by_name.get(part.on)
        if host is None or len(host.tris) == 0:
            raise ManifestError(f"{self.view.key} {part.name}: on {part.on!r}, which has no "
                                f"geometry in the scene; the scene has {sorted(self.by_name)}")
        return host

    def fit(self, part: PartMesh, host: PartMesh) -> Fit | None:
        """The part's exact fit with its host, where both are rounds about one axis."""
        return fit_of(part.tris, host.tris, part.turned and host.turned, self.crease, self.noise)

    def supports_of(self, part: PartMesh) -> tuple[PartMesh, ...]:
        """Every support the part names in `rests_on`, in that order."""
        out = []
        for name in part.rests_on:
            support = self.by_name.get(name)
            if support is None or len(support.tris) == 0:
                raise ManifestError(f"{self.view.key} {part.name}: rests on {name!r}, which has "
                                    f"no geometry in the scene; the scene has "
                                    f"{sorted(self.by_name)}")
            out.append(support)
        return tuple(out)

    def index(self, host: PartMesh) -> geom.SurfaceIndex:
        if host.name not in self._indexes:
            self._indexes[host.name] = geom.SurfaceIndex(host.tris)
        return self._indexes[host.name]

    def joins(self, host: PartMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The host's faces' neighbours across its interior edges (`edges.interior_edges`, welded
        at float noise), as (start, neighbour, turn in degrees): face k's neighbours are
        `neighbour[start[k]:start[k + 1]]`."""
        if host.name not in self._joins:
            found = edges.interior_edges(host.tris, self.noise)
            a = np.concatenate([found.faces[:, 0], found.faces[:, 1]])
            b = np.concatenate([found.faces[:, 1], found.faces[:, 0]])
            turn = np.concatenate([found.turn_deg, found.turn_deg])
            order = np.argsort(a, kind="stable")
            start = np.searchsorted(a[order], np.arange(len(host.tris) + 1))
            self._joins[host.name] = (start, b[order], turn[order])
        return self._joins[host.name]

    def bonded(self, part: PartMesh) -> bool:
        record = self.records.get(part.name)
        return record is not None and self.held.get(record.listed) == "bonded"

    def bones(self, part: PartMesh) -> frozenset[str]:
        record = self.records.get(part.name)
        return frozenset(record.bones) if record is not None else frozenset()

    def item(self, part: PartMesh, how: str, other: str) -> str:
        return f"{item_of(self.view, part.name)} {how} {other}"


def contact_patch(part: np.ndarray, host: np.ndarray, touch: float, sunk: float
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The contact of two parts' triangles (the module note's "Contact"): masks over the part's
    and the host's faces, `geom.contact_faces` with the touch distance and the allowed sink."""
    return geom.contact_faces(part, host, touch, sunk)


def _seat_point(piece: _Piece, part: PartMesh, host: PartMesh) -> np.ndarray:
    """The centroid of the part's faces nearest its host: those whose centres lie within the touch
    distance of the nearest face centre's distance to the host."""
    dist = piece.index(host).closest(part.tris.mean(axis=1)).dist
    return pieces.centroid(part.tris[dist <= dist.min() + piece.touch])


def _sink(piece: _Piece, part: PartMesh, host: PartMesh) -> float:
    """How far the part may sit in its host: `CROSS_OF_PART_THICKNESS` times the thinner part's
    thickness at the seat (`geom.thinner_thickness`, read once per part-host pair and kept).
    Raises `Unmeasurable` where that thickness cannot be read."""
    key = (part.name, host.name)
    if key not in piece.sinks:
        piece.sinks[key] = CROSS_OF_PART_THICKNESS * geom.thinner_thickness(
            part.tris, host.tris, _seat_point(piece, part, host))
    return piece.sinks[key]


def _contact(piece: _Piece, part: PartMesh, host: PartMesh) -> tuple[np.ndarray, np.ndarray]:
    """Raises `Unmeasurable` when the allowed sink cannot be read (`_sink`)."""
    return contact_patch(part.tris, host.tris, piece.touch, _sink(piece, part, host))


def contact_overlap(part: np.ndarray, host: np.ndarray, touch: float, sunk: float,
                    noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where two parts' faces touch: (the area of each touching piece of the part's
    surface, (K,); the normal of the host face it touches, (K, 3); each piece's corners, put on
    that host face's plane, (K, M, 3), NaN past a piece's last corner). `part` and `host` are the
    faces in contact (`contact_patch`).

    A piece is the part of one part face that lies over one host face it faces (their normals
    opposed): inside the host face's prism (the three planes through its edges along its normal)
    and between `sunk` behind its plane and `touch` in front of it. That is the module's contact
    band, read as a polygon clip of plane faces. The prism is read to float `noise`: a part face
    that stops within `noise` past the host face's edge (a board flush with a trestle's side, set
    off by rounding) still meets it, and each corner's foot is then moved to the nearest point of
    the host face, so the corners out there go back on the edge. A flat seat's patch so ends at the
    host's edge to float noise, a crowned part's where its gap opens to `touch`, and a contact
    along an edge is a line of no area. A point of the part further past every host face (in
    reach of a host edge only) is in no piece."""
    return faces_overlap(part, host, touch, sunk, noise)[:3]


def faces_overlap(part: np.ndarray, host: np.ndarray, touch: float, sunk: float, noise: float
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`contact_overlap`, and the normal of the part face each piece is of, (K, 3)."""
    width = 8  # a triangle cut by the five planes has at most 3 + 5 corners
    area, normal, corners = [np.zeros(0)], [np.zeros((0, 3))], [np.zeros((0, width, 3))]
    own = [np.zeros((0, 3))]
    pn, hn = normals(part), normals(host)
    plo, phi = part.min(axis=1), part.max(axis=1)
    hlo, hhi = host.min(axis=1) - touch, host.max(axis=1) + touch
    if len(part) * len(host) <= geom.PAIR_BLOCK:
        near = np.nonzero((pn @ hn.T < -geom.NO_DIRECTION) & (plo[:, None] <= hhi[None]).all(axis=2)
                          & (hlo[None] <= phi[:, None]).all(axis=2))
    else:  # the same pairs in the same order, without testing every face against every other
        i, j = geom.near_pairs(part, host, touch + noise)
        keep = ((np.einsum("kj,kj->k", pn[i], hn[j]) < -geom.NO_DIRECTION)
                & (plo[i] <= hhi[j]).all(axis=1) & (hlo[j] <= phi[i]).all(axis=1))
        near = i[keep], j[keep]
    step = geom.PAIR_BLOCK // width
    for lo in range(0, len(near[0]), step):
        i, j = near[0][lo : lo + step], near[1][lo : lo + step]
        n, face = hn[j], host[j]
        base = np.einsum("kj,kj->k", face[:, 0], n)
        poly, count = part[i], np.full(len(i), 3)
        # no further off than `touch`
        poly, count = geom.clip_convex(poly, count, -n, -(base + touch))
        poly, count = geom.clip_convex(poly, count, n, base - sunk)  # no deeper than `sunk`
        for e in range(3):  # inside the host face's prism, to float noise
            inward = np.cross(n, face[:, (e + 1) % 3] - face[:, e])
            inward /= np.linalg.norm(inward, axis=1, keepdims=True)
            poly, count = geom.clip_convex(
                poly, count, inward, np.einsum("kj,kj->k", face[:, e], inward) - noise)
        # each corner's foot on the host plane, moved to the nearest point of the host face (the
        # corners within noise past an edge go back onto it), and raised again to its own height
        rise = (np.einsum("kmj,kj->km", poly, n) - base[:, None])[..., None] * n[:, None]
        k = poly.shape[1]
        flat = geom._closest_on_triangles(
            (poly - rise).reshape(-1, 3), *(np.repeat(face[:, c], k, axis=0) for c in range(3))
        ).reshape(poly.shape)
        poly = flat + rise
        used = np.arange(width)[None, :] < count[:, None]
        fan = np.cross(poly[:, 1:-1] - poly[:, :1], poly[:, 2:] - poly[:, :1])
        size = 0.5 * np.linalg.norm((fan * used[:, 2:, None]).sum(axis=1), axis=1)
        live = count > 0  # a line or a point is contact too, of no area
        area.append(size[live])
        normal.append(n[live])
        corners.append(np.where(used[live, :, None], flat[live], np.nan))
        own.append(pn[i][live])
    return tuple(np.concatenate(g) for g in (area, normal, corners, own))


def _patch_direction(area: np.ndarray, n: np.ndarray) -> np.ndarray | None:
    """The unit mean of a contact patch's host normals, weighted by the area of each piece (by
    count when the patch is a line, of no area), or None when they cancel."""
    weight = area if area.sum() > 0.0 else np.ones(len(area))
    total = (weight[:, None] * n).sum(axis=0)
    length = float(np.linalg.norm(total))
    return total / length if length > geom.NO_DIRECTION * weight.sum() else None


def _patch_overlap(first: np.ndarray, second: np.ndarray, axis: np.ndarray
                   ) -> tuple[float, float]:
    """(the area where two patches' pieces overlap, seen along `axis`; the extent of that
    overlap's corners). Each is (K, M, 3) convex pieces, NaN past a piece's last corner
    (`contact_overlap`). Each pair of pieces whose boxes meet in the plane is cut, one by the
    other's edges (`geom.clip_convex`); a piece of fewer than three corners has no area and is left
    out."""
    u, v = _plane_basis(axis)

    def flat(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count = (~np.isnan(corners).any(axis=2)).sum(axis=1)
        keep = count >= 3
        pts = np.nan_to_num(corners[keep])
        return np.stack([pts @ u, pts @ v, np.zeros(pts.shape[:2])], axis=2), count[keep]

    a, na = flat(first)
    b, nb = flat(second)
    if not len(a) or not len(b):
        return 0.0, 0.0
    used_a = np.arange(a.shape[1])[None, :] < na[:, None]
    used_b = np.arange(b.shape[1])[None, :] < nb[:, None]
    alo = np.where(used_a[..., None], a, np.inf).min(axis=1)
    ahi = np.where(used_a[..., None], a, -np.inf).max(axis=1)
    blo = np.where(used_b[..., None], b, np.inf).min(axis=1)
    bhi = np.where(used_b[..., None], b, -np.inf).max(axis=1)
    i, j = np.nonzero(((alo[:, None, :2] <= bhi[None, :, :2])
                       & (blo[None, :, :2] <= ahi[:, None, :2])).all(axis=2))
    if not len(i):
        return 0.0, 0.0
    poly, count = a[i], na[i]
    cut, cut_count = b[j], nb[j]
    centre = (cut * used_b[j][..., None]).sum(axis=1) / cut_count[:, None]
    for e in range(cut.shape[1]):  # each edge of the cutting piece, inward
        live = e < cut_count
        start = cut[:, e]
        end = np.take_along_axis(cut, ((e + 1) % np.maximum(cut_count, 1))[:, None, None]
                                 .repeat(3, axis=2), axis=1)[:, 0]
        inward = np.cross([0.0, 0.0, 1.0], end - start)
        inward *= np.where(((centre - start) * inward).sum(axis=1) < 0.0, -1.0, 1.0)[:, None]
        inward = np.where(live[:, None], inward, 0.0)
        offset = np.where(live, (start * inward).sum(axis=1), -1.0)
        poly, count = geom.clip_convex(poly, count, inward, offset)
    used = np.arange(poly.shape[1])[None, :] < count[:, None]
    fan = np.cross(poly[:, 1:-1] - poly[:, :1], poly[:, 2:] - poly[:, :1])
    area = float((0.5 * np.linalg.norm((fan * used[:, 2:, None]).sum(axis=1), axis=1)).sum())
    every = poly[used & (count >= 3)[:, None]]
    extent = float(np.linalg.norm(np.ptp(every, axis=0))) if len(every) else 0.0
    return area, extent


def _patch(piece: _Piece, part: PartMesh, other: PartMesh
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`contact_overlap` of the part on another part: the pieces where they touch. Raises
    `Unmeasurable` when the allowed sink cannot be read (`_sink`)."""
    mine, theirs = _contact(piece, part, other)
    return contact_overlap(part.tris[mine], other.tris[theirs], piece.touch,
                           _sink(piece, part, other), piece.noise)


def _held_on(piece: _Piece, link: PartMesh) -> bool:
    """Whether a part is held to its own `on` host by more than gravity, as the kit already reads
    held: a row held `bonded`, or a fastener that engages its host (rule 2 passes); and whether it
    touches that host (`_contact`). A part whose seat thickness cannot be read is not held."""
    host = piece.by_name.get(link.on)
    if host is None or not len(host.tris):
        return False
    record = piece.records.get(link.name)
    if record is not None and record.fastener:
        plan = _fastener_plan(piece, link, host)
        if plan.status != "ready" or _engage(piece, link, plan).status != "pass":
            return False
    elif not piece.bonded(link):
        return False
    try:
        return bool(_contact(piece, link, host)[1].any())
    except Unmeasurable:
        return False


def _holds_to(piece: _Piece, retainer: PartMesh, host: PartMesh, part: PartMesh) -> bool:
    """Whether the retainer's own chain of `on` hosts reaches the host without passing through
    the part, every link on the way held to the part it is on and touching it (`_held_on`): the
    load the retainer takes goes back to the host, not round through the part, and no loose or
    parted link lets it go."""
    link, seen = retainer, set()
    while link.on is not None and link.on not in seen and link.on != part.name:
        if not _held_on(piece, link):
            return False
        if link.on == host.name:
            return True
        seen.add(link.on)
        link = piece.by_name.get(link.on)
        if link is None:
            return False
    return False


def clamps_of(piece: _Piece, part: PartMesh) -> tuple[PartMesh, PartMesh, float] | None:
    """(the part's `on` host, a part that retains it, the area where their patches overlap) when
    the two clamp it (the module note's "Clamped parts"), else None. All three must hold: the
    host's and the retainer's patches on the part (`contact_overlap`) look opposite ways, their
    area-weighted mean normals within 45 degrees of opposite (`BEARING_WALL_COSINE`); the
    retainer's chain of `on` hosts reaches the host without passing through the part, every link
    held and touching (`_holds_to`); and the two patches overlap, seen along the host patch's normal, by more than
    float noise times the overlap's own extent (rule 1's reading of no area). A patch whose
    thickness cannot be read clamps nothing."""
    if part.on is None:
        return None
    host = piece.host_of(part)
    for other in piece.view.parts:
        record = piece.records.get(other.name)
        if (record is None or part.name not in record.retains or other is host
                or not len(other.tris) or not _holds_to(piece, other, host, part)):
            continue
        try:
            (ha, hn, hc), (ra, rn, rc) = (_patch(piece, part, h) for h in (host, other))
        except Unmeasurable:
            continue
        if not len(ha) or not len(ra):
            continue
        axis, back = _patch_direction(ha, hn), _patch_direction(ra, rn)
        if axis is None or back is None or axis @ back > -BEARING_WALL_COSINE:
            continue
        area, extent = _patch_overlap(hc, rc, axis)
        if area > piece.noise * extent:
            return host, other, area
    return None


def area_on_host(corners: np.ndarray) -> np.ndarray:
    """The area of each piece of a patch as it lies on its host face, from `contact_overlap`'s
    corners. A piece's own area also counts its height over that face, so the edge of an eased
    corner, within float noise past a host's side face, has an area and lies on a line."""
    at = np.where(np.isnan(corners), corners[:, :1], corners)  # an unused corner adds nothing
    fan = np.cross(at[:, 1:-1] - at[:, :1], at[:, 2:] - at[:, :1])
    return 0.5 * np.linalg.norm(fan.sum(axis=1), axis=1)


def patch_extent(corners: np.ndarray) -> float:
    """The diagonal of the box of a patch's corners."""
    every = corners.reshape(-1, 3)
    every = every[~np.isnan(every).any(axis=1)]
    return float(np.linalg.norm(np.ptp(every, axis=0))) if len(every) else 0.0


def wide(corners: np.ndarray, noise: float) -> np.ndarray:
    """Which pieces of a patch each cover more of their host than float `noise` times their own
    extent: the rest are lines and points."""
    own = np.linalg.norm(np.nanmax(corners, axis=1) - np.nanmin(corners, axis=1), axis=1)
    return area_on_host(corners) > noise * own


def has_face(corners: np.ndarray, noise: float) -> bool:
    """Whether a piece of the patch, or a run of joined pieces (corners within float `noise`),
    covers more of its host than `noise` times its own extent. A run, for a round foot's cap is
    cut into slivers; a piece too, so that a long edge joined to a small face does not hide it;
    never the whole patch, whose extent spans the two feet of a long rail."""
    if not len(corners):
        return False
    if wide(corners, noise).any():
        return True
    area = area_on_host(corners)
    per = corners.shape[1] - 2
    verts, faces = geom.weld(_fans(corners), noise)
    for _, rows in geom.shells(faces, np.zeros(len(verts), dtype=int)):
        run = np.unique(rows // per)
        if area[run].sum() > noise * patch_extent(corners[run]):
            return True
    return False


def _fans(corners: np.ndarray) -> np.ndarray:
    """The triangles of a patch's pieces, `per` to a piece in the pieces' order, all on its first
    corner: (K * per, 3, 3), those past a piece's last corner of no size."""
    at = np.where(np.isnan(corners), corners[:, :1], corners)
    per = at.shape[1] - 2
    return np.stack([np.repeat(at[:, :1], per, axis=1), at[:, 1:-1], at[:, 2:]],
                    axis=2).reshape(-1, 3, 3)


def _within(corners: np.ndarray, others: np.ndarray, reach: float) -> bool:
    """Whether every corner of one patch lies within `reach` of the pieces of another."""
    if not len(others):
        return False
    pts = corners.reshape(-1, 3)
    pts = pts[~np.isnan(pts).any(axis=1)]
    lo, hi = np.nanmin(others, axis=(0, 1)) - reach, np.nanmax(others, axis=(0, 1)) + reach
    return bool(((pts >= lo) & (pts <= hi)).all()
                and (geom.SurfaceIndex(_fans(others)).closest(pts).dist <= reach).all())


def _rest_plan(piece: _Piece, part: PartMesh, hosts: tuple[PartMesh, ...],
               touched: list[tuple[PartMesh, np.ndarray, np.ndarray]]) -> Entry:
    """Rule 1's geometry for one part. `hosts` is every host the part names (one, or every support
    in `rests_on` order, touched or not); `touched` is (host, the part's contact faces, the host's
    contact faces) for each that touches. The patch is the exact overlap of the touching faces
    (`contact_overlap`), and it is read as a whole: the host faces' normals weighted by the area
    of the part that touches each. The entry is `ready` with the hull of the patch's pieces that
    look up (a rest) or down (a hang), the part's centre of mass and whether it rests or hangs, or
    says why the rule cannot judge the part."""
    def read(past: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        got = [contact_overlap(part.tris[mine], host.tris[theirs], piece.touch,
                               _sink(piece, part, host), past) for host, mine, theirs in touched]
        return tuple(np.concatenate(g) for g in zip(*got, strict=True))

    def joined_beside() -> bool:
        """Whether a side of a host and a face of the part lie on each other: they look at each
        other, within 45 degrees, and each covers some of the other seen along its own normal. The
        leaning side of a host and the upright face of a part past its edge do not: the part ends
        where the side begins."""
        got = []
        for host, mine, theirs in touched:
            sides = host.tris[theirs]
            sides = sides[np.abs(normals(sides)[:, Y]) <= BEARING_WALL_COSINE]
            _, face, ends, side = faces_overlap(sides, part.tris[mine], piece.touch,
                                                _sink(piece, part, host), piece.noise)
            got.append(ends[np.einsum("kj,kj->k", face, side)
                            < -BEARING_WALL_COSINE - geom.NO_DIRECTION])
        return has_face(np.concatenate(got), piece.noise)

    def over_an_edge() -> tuple[np.ndarray, np.ndarray, bool] | None:
        """What holds the part when its patch faces sideways as a whole and the edge of a face that
        looks up (else down) made all of that: (normals, corners, whether the part lies on that
        face at all). None when some of it is a joint, or may be one.

        A part that hangs over such an edge, or stands just past it, is off a leaning side of the
        host by a gap that is 0 at the edge and grows from there. Up to the touch distance that
        side is in contact, over a strip whose width says how far the part is from the edge and not
        that it is joined there. The strip reaches no further down the side than the touch distance
        and no further out than that over the cosine of 45 degrees, the steepest a side can lean.
        A part set lower, its own side on the host's, is joined beside it. Such a reading only finds
        a part that tips or swings; it never passes one."""
        _, past, ends = read(piece.touch / BEARING_WALL_COSINE)
        for way in (1.0, -1.0):
            held = way * past[:, Y] > BEARING_WALL_COSINE
            if _within(corners, ends[held], piece.touch + piece.noise) and not joined_beside():
                on = way * n[:, Y] > BEARING_WALL_COSINE
                lies = has_face(corners[on], piece.noise)
                return (n[on], corners[on], True) if lies else (past[held], ends[held], False)
        return None

    sideways = Entry(REST, part.name, "na", note="its patch faces neither up nor down as a whole")
    area, n, corners = read(piece.noise)
    up, down = n[:, Y] > BEARING_WALL_COSINE, n[:, Y] < -BEARING_WALL_COSINE
    # A line, a point or nothing on the host's faces, to float noise.
    line = area_on_host(corners).sum() <= piece.noise * patch_extent(corners)
    by, strip = "", False
    alone = line and not (up.any() or down.any())  # no face that looks up or down is touched
    # A patch that faces sideways: small faces far apart (`line` reads the whole patch's extent), or
    # a wide one by its mean normal. It may be a joint, unless an edge made all of it.
    if (has_face(corners, piece.noise) if alone else not line and len(n)
            and abs(float((area * n[:, Y]).sum() / area.sum())) <= BEARING_WALL_COSINE):
        if (made := over_an_edge()) is None:
            return sideways
        n, corners, lies = made
        line, strip, by = True, True, "" if lies else " by an edge alone"
        up, down = n[:, Y] > 0.0, n[:, Y] < 0.0
    elif alone:
        # Read each face as far past its edges as a contact may be off it, so that a part just
        # past the edge of the face it is meant to lie on meets that edge. With no face that looks
        # up or down in that reach (an upright edge), the edge it meets is the whole support.
        _, n, corners = read(piece.touch)
        up, down = n[:, Y] > BEARING_WALL_COSINE, n[:, Y] < -BEARING_WALL_COSINE
        if up.any() or down.any():
            n, corners = (g[up if up.any() else down] for g in (n, corners))
        by = " by an edge alone"
    if not len(n):
        return Entry(REST, part.name, "na", note="no point of it lies over a face of its host it "
                     "touches (it meets the host only past the faces' edges)")
    if line:
        # A support polygon with no width. Its normals are not averaged (at a host's edge the top
        # and the side both touch, and their mean lies on the 45 degree line): a face that looks
        # up bears it, else one that looks down hangs it.
        resting = bool(up.any() or not down.any())
    else:
        resting = float((area * n[:, Y]).sum()) > 0.0  # the patch's mean normal
    pts = (corners if by else corners[n[:, Y] > 0 if resting else n[:, Y] < 0]).reshape(-1, 3)
    pts = pts[~np.isnan(pts).any(axis=1)]
    try:
        com = geom.centre_of_mass(part.tris)
    except ValueError:
        return Entry(REST, part.name, "unmeasured", note="not a closed solid, no centre of mass")
    hull = hull_2d(pts[:, [0, 2]])
    if strip and depth_in(hull, com[[0, 2]]) >= piece.noise:
        return sideways
    if by and depth_in(hull, com[[0, 2]]) >= piece.noise:  # an edge reading never passes
        return Entry(REST, part.name, "na", note="it meets its host by edges alone, on both sides "
                     "of its centre of mass: no face of the host lies under it or over it")
    return Entry(REST, part.name, "ready", plan={
        "hosts": tuple(h.name for h in hosts), "pts": pts, "hull": hull, "com": com,
        "resting": resting, "by": by})


def _rest(piece: _Piece, part: PartMesh, entry: Entry) -> Entry:
    """Rule 1 for one part: its centre of mass over its patch."""
    plan = entry.plan
    hosts, pts, hull, com, resting = (plan[k] for k in ("hosts", "pts", "hull", "com", "resting"))
    named = ", ".join(hosts)
    depth = depth_in(hull, com[[0, 2]])
    verb, how = ("rests", "tips off") if resting else ("hangs", "swings off")
    why, rule = None, TIPS if resting else SWINGS
    if depth < piece.noise:
        shown = "outside" if depth < 0 else "on the edge of"
        gap = abs(depth) * piece.mm
        why = (f"{verb} on {named}{plan['by']}, and its centre of mass is {shown} the patch's "
               f"outline {gap:.2f} mm (it must lie inside)")
    elif not resting and com[Y] > float(pts[:, Y].min()):
        rule = ABOVE
        why = (f"hangs from {named}, and its centre of mass is above the patch's lowest point "
               f"by {(com[Y] - pts[:, Y].min()) * piece.mm:.2f} mm")
    if why is None:
        return Entry(REST, part.name, "pass", plan=plan)
    return Entry(REST, part.name, "fail", Finding(NAME, piece.item(part, how, named), why, rule),
                 plan=plan)


def _axis(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a point on the axis, the unit axis) of a set of vertices: the principal axis whose
    eigenvalue lies furthest from the other two."""
    mean = vertices.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((vertices - mean).T))
    long_axis = (values[2] - values[1]) >= (values[1] - values[0])
    return mean, vectors[:, 2 if long_axis else 0]


def _wall_radius(tris: np.ndarray, point: np.ndarray, axis: np.ndarray) -> float | None:
    """The area-weighted median, over the faces that look outward from the axis, of the mean
    distance of each face's corners from the axis (the circumradius of a faceted round shank).
    None with no such face."""
    n, area = normals(tris), areas(tris)
    along = n @ axis
    out = n - np.outer(along, axis)
    length = np.linalg.norm(out, axis=1)
    wall = (np.abs(along) < BEARING_WALL_COSINE) & (length > 0.0) & (area > 0.0)
    if not wall.any():
        return None
    rel = tris[wall] - point  # (W, 3, 3): each corner from the axis point
    across = rel - (rel @ axis)[..., None] * axis  # its part at right angles to the axis
    radius = np.linalg.norm(across, axis=2).mean(axis=1)
    order = np.argsort(radius)
    cum = np.cumsum(area[wall][order])
    return float(radius[order][np.searchsorted(cum, cum[-1] / 2.0)])


def _plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def ringed(host: np.ndarray, points: np.ndarray, axis: np.ndarray, reach: float) -> np.ndarray:
    """Which points the host's wall rings: every one of `ENGAGE_RAYS` rays, spread round the axis
    at right angles to it, meets the host within `reach`. That counts a bore the host closes
    all round, which `geom.inside` misses, and not a cavity wider than the shank's reach."""
    u, v = _plane_basis(axis)
    angle = 2.0 * math.pi * np.arange(ENGAGE_RAYS) / ENGAGE_RAYS
    rays = np.outer(np.cos(angle), u) + np.outer(np.sin(angle), v)
    return (geom.ray_counts(host, points, rays, reach) > 0).all(axis=1)


def _enclosed(host: np.ndarray, points: np.ndarray, axis: np.ndarray, reach: float
              ) -> np.ndarray:
    """Which axis points the host surrounds: inside its solid, or ringed by its wall (`ringed`)."""
    held = ringed(host, points, axis, reach)
    if geom.is_closed(host):
        held |= geom.inside(host, points)
    return held


def _fastener_plan(piece: _Piece, part: PartMesh, host: PartMesh) -> Entry:
    """Rule 2's geometry for one fastener: its axis, its shank radius and its extent along the
    axis, or why the rule cannot judge it."""
    vertices = np.unique(part.tris.reshape(-1, 3), axis=0)
    if len(vertices) < 4:
        return Entry(FASTENER, part.name, "unmeasured", note="too few vertices for an axis")
    point, axis = _axis(vertices)
    radius = _wall_radius(part.tris, point, axis)
    if radius is None or not radius > 0.0:
        return Entry(FASTENER, part.name, "unmeasured", note="no wall faces, no shank diameter")
    t = (vertices - point) @ axis
    return Entry(FASTENER, part.name, "ready", plan={
        "host": host, "point": point, "axis": axis, "radius": radius,
        "lo": float(t.min()), "hi": float(t.max())})


def _engage(piece: _Piece, part: PartMesh, entry: Entry) -> Entry:
    """Rule 2 for one fastener."""
    plan = entry.plan
    host, point, axis, radius = (plan[k] for k in ("host", "point", "axis", "radius"))
    lo, hi = plan["lo"], plan["hi"]
    length = hi - lo
    at = lo + (np.arange(ENGAGE_SAMPLES) + 0.5) * length / ENGAGE_SAMPLES
    held = _enclosed(host.tris, point + np.outer(at, axis), axis, radius + piece.touch)
    engaged = float(held.mean()) * length
    need = ENGAGE_OF_DIAMETER * 2.0 * radius
    plan = {**plan, "engaged": engaged, "need": need}
    if engaged >= need:
        return Entry(FASTENER, part.name, "pass", plan=plan)
    item = piece.item(part, "engages", f"{host.name} {engaged * piece.mm:.1f} mm")
    why = (f"sits {engaged * piece.mm:.2f} mm along its axis inside {host.name}; its shank "
           f"diameter is {2 * radius * piece.mm:.2f} mm, so it needs {need * piece.mm:.2f} mm")
    return Entry(FASTENER, part.name, "fail", Finding(NAME, item, why, FASTENER), plan=plan)


def _rays_meet(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """In a plane: whether each of `ENGAGE_RAYS` rays from each point meets the (N, 3, 2)
    triangles' edges, (M, ENGAGE_RAYS). A point inside a triangle is the caller's to settle."""
    angle = 2.0 * math.pi * np.arange(ENGAGE_RAYS) / ENGAGE_RAYS
    dirs = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    start = tris.reshape(-1, 2)
    along = (np.roll(tris, -1, axis=1) - tris).reshape(-1, 2)
    out = np.zeros((len(points), ENGAGE_RAYS), dtype=bool)
    step = max(1, geom.PAIR_BLOCK // max(1, len(start)))
    for k, d in enumerate(dirs):
        denom = d[0] * along[:, 1] - d[1] * along[:, 0]
        live = np.abs(denom) > geom.NO_DIRECTION * np.linalg.norm(along, axis=1)
        for lo in range(0, len(points), step):
            w = start[None, :, :] - points[lo : lo + step, None, :]
            t = (w[..., 0] * along[:, 1] - w[..., 1] * along[:, 0]) / np.where(live, denom, 1.0)
            u = (w[..., 0] * d[1] - w[..., 1] * d[0]) / np.where(live, denom, 1.0)
            out[lo : lo + step, k] = (live & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)).any(axis=1)
    return out


def _seat_corners_plane(piece: _Piece, faces: np.ndarray, host: PartMesh,
                        toward: np.ndarray) -> np.ndarray | None:
    """The unit normal of the plane through the part's seat corners, turned to face `toward` (the
    host patch's direction), or None. The seat corners are the corners of the part's contact faces
    nearest its host (within float noise of the nearest one). When there are four or more (three
    always span a plane, so only a fourth tests flatness), they spread along two directions (their
    RMS spread across the second is over float noise: they are not on a line) and all lie within
    float noise of one plane, the part sits flat on its host, and that plane is its seat's,
    whatever slanted host faces the slack let into the patch.

    The plane overrides the patch only where the two agree within 45 degrees
    (`BEARING_WALL_COSINE`, the cosine at which a face looks one way more than another). The
    patch's mean normal is the coarse direction of the whole contact; the corners refine it. When
    the nearest corners lie on a side contact (a heel's end face against a pocket wall, a fret's
    end against a board's end), their plane is a different contact from the one the patch
    describes, and it does not stand in for the seat. Else None, and the host patch decides."""
    corners = np.unique(faces.reshape(-1, 3), axis=0)
    dist = piece.index(host).closest(corners).dist
    seat = corners[dist <= dist.min() + piece.noise]
    if len(seat) < 4:
        return None
    centred = seat - seat.mean(axis=0)
    _, values, vh = np.linalg.svd(centred, full_matrices=False)
    if not values[1] / math.sqrt(len(seat)) > piece.noise:  # RMS spread across the second axis
        return None
    if float(np.abs(centred @ vh[2]).max()) > piece.noise:
        return None
    if abs(vh[2] @ toward) <= BEARING_WALL_COSINE:
        return None
    return vh[2] if vh[2] @ toward > 0.0 else -vh[2]


@dataclass
class _Touch:
    """The contact points of one part on its host, after Baraff's contact model: points of the
    part's surface, each with the contact normal there (out of the part, into the host) and its
    signed depth (positive inside the host's solid, negative off it)."""

    pts: np.ndarray  # (M, 3) points on the part's faces
    into: np.ndarray  # (M, 3) the unit contact normal at each, pointing into the host
    depth: np.ndarray  # (M,) how far inside the host (negative: how far off it)
    held: np.ndarray  # (M,) inside the host's solid
    face: np.ndarray  # (M,) the host face nearest each
    touching: np.ndarray  # (M,) in contact: inside the host, or within the touch distance of it
    reached: bool  # some face of the host lies in the wide contact (`_touch`)


def _touch(piece: _Piece, part: PartMesh, host: PartMesh) -> _Touch:
    """The contact points of the part on its host (`_Touch`), read once per part-host pair and
    kept: rule 3 and rule 5 read the same ones. Raises `Unmeasurable` where the sink cannot be
    read (`_sink`).

    Baraff's contact model (the module's `SOURCE`, rule 5): a contact is a point of one body on a
    face of the other, and its contact normal is that face's outward normal; the bodies are apart
    there by the normal's dot with the gap between the two points (eq. 9-1), negative when they
    interpenetrate. The faces read are those in the wide contact, which reaches the touch distance
    plus the sink (crossings' limit: a part pushed past the touch distance has no face within it of
    the host, so the narrow contact loses it), and those with a corner inside the host (the end of
    a rod set into a ball has none of its faces in a contact), cut to the host's box padded by that
    reach (a long face, a string's, reaches far past its contact). They are sampled
    `CROSS_SAMPLE_OF_THICKNESS` times the thinner part's thickness apart (crossings' step; their
    corners are always samples), so each sample stands for an equal share of the part's surface.
    Raises `TooManySamples` when the seat's samples would pass the kit's cap; its callers read
    that as an `unmeasured` entry.
    At each sample the nearest point of the host decides the contact: inside the host's solid, or
    on the inside of a host face (the sample lies square off it, to float noise), the normal is
    the host face's, reversed; on a host edge or corner the face is the part's, and the normal is
    the part's own. A sample is in contact when it lies inside the host or within the touch
    distance of it (a sample by a host edge that lies behind its own face is not). Its depth is
    its distance to the host's surface: Baraff's separation along the contact normal of the face
    it lies off or has gone through.
    """
    key = (part.name, host.name)
    if key in piece.touches:
        return piece.touches[key]
    sink = _sink(piece, part, host)
    window, patch = contact_patch(part.tris, host.tris, piece.touch + sink, sink)
    index = piece.index(host)
    window |= index.inside(part.tris.reshape(-1, 3)).reshape(-1, 3).any(axis=1)
    reach = piece.touch + sink  # no point further than this from the host's box is in reach
    faces = geom.clip_to_box(part.tris[window], (host.lo - reach, host.hi + reach))
    if not len(faces):
        none = np.zeros((0, 3))
        flags = np.zeros(0, dtype=bool)
        out = _Touch(none, none, np.zeros(0), flags, np.zeros(0, dtype=np.intp), flags,
                     bool(patch.any()))
        piece.touches[key] = out
        return out
    try:
        pts = geom.surface_samples(faces, CROSS_SAMPLE_OF_THICKNESS * sink
                                   / CROSS_OF_PART_THICKNESS)
    except TooManySamples as e:
        raise TooManySamples(e.points, e.spacing, e.cap,
                             lead=f"on {host.name}, the "
                                  f"thinner part reads {sink / CROSS_OF_PART_THICKNESS:.3g} thick "
                                  f"at the seat, and ",
                             note="a thin spot there, or a shell sunk inside another shell of "
                                  "the part") from e
    near = index.closest(pts)
    held = index.inside(pts)
    gap = pts - near.point  # from the host's nearest point out to the sample
    across = np.linalg.norm(gap - (gap * near.normal).sum(axis=1)[:, None] * near.normal, axis=1)
    on_face = held | (across <= piece.noise)
    into = -near.normal
    ahead = on_face.copy()
    if not on_face.all():  # the part's own face normal, where the host offers an edge or corner
        own = geom.SurfaceIndex(faces).closest(pts[~on_face]).normal
        into[~on_face] = own
        ahead[~on_face] = (-gap[~on_face] * own).sum(axis=1) >= -piece.noise
    touching = held | ((near.dist <= piece.touch + piece.noise) & ahead)
    out = _Touch(pts, into, np.where(held, near.dist, -near.dist), held, near.face, touching,
                 bool(patch.any()))
    piece.touches[key] = out
    return out


def _contact_direction(touch: _Touch) -> np.ndarray | None:
    """The part's contact direction, out of it into its host: the mean of the contact normals of
    its contact points (`_touch`), each point an equal share of the part's surface, so that a host
    face counts at the area of the part that touches it and not at its whole area, and a part's
    face only where it touches. Refined once to the points whose normal lies within 45 degrees of
    that mean (`BEARING_WALL_COSINE`), so that a side contact does not tilt it. None when no point
    is in contact, or when the normals cancel (a part held between surfaces)."""
    into = touch.into[touch.touching]
    if not len(into):
        return None
    total = into.sum(axis=0)
    if not np.linalg.norm(total) > geom.NO_DIRECTION * len(into):
        return None
    n = total / np.linalg.norm(total)
    near = into @ n > BEARING_WALL_COSINE
    if near.any():
        refined = into[near].sum(axis=0)
        n = refined / np.linalg.norm(refined)
    return n


def _seat_face(piece: _Piece, part: PartMesh, host: PartMesh, seat_faces: np.ndarray,
               rule: str) -> tuple[np.ndarray, float, np.ndarray] | Entry:
    """The seat of one part on its host, for rule 3: (the contact direction, the seat's offset
    along it, the rows of its seat faces), or the `rule` entry that says why the part has no seat.

    The contact direction is `_contact_direction`'s, from the part's contact points (`_touch`).
    It says which of the part's contact faces bear: those within 45 degrees of it
    (`BEARING_WALL_COSINE`). The seat is the part's, so the direction is refined to their own
    mean normal, by area (a face of the part bears on the host, as in Baraff's vertex and face
    contact with the face on the part: a host bevel or edge in reach of a flat seat then tilts
    nothing), and then to the plane of the part's seat corners when it sits flat and that plane
    agrees (`_seat_corners_plane`). The contact plane is the mean plane of the part's contact faces
    that look that way, and the seat is the faces of it that lie in that plane (within the touch
    distance).
    """
    faces = part.tris[seat_faces]
    try:
        touch = _touch(piece, part, host)
    except TooManySamples as err:
        return Entry(rule, part.name, "unmeasured", note=str(err))
    if not touch.touching.any():
        gap = float(-touch.depth.max()) * piece.mm
        return Entry(rule, part.name, "unmeasured", note=(
            f"no point of its contact faces lies within the contact length of its host (the "
            f"nearest is {gap:.2f} mm off), so where its seat bears cannot be read"))
    fn, fa = normals(faces), areas(faces)
    n = _contact_direction(touch)
    total = (fa[:, None] * fn).sum(axis=0)  # its contact faces, by area: none where they cancel
    if n is None or not np.linalg.norm(total) > geom.NO_DIRECTION * fa.sum():
        return Entry(rule, part.name, "na", note="its contact faces look opposite ways, it is "
                                                 "held between surfaces")
    bearing_faces = fn @ n > BEARING_WALL_COSINE
    if bearing_faces.any():
        own = (fa[bearing_faces, None] * fn[bearing_faces]).sum(axis=0)
        n = own / np.linalg.norm(own)
    from_corners = _seat_corners_plane(piece, faces, host, n)
    if from_corners is not None:
        n = from_corners
    square = fn @ n > BEARING_WALL_COSINE
    if not square.any():
        return Entry(rule, part.name, "na", note="no face of it looks squarely at its host")
    offset = float((faces[square].mean(axis=1) @ n * fa[square]).sum() / fa[square].sum())
    flat = square & (np.abs(faces @ n - offset) <= piece.touch).all(axis=1)
    if not flat.any():
        return Entry(rule, part.name, "na", note="no face of it lies in the contact plane")
    return n, offset, np.flatnonzero(seat_faces)[flat]


def _bearing_surface(piece: _Piece, host: PartMesh, touch: _Touch, n: np.ndarray) -> np.ndarray:
    """The host's surface a seat bears on, as a mask over the host's faces: the faces that look at
    the part (within 45 degrees of the contact direction `n`, `BEARING_WALL_COSINE`) and that join
    a face the seat meets without a crease.

    The faces the seat meets are those nearest its contact points along `n` that meet the host
    (Baraff's contact, the separation 0 to float noise, or inside it; a seat that rests a gap off
    meets it first at its nearest points, within float noise of the least gap), and that turn from
    the seat's plane by less than the style's crease angle (`Style.crease_deg`, the angle past
    which the look draws a fold line: under it two faces shade as one smooth surface). From them
    the surface runs on across every edge that turns less than the crease angle: such an edge is
    the faceting of a curve, a lathed base or a radiused board, not an edge of the host. So a seat
    on a curved host bears on the curve, and a seat past a host's edge (a sharp one, or a bevel
    turned more than the crease angle) does not bear on the far side of it: the seat meets a bevel
    only along its edge, as a face meets a corner."""
    hn = normals(host.tris)
    level = hn @ n < -max(BEARING_WALL_COSINE, math.cos(math.radians(piece.crease)))
    along = touch.touching & (touch.into @ n > BEARING_WALL_COSINE)
    gap = -touch.depth
    meets = along & (touch.held | (gap <= piece.noise))
    if along.any() and not meets.any():
        meets = along & (gap <= gap[along].min() + piece.noise)
    region = np.zeros(len(host.tris), dtype=bool)
    region[touch.face[meets]] = True
    region &= level
    if not region.any():
        return region
    start, neighbour, turn = piece.joins(host)
    frontier = np.flatnonzero(region)
    while len(frontier):  # out from the faces it meets, across every smooth edge
        count = start[frontier + 1] - start[frontier]
        at = np.repeat(start[frontier] - np.cumsum(count) + count, count) + np.arange(count.sum())
        step = neighbour[at][turn[at] < piece.crease]
        step = np.unique(step[level[step] & ~region[step]])
        region[step] = True
        frontier = step
    return region


def _seat_plan(piece: _Piece, part: PartMesh, host: PartMesh, seat_faces: np.ndarray) -> Entry:
    """Rule 3's geometry for one part with a host, or why the rule cannot judge it.

    The seat and its contact direction are `_seat_face`'s. The host's outline is the surface the
    seat bears on (`_bearing_surface`), holes inside it counted in (a point is inside when rays
    from it in the plane meet the host all round). Only the part of the seat within the touch
    distance of the host counts: the seat faces are cut to the outline's extent in the plane,
    padded by the touch distance, and a sample further than that from the host is no contact.
    A style with no crease angle cannot say where the host's surface turns into an edge, so the
    rule is `Unmeasured` there.
    """
    if piece.crease is None:
        return Entry(SEAT, part.name, "unmeasured", note="the style has no crease_deg in "
                     "dials.edges, so where its host's surface turns into an edge cannot be read")
    got = _seat_face(piece, part, host, seat_faces, SEAT)
    if isinstance(got, Entry):
        return got
    n, _, rows = got
    seat = part.tris[rows]
    lit = _bearing_surface(piece, host, _touch(piece, part, host), n)
    if not lit.any():
        return Entry(SEAT, part.name, "na", note="its host has no face in the contact plane")
    outline = host.tris[lit]
    u, v = _plane_basis(n)
    frame = np.stack([u, v, n])
    plane = outline @ frame.T
    lo, hi = plane.reshape(-1, 3).min(axis=0), plane.reshape(-1, 3).max(axis=0)
    deep = float(np.abs(seat @ n).max() + np.abs(lo[2]) + np.abs(hi[2])) + 1.0
    up = (areas(outline)[:, None] * normals(outline)).sum(axis=0)  # the surface's own normal
    up /= np.linalg.norm(up)
    level = outline.reshape(-1, 3) @ up
    reach = piece.touch + piece.noise
    return Entry(SEAT, part.name, "ready", plan={
        "host": host, "normal": n, "u": u, "v": v, "seat": seat, "rows": rows, "patch": outline,
        "bears": np.flatnonzero(lit), "frame": frame,
        "lo": lo, "hi": hi, "deep": deep, "up": up,
        "band": (float(level.min()) - reach, float(level.max()) + reach)})


def _seat(piece: _Piece, part: PartMesh, entry: Entry) -> Entry:
    """Rule 3 for one part: its seat face inside the host's outline."""
    plan = entry.plan
    host, n, u, v = plan["host"], plan["normal"], plan["u"], plan["v"]
    seat, outline, frame = plan["seat"], plan["patch"], plan["frame"]
    lo, hi, deep = plan["lo"], plan["hi"], plan["deep"]
    box = ([lo[0] - piece.touch, lo[1] - piece.touch, -deep],
           [hi[0] + piece.touch, hi[1] + piece.touch, deep])
    near = geom.clip_to_box(seat @ frame.T, box) @ frame if len(seat) else seat
    pts = _sample_points(near, CALIBRATION_PASS * piece.touch) if len(near) else seat[:0, 0]
    # The seat is read where it lies at the level of the surface it bears on, to the contact length
    # (along that surface's own normal): a point at that level past the surface's edge hangs past
    # it, and a point that climbs away from the host (a bar sheared up off its block) rests on
    # nothing there and is not read.
    at = pts @ plan["up"]
    counted = pts[(at >= plan["band"][0]) & (at <= plan["band"][1])]
    if not len(counted):
        # A seat with no point read has nothing to read an overhang from: no pass.
        return Entry(SEAT, part.name, "unmeasured", plan=plan, note=(
            "no point of its seat face lies at the level of the surface it bears on, within the "
            "contact length, so where it bears cannot be read"))
    over = 0.0
    dist = geom.footprint_distance(outline, n, counted)
    off = dist > piece.noise
    if off.any():
        flat2 = np.stack([u, v], axis=1)
        hole = _rays_meet(counted[off] @ flat2, outline @ flat2).all(axis=1)
        over = float(dist[off][~hole].max()) if (~hole).any() else 0.0
    if over > piece.noise and (fit := piece.fit(part, host)) is not None and fit.seated(
            plan["rows"], plan["bears"], n):
        over = 0.0  # the rounds the facets stand for do not overhang
    if not over > piece.noise:
        return Entry(SEAT, part.name, "pass", plan=plan)
    why = (f"its seat face on {host.name} reaches at least {over * piece.mm:.2f} mm past the "
           f"surface it bears on, in the contact plane (read over that surface's extent, padded by "
           f"the contact length)")
    return Entry(SEAT, part.name, "fail", Finding(NAME, piece.item(part, "overhangs", host.name),
                                                  why, SEAT), plan=plan)


def _sink_plan(piece: _Piece, part: PartMesh, host: PartMesh) -> Entry:
    """Rule 5's geometry for one part of a `rests` row, or why the rule cannot judge it.

    The part's contact points (`_touch`, rule 3's) say where it has gone into its host: those
    inside its solid. Its depth is their penetration depth
    (`_contact.exit_as_drawn`): Baraff's separation (eq. 9-1) is read along a contact normal, and the
    shortest way out is the one along the normal of the face the part went in by, so a fret on a
    board's top that hangs over the board's end is as deep as it lies under the top, and a heel
    pushed into a pocket's end wall as deep as it lies past that wall. 0 when no point is inside.
    The contact direction (`_contact_direction`, rule 3's) is the way a plant pushes; `level` is
    how deep the seat lies along it (the depth when the part is in its host, else minus the gap
    of the nearest point whose normal lies within 45 degrees of it), and the plan keeps the least
    extent of the part and of the host in that frame (a rod's thickness is its width, not its
    length), which the plant sizes its push by. The host is a closed solid here (the sink was read
    from it).
    """
    touch = _touch(piece, part, host)
    if not touch.touching.any():
        return Entry(SINK, part.name, "na", note="no point of it is in contact with its host "
                     "(floaters reports a part off its host)")
    n = _contact_direction(touch)
    if n is None:
        return Entry(SINK, part.name, "na", note="its contact points look opposite ways, it is "
                     "held between surfaces")
    if touch.held.any():
        held = touch.held
        depth = level = exit_as_drawn(host.tris, touch.pts[held], touch.depth[held],
                                      touch.into[held], n, piece.noise, piece.touch)
        if depth > piece.touch and (fit := piece.fit(part, host)) is not None and fit.apart():
            depth = level = 0.0  # the rounds the facets stand for share no space
    else:
        depth = 0.0
        level = float(touch.depth[touch.into @ n > BEARING_WALL_COSINE].max(initial=-np.inf))
    u, v = _plane_basis(n)
    frame = np.stack([u, v, n])
    extent = min(float(np.ptp(m.tris.reshape(-1, 3) @ frame.T, axis=0).min())
                 for m in (part, host))
    return Entry(SINK, part.name, "ready", plan={
        "host": host, "normal": n, "level": level, "depth": depth, "extent": extent})


def _sinks(piece: _Piece, part: PartMesh, entry: Entry) -> Entry:
    """Rule 5 for one part: its seat no deeper in the host than the contact length."""
    plan = entry.plan
    host, depth = plan["host"], plan["depth"]
    if not depth > piece.touch:
        return Entry(SINK, part.name, "pass", plan=plan)
    item = piece.item(part, "sinks into", f"{host.name} {depth * piece.mm:.1f} mm")
    why = (f"it sits {depth * piece.mm:.2f} mm inside {host.name} (the shortest move out of it); a "
           f"resting part lies on the host's surface, and a gap under "
           f"{piece.touch * piece.mm:.2f} mm (the contact length) is all it may sink")
    return Entry(SINK, part.name, "fail", Finding(NAME, item, why, SINK), plan=plan)


def _retainer_plans(piece: _Piece, part: PartMesh) -> list[Entry]:
    """Rule 4's geometry for one part that retains others: one `ready` entry per retained part."""
    out = []
    for name in piece.records[part.name].retains:
        held = piece.by_name.get(name)
        if held is None or len(held.tris) == 0:
            raise ManifestError(f"{piece.view.key} {part.name}: retains {name!r}, which has no "
                                f"geometry in the scene; the scene has {sorted(piece.by_name)}")
        out.append(Entry(RETAINER, part.name, "ready", plan={"held": name}))
    return out


def _retain(piece: _Piece, part: PartMesh, entry: Entry) -> Entry:
    """Rule 4 for one retained part: the retainer touches it."""
    name = entry.plan["held"]
    held = piece.by_name[name]
    a = geom.SurfaceIndex(part.tris)
    b = geom.SurfaceIndex(held.tris)
    gap = geom.surface_gap(a, b, piece.noise)
    if gap <= piece.noise:
        return Entry(RETAINER, part.name, "pass", plan=entry.plan)
    gap = geom.nearest_gap(a, b, piece.touch)
    why = f"{gap * piece.mm:.2f} mm from {name}, which it retains (it must touch)"
    return Entry(RETAINER, part.name, "fail", Finding(NAME, piece.item(part, "off", name), why,
                                                      RETAINER),
                 plan=entry.plan)


def _sink_entry(piece: _Piece, part: PartMesh, host: PartMesh, lost: str | None) -> Entry:
    """Rule 5's entry for one part with a host that is not a fastener (a fastener's depth is rule
    2's): `ready`, or why the rule does not judge it."""
    if piece.bonded(part):
        return Entry(SINK, part.name, "na", note="its parts-list row is held bonded: the bond, "
                     "not the surface it rests on, joins it (a bond may be set into its host)")
    if piece.rigged and piece.bones(part) != piece.bones(host):
        return Entry(SINK, part.name, "na", note="a joint carries it: its bones differ from its "
                     "host's")
    if lost:
        return Entry(SINK, part.name, "unmeasured", note=lost)
    sink = _sink(piece, part, host)
    if not sink > piece.touch:
        return Entry(SINK, part.name, "na", note="half the thinner part's thickness is not over "
                     "the contact length, so no depth lies between a seat and crossings' limit")
    try:
        touch = _touch(piece, part, host)
    except TooManySamples as err:
        return Entry(SINK, part.name, "unmeasured", note=str(err))
    if not touch.reached and not touch.touching.any():
        return Entry(SINK, part.name, "na", note="no face of it lies on or in its host (floaters "
                     "reports a part off its host)")
    return _sink_plan(piece, part, host)


def _bridge_plans(piece: _Piece, part: PartMesh) -> list[Entry]:
    """Rules 1, 3 and 5 for a part with `rests_on`. Rule 3 does not apply: no single surface holds
    the whole seat. Rule 1 reads the part's centre of mass over the support polygon, the convex
    hull of its upward contact points on all its supports (`_rest_plan`). Rule 5 runs once per
    support."""
    entries = [Entry(SEAT, part.name, "na", note="rests on several supports: no single surface "
                     "holds its whole seat")]
    supports = piece.supports_of(part)
    patches: list[tuple[np.ndarray, np.ndarray] | None] = []
    lost: list[str | None] = []
    for s in supports:
        try:
            patches.append(_contact(piece, part, s))
            lost.append(None)
        except Unmeasurable as err:
            patches.append(None)
            lost.append(f"no seat thickness (the first part is the part, the second its host "
                        f"{s.name}): {err}")
    lost_notes = [note for note in lost if note]
    if piece.bonded(part):
        entries.append(Entry(REST, part.name, "na", note="its parts-list row is held bonded: the "
                             "bond, not gravity, holds it"))
    elif lost_notes:
        entries.append(Entry(REST, part.name, "unmeasured", note=lost_notes[0]))
    elif not any(theirs.any() for _, theirs in patches):
        entries.append(Entry(REST, part.name, "na", note="no face of it bears on its supports "
                             "(floaters reports a part off its support)"))
    else:
        entries.append(_rest_plan(piece, part, supports, [
            (s, mine, theirs) for s, (mine, theirs) in zip(supports, patches) if theirs.any()]))
    entries += [_sink_entry(piece, part, s, note) for s, note in zip(supports, lost)]
    return entries


def _plan_part(piece: _Piece, part: PartMesh) -> list[Entry]:
    """Every rule's entry for one solid part with geometry, before it is judged: `ready` with the
    geometry the rule reads, or `na` or `unmeasured` with the reason."""
    record = piece.records.get(part.name)
    entries: list[Entry] = []
    fastener = record is not None and record.fastener
    if part.on is not None:
        host = piece.host_of(part)
        lost = None  # why the contact cannot be read, when it cannot
        try:
            seat_faces, patch = _contact(piece, part, host)
        except Unmeasurable as err:
            seat_faces = patch = None
            lost = (f"no seat thickness (the first part is the part, the second its host "
                    f"{host.name}): {err}")
        clamp = clamps_of(piece, part) if lost is None and patch.any() else None
        if clamp:
            clamped = (f"clamped between {clamp[0].name} and {clamp[1].name}, whose contact "
                       f"patches overlap {clamp[2] * piece.mm ** 2:.2f} mm2 along the clamp's "
                       f"axis: the clamp is judged in place of rules 1 and 3")
        if not fastener:
            if piece.bonded(part):
                entries.append(Entry(REST, part.name, "na", note="its parts-list row is held "
                                     "bonded: the bond, not gravity, holds it"))
            elif piece.rigged:
                entries.append(Entry(REST, part.name, "na", note="its piece is rigged: a joint "
                                     "carries each part, not gravity"))
            elif lost:
                entries.append(Entry(REST, part.name, "unmeasured", note=lost))
            elif clamp:
                entries.append(Entry(REST, part.name, "na", note=clamped))
            elif patch.any():
                entries.append(_rest_plan(piece, part, (host,), [(host, seat_faces, patch)]))
        if piece.rigged and piece.bones(part) != piece.bones(host):
            entries.append(Entry(SEAT, part.name, "na", note="a joint carries it: its bones "
                                 "differ from its host's"))
        elif lost:
            entries.append(Entry(SEAT, part.name, "unmeasured", note=lost))
        elif clamp:
            entries.append(Entry(SEAT, part.name, "na", note=clamped))
        elif patch.any():
            entries.append(_seat_plan(piece, part, host, seat_faces))
        if lost is None and not patch.any():
            note = "no face of it bears on its host (floaters reports a part off its host)"
            if not fastener and not piece.rigged and not piece.bonded(part):
                entries.append(Entry(REST, part.name, "na", note=note))
            if not (piece.rigged and piece.bones(part) != piece.bones(host)):
                entries.append(Entry(SEAT, part.name, "na", note=note))
        if fastener:
            entries.append(_fastener_plan(piece, part, host))
        else:
            entries.append(_sink_entry(piece, part, host, lost))
    elif part.rests_on:
        entries += _bridge_plans(piece, part)
    elif fastener:
        entries.append(Entry(FASTENER, part.name, "unmeasured", note="fastener with no host"))
    if record is not None and record.retains:
        entries += _retainer_plans(piece, part)
    return entries


_JUDGE = {REST: _rest, FASTENER: _engage, SEAT: _seat, RETAINER: _retain, SINK: _sinks}


def _measure_part(piece: _Piece, part: PartMesh) -> list[Entry]:
    """Every rule's entries for one solid part with geometry."""
    return [_JUDGE[e.rule](piece, part, e) if e.status == "ready" else e
            for e in _plan_part(piece, part)]


def measure(ctx: SceneCtx, view: PieceView, parts: Collection[str] | None = None
            ) -> list[Entry]:
    """Every entry of a piece, or of just the named parts."""
    piece = _Piece(ctx, view)
    entries: list[Entry] = []
    for part in view.parts:
        if (parts is not None and part.name not in parts) or not part.solid or not len(part.tris):
            continue
        entries += _measure_part(piece, part)
    return entries


# --- plants ---------------------------------------------------------------------------------


def _unit_vector(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _margin(touch: float, room: float, share: float = 0.5) -> float:
    """How far past an edge a plant slides a part: `CALIBRATION_FAIL` touches, but at most `share`
    of the part's own `room` along the slide, so that a part narrower than that stays partly over
    the edge and keeps its contact."""
    return min(CALIBRATION_FAIL * touch, share * room)


def _speaks(rule: str, entry: Entry) -> bool:
    """Whether a `ready` entry is judged by this rule of the gate's (`RULES`)."""
    if entry.rule == REST:
        return rule == TIPS if entry.plan["resting"] else rule in (SWINGS, ABOVE)
    return entry.rule == rule


def _weighted(piece: _Piece, part: PartMesh, entry: Entry) -> np.ndarray:
    """A hanging part with a cube of twice its volume added to it, straight over its centre of mass
    and clear over its hosts: its contact stays, and its centre of mass rises above its patch."""
    com, low = entry.plan["com"], float(entry.plan["pts"][:, Y].min())
    half = 0.5 * (2.0 * abs(geom.signed_volume(part.tris))) ** (1.0 / 3.0)
    top = max(float(piece.by_name[name].hi[Y]) for name in entry.plan["hosts"])
    # at least as far over the patch as the part's own centre lies under it: twice the volume wins
    base = max(top + pieces.DUMMY_SIDE * piece.touch, 2.0 * low - float(com[Y]))
    centre = np.array([com[0], base + half, com[2]])
    return np.concatenate([part.tris, pieces.box_mesh(centre - half, centre + half)])


def _moves(piece: _Piece, part: PartMesh, entry: Entry) -> list[np.ndarray]:
    """Displacements to try on a part, most likely first, read from the entry's geometry."""
    touch = piece.touch
    plan = entry.plan
    out: list[np.ndarray] = []
    if entry.rule == REST:
        # past the hosts' own extent, then settled onto them: a crowned part's patch slides with
        # it over a flat host, and a slide past the patch's edge alone would tip nothing
        host = np.concatenate([piece.by_name[name].tris for name in plan["hosts"]])
        reach_of = host.reshape(-1, 3)[:, [0, 2]]
        for d2 in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
            d = np.array([d2[0], 0.0, d2[1]])
            reach = float((reach_of @ np.array(d2)).max() - plan["com"][[0, 2]] @ np.array(d2))
            half = 0.5 * float(np.ptp(part.tris.reshape(-1, 3) @ d))
            move = settle(part.tris, host, d * (reach + _margin(touch, half)), plan["resting"])
            if move is not None:
                out.append(move)
    elif entry.rule == FASTENER:
        # clear of the host along the axis, so that nothing of the shank is surrounded
        axis, point = plan["axis"], plan["point"]
        along = (plan["host"].tris.reshape(-1, 3) - point) @ axis
        out = [axis * (float(along.max()) - plan["lo"] + touch),
               -axis * (plan["hi"] - float(along.min()) + touch)]
    elif entry.rule == SEAT:
        patch = plan["patch"].reshape(-1, 3)
        seat = plan["seat"].reshape(-1, 3)
        # a fastener's shank crosses the host, so a long slide takes its head clear of the seat
        # and the contact is lost; the shorter slides keep it, and the same overhang is read
        for share in (0.5, 0.1, 0.02):  # of the seat's own extent, longest slide first
            for d in (plan["u"], -plan["u"], plan["v"], -plan["v"]):
                reach = float((patch @ d).max() - (seat @ d).max())
                out.append(d * (reach + _margin(touch, float(np.ptp(seat @ d)), share)))
    elif entry.rule == SINK:
        # into the host along the contact direction, to the depth `_sink_push` names, from where
        # the seat lies now (a seat off the surface by a gap goes the gap further)
        out = [plan["normal"] * max(_sink_push(piece, plan) - plan["level"], 0.0)]
    else:
        held = piece.by_name[plan["held"]]
        for d in np.vstack([np.eye(3), -np.eye(3)]):
            reach = float((held.tris.reshape(-1, 3) @ d).max() - (part.tris.reshape(-1, 3) @ d).min())
            out.append(d * (max(reach, 0.0) + CALIBRATION_FAIL * touch))
    return out


def _fault_item(piece: _Piece, part: PartMesh, entry: Entry) -> str:
    """The item the check reports once the part is moved, from its names and its geometry."""
    if entry.rule == REST:
        return piece.item(part, "tips off" if entry.plan["resting"] else "swings off",
                          ", ".join(entry.plan["hosts"]))
    if entry.rule == FASTENER:  # pulled clear, a fastener holds nothing
        return piece.item(part, "engages", f"{entry.plan['host'].name} 0.0 mm")
    if entry.rule == SEAT:
        return piece.item(part, "overhangs", entry.plan["host"].name)
    if entry.rule == SINK:  # the depth the push puts the seat at (or the one it has, if deeper)
        deep = max(_sink_push(piece, entry.plan), entry.plan["level"])
        return piece.item(part, "sinks into", f"{entry.plan['host'].name} {deep * piece.mm:.1f} mm")
    return piece.item(part, "off", entry.plan["held"])


def _size(part: PartMesh) -> float:
    return float(np.linalg.norm(part.hi - part.lo))


def _sink_push(piece: _Piece, plan: dict) -> float:
    """How deep the sink plant puts the seat: `CALIBRATION_FAIL` contact lengths, but at most
    `SINK_PLANT_OF_CROSS` of the depth crossings fails at (`CROSS_OF_PART_THICKNESS`) of the
    thinner extent of the part and its host, so the seat keeps its contact. Geometry alone: no
    check compares it."""
    return min(CALIBRATION_FAIL * piece.touch,
               SINK_PLANT_OF_CROSS * CROSS_OF_PART_THICKNESS * plan["extent"])


def _unit(ctx: SceneCtx, view: PieceView, piece: _Piece, rule: str,
          planned: list[tuple[PartMesh, list[Entry]]]) -> PlantUnit | None:
    """The unit for one rule: on the smallest part the rule judges, every move that could make
    the check report that rule's item on it. None when the rule judges no part of the piece.
    Read from `_plan_part`'s geometry (`planned`, smallest part first); no rule is judged.

    The sink rule is planted on the smallest part whose push can be deeper than the contact length
    (`_sink_push`); failing that, on the part with the deepest push, which the gate then reports
    blind. A part whose plan has no finite `level` (no contact normal lies within 45 degrees of
    its contact direction) is not pushed: its push would be infinite. With no other part to push, the
    unit holds the dummy alone."""
    ready = [(part, entry) for part, entries in planned for entry in entries
             if entry.status == "ready" and _speaks(rule, entry)]
    if not ready:
        return None
    if rule == SINK:
        pushed = [pe for pe in ready if np.isfinite(pe[1].plan["level"])]
        deep = [pe for pe in pushed if _sink_push(piece, pe[1].plan) > piece.touch]
        ready = deep or [max(pushed or ready, key=lambda pe: _sink_push(piece, pe[1].plan))]
    part, entry = ready[0]
    if rule == ABOVE:
        planted = [_weighted(piece, part, entry)]
    elif rule == SINK and not np.isfinite(entry.plan["level"]):
        planted = []
    else:
        moves = _moves(piece, part, entry)
        if rule == RETAINER:
            moves = [m for m in moves if _unclamps(ctx, view, piece, part, entry.plan["held"], m)]
        planted = [part.tris + move for move in moves]
    item = _fault_item(piece, part, entry)
    geometry = {p.name: p.tris for p in view.parts}
    return PlantUnit(item, tuple(
        Plant(f"{rule}: {item}", item,
              pieces.with_geometry(ctx, view, geometry | {part.name: tris}),
              rule=rule)
        for tris in planted), dummy=_dummy(ctx, view, piece, entry, rule))


def _dummy(ctx: SceneCtx, view: PieceView, piece: _Piece, entry: Entry, rule: str) -> Plant:
    """The fault of `rule` on boxes added beside the piece, in contact lengths, so that
    it is a fault whatever the real part's seat is like. A hanging part gets a hanging dummy, and a
    part with several supports one with two."""
    fault, side = CALIBRATION_FAIL * piece.touch, pieces.DUMMY_SIDE * piece.touch
    hosts, over = 1, None
    facts: dict = {}
    if rule == ABOVE:  # a plate under the slab, and clear over the slab a block of three times it
        slab, block = (0.0, side, 3 * side, side), (side, 0.0, side, side)
        over = (side, 3 * side, side, 3 * side)
    elif rule in (TIPS, SWINGS):  # its centre of mass lies `fault` past the edge of what holds it
        hosts = min(len(entry.plan["hosts"]), 2)
        slab, block = (0.0, 0.0, 3 * side, side), (2 * side + fault, side, 2 * side, side)
        if hosts == 2:  # it reaches back over both slabs
            block = (0.5 * side + fault, side, 5 * side, side)
        if rule == SWINGS:
            slab, block = (slab[0], side, *slab[2:]), (block[0], 0.0, *block[2:])
    elif rule == FASTENER:  # a pin that stands clear of its host, on its axis
        slab, block = (0.0, 0.0, 3 * side, side), (side, side + fault, side, 3 * side)
        facts = {"fastener": True}
    elif rule == SEAT:  # it reaches `fault` past the host's edge
        slab, block = (0.0, 0.0, 3 * side, side), (side, side, 2 * side + fault, side)
    elif rule == RETAINER:
        slab, block = (0.0, 0.0, side, side), (side + fault, 0.0, side, side)
    else:
        # The item names the depth to a tenth of a millimetre: a whole number of tenths, so that
        # rounding cannot part the plant's item from the finding's.
        fault = math.ceil(fault * piece.mm * 10.0) / 10.0 / piece.mm
        side = pieces.DUMMY_SIDE * fault
        slab, block = (0.0, 0.0, 3 * side, side), (side, side - fault, side, side)
    name, *others = pieces.dummy_names(view, "part", "host", "host_2")
    host, second = others
    lo = pieces.beside(view, side)

    def mesh(x: float, y: float, wide: float, high: float) -> np.ndarray:
        at = lo + np.array([x, y, 0.0])
        return pieces.box_mesh(at, at + np.array([wide, high, side]))

    meshes = {host: mesh(*slab), name: mesh(*block)}
    if over is not None:
        meshes[name] = np.concatenate([meshes[name], mesh(*over)])
    if hosts == 2:  # the slab in two, with a gap between
        x, y, wide, high = slab
        third = wide / 3.0
        meshes[host] = mesh(x, y, third, high)
        meshes[second] = mesh(x + 2 * third, y, third, high)
        facts = {"rests_on": (host, second)}
    elif rule != RETAINER:
        facts["on"] = host
    else:
        facts["retains"] = (host,)
    held = f"{host}, {second}" if hosts == 2 else host
    item = {
        TIPS: lambda: f"tips off {held}",
        SWINGS: lambda: f"swings off {held}",
        ABOVE: lambda: f"swings off {held}",
        FASTENER: lambda: f"engages {host} 0.0 mm",
        SEAT: lambda: f"overhangs {host}",
        RETAINER: lambda: f"off {host}",
        SINK: lambda: f"sinks into {host} {fault * piece.mm:.1f} mm",
    }[rule]()
    item = f"{item_of(view, name)} {item}"
    return Plant(f"dummy, {rule}: {item}", item,
                 pieces.with_dummy(ctx, view, meshes, {name: facts}), rule=rule)


def _left_out(view: PieceView, entries: list[Entry]) -> list[tuple[str, str, str, bool]]:
    """(rule, reason, the piece and its parts, whether data is missing) for each rule and reason that
    leaves parts of the piece unjudged. The coverage lines and the not-applicable units both read
    it, so the gate prints one line for the two."""
    by_note: dict[tuple[str, str, bool], set[str]] = {}
    for e in entries:
        if e.status in ("na", "unmeasured"):
            by_note.setdefault((e.rule, e.note, e.status == "unmeasured"), set()).add(e.part)
    out = [(rule, f"{note}; {rule} rule", f"{view.key} {', '.join(sorted(names))}", lost)
           for (rule, note, lost), names in sorted(by_note.items())]
    return out + [(rule, f"{why}; {rule} rule", view.key, False)
                  for rule, why in NOT_APPLICABLE.items()
                  if not any(e.rule == rule for e in entries)]


def _idle_units(pieces_planned: list[tuple[PieceView, list[Entry]]], named: Collection[str]
                ) -> list[PlantUnit]:
    """A not-applicable unit for each rule in `RULES` that no part of the scene is judged by. The
    reasons are the ones `coverage` prints; where it prints none, the scene has no such part."""
    units = []
    for judge, rules in ((REST, (TIPS, SWINGS, ABOVE)), *((r, (r,)) for r in _JUDGE if r != REST)):
        rules = tuple(rule for rule in rules if rule not in named)
        if not rules:
            continue
        said = [row for view, entries in pieces_planned for row in _left_out(view, entries)
                if row[0] == judge]
        idle = [(why, item) for _, why, item, lost in said if not lost]
        label = ", ".join(f"{rule} rule" for rule in rules)
        if any(e.rule == judge and e.status == "ready" for _, es in pieces_planned for e in es):
            # rule 1 judges a part, and none that this rule speaks for
            idle = [("no part it judges rests on its host" if TIPS in rules
                     else "no part it judges hangs from its host", label)]
        elif not idle:
            idle = [(f"the {judge} rule can be read on no part" if said else NO_HOST[judge], label)]
        units += [PlantUnit(item, (), not_applicable=why, rules=rules) for why, item in idle]
    return units


def _unclamps(ctx: SceneCtx, view: PieceView, piece: _Piece, retainer: PartMesh, held: str,
              move: np.ndarray) -> bool:
    """Whether a retainer's plant move frees the part it retains: when the retainer clamps that
    part as built (`clamps_of`), the moved copy must not, so that the plain rules judge the part
    again. A move that leaves the clamp in place is no plant, and a retainer whose every move
    does leaves its unit the dummy alone. A retainer that clamps nothing keeps every move."""
    clamp = clamps_of(piece, piece.by_name[held])
    if clamp is None or clamp[1].name != retainer.name:
        return True
    moved = dataclasses.replace(view, parts=tuple(
        dataclasses.replace(p, tris=p.tris + move) if p.name == retainer.name else p
        for p in view.parts))
    after = _Piece(ctx, moved)
    clamp = clamps_of(after, after.by_name[held])
    return clamp is None or clamp[1].name != retainer.name


# --- the check ------------------------------------------------------------------------------

NOT_APPLICABLE = {
    FASTENER: "no part is a fastener",
    RETAINER: "no part retains another",
}
# Why a rule left no part out and judged none either.
NO_HOST = {
    REST: "no part but a fastener has a host",
    SEAT: "no part has a host",
    SINK: "no part but a fastener has a host",
}


_Planned = tuple[_Piece, list[tuple[PartMesh, list[Entry]]]]


def _piece_memo(table: str, ctx: SceneCtx, view: PieceView, compute):
    """`compute()` once per gate run for the piece's inputs (`view_identity`) and the style's
    crease angle and units, the only parts of the scene a `_Piece` reads."""
    key, hold = view_identity(view)
    return memo.cached(table, (key, ctx.style.crease_deg, ctx.style.units_per_metre), compute,
                       hold=hold)


class Bearing:
    name = NAME
    kinds: frozenset[str] = frozenset({"assembly"})
    scope = "piece"
    principle = PRINCIPLE
    source = SOURCE
    rules = RULES

    def __init__(self) -> None:
        self._seen: tuple[SceneCtx, dict[str, list[Entry]]] | None = None
        self._kept: tuple[SceneCtx, dict[str, _Planned]] | None = None

    def _plans(self, ctx: SceneCtx) -> dict[str, _Planned]:
        """Every solid part's plan (`_plan_part`), per piece in `view.parts` order, kept for the
        scene it was made for. The real run and the plants both read it, so a part is planned
        once. No judge changes an entry or its plan, so the one plan serves both. A piece reads
        only its view and the style's crease and units, so it is planned once per gate run for
        the same inputs (`_piece_memo`): coverage's planted copy of the scene reuses it."""
        if self._kept is None or self._kept[0] is not ctx:
            plans: dict[str, _Planned] = {}
            for view in pieces.contact_pieces(ctx, self.kinds):
                def plan(view: PieceView = view) -> _Planned:
                    piece = _Piece(ctx, view)
                    return (piece, [(p, _plan_part(piece, p)) for p in view.parts
                                    if p.solid and len(p.tris)])
                plans[view.key] = _piece_memo("bearing.plans", ctx, view, plan)
            self._kept = (ctx, plans)
        return self._kept[1]

    def _entries(self, ctx: SceneCtx) -> dict[str, list[Entry]]:
        """Every entry of every piece, kept for the scene it was made for, and once per gate run
        for the same piece inputs (`_piece_memo`)."""
        if self._seen is None or self._seen[0] is not ctx:
            planned = self._plans(ctx)
            self._seen = (ctx, {
                view.key: _piece_memo("bearing.entries", ctx, view, lambda piece=planned[
                    view.key][0], parts=planned[view.key][1]: [
                        _JUDGE[e.rule](piece, part, e) if e.status == "ready" else e
                        for part, plan in parts for e in plan])
                for view in pieces.contact_pieces(ctx, self.kinds)})
        return self._seen[1]

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        units: list[PlantUnit] = []
        for view in pieces.contact_pieces(ctx, self.kinds):
            piece, parts = self._plans(ctx)[view.key]
            planned = sorted(parts, key=lambda pe: _size(pe[0]))
            plain = [pe for pe in planned if not pe[0].rests_on]
            bridging = [pe for pe in planned if pe[0].rests_on]
            for rule in RULES:
                unit = _unit(ctx, view, piece, rule, plain)
                if unit:
                    units.append(unit)
                # a bridging part adds its own rest and sink units; any other rule is planted on
                # it only when no other part carries the rule
                if bridging and (rule in (TIPS, SWINGS, ABOVE, SINK) or unit is None) and (
                        extra := _unit(ctx, view, piece, rule, bridging)):
                    units.append(extra)
        measured = [(view, [e for _, entries in self._plans(ctx)[view.key][1] for e in entries])
                    for view in pieces.contact_pieces(ctx, self.kinds)]
        return units + (_idle_units(measured, {u.rule for u in units}) if measured else [])

    def measured(self, ctx: SceneCtx) -> set[str]:
        """Every part with a verdict under some rule: a rule that is not applicable or could
        not be measured judges nothing."""
        entries = self._entries(ctx)
        return {item_of(view, e.part) for view in pieces.contact_pieces(ctx, self.kinds)
                for e in entries[view.key] if e.status in ("pass", "fail")}

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        found: list[Finding] = []
        if only is None:
            for entries in self._entries(ctx).values():
                found += [e.finding for e in entries if e.finding is not None]
            return found
        for view in pieces.contact_pieces(ctx, self.kinds, only):
            wanted = {p.name for p in view.parts
                      if any(i.startswith(f"{item_of(view, p.name)} ") for i in only)}
            found += [e.finding for e in measure(ctx, view, wanted)
                      if e.finding is not None and e.finding.item in only]
        return found

    def coverage(self, ctx: SceneCtx) -> list[str]:
        lines = pieces.coverage(ctx, NAME, self.kinds, printed=True)
        lines += pieces.unviewed(ctx, NAME, self.kinds)
        for view in pieces.contact_pieces(ctx, self.kinds):
            entries = self._entries(ctx)[view.key]
            for _, why, item, lost in _left_out(view, entries):
                text = f"{NAME}: {'skipped' if lost else 'not applicable'} ({why}): {item}"
                lines.append(Unmeasured(text) if lost else text)
        return lines
