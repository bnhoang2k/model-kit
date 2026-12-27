"""Cloth goods built from sizes: a box cushion, a knife-edge pillow, piping and fringe tassels.

Think of a sewn cushion as cut panels stitched along seams: this module cuts the panels as a mesh
and keeps, for every face corner, where that corner lies on the flat cloth it was cut from. The
Blender side (`blender.cloth`) turns a `ClothMesh` into a part and runs the cloth simulation of a
draped throw, which needs Blender.

Shapes. A footprint is an `Outline`: a closed curve in the glTF x-z plane, built from arcs and
straight runs, with an outward normal at each sample. A face panel is domed by homothety: a ring
at share `rho` of the way out from the centre is the outline scaled by `rho`, raised by
`crown * (1 - rho^2)`. That is the paraboloid a membrane under even pressure takes (the
Young-Laplace law with even tension: the Laplacian of the height is constant), so the stuffing's
push gives the crown. A box cushion's side band bulges out by `pinch` at its middle on the same
parabola, so its seams sit pinched in against it. A knife-edge pillow is two domed faces that meet
at one seam; its sides bow in by `waist`, so its corners stand out as soft points.

Facets. Every count comes from the viewer's eye limit (`Sight.gap`, the piece's seen floor) by
`edges.segments_for`, the `detail` check's inequality turned round, and never falls below the
count that keeps each joint's turn under the crease angle (so no line is drawn along a curve). A
parabola is cut by the circle of its tightest bend (its vertex), which is never under-cut.

Paint. Every face corner carries a UV in real metres on the cloth's own grain: a face panel is
unrolled along each ray from its centre (the ray's arc length, in the ray's plan direction;
u along the panel's x, so the warp runs across the cushion's width), a band along its run (u) and
down its height (v), a piping cord along its run (u) and round its girth (v), a tassel along its
yarn (v). A tiling cloth picture of known real size then maps at its size. Each face also names
its region (`REGIONS`): the Blender side gives each region its own material.

Frames. Every mesh is built in its own glTF frame (x right, y up, z front) and posed by `pose`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from model_kit.core import edges
from model_kit.core.errors import ManifestError
from model_kit.core.geom import signed_volume
from model_kit.core.sight import Sight
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE

REGIONS = ("face", "band", "piping", "fringe")
"""The material regions a cloth mesh names, in the order a part lists its materials."""


# --- facet counts ------------------------------------------------------------------------


def facets(radius: float, turn_deg: float, sight: Sight) -> int:
    """The fewest equal segments for an arc of `radius` through `turn_deg` degrees: the gap to the
    curve stays under `sight.gap` (`edges.segments_for`) and each joint turns less than the
    crease angle, so the curve shades smooth. A turn of 0 is one straight segment."""
    if turn_deg <= 0.0:
        return 1
    smooth = int(turn_deg // sight.crease_deg) + 1
    return max(smooth, edges.segments_for(radius, turn_deg, sight.gap))


def ring_sides(radius: float, sight: Sight) -> int:
    """The corners of a round section of `radius`: `facets` for a whole turn."""
    return facets(radius, 360.0, sight)


def _parabola(depth: float, half: float, sight: Sight) -> int:
    """Segments for the parabola `depth * (1 - (x / half)^2)` over x from 0 to `half`: cut as the
    circle of its tightest bend, radius `half^2 / (2 depth)`, through its whole turn."""
    if depth <= 0.0:
        return 1
    turn = math.degrees(math.atan(2.0 * depth / half))
    return facets(half * half / (2.0 * depth), turn, sight)


BALL_ROOM = 1.25
"""CHOICE: a cord's round end takes one cord radius of its length; the next section of the cord
stands at least this many radii from the tip, so no step beside the ball is a hair long."""
BALL_TIP = 1.2
"""CHOICE: a cord's round end is cut flat at its tip, where the ball has this many crease angles
left to turn. The rim of that flat is then a crease, clear of the crease angle, so the cord is a
tube with two caps: a light map opens it with one cut along it. A ball round to its pole has no
edge to open and is laid in pieces. At a crease angle of 35 the flat is two thirds of the cord wide,
under 4 mm on a 5 mm cord."""

ROUND_IN = 3.0
"""CHOICE: how fast a filled face's contour lines turn from the seam's outline to an ellipse on the
way in: a ring at the share `rho` of the way out is the ellipse by `1 - rho^ROUND_IN`. Stuffing
pushes a panel out evenly, so only the seam keeps the corners; rings that stay copies of the
outline carry a ridge from every corner to the centre (a pyramid, seen on a 0.44 m pillow). At 3 the ring half way in is seven eighths ellipse."""

RING_STEP = 0.125
"""CHOICE: the widest step between two rings of a filled face, as a share of the way from the
centre to the seam, so the turn from outline to ellipse (`ROUND_IN`) is drawn in steps of an
eighth however flat the face is."""


def _rise(rho, plump: float, flat: float):
    """A filled face's height over its seam at the share `rho` of the way out, as a share of its
    crown: 1 over the middle `flat` share of the way (a face pressed flat on what it lies on),
    then down to 0 at the seam as a curve of power `plump`."""
    return 1.0 - (np.maximum(rho - flat, 0.0) / (1.0 - flat)) ** plump


def _fill_rhos(crown: float, half: float, plump: float, sight: Sight,
               flat: float = 0.0) -> list[float]:
    """The rings of a filled face, as shares of the way from the centre (0) to the seam (1), from
    the seam inward and ending at 0. The face's section is `crown * _rise(rho)` over the
    half-width `half`; each chord between two rings stays within `sight.gap` of it and turns less
    than the crease angle from the one before, and no step is wider than `RING_STEP`. A ring lies
    on the rim of the flat middle, so every face inside it is flat."""
    if not plump >= 1.0:
        raise ManifestError(f"a filled face's plump {plump!r} must be 1 or more")
    if not 0.0 <= flat < 1.0:
        raise ManifestError(f"a filled face's flat share {flat!r} must be 0 or more and under 1")
    t = np.linspace(1.0, 0.0, 2001)
    rim = int(np.argmin(np.abs(t - flat)))
    t[rim] = flat
    pts = np.stack([t * half, crown * _rise(t, plump, flat)], axis=1)
    out, i, prev = [1.0], 0, None
    while i < len(t) - 1:
        j = rim if i < rim else len(t) - 1
        while j > i + 1:
            chord = pts[j] - pts[i]
            mid = pts[i + 1:j] - pts[i]
            gap = np.abs(chord[0] * mid[:, 1] - chord[1] * mid[:, 0]).max() / np.linalg.norm(chord)
            turn = 0.0 if prev is None else abs(math.degrees(
                math.atan2(prev[0] * chord[1] - prev[1] * chord[0], float(prev @ chord))))
            if gap <= sight.gap and t[i] - t[j] <= RING_STEP and turn < sight.crease_deg:
                break
            j = i + max(1, (j - i) * 3 // 4)
        prev, i = pts[j] - pts[i], j
        out.append(float(t[i]))
    return out


# --- poses -------------------------------------------------------------------------------


def pose(at=(0.0, 0.0, 0.0), *, yaw_deg: float = 0.0, pitch_deg: float = 0.0,
         roll_deg: float = 0.0) -> np.ndarray:
    """A 4x4 glTF matrix: turn `roll_deg` about z, then `pitch_deg` about x (positive tips +y
    toward +z), then `yaw_deg` about y (positive turns +z toward +x), then move to `at`."""
    def rot(axis: int, deg: float) -> np.ndarray:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        m = np.eye(3)
        m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
        return m

    m = np.eye(4)
    m[:3, :3] = rot(1, yaw_deg) @ rot(0, pitch_deg) @ rot(2, roll_deg)
    m[:3, 3] = at
    return m


# --- the mesh record ---------------------------------------------------------------------


@dataclass
class ClothMesh:
    """A mesh with a flat-cloth UV and a region on every face. `verts` (N, 3) are glTF points;
    `faces` index them; `uvs[f]` holds one (u, v) in real metres per corner of face f; `regions[f]`
    is one of `REGIONS`. A closed mesh is wound outward."""

    verts: np.ndarray
    faces: list[tuple[int, ...]] = field(default_factory=list)
    uvs: list[tuple[tuple[float, float], ...]] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)

    def tris(self, turn: int = 0) -> np.ndarray:
        """The faces as a fan of triangles (T, 3, 3). A quad is not flat, and a file may cut it
        by either diagonal: `turn` 1 fans each quad from its second corner, so it is cut by the
        other one."""
        out = []
        for f in self.faces:
            f = tuple(f[turn:]) + tuple(f[:turn]) if len(f) == 4 else f
            out += [(f[0], f[k], f[k + 1]) for k in range(1, len(f) - 1)]
        return self.verts[np.array(out, dtype=int)] if out else np.zeros((0, 3, 3))

    def posed(self, m4) -> ClothMesh:
        """This mesh moved by the 4x4 glTF matrix `m4` (UVs and regions unchanged)."""
        m = np.asarray(m4, dtype=float)
        if np.linalg.det(m[:3, :3]) <= 0.0:
            raise ManifestError("cloth pose: the matrix must turn, not mirror or flatten")
        return ClothMesh(self.verts @ m[:3, :3].T + m[:3, 3], list(self.faces), list(self.uvs),
                         list(self.regions))

    def uv_stretch(self) -> np.ndarray:
        """Per face edge, its UV length over its length in the mesh (1 where the picture lies at
        its real size). The caller divides by `units_per_metre` when the mesh is not in metres."""
        out = []
        for f, uv in zip(self.faces, self.uvs, strict=True):
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                d = float(np.linalg.norm(self.verts[a] - self.verts[b]))
                if d > 0.0:
                    out.append(math.dist(uv[k], uv[(k + 1) % len(f)]) / d)
        return np.array(out)


class _Builder:
    """Collects vertices, faces, per-corner UVs and regions."""

    def __init__(self) -> None:
        self.verts: list[np.ndarray] = []
        self.mesh = ClothMesh(np.zeros((0, 3)))

    def vert(self, p) -> int:
        self.verts.append(np.asarray(p, dtype=float))
        return len(self.verts) - 1

    def face(self, idx: Sequence[int], uv: Sequence[Sequence[float]], region: str,
             scale: float) -> None:
        self.mesh.faces.append(tuple(int(i) for i in idx))
        self.mesh.uvs.append(tuple((float(u) / scale, float(v) / scale) for u, v in uv))
        self.mesh.regions.append(region)

    def done(self, closed: bool = True) -> ClothMesh:
        """The mesh, wound outward when `closed`."""
        self.mesh.verts = np.array(self.verts, dtype=float).reshape(-1, 3)
        if closed and signed_volume(self.mesh.tris()) < 0.0:
            self.mesh.faces = [f[::-1] for f in self.mesh.faces]
            self.mesh.uvs = [uv[::-1] for uv in self.mesh.uvs]
        return self.mesh


# --- outlines ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Outline:
    """A closed footprint in the glTF x-z plane, counter-clockwise from above-right (x to z), with
    no repeated point. `points` (n, 2) are (x, z); `normals` (n, 2) point out of it."""

    points: np.ndarray
    normals: np.ndarray

    @property
    def run(self) -> np.ndarray:
        """The polyline's length from point 0 to each point, and the whole loop last (n + 1)."""
        step = np.linalg.norm(np.roll(self.points, -1, axis=0) - self.points, axis=1)
        return np.concatenate([[0.0], np.cumsum(step)])


def _arc(centre, radius: float, start: float, end: float, count: int, outward: bool):
    """`count + 1` points on a circle from angle `start` to `end` (radians, the short way), with
    the normal pointing away from the centre when `outward`, else toward it."""
    sweep = (end - start + math.pi) % (2.0 * math.pi) - math.pi
    t = start + sweep * np.arange(count + 1) / count
    radial = np.stack([np.cos(t), np.sin(t)], axis=1)
    return np.asarray(centre) + radius * radial, radial if outward else -radial


def _sweep_deg(start: float, end: float) -> float:
    return abs(math.degrees((end - start + math.pi) % (2.0 * math.pi) - math.pi))


def _circles_meet(c0, r0: float, c1, r1: float) -> list[np.ndarray]:
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    d = float(np.linalg.norm(c1 - c0))
    if d == 0.0 or d > r0 + r1 or d < abs(r0 - r1):
        return []
    a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d)
    h = math.sqrt(max(r0 * r0 - a * a, 0.0))
    mid = c0 + a * (c1 - c0) / d
    perp = np.array([-(c1 - c0)[1], (c1 - c0)[0]]) / d
    return [mid + h * perp, mid - h * perp]


def outline(width: float, depth: float, corner: float, sight: Sight, *, waist: float = 0.0,
            reach: float = 0.0) -> Outline:
    """A footprint `width` (x) by `depth` (z), centred on the origin, its corners rounded to
    radius `corner`. With `waist` above 0 each side bows in by that much at its middle on a
    circular arc, and the corner fillets join the arcs: the soft points of a knife-edge pillow.
    `reach` is how far outside the outline other surfaces follow it (a band's bulge, a piping
    cord): the corner fillets are counted for their radius plus it, so those stay smooth too."""
    a, b = width / 2.0, depth / 2.0
    if not (a > 0 and b > 0 and corner > 0 and waist >= 0 and reach >= 0):
        raise ManifestError(f"outline: width {width!r}, depth {depth!r} and corner {corner!r} must "
                            f"be above 0, waist {waist!r} and reach {reach!r} 0 or more")
    if corner > min(a, b) - waist:
        raise ManifestError(f"outline: corner {corner} is wider than half the side "
                            f"{min(a, b) - waist:.4f} left inside the waist")
    if waist == 0.0:
        n = facets(corner + reach, 90.0, sight)
        pts, nrm = _arc((a - corner, b - corner), corner, 0.0, math.pi / 2.0, n, True)
        # A filled face's inner rings turn to an ellipse (`_dome`), so a straight side is cut too:
        # no step longer than the chord that stays `sight.gap` off the ellipse's tightest bend.
        across = 2.0 * math.sqrt(2.0 * (min(a, b) ** 2 / max(a, b)) * sight.gap)

        def run(start, end):  # the points of a straight side from `start` up to, not with, `end`
            start, end = np.array(start), np.array(end)
            k = math.ceil(float(np.linalg.norm(end - start)) / across)
            return [start + (end - start) * i / k for i in range(k)]

        side, top = run((a, 0.0), pts[0]), run((0.0, b), pts[-1])[::-1]
        q_pts = np.vstack(side + [pts] + top)
        q_nrm = np.vstack([[1.0, 0.0]] * len(side) + [nrm] + [[0.0, 1.0]] * len(top))
    else:
        r_side, t_side = (b * b + waist * waist) / (2 * waist), (a * a + waist * waist) / (2 * waist)
        c_side = np.array([a - waist + r_side, 0.0])   # the right side's circle, outside
        c_top = np.array([0.0, b - waist + t_side])    # the top side's circle, outside
        meets = _circles_meet(c_side, r_side + corner, c_top, t_side + corner)
        if not meets:
            raise ManifestError(f"outline: no fillet of radius {corner} joins the bowed sides")
        f = min(meets, key=lambda p: float(np.linalg.norm(p)))
        t_r = c_side + r_side * (f - c_side) / np.linalg.norm(f - c_side)
        t_t = c_top + t_side * (f - c_top) / np.linalg.norm(f - c_top)
        if not (0.0 < t_r[1] < b and 0.0 < t_t[0] < a):
            raise ManifestError(f"outline: the fillet of radius {corner} does not fit the corner")
        ang = lambda c, p: math.atan2(p[1] - c[1], p[0] - c[0])
        s0, s1 = math.pi, ang(c_side, t_r)
        side_pts, side_nrm = _arc(c_side, r_side, s0, s1,
                                  facets(r_side, _sweep_deg(s0, s1), sight), False)
        f0, f1 = ang(f, t_r), ang(f, t_t)
        fil_pts, fil_nrm = _arc(f, corner, f0, f1,
                                facets(corner + reach, _sweep_deg(f0, f1), sight), True)
        p0, p1 = ang(c_top, t_t), -math.pi / 2.0
        top_pts, top_nrm = _arc(c_top, t_side, p0, p1,
                                facets(t_side, _sweep_deg(p0, p1), sight), False)
        q_pts = np.vstack([side_pts, fil_pts[1:], top_pts[1:]])
        q_nrm = np.vstack([side_nrm, fil_nrm[1:], top_nrm[1:]])
    # q runs from the right side's middle to the top side's middle; mirror it round the loop
    flip_x, flip_z = np.array([-1.0, 1.0]), np.array([1.0, -1.0])
    quarters = [(q_pts, q_nrm), (q_pts[::-1] * flip_x, q_nrm[::-1] * flip_x),
                (q_pts * -1.0, q_nrm * -1.0), (q_pts[::-1] * flip_z, q_nrm[::-1] * flip_z)]
    pts = np.vstack([p[:-1] for p, _ in quarters])
    nrm = np.vstack([n[:-1] for _, n in quarters])
    return Outline(pts, nrm / np.linalg.norm(nrm, axis=1)[:, None])


# --- panels ------------------------------------------------------------------------------


def _dome(bld: _Builder, line: Outline, seam: list[int], y_seam: float, crown: float, up: float,
          rhos: list[float], scale: float, plump: float = 2.0,
          flat: float = 0.0) -> list[list[int]]:
    """A filled face panel inside `seam` (the outline's vertex ids at height `y_seam`), pushed out
    by `crown` toward `up` (+1 or -1). `rhos` are its rings (`_fill_rhos`: 1 at the seam down to 0
    at the centre). Its section is `crown * _rise(rho)`: a `plump` of 2 is a parabola, more keeps
    the middle full and turns down nearer the seam, and the middle `flat` share is flat. A ring's plan turns from the outline at the seam to
    an ellipse on the way in (`ROUND_IN`). Returns its loops from the seam inward; the centre is
    the last."""
    n = len(line.points)
    reach = np.linalg.norm(line.points, axis=1)  # the ray's plan length to the seam
    unit = line.points / reach[:, None]
    a = float(reach[np.argmin(np.abs(line.points[:, 1]))])  # the outline's half-width on x
    b = float(reach[np.argmin(np.abs(line.points[:, 0]))])  # and on z
    oval = np.minimum(reach, 1.0 / np.hypot(unit[:, 0] / a, unit[:, 1] / b))
    pos = np.zeros((len(rhos), n, 3))
    for k, rho in enumerate(rhos):
        w = 1.0 - rho ** ROUND_IN
        plan = rho * ((1.0 - w) * reach + w * oval)
        pos[k, :, 0], pos[k, :, 2] = plan * unit[:, 0], plan * unit[:, 1]
        pos[k, :, 1] = y_seam + up * crown * float(_rise(rho, plump, flat))
    loops = [seam] + [[bld.vert(tuple(q)) for q in pos[k]] for k in range(1, len(rhos) - 1)]
    centre = bld.vert((0.0, y_seam + up * crown, 0.0))
    # UV: the length along each ray's own line from the centre, laid in the ray's plan direction
    step = np.linalg.norm(np.diff(pos, axis=0), axis=2)
    from_centre = np.vstack([np.cumsum(step[::-1], axis=0)[::-1], np.zeros((1, n))])
    way = unit * np.array([1.0, -up])  # seen from outside, not mirrored

    def uv(k: int, i: int):
        return from_centre[k, i] * way[i]

    def face(idx, uvs) -> None:  # the bottom panel faces the other way
        bld.face(idx if up > 0 else idx[::-1], uvs if up > 0 else uvs[::-1], "face", scale)

    rings = len(rhos) - 1
    for k in range(rings - 1):
        for i in range(n):
            j = (i + 1) % n
            face([loops[k][i], loops[k][j], loops[k + 1][j], loops[k + 1][i]],
                 [uv(k, i), uv(k, j), uv(k + 1, j), uv(k + 1, i)])
    last = rings - 1
    for i in range(n):
        j = (i + 1) % n
        face([loops[last][i], loops[last][j], centre], [uv(last, i), uv(last, j), (0.0, 0.0)])
    return loops + [[centre]]


def _seam_turns(verts: np.ndarray, seam: list[int], into_a: list[int], into_b: list[int]):
    """Per seam vertex, the turn in degrees between the two panels that meet there, read from the
    vectors into each panel (`into_a`, `into_b`: the next ring's ids), and the outward bisector."""
    s = verts[seam]
    ta = verts[into_a] - s
    tb = verts[into_b] - s
    ta /= np.linalg.norm(ta, axis=1)[:, None]
    tb /= np.linalg.norm(tb, axis=1)[:, None]
    inside = np.degrees(np.arccos(np.clip((ta * tb).sum(axis=1), -1.0, 1.0)))
    out = -(ta + tb)
    out /= np.linalg.norm(out, axis=1)[:, None]
    return 180.0 - inside, out, inside


def _seam_out(verts: np.ndarray, seam: list[int], into_a: list[int], into_b: list[int]):
    """Per seam vertex, the unit direction out of the cover that halves the angle between its two
    panels, square to the seam's own run. `_seam_turns` reads the panels along the rays to the
    centre, which lean along the seam wherever the outline is not a circle; a cord set out along
    that leaning bisector would cut into a panel."""
    s = verts[seam]
    along = np.roll(s, -1, axis=0) - np.roll(s, 1, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    sides = []
    for into in (into_a, into_b):
        t = verts[into] - s
        t -= (t * along).sum(axis=1)[:, None] * along
        sides.append(t / np.linalg.norm(t, axis=1)[:, None])
    out = -(sides[0] + sides[1])
    return out / np.linalg.norm(out, axis=1)[:, None]


def _check_seam(what: str, turns: np.ndarray, sight: Sight) -> None:
    """A seam is a drawn line all round or nowhere: a seam whose turn crosses the crease angle
    would draw a line that stops part way (the `near-crease` check)."""
    lo, hi = float(turns.min()), float(turns.max())
    if lo < sight.crease_deg <= hi:
        raise ManifestError(f"{what}: the seam turns from {lo:.1f} to {hi:.1f} degrees, across the "
                            f"crease angle {sight.crease_deg}: its drawn line would stop part way "
                            "round. Change the crown or the size so it turns past the crease "
                            "angle all round.")


# --- piping ------------------------------------------------------------------------------

PIPING_CLEAR_OF_EYE = 0.25
"""CHOICE: a piping cord stands this share of the eye limit (`sight.gap`) clear of the seam it is
sewn along, unless the weld needs more (`clearance`). The cord lies outside the cover on the
seam's outward bisector: cover and cords are closed shells of one part, so an inside test stays
exact. A quarter of the eye limit is a gap no viewer sees."""

PIECE_OF_COVER = 4.0
"""CHOICE: where the caller gives a maker no `piece_size`, the piece (the diagonal of the box of
all its parts) is taken to be this many times the extent of the one cover being made
(`piece_of`). The `topology` check welds corners nearer than `WELD_OF_PIECE_SIZE` times the
piece's size, which a maker cannot see. The number rests on one piece, the armchair bar: it is 1.6
times its back, 2.0 times an arm and at most 2.4 times any of its cloth parts; a cord spans less
than its cover, hence the room over that. A small cushion on a long bench can pass it: give
`piece_size` there."""


def piece_of(extent: float, piece_size: float | None = None) -> float:
    """The size of the piece a cover of `extent` belongs to: `piece_size` where the caller gives it,
    but never less than the cover itself, else `PIECE_OF_COVER` times the cover."""
    if piece_size is None:
        return PIECE_OF_COVER * extent
    if not 0.0 < piece_size < math.inf:
        raise ManifestError(f"piece_size {piece_size!r} must be above 0 and finite: the diagonal "
                            "of the box of all the piece's parts, in the pack's units")
    return max(piece_size, extent)


def clearance(sight: Sight, piece: float) -> float:
    """The least distance two corners of one cover (or a cover and its cord) may stand apart: a
    quarter of the eye limit (`PIPING_CLEAR_OF_EYE`), or the weld of a piece of size `piece`
    (`piece_of`), whichever is larger. Nearer, a weld at the piece's size may close a face
    between them to no area. One rule for the corners of a cut, the sections of a cord and the
    gap between a cord and its seam."""
    return max(PIPING_CLEAR_OF_EYE * sight.gap, WELD_OF_PIECE_SIZE * piece)


def _extent(points: np.ndarray) -> float:
    """The diagonal of the box of `points` (m, 3)."""
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def _tangents(path: np.ndarray, closed: bool = True) -> np.ndarray:
    """Per point of the `path` (m, 3), the unit tangent `_frames` stands its section square to:
    the step from the point before to the point after (on an open path, `np.gradient`: half of
    it, and at each end the one segment there)."""
    if closed:
        tangent = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
    else:
        tangent = np.gradient(path, axis=0)
    return tangent / np.linalg.norm(tangent, axis=1)[:, None]


def _rings(path: np.ndarray, radius: float, sight: Sight, closed: bool = True,
           sides: int | None = None) -> np.ndarray:
    """The corners (m, sides, 3) of the round sections `_tube` stands along `path` (m, 3): `sides`
    corners each, or `ring_sides` for `sight`."""
    sides = sides or ring_sides(radius, sight)
    _, e1, e2 = _frames(path, closed)
    theta = 2.0 * np.pi * np.arange(sides) / sides
    return (path[:, None] + radius * (np.cos(theta)[None, :, None] * e1[:, None]
                                      + np.sin(theta)[None, :, None] * e2[:, None]))


def _rings_meet(path: np.ndarray, radius: float, sight: Sight, closed: bool = True, *,
                piece: float, sides: int | None = None) -> np.ndarray:
    """Per step of the `path` (m, 3), from point i to i + 1 (on a closed path the last step
    closes the loop), True where the two round sections of `radius` that `_tube` stands at its
    ends stand too close. Two rules, both from the cord and its turn:

    - The step must be at least `radius x tan(a)` long, a being the angle between the two points'
      tangents (`_tangents`; at 90 degrees or more no step is long enough). Each section is square
      to its own tangent, so the two lean toward each other by a on one side; where one of them is
      square to the step, as at an open path's end, the other reaches back across the step by
      `radius x tan(a)` at its rim, and a shorter step crosses the tube's faces between them.
    - Each corner of one section stands at least the cord's clearance (`clearance` of `piece`,
      the size of the piece the cord is part of) from the same corner of the next: the gap the
      kit keeps between a cord and its seam. Nearer, the face between them on the inside of a turn
      is a fold that a weld at the piece's size may close to no area."""
    t = _tangents(path, closed)
    step = np.linalg.norm(np.roll(path, -1, axis=0) - path, axis=1)
    cos = np.clip((t * np.roll(t, -1, axis=0)).sum(axis=1), -1.0, 1.0)
    sin = np.sqrt(1.0 - cos * cos)
    ring = _rings(path, radius, sight, closed, sides)
    nearest = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=2).min(axis=1)
    meet = ((cos <= 0.0) | (step * cos < radius * sin)
            | (nearest < clearance(sight, piece)))
    return meet if closed else meet[:-1]


def _spaced(path: np.ndarray, radius: float, sight: Sight, closed: bool = True, *,
            piece: float, sides: int | None = None) -> np.ndarray:
    """`path` (m, 3) with points dropped where the sections at the two ends of one step stand too
    close (`_rings_meet`), one at a time from the first such step, while the point dropped lies
    within the cord's clearance (`clearance` of `piece`) of the straight line between
    its two neighbours: the cord then moves by less than it stands clear of the seam, and touches
    nothing it did not. At each such step the later point is dropped where it may be, else the
    earlier. An open path keeps both its ends and the point next to each: a cord's end is cut
    where its end section just reaches a plane (`upholstery._trim`), and dropping the point next
    to it would turn that section. A path whose sections all stand apart is returned as it is. What is left too close is the caller's to refuse (`_tube` does)."""
    clear = clearance(sight, piece)

    def off(path: np.ndarray, k: int) -> float:
        """How far point k lies from the straight line between its two neighbours."""
        a, b = path[k - 1], path[(k + 1) % len(path)]
        u = (b - a) / np.linalg.norm(b - a)
        d = path[k] - a
        return float(np.linalg.norm(d - (d @ u) * u))

    while len(path) > (3 if closed else 2):
        for i in np.flatnonzero(_rings_meet(path, radius, sight, closed, piece=piece,
                                            sides=sides)):
            ends = [int(i) + 1, int(i)] if closed else [k for k in (int(i) + 1, int(i))
                                                        if 1 < k < len(path) - 2]
            drop = next((k % len(path) for k in ends if off(path, k % len(path)) < clear), None)
            if drop is not None:
                path = np.delete(path, drop, axis=0)
                break
        else:
            return path
    return path


def _frames(path: np.ndarray, closed: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point of the `path` (m, 3): its unit tangent and two unit directions across it that do
    not twist along the path. The first is carried from point to point. On a closed path the turn
    left over where the loop joins is spread evenly along it; an open path has no join, and its
    end points take the tangent of their one segment. A section that twisted would turn the
    tube's long edges by different angles, some past the crease angle: lines that stop part way."""
    m = len(path)
    tangent = _tangents(path, closed)
    e1 = np.zeros((m, 3))
    v = np.eye(3)[int(np.argmin(np.abs(tangent[0])))]
    for i in range(m):
        v = v - float(v @ tangent[i]) * tangent[i]
        v = v / np.linalg.norm(v)
        e1[i] = v
    if not closed:
        return tangent, e1, np.cross(tangent, e1)
    back = e1[-1] - float(e1[-1] @ tangent[0]) * tangent[0]  # carried once round, at point 0
    back /= np.linalg.norm(back)
    left = math.atan2(float(np.cross(e1[0], back) @ tangent[0]), float(e1[0] @ back))
    e2 = np.cross(tangent, e1)
    undo = -left * np.arange(m) / m
    c, s = np.cos(undo)[:, None], np.sin(undo)[:, None]
    return tangent, c * e1 + s * e2, c * e2 - s * e1


def _tube(bld: _Builder, path: np.ndarray, radius: float, sight: Sight, scale: float,
          region: str, closed: bool = True, *, piece: float, sides: int | None = None,
          round_ends: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A round tube of `radius` along `path` (m, 3), its section held without twist (`_frames`).
    A closed path makes a closed ring of tube. An open one has two ends, each shut by a flat cap
    square to the path that meets the tube at a right angle (a crease); its vertices are the
    rings in path order, then the first cap's centre, then the last's. A cap's UV is its own flat
    disk in real metres, laid as the cap is seen from outside: the two caps face opposite ways
    along the path, so the first cap's disk is the last's mirrored. Where two sections stand too
    close (`_rings_meet`, for a piece of size `piece`), a point is dropped first (`_spaced`);
    sections still too close are refused. Each section has `sides` corners (`ring_sides` for
    `sight` when None): a maker that fits its cut finer than `sight` cuts its cord's sections
    with it. With `round_ends` each end is rounded over to a small flat tip (`_ball_ends`), inside
    the length the flat-ended cord has. Returns the centre line it drew and each section's radius."""
    path = _spaced(path, radius, sight, closed, piece=piece, sides=sides)
    if _rings_meet(path, radius, sight, closed, piece=piece, sides=sides).any():
        raise ManifestError(f"piping: two sections of a cord of radius {radius:.4g} cross, or "
                            f"stand closer than {clearance(sight, piece):.3g} (its "
                            "clearance), where its centre line turns: the cord would fold on the "
                            "inside of its bend. Round the corner wider or use a thinner cord.")
    sides = sides or ring_sides(radius, sight)
    wide = np.full(len(path), radius)
    if round_ends and not closed:
        path, wide = _ball_ends(path, radius, sight, clearance(sight, piece))
    m = len(path)
    _, e1, e2 = _frames(path, closed)
    theta = 2.0 * np.pi * np.arange(sides) / sides
    rings = [[bld.vert(path[i] + wide[i] * (math.cos(t) * e1[i] + math.sin(t) * e2[i]))
              for t in theta] for i in range(m)]
    ahead = np.roll(path, -1, axis=0) if closed else np.vstack([path[1:], path[-1:]])
    skin = np.hypot(np.linalg.norm(ahead - path, axis=1), np.diff(wide, append=wide[-1]))
    run = np.concatenate([[0.0], np.cumsum(skin)])
    # each section at its own girth about the middle of the strip, so a round end narrows evenly
    girth = ((radius - wide)[:, None] * np.pi
             + wide[:, None] * np.concatenate([theta, [2.0 * np.pi]]))
    for i in range(m if closed else m - 1):
        j = (i + 1) % m
        for k in range(sides):
            q = (k + 1) % sides
            bld.face([rings[i][k], rings[j][k], rings[j][q], rings[i][q]],
                     [(run[i], girth[i, k]), (run[i + 1], girth[j, k]),
                      (run[i + 1], girth[j, k + 1]), (run[i], girth[i, k + 1])], region, scale)
    if closed:
        return path, wide
    disk = wide[0] * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    for end, ring, lay in ((0, rings[0], disk * (1.0, -1.0)), (m - 1, rings[-1], disk)):
        centre = bld.vert(path[end])
        for k in range(sides):  # wound as the side is, so `_Builder.done` turns all of it out
            q = (k + 1) % sides
            a, b = (k, q) if end == 0 else (q, k)
            bld.face([centre, ring[a], ring[b]], [(0.0, 0.0), lay[a], lay[b]], region, scale)
    return path, wide


def _sections_cross(path: np.ndarray, wide: np.ndarray, sight: Sight) -> bool:
    """Whether two neighbouring sections of an open tube along `path` (m, 3), of radii `wide` (m,),
    cross: a corner of one lies at or behind the plane of the other."""
    tangent = _tangents(path, closed=False)
    ring = path[:, None] + wide[:, None, None] * (_rings(path, 1.0, sight, False,
                                                         ring_sides(float(wide.max()), sight))
                                                  - path[:, None])
    ahead = np.einsum("mkj,mj->mk", ring[1:] - path[:-1, None], tangent[:-1])
    behind = np.einsum("mkj,mj->mk", ring[:-1] - path[1:, None], tangent[1:])
    return bool((ahead <= 0.0).any() or (behind >= 0.0).any())


def _ball_ends(path: np.ndarray, radius: float, sight: Sight, clear: float) -> tuple[np.ndarray, np.ndarray]:
    """The open `path` (m, 3) with the points near each end replaced by the sections of a half
    ball cut flat at its tip (`BALL_TIP`), and each point's section radius (the flat's own at the
    two ends). The sections stand on the path itself. A point of the path among them is kept where
    leaving it out would move the line by more than `clear`, the cord's clearance, so a cord that
    bends at its end keeps its line: straightened, it would cut into the cover or into itself. A
    point so near a section of the ball that the two would cross (`_sections_cross`) takes that
    section's place, and one that crosses its neighbours even so is left out."""
    tip = math.radians(BALL_TIP * sight.crease_deg)
    if not tip < math.pi / 2.0:
        raise ManifestError(f"piping: a crease angle of {sight.crease_deg:g} leaves no room for a "
                            f"round cord end: give one under {90.0 / BALL_TIP:g}, or flat ends")
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    whole = run[-1]
    room = BALL_ROOM * radius
    if not whole > 2.0 * room:
        raise ManifestError(f"piping: a cord {whole:.4g} long is too short for two round ends of "
                            f"radius {radius:.4g}: give it more than {2.0 * room:.4g}")
    turn = np.linspace(tip, np.pi / 2.0,  # from the tip's rim to the cord's full width
                       facets(radius, 90.0 - math.degrees(tip), sight) + 1)
    into, wide = radius * (math.cos(tip) - np.cos(turn)), radius * np.sin(turn)
    kept = run[(run > room) & (run < whole - room)]
    at = np.concatenate([into, kept, whole - into[::-1]])
    girth = np.concatenate([wide, np.full(len(kept), radius), wide[::-1]])
    left = [t for t in run[1:-1] if not room < t < whole - room]

    def line(at: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(at, run, path[:, k]) for k in range(3)], axis=1)

    while True:
        points = line(at)
        off = [float(np.linalg.norm([np.interp(t, at, points[:, k]) - np.interp(t, run, path[:, k])
                                     for k in range(3)])) for t in left]
        if not max(off, default=0.0) > clear:
            return points, girth
        t = left.pop(int(np.argmax(off)))
        k = int(np.searchsorted(at, t))
        more, wider = np.insert(at, k, t), np.insert(girth, k, np.interp(t, at, girth))
        near = [i for i in (k - 1, k + 1) if 0 < i < len(more) - 1 and more[i] not in run]
        for out in ([], *([i] for i in sorted(near, key=lambda i: abs(more[i] - t))), near):
            tried = np.delete(more, out), np.delete(wider, out)
            if not _sections_cross(line(tried[0]), tried[1], sight):
                at, girth = tried
                break


def bend_radii(path: np.ndarray, closed: bool = True) -> np.ndarray:
    """Per point of `path` (m, 3), each point of a closed one and each inner point of an open one:
    the radius of the circle through it and its two neighbours, the discrete radius of curvature.
    It is infinite where the three lie on one line, and 0 where two of them are one point: the
    step between those has no direction, so the path may turn there by any angle in no length."""
    whole = np.vstack([path[-1:], path, path[:1]]) if closed else path
    a, b = whole[1:-1] - whole[:-2], whole[2:] - whole[1:-1]
    double_area = np.linalg.norm(np.cross(a, b), axis=1)
    sides = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sides > 0.0, sides / (2.0 * double_area), 0.0)


def _piping(verts: np.ndarray, seams, radius: float, sight: Sight, scale: float,
            piece_size: float | None = None) -> ClothMesh:
    """One cord along each seam: `seams` holds (seam ids, outward bisectors). A seam is a convex
    edge of the cover, so a cord whose centre is its radius plus the clearance out along the
    bisector stands clear of that edge's line (`clearance`).

    A tube of radius r round a curve folds where the curve bends on a circle of radius r or less.
    The tube `c(s) + r (cos t N(s) + sin t B(s))` (N, B the curve's normal and binormal, k its
    curvature) has a surface normal of length `r (1 - r k cos t)` per unit of `s` and `t`: it
    vanishes on the inner side where `r k = 1`, and past that the inner side runs backward through
    itself. Such a cord is refused: its faces fold, and no light map lays them out."""
    bld = _Builder()
    piece = piece_of(_extent(verts), piece_size)
    off = radius + clearance(sight, piece)
    for ids, out in seams:
        path = verts[ids] + off * out
        bend = float(bend_radii(path).min())
        if bend <= radius:
            raise ManifestError(f"piping: the cord's centre line bends on a radius of {bend:.4g}, "
                                f"tighter than the cord's own radius {radius:.4g} (the pack's "
                                "units), so the cord would pass through itself. Round the corner "
                                "wider or use a thinner cord.")
        _tube(bld, path, radius, sight, scale, "piping", piece=piece)
    return bld.done()


# --- fitting the facets to the eye ---------------------------------------------------------

FIT_STEP = 0.8
"""CHOICE: each fitting round cuts the over-size faces to this share of their last size."""
FIT_ROUNDS = 8
"""CHOICE: the most fitting rounds before a maker gives up (faces a sixth of their first size)."""
EDGE_WELD = 1e-9
"""Corners of one mesh nearer than this are one corner when its edges are read: the makers place
shared corners exactly, so this only absorbs float noise."""


def _blocky(body: ClothMesh, sight: Sight) -> tuple[bool, bool]:
    """Whether a smooth edge of `body` is blockier than the eye sees, by the `detail` check's own
    measure (`edges.sagittas`), as two answers. An edge that runs round the centre has faces too
    long toward the centre: more rings or band rows cure it. An edge that runs toward the centre
    or up a band has faces too long round the outline: more outline points cure it. A slanted
    edge (a quad's diagonal) counts as both. Each quad is read cut by either diagonal
    (`ClothMesh.tris`), as a file may cut it."""
    ends = []
    for turn in (0, 1):
        tris = body.tris(turn)
        es = edges.interior_edges(tris, EDGE_WELD)
        over = (es.turn_deg < sight.crease_deg) & (edges.sagittas(tris, es) > sight.gap)
        ends.append(es.points[es.v[over]])
    ends = np.concatenate(ends)
    if not len(ends):
        return False, False
    a, b = ends[:, 0], ends[:, 1]
    d, mid = b - a, (a + b)[:, [0, 2]] / 2.0
    radial = mid / np.maximum(np.linalg.norm(mid, axis=1), 1e-12)[:, None]
    toward = np.hypot((d[:, [0, 2]] * radial).sum(axis=1), d[:, 1])
    around = np.abs(d[:, 0] * radial[:, 1] - d[:, 2] * radial[:, 0])
    return bool((around >= 0.5 * toward).any()), bool((toward >= 0.5 * around).any())


def _fitted(what: str, cut, sight: Sight):
    """`cut(line, rows)` builds a cover from two sights, one that spaces the outline's points and
    one that spaces the rings and rows; its first value is the body. The 1-D rules that space them
    read one section or one outline, and a domed face bends both ways at once, so the body is
    measured as the `detail` check will measure it and cut finer where it reads blocky. Returns
    what `cut` returned for the first body the eye reads as smooth."""
    line = rows = 1.0
    for _ in range(FIT_ROUNDS):
        made = cut(Sight(sight.gap * line, sight.crease_deg, sight.round),
                   Sight(sight.gap * rows, sight.crease_deg, sight.round))
        around, toward = _blocky(made[0], sight)
        if not (around or toward):
            return made
        rows *= FIT_STEP if around else 1.0
        line *= FIT_STEP if toward else 1.0
    raise ManifestError(f"{what}: {FIT_ROUNDS} fitting rounds still leave a facet the eye sees at "
                        f"{sight.gap}; a flatter crown or a lower plump needs fewer faces")


# --- the makers --------------------------------------------------------------------------


@dataclass(frozen=True)
class Sewn:
    """A sewn cushion or pillow: its `body` (regions face and band) and its `piping` (None when it
    has none), both in the maker's frame."""

    body: ClothMesh
    piping: ClothMesh | None

    def posed(self, m4) -> Sewn:
        return Sewn(self.body.posed(m4), None if self.piping is None else self.piping.posed(m4))

    def whole(self) -> ClothMesh:
        """The cover and its cords as one mesh, the part a build makes of it: each a closed shell,
        with its own regions."""
        if self.piping is None:
            return self.body
        b, p, n = self.body, self.piping, len(self.body.verts)
        return ClothMesh(np.vstack([b.verts, p.verts]),
                         b.faces + [tuple(i + n for i in f) for f in p.faces],
                         b.uvs + p.uvs, b.regions + p.regions)


def box_cushion(width: float, depth: float, height: float, *, corner: float, crown: float,
                pinch: float, sight: Sight, crown_bottom: float | None = None,
                piping: float | None = None, plump: float = 2.0, flat_bottom: float = 0.0,
                units_per_metre: float = 1.0, piece_size: float | None = None) -> Sewn:
    """A box cushion: two domed face panels and a side band, in the cushion's frame (x across its
    `width`, z along its `depth`, y up; origin at the centre of its footprint, y 0 at the lowest
    point of its bottom face).

    `height` is the band's height, seam to seam. `corner` rounds the footprint's corners. `crown`
    is how far the top face domes above its seam; `crown_bottom` (default `crown`) the bottom face
    below its seam, so the whole centre is `height + crown + crown_bottom` thick. `pinch` is how
    far the band's middle bulges out past its seams. `piping` is a cord radius: a cord then runs
    along both seams. `plump` shapes the top face's section (`_dome`): 2 is a parabola, more keeps
    the middle full and rolls the edge down nearer the seam. `flat_bottom` is the share of the
    bottom face, from its centre toward its seam, that is pressed flat (y 0): a cushion lying on a
    board bears on that patch, where a fully domed one would touch at one point. All lengths are
    in the pack's units; `units_per_metre` turns UVs to metres. `piece_size` is the size of the
    whole piece the cushion is part of (`piece_of`), which sets how far a cord stands clear.
    """
    c_bot = crown if crown_bottom is None else crown_bottom
    if not (height > 0 and crown >= 0 and c_bot >= 0 and pinch >= 0):
        raise ManifestError(f"box_cushion: height {height!r} must be above 0, crown {crown!r}, "
                            f"crown_bottom {c_bot!r} and pinch {pinch!r} 0 or more")
    if piping is not None and not piping > 0:
        raise ManifestError(f"box_cushion: piping {piping!r} must be a radius above 0")
    reach = pinch + (2.0 * piping if piping else 0.0)

    def cut(fine_line: Sight, fine_rows: Sight):
        line = outline(width, depth, corner, fine_line, reach=reach)
        n = len(line.points)
        half_max = float(np.linalg.norm(line.points, axis=1).max())
        rows = _parabola(pinch, height / 2.0, fine_rows) * 2 if pinch > 0 else 1
        bld = _Builder()
        # the band: rows from the bottom seam (row 0) to the top seam (row `rows`)
        band, v_run = [], [0.0]
        for j in range(rows + 1):
            s = 2.0 * j / rows - 1.0
            bulge, y = pinch * (1.0 - s * s), c_bot + height * j / rows
            band.append([bld.vert((x + bulge * nx, y, z + bulge * nz))
                         for (x, z), (nx, nz) in zip(line.points, line.normals, strict=True)])
            if j:
                prev = pinch * (1.0 - (2.0 * (j - 1) / rows - 1.0) ** 2)
                v_run.append(v_run[-1] + math.hypot(height / rows, bulge - prev))
        u_run = line.run
        for j in range(rows):
            for i in range(n):
                k = (i + 1) % n
                bld.face([band[j][i], band[j][k], band[j + 1][k], band[j + 1][i]],
                         [(u_run[i], v_run[j]), (u_run[i + 1], v_run[j]),
                          (u_run[i + 1], v_run[j + 1]), (u_run[i], v_run[j + 1])], "band",
                         units_per_metre)
        top = _dome(bld, line, band[-1], c_bot + height, crown, 1.0,
                    _fill_rhos(crown, half_max, plump, fine_rows), units_per_metre, plump)
        bot = _dome(bld, line, band[0], c_bot, c_bot, -1.0,
                    _fill_rhos(c_bot, half_max, 2.0, fine_rows, flat_bottom), units_per_metre,
                    flat=flat_bottom)
        joins = [(seam, face_ring if len(face_ring) == n else face_ring * n, band_ring)
                 for seam, face_ring, band_ring in ((band[-1], top[1], band[-2]),
                                                    (band[0], bot[1], band[1]))]
        return bld.done(), joins

    body, joins = _fitted("box_cushion", cut, sight)
    seams = []
    for seam, into_face, into_band in joins:
        turns, _, _ = _seam_turns(body.verts, seam, into_face, into_band)
        _check_seam("box_cushion", turns, sight)
        seams.append((seam, _seam_out(body.verts, seam, into_face, into_band)))
    pipe = _piping(body.verts, seams, piping, sight, units_per_metre, piece_size) if piping else None
    return Sewn(body, pipe)


def knife_pillow(width: float, height: float, thick: float, *, waist: float, corner: float,
                 sight: Sight, piping: float | None = None, plump: float = 2.0,
                 units_per_metre: float = 1.0, piece_size: float | None = None) -> Sewn:
    """A knife-edge pillow lying flat: two domed faces that meet at one seam, in the pillow's frame
    (x across its `width`, z along its `height`, y through its thickness; origin at its centre,
    the seam in y 0). `thick` is its thickness at the centre. Each side bows in by `waist` at its
    middle, and `corner` rounds the soft points the bowed sides meet at. `piping` is a cord radius
    along the seam. `plump` shapes both faces' section (`_dome`). Lengths in the pack's units; `units_per_metre` turns UVs to
    metres. `piece_size` is the size of the whole piece the pillow is part of (`piece_of`), which
    sets how far a cord stands clear."""
    if not thick > 0:
        raise ManifestError(f"knife_pillow: thick {thick!r} must be above 0")
    if piping is not None and not piping > 0:
        raise ManifestError(f"knife_pillow: piping {piping!r} must be a radius above 0")
    crown = thick / 2.0

    def cut(fine_line: Sight, fine_rows: Sight):
        line = outline(width, height, corner, fine_line, waist=waist,
                       reach=2.0 * piping if piping else 0.0)
        n = len(line.points)
        rhos = _fill_rhos(crown, float(np.linalg.norm(line.points, axis=1).max()), plump,
                          fine_rows)
        bld = _Builder()
        seam = [bld.vert((x, 0.0, z)) for x, z in line.points]
        top = _dome(bld, line, seam, 0.0, crown, 1.0, rhos, units_per_metre, plump)
        bot = _dome(bld, line, seam, 0.0, crown, -1.0, rhos, units_per_metre, plump)
        return (bld.done(), seam, top[1] if len(top[1]) == n else top[1] * n,
                bot[1] if len(bot[1]) == n else bot[1] * n)

    body, seam, into_top, into_bot = _fitted("knife_pillow", cut, sight)
    turns, _, _ = _seam_turns(body.verts, seam, into_top, into_bot)
    _check_seam("knife_pillow", turns, sight)
    seams = [(seam, _seam_out(body.verts, seam, into_top, into_bot))]
    pipe = _piping(body.verts, seams, piping, sight, units_per_metre, piece_size) if piping else None
    return Sewn(body, pipe)


# --- tassels -----------------------------------------------------------------------------


def tassel(root, axis, across, *, length: float, thick: float, knot: float, sink: float,
           sight: Sight, units_per_metre: float = 1.0, bld: _Builder | None = None) -> ClothMesh:
    """One knotted tassel: a closed round bundle of yarn from `root` along the unit `axis`, `length`
    long past `root` and `thick` across, with a round knot `knot` across whose top touches `root`
    and a round tip. It starts `sink` behind `root` (inside the cloth's hem). `across` is any
    direction not along `axis`; it fixes the section's turn. With `bld`, the tassel is added to
    that builder (one part of many tassels) and the builder's mesh so far is returned unwound."""
    rt, kr = thick / 2.0, knot / 2.0
    if not (0.0 < rt < kr and length > 2.0 * kr + rt and sink >= 0.0):
        raise ManifestError(f"tassel: need 0 < thick {thick!r} < knot {knot!r}, length {length!r} "
                            f"past the knot and the tip, and sink {sink!r} 0 or more")
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.asarray(across, float) - np.dot(across, axis) * axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    # the profile: (distance along the axis, radius)
    neck = math.sqrt(kr * kr - rt * rt)
    a_in = math.acos(neck / kr)                    # where the knot meets the neck, from the axis
    k_n = facets(kr, math.degrees(math.pi - 2.0 * a_in), sight)
    knot_pts = [(kr - kr * math.cos(a_in + (math.pi - 2 * a_in) * i / k_n),
                 kr * math.sin(a_in + (math.pi - 2 * a_in) * i / k_n)) for i in range(k_n + 1)]
    tip_n = facets(rt, 90.0, sight)
    tip = [(length - rt + rt * math.sin(math.pi / 2 * i / tip_n), rt * math.cos(math.pi / 2 * i /
                                                                               tip_n))
           for i in range(tip_n)]
    profile = [(-sink, rt), *knot_pts, *tip]
    sides = ring_sides(kr, sight)
    own = bld is None
    bld = bld or _Builder()
    base = np.asarray(root, float)
    theta = 2.0 * np.pi * np.arange(sides) / sides
    rings = [[bld.vert(base + a * axis + r * (math.cos(t) * e1 + math.sin(t) * e2)) for t in theta]
             for a, r in profile]
    start, end = bld.vert(base - sink * axis), bld.vert(base + length * axis)
    run = np.concatenate([[0.0], np.cumsum([math.dist(p, q) for p, q in itertools.pairwise(profile)])])
    girth = rt * np.concatenate([theta, [2.0 * np.pi]])
    for i in range(len(profile) - 1):
        for k in range(sides):
            q = (k + 1) % sides
            bld.face([rings[i][k], rings[i][q], rings[i + 1][q], rings[i + 1][k]],
                     [(girth[k], run[i]), (girth[k + 1], run[i]), (girth[k + 1], run[i + 1]),
                      (girth[k], run[i + 1])], "fringe", units_per_metre)
    for k in range(sides):
        q = (k + 1) % sides
        bld.face([start, rings[0][q], rings[0][k]], [(0.0, 0.0), (girth[k + 1], 0.0),
                                                     (girth[k], 0.0)], "fringe", units_per_metre)
        bld.face([rings[-1][k], rings[-1][q], end], [(girth[k], run[-1]), (girth[k + 1], run[-1]),
                                                     (girth[k], run[-1] + rt)], "fringe",
                 units_per_metre)
    return bld.done() if own else bld.mesh


def fringe_spots(edge_length: float, pitch: float) -> np.ndarray:
    """Where tassels stand along an edge `edge_length` long, `pitch` apart: as many as fit,
    centred, each at its distance from the edge's start."""
    if not (edge_length > 0 and pitch > 0):
        raise ManifestError(f"fringe: edge {edge_length!r} and pitch {pitch!r} must be above 0")
    count = math.floor(edge_length / pitch + 1e-9)
    if count == 0:
        return np.zeros(0)
    first = (edge_length - (count - 1) * pitch) / 2.0
    return first + pitch * np.arange(count)
