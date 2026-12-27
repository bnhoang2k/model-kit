"""Upholstered chair parts cut from sizes: a rolled arm, a wing back (`wing_back`), and hung cloth
in deep folds (`hung_cloth`), as a curtain falls.

Think of an upholstered arm as cloth stretched over a frame and sewn along seams: a flat panel
on each side, and between them a padded roll that runs along the arm's top, turns down round its
front (the nose) and ends at its foot. This module cuts those panels as one closed mesh, with the
same records `core.cloth` keeps for a cushion (a `ClothMesh`: per-corner UVs in real metres and a
region per face), and sews a piping cord into the seam under the roll.

The arm. In the side view the roll's crown runs in a straight line from the back end to the front
and is rounded down the front by the nose, a circle of radius `nose`; the front is a straight
line down to the foot. The roll's section is one round arc of radius `roll` swept along that
outline (its centre `roll` inside the crown). The arc starts on the outside panel, bulges out past
it by `overhang`, runs over the crown, and comes down onto the inside panel. Where it leaves the
outside panel it overhangs it: the seam lies in a notch, and the cord is sewn into the notch. On
the inside it meets the panel at a plain crease. Both panels are flat; unless the arm narrows
(below) they are parallel, `thick` minus `overhang` apart, so the arm is `thick` across at the
roll. The whole arm leans out by `lean_deg` (its top farther out than its foot), and its foot is
cut flat on the floor, so the foot is a flat face and the inside panel reaches a little lower than
the outside one.

The taper. Given `thick_foot`, the arm narrows from its roll toward its foot: the inside panel
stays where it was, and the outside panel is the plane through the roll's notch and the foot,
where the arm is `thick_foot` across: it leans out more than the arm does, its top farther out.
Each ring of the roll is the roll's own section scaled by one share k about the point of the
inside panel level with its crown, so its radius and its overhang both go as the arm's width
there: the crease stays on the inside panel, the crown on the
outline, and the notch lands on the outside panel. k grows in a straight line with the notch's
height, from `thick_foot` / `thick` where the front's outermost point stands on the floor to 1 at
the notch where the crown's straight line meets the nose (the crown rises past that round the
nose, so k there is a little over 1). Between two rings on a straight run the roll is then part
of a cone: each quad is flat, and the strip down the front is one piece of flat cloth, wide at
the roll and narrow at the foot. The back end and the foot are cut through those cones, each
point slid along its own line.

Shape rules. The inside crease and the notch each turn past the crease angle all along, so each
draws one whole line (`cloth._check_seam`); sizes that would let either seam turn under it are
refused. The roll must reach the inside panel, so an arm 2 x `roll` thick or more is refused. A
section round the nose must not cross itself, so a nose tighter than the roll's reach below its
centre is refused; nor may the cord, whose centre line lies further in, so a nose that bends it
tighter than its own radius is refused too. A cord ends where its round section just reaches the
back end and the floor.

Every cord's two end sections must stand apart (`cloth._rings_meet`), so where the end step is
too short for them, the cord ends at the point before instead (`_trim`); on a narrowing arm the
cord's path is pushed down with the outside panel's lean, which makes that step short when the
nose is about as tall as the front. A cord whose sections, round a turn, still stand too close
once surplus points are dropped (`cloth._spaced`) is refused: give the nose more radius or the
cord less. A narrowing arm has more rules. Its outside panel's extra lean closes the notch under the
roll by as much: a taper too steep for the overhang leaves the notch turning under the crease
angle, and is refused like any such seam (give the roll more overhang). A `thick_foot` wider than
`thick` is refused, and so is one whose roll passes the outside panel by less than the cord
stands out from it (`2 x piping` plus its clearance): the cord would stand out past the roll
instead of lying in the notch. An edge inside the roll that turns past the crease angle once its
corners are rounded to float32 is refused, as the wing back's are.

Facets. The section is cut by `cloth.facets` at the roll's radius, with corners at the outermost
point and at the crown; the nose by `cloth.facets` at its own radius, the largest the roll has
there. The straight runs are one segment each. On a narrowing arm the rings scale as they turn
round the nose, and k's growth per unit of run there differs from the front's (it follows the
ring's normal as well as the notch's height), so the run turns a little more at the joints than
the nose's arc, most where the nose meets the front. There the nose takes the least count, from
the arc's up, at which every joint between two of its rings stands off its curve by no more than
the eye limit, as `detail` reads it (`edges.chord_sagitta`). The joint where the nose meets the
front is a corner of the taper itself, not of the count: more steps narrow its faces, not its
turn. The finished arm is then measured as `detail` reads it (`_facet_shows`), and cut again with
finer steps while a facet inside a region shows. A fold between two regions that turns just under
the crease angle would show at any count, so an arm with one is refused.

Paint. Every face corner carries a UV in real metres. The panels, the back end and the foot are
flat and are laid as they lie. The roll is laid along its run (u) and across its section (v, the
section's chord lengths). On the straight runs this is exact. Round the nose the roll bends both
ways and no flat cloth fits it: u is laid at the crown, so the crown's edges are exact and an
edge nearer the nose's middle is stretched by the crown's radius over its own. The cord's UV is
`cloth._tube`'s.

On a narrowing arm each straight run is part of a cone, whose lines along the run spread from its
apex. Such a cone lies flat without stretch, like a paper cup cut open: each run is laid as that
flat fan with its crown along u, so every length on its faces is exact, the ones across the back end
and the foot included. The rings round the nose are laid at their own widths, u at the crown's run,
and each is then moved by an even share, ring by ring, of what laying the two runs flat moved the
first and the last of them, so the strip stays one piece where a run meets the nose. The crown is
not moved. No bound is claimed for an edge round the nose, which no flat cloth fits.

The padded front. Given `front_pad` in place of `nose`, the roll does not turn down: it runs
straight to a flat front, and the arm is cut there. Each section of the roll then stands upright,
square to z, and grows by the taper's k in a straight line, so the roll is one cone from end to
end and is laid flat as the straight runs are. Two more shells stand on the cut front, as an
upholsterer nails on a facing: a pad, `front_pad` from the cut front to its flat face, and a cord
round it, in the step between the pad and the arm's edge. The cord's far side lies inside the
arm's outline by its clearance, except at the notch, which it crosses on a wider bend (`CORD_TURN`)
and so covers the end of the notch's own cord. The pad's outline is the cord's, one cord farther
in, with its corners rounded; its edge is a quarter ellipse, drawn in along the outline's normals.
The pad's rim, on the arm's front, is its one crease.
The cut front itself shows only as a strip between its edge and the cord: the strip is a border
of narrow faces, so that a light map bakes it.

Cord ends. An open cord is cut square at each end, or with `cord_ends` "round" is rounded over
to a small flat tip inside the same length (`cloth._ball_ends`).

The frame: x across the arm with the outside at -x, y up from its foot, z along it with the
front at +z. The origin is on the floor at the back end, where the inside panel meets the floor.
Lengths are in the pack's units; `units_per_metre` turns UVs to metres.
"""

from __future__ import annotations

import functools
import itertools
import math
import sys

import numpy as np

from model_kit.core import cloth, edges, geom
from model_kit.core.cloth import Sewn
from model_kit.core.errors import ManifestError
from model_kit.core.geom import face_areas
from model_kit.core.sight import Sight
from model_kit.core.tolerances import ZERO_AREA_OF_LONGEST_EDGE_SQUARED


def _section_angles(start: float, end: float, radius: float, sight: Sight) -> list[float]:
    """Section angles from `start` to `end` (radians, not counting `end`), cut by `facets`."""
    n = cloth.facets(radius, math.degrees(end - start), sight)
    return [start + (end - start) * k / n for k in range(n)]


def _normals(quads: np.ndarray) -> np.ndarray:
    """The unit normal of each flat quad of `quads` (k, 4, 3), from its diagonals."""
    n = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    return n / np.linalg.norm(n, axis=1)[:, None]


def _cone_layout(low: np.ndarray, high: np.ndarray, start: int) -> np.ndarray:
    """The flat layout (2, n, 2), `low`'s points then `high`'s, of the strip of flat quads between
    two sections `low` and `high` (n, 3) of a cone: quad j has corners low j, high j, high j + 1
    and low j + 1, and is turned rigidly about the edge it shares with the one before, so every
    length on it is laid at itself. The edge from low to high at `start` runs along +u from (0, 0);
    the quads past it are laid toward +v, those before it toward -v."""
    out = np.zeros((2, len(low), 2))
    out[1, start, 0] = np.linalg.norm(high[start] - low[start])
    for j, step in ([(j, 1) for j in range(start, len(low) - 1)]
                    + [(j, -1) for j in range(start, 0, -1)]):
        x = high[j] - low[j]
        x /= np.linalg.norm(x)
        ends = np.stack([low[j + step], high[j + step]]) - low[j]
        along = ends @ x
        off = np.linalg.norm(ends - along[:, None] * x, axis=1)
        u = out[1, j] - out[0, j]
        u /= np.linalg.norm(u)
        out[:, j + step] = (out[0, j] + along[:, None] * u
                            + step * off[:, None] * np.array([-u[1], u[0]]))
    return out


def _cord_path(seam: np.ndarray, under: np.ndarray, panel: np.ndarray,
               clear: float) -> np.ndarray:
    """The centre line of a cord in the notch along `seam` (m, 3). `under` (m - 1, 4, 3) are the
    roll's faces along the seam (face i between seam points i and i + 1) and `panel` the outside
    panel's unit outward normal. At each seam point, in the plane square to the seam's run, the
    centre lies `clear` out from the panel's plane and from the plane of the roll face beside it;
    where two faces lie beside it, `clear` from the nearer and farther from the other. On a
    straight run this is the notch's bisector, `clear / sin(half the open angle)` from the seam."""
    run = np.gradient(seam, axis=0)
    run /= np.linalg.norm(run, axis=1)[:, None]
    faces = _normals(under)
    out = np.zeros_like(seam)
    for i in range(len(seam)):
        beside = faces[max(i - 1, 0):i + 1]
        steps = [np.linalg.solve(np.stack([panel, f, run[i]]), [clear, clear, 0.0])
                 for f in beside]
        out[i] = seam[i] + max(steps, key=lambda s: float((beside @ s).min()))
    return out


def _bend_radius(path: np.ndarray) -> float:
    """The tightest bend of the open polyline `path` (m, 3), the least of `cloth.bend_radii`.
    Where the three points lie evenly spaced on a circle, the radius is that circle's, and a round
    tube of that radius or more passes through itself on the inside of the bend. With uneven
    spacing it is an estimate of the path's bend there, not a bound."""
    return float(np.min(cloth.bend_radii(path, closed=False), initial=np.inf))


def _trim(path: np.ndarray, radius: float, axis: int, end: int, sight: Sight,
          piece: float, sides: int | None = None) -> np.ndarray:
    """`path` with its point `end` (0 or -1) moved along its end segment until the round section
    of `radius` square to the path there just reaches 0 on `axis`, so a cord stops at the arm's
    back end (z 0) and on the floor (y 0) instead of passing them. Where the end step, so moved,
    leaves the two sections at its ends too close (`cloth._rings_meet`: under `radius x tan` of
    the turn between their tangents, or nearer than the cord's clearance on a piece of size
    `piece`), the end point is dropped
    and the cord is cut back from the point next to it instead. (`cloth._spaced` never drops the
    point next to an end: that would turn the end section, already cut to just reach 0.)"""
    path = path.copy()
    inner = 1 if end == 0 else -2
    while True:
        out = path[end] - path[inner]
        out /= np.linalg.norm(out)
        reach = radius * math.sqrt(1.0 - out[axis] ** 2)
        path[end] = path[end] + out * (reach - path[end][axis]) / out[axis]
        if len(path) < 3 or not cloth._rings_meet(path, radius, sight, closed=False,
                                                   piece=piece, sides=sides)[end]:
            return path
        path = np.delete(path, end, axis=0)


def _check_cord_ends(maker: str, cord_ends: str) -> None:
    if cord_ends not in ("flat", "round"):
        raise ManifestError(f"{maker}: cord_ends {cord_ends!r} must be 'flat' or 'round'")


def _ears(points: np.ndarray) -> list[tuple[int, int, int]]:
    """The simple polygon `points` (n, 2), counter-clockwise, cut into triangles by taking off, one
    at a time, the corner whose triangle holds no other point and has the widest least angle; then
    each pair of triangles is cut by its other diagonal wherever that widens their least angle
    (`_flipped`), so no needle is left where a fatter face fits."""
    left, out = list(range(len(points))), []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[..., 1] - a[1]) - (b[1] - a[1]) * (c[..., 0] - a[0])

    def worth(i: int) -> float:
        n = len(left)
        ids = [left[i - 1], left[i], left[(i + 1) % n]]
        a, b, c = points[ids]
        area = cross(a, b, c)
        if not area > 0.0:
            return -1.0
        rest = points[[k for k in left if k not in ids]]
        if len(rest) and ((cross(a, b, rest) >= 0.0) & (cross(b, c, rest) >= 0.0)
                          & (cross(c, a, rest) >= 0.0)).any():
            return -1.0
        edge = [np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)]
        return float(area * min(edge) / np.prod(edge))      # the sine of the least angle

    worths = [worth(i) for i in range(len(left))]
    while len(left) > 3:
        i = int(np.argmax(worths))
        if not worths[i] > 0.0:
            raise ManifestError("rolled_arm: the front's outline crosses itself: the arm's foot is "
                                "too thin for its padded front")
        out.append((left[i - 1], left[i], left[(i + 1) % len(left)]))
        del left[i], worths[i]
        for k in (i - 1, i % len(left)):
            worths[k] = worth(k % len(left))
    return _flipped(points, [*out, tuple(left)])


def _flipped(points: np.ndarray, tris: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Counter-clockwise triangles over `points` (n, 2) with each shared edge turned to the other
    diagonal of its two triangles while the angles facing it add up to over half a turn
    (Lawson's flips: they end, at the triangles whose least angles are widest)."""
    tris = list(tris)

    def facing(at: int, a: int, b: int) -> float:
        u, v = points[a] - points[at], points[b] - points[at]
        return math.atan2(abs(u[0] * v[1] - u[1] * v[0]), float(u @ v))

    turned = True
    while turned:
        turned = False
        side = {(t[k], t[(k + 1) % 3]): (i, t[(k + 2) % 3])
                for i, t in enumerate(tris) for k in range(3)}
        for (a, b), (i, c) in side.items():
            j, d = side.get((b, a), (i, c))
            # past half a turn by more than float noise, or four corners of one circle flip for ever
            if j != i and facing(c, a, b) + facing(d, a, b) > math.pi + 1e-9:
                tris[i], tris[j] = (a, d, c), (d, b, c)
                turned = True
                break
    return tris


PAD_CORNER = 0.3
"""CHOICE: the front pad's corners are rounded to this share of the pad's width at its foot: under
half, so the foot keeps a flat run between its two corners."""
PAD_EDGE = 0.8
"""CHOICE: the pad's soft edge reaches in by this share of its corner radius: under one, so every
ring of the edge keeps a round corner and none crosses itself."""
PAD_STEPS = 64
"""CHOICE: the most steps round the front pad's edge before the maker gives up."""
PAD_TURN = 0.9
"""CHOICE: no step of the pad's edge turns more than this share of the crease angle."""
CORD_TURN = 3.0
"""CHOICE: the front cord turns through the notch on this many of its own radii: over one, where a
cord folds, and small enough that it follows the notch."""


def _drawn_in(outline: np.ndarray, by: float) -> np.ndarray:
    """The counter-clockwise `outline` (n, 2) with each of its sides moved in by `by`."""
    ahead = np.roll(outline, -1, axis=0) - outline
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    inward = np.stack([-ahead[:, 1], ahead[:, 0]], axis=1)
    before = np.roll(inward, 1, axis=0)
    return outline + by * (before + inward) / (1.0 + (before * inward).sum(axis=1))[:, None]


def _front_pad(centre, radius: float, crease, notch, foot_in, foot_out, *, inset: float,
               low: float, corner: float, turn: float, finest: float, sight: Sight):
    """The front pad's outline, drawn in from the arm's front: its points (n, 2) counter-clockwise
    from the inside of the foot, their outward unit normals, and the slice of them that lies
    along the roll and its two corners (the part a cord follows). The arm's front is the foot line,
    the inside panel up from `foot_in` to `crease`, the roll's circle (`centre`, `radius`) over to
    `notch` and the outside panel down to `foot_out`. The pad stands `low` over the foot and
    `inset` in from the rest; its corners turn on `corner` and, outside the notch, on `turn`.
    Each arc is cut for a radius of `finest` more, that of what follows the outline outside it."""
    up, down, floor = crease - foot_in, foot_out - notch, foot_in - foot_out
    up, down, floor = (v / np.linalg.norm(v) for v in (up, down, floor))

    def out(d: np.ndarray) -> np.ndarray:
        return np.array([d[1], -d[0]])

    def between(p, d, by_p: float, q, e, by_q: float) -> np.ndarray:
        """Where two lines meet, each drawn in from its place."""
        p, q = p - by_p * out(d), q - by_q * out(e)
        return p + np.linalg.solve(np.stack([d, -e], axis=1), q - p)[0] * d

    def on_roll(p, d, by: float) -> np.ndarray:
        """Where a panel and the roll meet, both drawn in by `by`, beside `p`."""
        q = p - by * out(d)
        along, off = float((centre - q) @ d), float((centre - q) @ out(d))
        if not radius - by > abs(off):
            raise ManifestError(f"rolled_arm: the front pad does not fit a roll of {radius:.4g}: "
                                "give the arm more roll, or the cord less")
        half = math.sqrt((radius - by) ** 2 - off ** 2)
        return min((q + (along + s * half) * d for s in (-1.0, 1.0)),
                   key=lambda at: float(np.linalg.norm(at - p)))

    corners = [(between(foot_in, floor, low + corner, foot_in, up, inset + corner), corner),
               (on_roll(crease, up, inset + corner), corner),
               (on_roll(notch, down, inset - turn), -turn),
               (between(foot_out, down, inset + corner, foot_out, floor, low + corner), corner)]
    c1, c2 = corners[1][0], corners[2][0]
    ways = [(out(floor), out(up)), (out(up), (c1 - centre) / np.linalg.norm(c1 - centre)),
            ((c2 - centre) / np.linalg.norm(c2 - centre), out(down)), (out(down), out(floor))]

    def arc(at, by: float, start: float, sweep: float, inner: bool = False) -> None:
        n = cloth.facets(abs(by) + finest, abs(math.degrees(sweep)), sight)
        for k in range(1, n) if inner else range(n + 1):
            t = start + sweep * k / n
            normals.append(np.array([math.cos(t), math.sin(t)]))
            points.append(at + by * normals[-1])

    points, normals, ends = [], [], []
    for i, ((at, by), (a, b)) in enumerate(zip(corners, ways, strict=True)):
        start, end = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
        ends.append(len(points))
        arc(at, by, start, (end - start + math.pi) % (2.0 * math.pi) - math.pi)
        if i == 1:                                  # the roll, on to the notch
            to = math.atan2(ways[2][0][1], ways[2][0][0])
            arc(centre, radius - inset, end, (to - end) % (2.0 * math.pi), inner=True)
    return np.array(points), np.array(normals), slice(ends[1], ends[3])


def _lies_in_notch(clear: float, piping: float, foot: float, thick: float, overhang: float) -> None:
    """Refuse an arm's cord `clear` off the panel whose far side the roll does not reach past, for an
    arm `foot` thick at its foot."""
    stand = 2.0 * piping + clear  # the cord's far side
    past = foot / thick * overhang
    if not past >= stand:
        least = math.ceil(stand / overhang * thick * 1e4) / 1e4   # up, so that it builds
        raise ManifestError(f"rolled_arm: thick_foot {foot:g} is too thin for the cord: at the foot "
                            f"the roll passes the outside panel by {past:.4f}, and the cord stands "
                            f"{stand:.4f} out from it, so it would stand out past the roll instead "
                            f"of lying in the notch under it. The least thick_foot for this cord is "
                            f"{least:.4f}.")


def _roll_angles(alpha: float, beta: float, roll: float, sight: Sight) -> list[float]:
    """The angles of the points along an arm's roll, from its notch on the outside panel (`alpha`
    under its middle) over the crown to its crease on the inside panel (`beta` over its middle)."""
    return (_section_angles(-alpha, 0.0, roll, sight)
            + _section_angles(0.0, math.pi / 2.0, roll, sight)
            + _section_angles(math.pi / 2.0, math.pi - beta, roll, sight) + [math.pi - beta])


def _check_folds(folds: dict[str, tuple[np.ndarray, np.ndarray]], sight: Sight) -> None:
    """Refuse an arm whose roll does not fold away from a panel by more than the crease angle all
    along. `folds` gives, by name, the roll's faces beside the panel and the panel's normal."""
    for what, (faces, normal) in folds.items():
        turns = np.degrees(np.arccos(np.clip(_normals(faces) @ normal, -1.0, 1.0)))
        cloth._check_seam(f"rolled_arm, {what}", turns, sight)
        if turns.max() < sight.crease_deg:
            raise ManifestError(f"rolled_arm: {what} turns only {turns.max():.1f} degrees, under "
                                f"the crease angle {sight.crease_deg}: it would draw no line. "
                                "Give the roll more overhang, or make the arm thinner against it.")


def _padded_arm(*, length: float, height_back: float, height_front: float, thick: float,
                foot: float, narrowed: bool, roll: float, overhang: float, lean: float, front_pad: float,
                piping: float, sight: Sight, units_per_metre: float,
                piece_size: float | None, cord_ends: str) -> Sewn:
    """`rolled_arm` with a flat padded front (the module docstring's "The padded front"). `narrowed`
    says that the caller gave the foot its thickness."""
    k_foot = foot / thick
    alpha = math.acos(1.0 - overhang / roll)
    beta = math.acos((thick - roll) / roll)
    reach = roll * (1.0 + math.sin(alpha))
    c, gap = roll - overhang, thick - overhang
    piece = cloth.piece_of(math.hypot(length, height_front, thick), piece_size)
    clear = cloth.clearance(sight, piece)
    if narrowed:
        _lies_in_notch(clear, piping, foot, thick, overhang)
    off = piping + clear
    if not front_pad > 2.0 * off:
        raise ManifestError(f"rolled_arm: front_pad {front_pad:g} stands out no farther than the "
                            f"cord round it, {2.0 * off:.4f}: give the pad more, or the cord less")
    front_z = length - front_pad
    if not front_z > 2.0 * cloth.BALL_ROOM * piping:
        raise ManifestError(f"rolled_arm: front_pad {front_pad:g} leaves {front_z:.4f} of an arm "
                            f"{length:g} long: too short for its cord")

    def upright_top(height: float) -> float:        # the crown, so that leaning puts it there
        return (height - c * math.sin(lean)) / math.cos(lean)

    q_back, q_front = upright_top(height_back), upright_top(height_front)
    q_star = -(gap - k_foot * thick) * math.tan(lean)
    if not min(q_back, q_front) - reach > max(q_star, 0.0, -gap * math.tan(lean)):
        raise ManifestError("rolled_arm: the roll's notch would stand under the foot: the arm is "
                            "too low for its roll")
    slope = (1.0 - k_foot) / (q_front - reach - q_star)     # K's growth per unit of height
    tilt = math.atan(gap * slope)
    phis = np.array(_roll_angles(alpha, beta, roll, sight))
    crown = int(np.argmin(np.abs(phis - math.pi / 2.0)))
    turn = np.array([[math.cos(lean), math.sin(lean)], [-math.sin(lean), math.cos(lean)]])

    def leant(p, q) -> np.ndarray:                  # upright (p, q) to (x, y)
        return (np.stack(np.broadcast_arrays(p, q), axis=-1) @ turn
                - [gap / math.cos(lean), 0.0])

    def section(z: float):
        """The roll's points at `z`, its circle's centre, and its scale."""
        top = q_back + (q_front - q_back) * z / front_z
        k = (k_foot + slope * (top - q_star)) / (1.0 + slope * reach)
        at = leant(gap + k * (c - roll * np.cos(phis) - gap), top + k * roll * (np.sin(phis) - 1.0))
        return at, leant(gap + k * (c - gap), top - k * roll), k

    p_foot = gap * (1.0 - k_foot + slope * q_star) / (1.0 - gap * slope * math.tan(lean))
    foot_out, foot_in = (leant(p, -p * math.tan(lean)) for p in (p_foot, gap))
    foot_out[1] = foot_in[1] = 0.0

    bld = cloth._Builder()
    ends, rows, hubs, feet = [], [], [], []
    for z in (0.0, front_z):
        at, centre, k = section(z)
        ends.append((at, centre, k))
        rows.append([bld.vert((*q, z)) for q in at])
        hubs.append(bld.vert((*centre, z)))
        feet.append([bld.vert((*q, z)) for q in (foot_out, foot_in)])
    back, front = (np.array(bld.verts)[row] for row in rows)
    uv = _cone_layout(back, front, crown)
    span = len(phis) - 1
    for j in range(span):
        quad = [(0, j), (1, j), (1, j + 1), (0, j + 1)]
        bld.face([rows[i][n] for i, n in quad], [uv[i, n] for i, n in quad], "band",
                 units_per_metre)

    def flat(loop: list[int], u, v, hub: int | None = None) -> None:
        """A flat face laid along its own unit axes `u` and `v`; a fan from `hub` when given."""
        def lay(i: int):
            return float(bld.verts[i] @ u), float(bld.verts[i] @ v)
        for part in ([loop] if hub is None else
                     [[hub, a, b] for a, b in zip(loop, loop[1:] + loop[:1], strict=True)]):
            bld.face(part, [lay(i) for i in part], "face", units_per_metre)

    x, y, z = np.eye(3)
    rise_out = np.array([-math.sin(lean + tilt), math.cos(lean + tilt), 0.0])
    rise_in = np.array([-math.sin(lean), math.cos(lean), 0.0])
    flat([feet[0][0], feet[1][0], rows[1][0], rows[0][0]], z, rise_out)
    flat([feet[1][1], feet[0][1], rows[0][-1], rows[1][-1]], -z, rise_in)
    flat([feet[0][0], feet[0][1], feet[1][1], feet[1][0]], x, z)
    flat([feet[0][0], *rows[0], feet[0][1]], -x, y, hubs[0])
    # The front shows only as a strip between its edge and the cord. The strip is a border of its
    # own, half as wide as the cord stands in, so a light map bakes it: a face that runs on under
    # the pad shows too little of itself to be found, and an unbaked one draws black.
    rim = [feet[1][1], *rows[1][::-1], feet[1][0]]
    border = [bld.vert((*q, front_z))
              for q in _drawn_in(np.array([bld.verts[i][:2] for i in rim]), off / 2.0)]
    for i in range(len(rim)):
        n = (i + 1) % len(rim)
        flat([rim[i], rim[n], border[n], border[i]], x, y)
    flat(border, x, y, hubs[1])
    body = bld.done()
    strips = np.stack([back[:-1], front[:-1], front[1:], back[1:]], axis=1)
    panel = np.array([-math.cos(lean + tilt), -math.sin(lean + tilt), 0.0])
    _check_folds({"the notch under the roll": (strips[:1], panel),
                  "the crease on the inside": (strips[span - 1:span],
                                               np.array([math.cos(lean), math.sin(lean), 0.0]))},
                 sight)

    # the pad: a shell of its own that stands on the arm's front inside the cord
    _, centre, k = ends[1]
    inset = 2.0 * off
    room = float(foot_in[0] - foot_out[0]) - 2.0 * inset
    if not room > 0.0:
        raise ManifestError(f"rolled_arm: the foot is {foot_in[0] - foot_out[0]:.4f} across its "
                            f"panels, too thin for a front pad inside a cord on each side "
                            f"({2.0 * inset:.4f}): give thick_foot more, or piping less")
    corner = PAD_CORNER * room
    line, normals, along = _front_pad(
        centre, k * roll, front[-1, :2], front[0, :2], foot_in, foot_out, inset=inset, low=clear,
        corner=corner, turn=CORD_TURN * piping + off, finest=off + piping, sight=sight)
    edge, high = PAD_EDGE * corner, front_pad - clear
    pad = _pad_shell(line, normals, front_z + clear, min(edge, high), high, sight, units_per_metre)

    cord = cloth._Builder()
    path = _cord_path(np.stack([back[0], front[0]]), strips[:1], panel, off)
    path = _trim(path, piping, 2, 0, sight, piece)
    way = (path[1] - path[0]) / np.linalg.norm(path[1] - path[0])
    path[1] += way * (front_z - piping * math.sqrt(1.0 - way[2] ** 2) - path[1, 2]) / way[2]
    round_ends = cord_ends == "round"
    cloth._tube(cord, path, piping, sight, units_per_metre, "piping", closed=False, piece=piece,
                round_ends=round_ends)
    # round the front: up the inside panel, over the roll, through the notch and down the outside
    bend = line[along] + off * normals[along]
    down = [np.array([n[1], -n[0]]) * s for n, s in ((normals[along][0], 1.0),
                                                    (normals[along][-1], -1.0))]
    first, final = (q + d * q[1] / -d[1] for q, d in zip((bend[0], bend[-1]), down, strict=True))
    flat_path = np.vstack([first, bend, final])
    path = np.concatenate([flat_path, np.full((len(flat_path), 1), front_z + off)], axis=1)
    path = _trim(_trim(path, piping, 1, 0, sight, piece), piping, 1, -1, sight, piece)
    cloth._tube(cord, path, piping, sight, units_per_metre, "piping", closed=False, piece=piece,
                round_ends=round_ends)
    return Sewn(_joined([body, pad]), cord.done())


def _pad_shell(line: np.ndarray, normals: np.ndarray, z: float, edge: float, high: float,
               sight: Sight, scale: float) -> cloth.ClothMesh:
    """The front pad as a closed shell: a flat rear on the outline `line` at `z`, and a front that
    stands `high` over it, its edge rounded in by `edge` on a quarter ellipse. The front is laid
    from its flat middle, each ring of the edge out along the outline's normals by the edge's own
    length, so the way across the edge is exact."""
    steps = cloth.facets(max(edge, high), 90.0, sight)
    while True:
        bld = cloth._Builder()
        turn = np.pi / 2.0 * np.arange(steps + 1) / steps
        into, rise = edge * (1.0 - np.cos(turn)), high * np.sin(turn)
        left = np.concatenate([np.cumsum(np.hypot(np.diff(into), np.diff(rise))[::-1])[::-1],
                               [0.0]])
        rings = [line - d * normals for d in into]
        ids = [[bld.vert((*q, z + h)) for q in ring] for ring, h in zip(rings, rise, strict=True)]
        laid = [rings[-1] + far * normals for far in left]
        n = len(line)
        for i in range(steps):
            for j in range(n):
                k = (j + 1) % n
                bld.face([ids[i][j], ids[i][k], ids[i + 1][k], ids[i + 1][j]],
                         [laid[i][j], laid[i][k], laid[i + 1][k], laid[i + 1][j]], "face", scale)
        for tri in _ears(rings[-1]):
            bld.face([ids[-1][k] for k in tri], [laid[-1][k] for k in tri], "face", scale)
        for tri in _ears(line):
            bld.face([ids[0][k] for k in tri[::-1]], [line[k] * (-1.0, 1.0) for k in tri[::-1]],
                     "face", scale)
        shell = bld.done()
        # a quarter ellipse turns unevenly from step to step: where it turns most, a step must stay
        # clear of the crease angle, or it draws a line that stops at the next one
        sharp = 0.0
        for diagonal in (0, 1):
            found = edges.interior_edges(shell.tris(diagonal), cloth.EDGE_WELD)
            soft = (found.points[found.v][:, :, 2] > z).any(axis=1)     # all but the rear's rim
            sharp = max(sharp, float(found.turn_deg[soft].max()))
        if sharp <= PAD_TURN * sight.crease_deg and not any(cloth._blocky(shell, sight)):
            return shell
        if steps >= PAD_STEPS:
            raise ManifestError(f"rolled_arm: {steps} steps round the front pad's edge still leave "
                                f"a facet the eye sees at {sight.gap}, or one that turns "
                                f"{sharp:.1f} degrees")
        steps += 1


def _joined(meshes: list[cloth.ClothMesh]) -> cloth.ClothMesh:
    """Several closed shells as one mesh."""
    out, at = cloth._Builder(), 0
    for m in meshes:
        out.verts.extend(m.verts)
        out.mesh.faces.extend(tuple(i + at for i in f) for f in m.faces)
        out.mesh.uvs.extend(m.uvs)
        out.mesh.regions.extend(m.regions)
        at += len(m.verts)
    return out.done()


def rolled_arm(*, length: float, height_back: float, height_front: float, thick: float,
               roll: float, overhang: float, lean_deg: float, sight: Sight,
               nose: float | None = None, front_pad: float | None = None,
               thick_foot: float | None = None, piping: float | None = None,
               units_per_metre: float = 1.0, piece_size: float | None = None,
               cord_ends: str = "flat") -> Sewn:
    """An upholstered rolled arm (the module docstring has its shape and frame): regions `face`
    (the two panels, the back end and the foot) and `band` (the roll), and a cord in the notch
    when `piping` (a cord radius) is given.

    `length` runs from the back end to the front of the nose. `height_back` and `height_front` are
    the crown's height over the foot at the back end and where its straight line meets the front
    (before the nose rounds that corner). `thick` is the arm's width at the roll, from the roll's
    outermost point to the inside panel, square to the panels, where the crown's straight line
    meets the nose. `thick_foot` is the arm's width at its foot, from the roll's outermost point
    there to the inside panel, square to it: the arm narrows toward its foot (the module
    docstring's "The taper"); None keeps one width, `thick`, all along. `nose` is the crown's
    radius where it turns down the front, `roll` the section's radius, `overhang` how far the roll
    passes the outside panel, and `lean_deg` how far the arm leans out from upright: it tips the
    whole arm, the inside panel with it, so a tapered arm's outside panel leans out by `lean_deg`
    and the taper's own lean together. `piece_size` is the size of the whole piece the
    arm is part of (`cloth.piece_of`), which sets how far the cord stands clear.

    Give either `nose` or `front_pad`. `front_pad` is how far a flat padded front stands out from
    the arm's cut front ("The padded front"); `length` then runs to the pad's face, and `piping` is
    needed, for the cord round the pad. `cord_ends` is "flat" (each cord is cut square) or "round"
    (each is rounded over to a small flat tip inside the same length)."""
    _check_cord_ends("rolled_arm", cord_ends)
    if (nose is None) == (front_pad is None):
        raise ManifestError(f"rolled_arm: nose {nose!r} and front_pad {front_pad!r}: give one of "
                            "them, a nose for a front the roll turns down over, or a front_pad for "
                            "a flat padded front")
    if front_pad is not None and piping is None:
        raise ManifestError("rolled_arm: front_pad needs piping: the cord covers the seam round "
                            "the pad")
    foot = thick if thick_foot is None else thick_foot
    front = {"nose": nose} if front_pad is None else {"front_pad": front_pad}
    sizes = {"length": length, "height_back": height_back, "height_front": height_front,
             "thick": thick, **front, "roll": roll, "overhang": overhang}
    if thick_foot is not None:
        sizes["thick_foot"] = thick_foot
    bad = [f"{k} {v!r}" for k, v in sizes.items() if not v > 0]
    if bad:
        raise ManifestError(f"rolled_arm: {', '.join(bad)}: each size must be above 0")
    if not abs(lean_deg) < 90.0:
        raise ManifestError(f"rolled_arm: lean_deg {lean_deg!r} must be under 90 either way: at 90 "
                            "the arm lies on its side")
    if piping is not None and not piping > 0:
        raise ManifestError(f"rolled_arm: piping {piping!r} must be a cord radius above 0")
    if not overhang < roll < thick < 2.0 * roll:
        raise ManifestError(f"rolled_arm: need overhang {overhang} < roll {roll} < thick {thick} < "
                            "2 x roll: the roll passes the outside panel and comes down onto the "
                            "inside panel past its crown; an arm 2 x roll thick or more puts the "
                            "inside panel where the roll cannot reach it")
    if not foot <= thick:
        raise ManifestError(f"rolled_arm: thick_foot {foot:g} is wider than thick {thick:g}: the "
                            "arm narrows from its roll toward its foot and never widens")
    lean = math.radians(lean_deg)
    alpha = math.acos(1.0 - overhang / roll)    # where the roll leaves the outside panel
    reach = roll * (1.0 + math.sin(alpha))      # how far the notch lies under the crown
    if nose is not None and not nose > reach:
        raise ManifestError(f"rolled_arm: nose {nose} is tighter than the roll reaches below its "
                            f"crown, {reach:.4f}: the roll would cross itself round the front")
    if thick_foot is not None and piping is not None:
        # the least it can stand off, before the cut says how large the piece is
        _lies_in_notch(cloth.PIPING_CLEAR_OF_EYE * sight.gap, piping, foot, thick, overhang)
    if front_pad is not None:
        return _padded_arm(length=length, height_back=height_back, height_front=height_front,
                           thick=thick, foot=foot, narrowed=thick_foot is not None, roll=roll,
                           overhang=overhang, lean=lean,
                           front_pad=front_pad, piping=piping, sight=sight,
                           units_per_metre=units_per_metre, piece_size=piece_size,
                           cord_ends=cord_ends)
    return _nosed_arm(length=length, height_back=height_back, height_front=height_front,
                      thick=thick, foot=foot, narrowed=thick_foot is not None, roll=roll,
                      overhang=overhang, lean=lean, nose=nose, piping=piping, sight=sight,
                      units_per_metre=units_per_metre, piece_size=piece_size,
                      cord_ends=cord_ends)


def _nosed_arm(*, piping: float | None, sight: Sight, units_per_metre: float,
               piece_size: float | None, cord_ends: str, **sizes) -> Sewn:
    """`rolled_arm` with a front the roll turns down over. The rules that space the section's
    points and the steps round the nose read one arc each, and a narrowing arm bends both ways at
    once: so the body is measured as the `detail` check will measure it, and cut finer where a
    facet shows."""
    fine = 1.0
    for _ in range(cloth.FIT_ROUNDS):
        body, seam, under, panel = _nose_body(sight=sight, fine=fine,
                                              units_per_metre=units_per_metre, **sizes)
        if not _facet_shows(body, sight):
            break
        fine *= cloth.FIT_STEP
    else:
        raise ManifestError(f"rolled_arm: {cloth.FIT_ROUNDS} fitting rounds still leave a facet "
                            f"the eye sees at {sight.gap}: give the nose or the roll more radius")
    foot, thick, overhang, nose = (sizes[k] for k in ("foot", "thick", "overhang", "nose"))
    if piping is None:
        return Sewn(body, None)
    piece = cloth.piece_of(cloth._extent(body.verts), piece_size)
    clear = cloth.clearance(sight, piece)
    if sizes["narrowed"]:
        _lies_in_notch(clear, piping, foot, thick, overhang)
    path = _cord_path(seam, under, panel, piping + clear)
    path = _trim(_trim(path, piping, 2, 0, sight, piece), piping, 1, -1, sight, piece)
    bend = _bend_radius(path)
    if not bend > piping:
        raise ManifestError(f"rolled_arm: the cord's centre line bends at a radius of {bend:.6f} "
                            f"round the nose, not above the cord's radius {piping}: the cord would "
                            f"pass through itself. Give the nose more radius than {nose}.")
    path = cloth._spaced(path, piping, sight, closed=False, piece=piece)
    if cloth._rings_meet(path, piping, sight, closed=False, piece=piece).any():
        raise ManifestError(f"rolled_arm: two of the cord's sections cross, or stand closer "
                            f"than its clearance {clear:.3g}, on "
                            f"the inside of a turn of its centre line (its tightest bend radius is {_bend_radius(path):.6f}, "
                            f"the cord's radius {piping}): the cord would fold there. Give the "
                            f"nose more radius than {nose}, or the cord less than {piping}.")
    cord = cloth._Builder()
    cloth._tube(cord, path, piping, sight, units_per_metre, "piping", closed=False, piece=piece,
                round_ends=cord_ends == "round")
    return Sewn(body, cord.done())


def _facet_shows(body: cloth.ClothMesh, sight: Sight) -> bool:
    """Whether a smooth edge inside a region of an arm's `body` is blockier than the eye sees, as
    the `detail` check reads it, with each quad cut by either diagonal. At an edge between two
    regions the arm is meant to fold, and no finer cut changes the fold's angle: one that turns
    just under the crease angle there is refused."""
    regions = np.repeat(body.regions, [len(f) - 2 for f in body.faces])
    shows = False
    for turn in (0, 1):
        tris = body.tris(turn)
        es = edges.interior_edges(tris, cloth.EDGE_WELD)
        over = edges.smooth_edges(es, sight.crease_deg) & (edges.sagittas(tris, es) > sight.gap)
        fold = over & (regions[es.faces[:, 0]] != regions[es.faces[:, 1]])
        if fold.any():
            i = int(np.nonzero(fold)[0][0])
            raise ManifestError(
                f"rolled_arm: the fold at {np.round(es.points[es.v[i]].mean(axis=0), 4).tolist()} "
                f"turns {es.turn_deg[i]:.1f} degrees, just under the crease angle "
                f"{sight.crease_deg}: it would shade as a curve and show as a facet. Change the "
                "overhang, the thick or the lean_deg so that it turns past the crease angle")
        shows |= bool(over.any())
    return shows


def _nose_body(*, length: float, height_back: float, height_front: float, thick: float,
               foot: float, narrowed: bool, roll: float, overhang: float, lean: float,
               nose: float, sight: Sight, fine: float, units_per_metre: float
               ) -> tuple[cloth.ClothMesh, np.ndarray, np.ndarray, np.ndarray]:
    """The body of `_nosed_arm`, its section and nose spaced for the eye at `fine` times
    `sight.gap`: the mesh, its notch's corners along the run, the roll's faces beside the notch,
    and the outside panel's normal."""
    cut = Sight(sight.gap * fine, sight.crease_deg, sight.round)
    k_foot = foot / thick                       # the foot's section, as a share of the roll's
    alpha = math.acos(1.0 - overhang / roll)    # where the roll leaves the outside panel
    beta = math.acos((thick - roll) / roll)     # where it meets the inside panel, over its middle
    reach = roll * (1.0 + math.sin(alpha))      # how far the notch lies under the crown
    # The arm upright, in the panels' own frame: p across (0 on the outside panel, + inward), q up
    # the panels, z along. The section's centre is at p = c, the inside panel at p = gap.
    c, gap = roll - overhang, thick - overhang
    q_back = (height_back - c * math.sin(lean)) / math.cos(lean)    # the crown, so that leaning
    q_front = (height_front - c * math.sin(lean)) / math.cos(lean)  # it puts it at that height
    top = np.array([q_front - q_back, length])
    top /= np.linalg.norm(top)                  # along the crown's straight line, (q, z)
    up = np.array([top[1], -top[0]])            # the outline's outward normal there
    centre = np.array([0.0, length - nose])     # the nose's centre, `nose` in from both lines
    centre[0] = (q_back + (q_front - q_back) * (centre[1] + nose * up[1]) / length
                 - nose * up[0])
    start = centre + nose * up                  # where the crown's straight line meets the nose

    def floor_q(p: float) -> float:  # the q at which the upright point at p, leant, is on y 0
        return -p * math.tan(lean)

    if not (start[1] > 0.0 and centre[0] > max(floor_q(-overhang), floor_q(gap))):
        raise ManifestError(f"rolled_arm: a nose of {nose} does not fit an arm {length} long and "
                            f"{height_front} high at the front")
    turn_from = math.atan2(up[0], up[1])        # the outline's normal as (q, z) = (sin, cos)
    to_nose = float(np.linalg.norm(start - [q_back, 0.0]))
    phis = _roll_angles(alpha, beta, roll, cut)
    v_run = np.concatenate([[0.0], np.cumsum(2.0 * roll * np.sin(np.diff(phis) / 2.0))])
    v_crown = v_run[phis.index(math.pi / 2.0)]

    # The taper: ring i is the roll's section scaled by ks[i] about the inside panel level with its
    # crown, its scale K(q) at its notch's height q (the module docstring's "The taper"). K is 1 at
    # the notch where the crown's line meets the nose and k_foot where the outermost point of the
    # front's section stands on the floor; it is k_foot all along when the arm does not narrow.
    q_star = floor_q(gap - k_foot * thick)
    slope = (1.0 - k_foot) / (start[0] - reach * up[0] - q_star)    # K's growth per unit of q
    grow = slope * top[0] / (1.0 + slope * reach * up[0])  # k's growth per unit of the top's run
    tilt = math.atan(gap * slope)               # how much more the outside panel leans out

    def lay(bends: int) -> tuple[list, list]:
        """The rings along the run with `bends` steps round the nose: (the section's centre in
        (q, z), the outline's normal, crown run) each, and each ring's scale."""
        chord = 2.0 * nose * math.sin(turn_from / bends / 2.0)  # the crown's step round the nose
        rings = [(np.array([q_back, 0.0]) - roll * up, up, 0.0)]
        for i in range(bends + 1):
            t = turn_from * (1.0 - i / bends)
            normal = np.array([math.sin(t), math.cos(t)])
            rings.append((centre + (nose - roll) * normal, normal, to_nose + i * chord))
        rings.append((np.array([0.0, length - roll]), np.array([0.0, 1.0]),
                      to_nose + bends * chord + centre[0]))
        ks = [(k_foot + slope * (mid[0] + roll * normal[0] - q_star))
              / (1.0 + slope * reach * normal[0]) for mid, normal, _ in rings]
        return rings, ks

    def place(i: int, last: int, mid, normal, u0: float, k: float, phi: float):
        """The upright point (p, q, z) of ring `i` (of 0 to `last`) at section angle `phi`, and its
        run u."""
        p = c - roll * math.cos(phi)
        q, z = mid + roll * math.sin(phi) * normal
        # from the centre of scaling: across, and along the ring's normal
        dp, dt = p - gap, roll * (math.sin(phi) - 1.0)
        p, q, z = (p - (1.0 - k) * dp, q - (1.0 - k) * dt * normal[0],
                   z - (1.0 - k) * dt * normal[1])
        u = u0
        if i == 0:          # slid along its line on the top back to the back end, z 0
            run = -z / (top[1] + grow * dt * up[1])
            p, q, u, z = (p + run * grow * dp, q + run * (top[0] + grow * dt * up[0]),
                          u0 + run, 0.0)
        elif i == last:     # slid down its line on the front onto the floor
            to = floor_q(p) / (1.0 + slope * dp * math.tan(lean))
            p, q, u, z = p + slope * to * dp, to, u0 + q - to, z + slope * to * dt
        return (p, q, z), u

    def joint_gaps(rings: list, ks: list) -> np.ndarray:
        """The gap, as the `detail` check reads it (`edges.chord_sagitta`), at each edge along a
        section of the nose's rings: across it the run turns from one ring's faces to the next.
        A quad here is not flat, and the file may cut it by either diagonal, so each edge's far
        corner on either side is either corner of the next ring's step: the worst of the four."""
        last = len(rings) - 1
        pts = np.array([[place(i, last, *ring, k, phi)[0] for phi in phis]
                        for i, (ring, k) in enumerate(zip(rings, ks, strict=True))])
        a, b = pts[1:-1, :-1], pts[1:-1, 1:]           # each section edge of rings 1 to last - 1
        side = b - a
        gaps = []
        for back in (pts[:-2, :-1], pts[:-2, 1:]):
            for ahead in (pts[2:, :-1], pts[2:, 1:]):
                n0, n1 = np.cross(a - back, side), np.cross(ahead - a, side)  # as the faces wind
                cos = (n0 * n1).sum(axis=2) / (np.linalg.norm(n0, axis=2)
                                               * np.linalg.norm(n1, axis=2))
                turn = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
                width = np.minimum(np.linalg.norm(n0, axis=2),
                                   np.linalg.norm(n1, axis=2)) / np.linalg.norm(side, axis=2)
                gaps.append(edges.chord_sagitta(width, turn))
        return np.max(gaps, axis=0)

    # Round the nose the run turns by `cloth.facets` of the nose. A narrowing arm's rings scale as
    # they turn, so the curve its sections make round the nose is not the nose's arc; there the
    # count is the least, from that one up, at which every joint between two rings reads within
    # the eye limit, as `detail` reads it.
    bends = cloth.facets(nose, math.degrees(turn_from), cut)
    rings, ks = lay(bends)
    while narrowed and joint_gaps(rings, ks).max() > cut.gap:
        bends += 1
        rings, ks = lay(bends)

    bld, upright = cloth._Builder(), []

    def vert(p: float, q: float, z: float) -> int:
        """A vertex at (p, q, z) upright, leant out about the outside foot line and moved so the
        inside panel's foot is at x 0."""
        upright.append((p, q, z))
        return bld.vert((p * math.cos(lean) - q * math.sin(lean) - gap / math.cos(lean),
                         p * math.sin(lean) + q * math.cos(lean), z))

    last, span = len(rings) - 1, len(phis) - 1
    grid, uv = [], []
    for i, ((mid, normal, u0), k) in enumerate(zip(rings, ks, strict=True)):
        row, row_uv = [], []
        for phi, v in zip(phis, v_run, strict=True):
            (p, q, z), u = place(i, last, mid, normal, u0, k, phi)
            row.append(vert(p, q, z))
            row_uv.append((u, v + (k - 1.0) * (v - v_crown)))
        grid.append(row)
        uv.append(row_uv)
    if narrowed:
        # Lay each straight run flat, its crown's end at the nose where it was; then move the rings
        # round the nose (1 to last - 1) by a share of what that moved ring 1 and ring last - 1.
        uv, crown = np.array(uv), phis.index(math.pi / 2.0)
        points = np.array(bld.verts)[np.array(grid)]
        back = _cone_layout(points[0], points[1], crown)
        back += uv[1, crown] - back[1, crown]
        front = _cone_layout(points[-2], points[-1], crown)
        front += uv[-2, crown] - front[0, crown]
        share = np.linspace(0.0, 1.0, last - 1)[:, None, None]
        uv[1:-1] += (1.0 - share) * (back[1] - uv[1]) + share * (front[0] - uv[-2])
        uv[0], uv[-1] = back[0], front[1]
        uv = [[tuple(map(float, at)) for at in row] for row in uv]
    for i in range(last):
        for j in range(span):
            bld.face([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]],
                     [uv[i][j], uv[i + 1][j], uv[i + 1][j + 1], uv[i][j + 1]], "band",
                     units_per_metre)
    low = min(upright[grid[0][0]][1], upright[grid[0][span]][1] - floor_q(gap))
    if not low > 0.0:
        raise ManifestError(f"rolled_arm: the roll's seams at the back end stand {low:.4f} over "
                            "the foot: the arm is too low for its roll")

    notch = [grid[i][0] for i in range(last + 1)]
    crease = [grid[i][span] for i in range(last + 1)]
    # the outside panel's foot at the back end, where its plane meets the floor
    p_foot = gap * (1.0 - k_foot + slope * q_star) / (1.0 - gap * slope * math.tan(lean))
    q_foot = 0.0 - p_foot * math.tan(lean)      # floor_q, but +0.0 where p_foot is 0, as before
    out_foot, in_foot = vert(p_foot, q_foot, 0.0), vert(gap, floor_q(gap), 0.0)
    hub = rings[0][0] + (1.0 - ks[0]) * roll * up       # the back end's section centre, scaled
    back_hub = vert(c - (1.0 - ks[0]) * (c - gap), hub[0] - hub[1] / top[1] * top[0], 0.0)
    p_hub = c - (1.0 - ks[last]) * (c - gap)
    foot_hub = vert(p_hub, floor_q(p_hub), length - roll + (1.0 - ks[last]) * roll)

    def flat(loop: list[int], lay, hub: int | None = None) -> None:
        """A flat face round `loop` (counter-clockwise seen from outside), each corner laid at
        `lay(vertex id)`: one polygon, or a fan from `hub` when the loop is not convex."""
        if hub is None:
            bld.face(loop, [lay(k) for k in loop], "face", units_per_metre)
            return
        for a, b in zip(loop, loop[1:] + loop[:1], strict=True):
            bld.face([hub, a, b], [lay(hub), lay(a), lay(b)], "face", units_per_metre)

    # each laid as seen from outside: the outside panel from -x, the inside from +x, the back end
    # from behind, the foot from below
    flat([out_foot] + notch[::-1],
         lambda k: (upright[k][2], (upright[k][1] - q_foot) / math.cos(tilt)))
    flat([in_foot] + crease, lambda k: (-upright[k][2], upright[k][1]))
    flat([out_foot] + grid[0] + [in_foot], lambda k: (-upright[k][0], upright[k][1]), back_hub)
    flat([out_foot, in_foot] + grid[last][::-1], lambda k: (bld.verts[k][0], bld.verts[k][2]),
         foot_hub)
    body = bld.done()

    out_normal = np.array([-math.cos(lean + tilt), -math.sin(lean + tilt), 0.0])
    in_normal = np.array([math.cos(lean), math.sin(lean), 0.0])

    def quads(j: int) -> np.ndarray:
        """The roll's faces between section points j and j + 1, along the run (last, 4, 3)."""
        return body.verts[[[grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
                           for i in range(last)]]

    _check_folds({"the notch under the roll": (quads(0), out_normal),
                  "the crease on the inside": (quads(span - 1), in_normal)}, sight)
    if narrowed:
        _check_smooth_in_float32(body, sight, "rolled_arm", ("band",))  # the faces meet square
    return body, body.verts[notch], quads(0), out_normal


# --- the wing back -------------------------------------------------------------------------------


def _seam_faces(mesh: cloth.ClothMesh, loop: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """For each edge of the closed `loop` of vertex ids (from each id to the next), the unit
    normals (E, 3) of the face on its left and of the face on its right, each read from its
    corners (Newell's sum, so a quad that is not flat counts as its mean plane)."""
    owner = {}
    for i, f in enumerate(mesh.faces):
        for k in range(len(f)):
            owner[(f[k], f[(k + 1) % len(f)])] = i

    def normal(i: int) -> np.ndarray:
        p = mesh.verts[list(mesh.faces[i])]
        n = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
        return n / np.linalg.norm(n)

    pairs = list(zip(loop, loop[1:] + loop[:1], strict=True))
    lone = [(a, b) for a, b in pairs if (a, b) not in owner or (b, a) not in owner]
    if lone:
        raise ManifestError(f"{len(lone)} seam edges have a face on one side only, the first "
                            f"between vertices {lone[0]}: the shell is not closed")
    return (np.array([normal(owner[(a, b)]) for a, b in pairs]),
            np.array([normal(owner[(b, a)]) for a, b in pairs]))


def _edge_turns(mesh: cloth.ClothMesh, loop: list[int]) -> np.ndarray:
    """The turn in degrees between the two faces that share each edge of the closed `loop`."""
    left, right = _seam_faces(mesh, loop)
    return np.degrees(np.arccos(np.clip((left * right).sum(axis=1), -1.0, 1.0)))


def _seam_out_by_faces(mesh: cloth.ClothMesh, loop: list[int]) -> np.ndarray:
    """Per vertex of the closed `loop`, a seam of `mesh` along a convex edge: a unit direction
    out of the cover between its faces. Each loop edge has one, halving its two faces; a vertex
    takes the two of its edges laid linearly by length from their middles, as a smooth seam's
    direction runs. `cloth._seam_out` reads the run from a vertex's two neighbours, which leans
    toward the longer step where the steps differ, and a plain mean of the two edges swings
    across a short step; a cord set out along either kinks there. On a convex edge a direction
    between the two faces' normals has the edge as its nearest point of both."""
    left, right = _seam_faces(mesh, loop)
    half = left + right
    half /= np.linalg.norm(half, axis=1)[:, None]
    p = mesh.verts[loop]
    length = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)   # edge i: vertex i to i + 1
    before, after = np.roll(half, 1, axis=0), half
    out = (length[:, None] * before + np.roll(length, 1)[:, None] * after)
    return out / np.linalg.norm(out, axis=1)[:, None]


def _check_smooth_in_float32(mesh: cloth.ClothMesh, sight: Sight, what: str = "wing_back",
                             regions: tuple[str, ...] | None = None) -> None:
    """Raise if an edge inside one region of `mesh` (of `regions`, or each) turns past the crease
    angle, as built or once its corners are rounded to the float32 the shipped file keeps, with
    each quad cut by either diagonal (`cloth.ClothMesh.tris`): such an edge would draw a line
    across a panel or the band, and the bake would split the region there."""
    for region in regions or sorted(set(mesh.regions)):
        kept = [i for i, r in enumerate(mesh.regions) if r == region]
        part = cloth.ClothMesh(mesh.verts, [mesh.faces[i] for i in kept])
        for verts, when in ((mesh.verts, "as built"),
                            (mesh.verts.astype(np.float32).astype(float),
                             "once rounded to float32")):
            for turn in (0, 1):
                es = edges.interior_edges(cloth.ClothMesh(verts, part.faces).tris(turn),
                                          cloth.EDGE_WELD)
                if len(es) and es.turn_deg.max() >= sight.crease_deg:
                    i = int(np.argmax(es.turn_deg))
                    raise _Creased(
                        f"{what}: an edge inside the {region} turns {es.turn_deg[i]:.1f} degrees "
                        f"at {np.round(es.points[es.v[i]].mean(axis=0), 4).tolist()} {when}, "
                        f"over the crease angle {sight.crease_deg}", region)


class _Creased(ManifestError):
    """A refusal of an edge past the crease angle inside one `region`."""

    def __init__(self, message: str, region: str):
        super().__init__(message)
        self.region = region


class _Crowded(ManifestError):
    """A refusal that one size changed may cure: `name` is the size (one of `SEARCHED`), `value` its value now and `factor` the way to change it (2 to grow, 0.5 to
    shrink). `_names_least` names the nearest found that builds; when no such value builds, it
    tries each of `others`, (name, value, factor) the same way, in turn. The message ends with a
    full stop, because `_names_least` adds a sentence to it."""

    def __init__(self, message: str, name: str, value: float, factor: float = 2.0,
                 others: tuple = ()):
        super().__init__(message)
        self.name, self.value, self.factor, self.others = name, value, factor, others

    def then(self) -> _Crowded | None:
        """The same refusal, for the next size of `others`, or None when none is left."""
        return _Crowded(str(self), *self.others[0], others=self.others[1:]) if self.others else None


LEAST_TRIES = 10
"""CHOICE: `_names_least` doubles (or halves) a size at most this many times, a factor of 1024,
before it gives up: a size refused for another reason on the way may build again past it."""

LEAST_WITHIN = 1.1
"""CHOICE: `_names_least` narrows the size that builds until it stands within this factor of one
that does not: each try is a whole build, which on a large back seen close takes seconds."""


SAG_SAMPLES = 65
"""CHOICE: points read along each step of the wing back's cut to find its chord's largest gap to
the seam's true curve (the ends included)."""


SEARCHED = ("corner", "foot_corner", "thick", "crown")
"""The sizes `_names_least` may change, in the order a refusal prints them."""


def _names_least(make):
    """`make`, a maker that takes its sizes by keyword, which where it refuses a size that one
    change may cure (`_Crowded`) names sizes that build. The size is doubled (or halved) until
    the maker no longer refuses it for that size (`LEAST_TRIES` times at most), then the gap
    between the last value it refused and the first it did not is halved (by ratio) until it is
    within `LEAST_WITHIN`, and the value is rounded
    to three figures away from the one refused. If the maker then refuses another size, that one
    is found the same way, the first held; then the first is put back to the value it was given,
    and stays there if the back builds so. No sizes are built twice in one search. The sizes named
    built; they are the nearest found, not a proof that every size past them builds. The refusal
    itself is printed on stderr before the search starts."""

    @functools.wraps(make)
    def named(**sizes):
        try:
            return make(**sizes)
        except _Crowded as crowd:
            # The search can take minutes: a caller that watches stderr reads now which size is
            # refused, and may stop there.
            print(f"{crowd} Searching for sizes that build.", file=sys.stderr, flush=True)
            found = least(sizes, crowd, {})
            changed = ", ".join(f"{k} {found[k]!r}" for k in SEARCHED
                                if found.get(k) != sizes.get(k))
            raise ManifestError(f"{crowd} Sizes found that build: {changed}.") from None

    def refusal(sizes: dict, tried: dict) -> ManifestError | None:
        """How `make` refuses `sizes`, or None where it builds; `tried` keeps each answer."""
        key = tuple(sizes.get(k) for k in SEARCHED)
        if key not in tried:
            try:
                make(**sizes)
                tried[key] = None
            except ManifestError as err:
                tried[key] = err.with_traceback(None)       # which would hold the whole cut
        return tried[key]

    def least(sizes: dict, crowd: _Crowded, tried: dict) -> dict:
        name, factor = crowd.name, crowd.factor

        def cured(value: float) -> bool:
            """Whether `make` builds at `value`, or refuses another size one change may cure."""
            err = refusal({**sizes, name: value}, tried)
            return err is None or isinstance(err, _Crowded) and err.name != name

        bad, good = crowd.value, crowd.value * factor
        for _ in range(LEAST_TRIES):
            if cured(good):
                break
            bad, good = good, good * factor
        else:
            if crowd.others:
                return least(sizes, crowd.then(), tried)
            last = refusal({**sizes, name: bad}, tried)
            why = "it is still refused so" if isinstance(last, _Crowded) else last
            raise ManifestError(f"{crowd} No {name} {'up' if factor > 1.0 else 'down'} to "
                                f"{bad:.6g} builds: {why}") from None
        while max(bad, good) > min(bad, good) * LEAST_WITHIN:
            mid = math.sqrt(bad * good)
            bad, good = (bad, mid) if cured(mid) else (mid, good)
        places = 2 - math.floor(math.log10(good))
        away = math.ceil if factor > 1.0 else math.floor
        shown = away(good * 10.0 ** places) / 10.0 ** places
        found = {**sizes, name: shown if cured(shown) else good}
        again = refusal(found, tried)
        if again is None:
            return found
        found = least(found, again, tried)
        back = {**found, name: sizes[name]}
        return back if refusal(back, tried) is None else found

    return named


@_names_least
def wing_back(*, width_top: float, width_foot: float, height: float, thick: float, wing: float,
              wing_radius: float, wing_deg: float, corner: float, lean_deg: float, crown: float,
              sight: Sight, foot_corner: float | None = None, piping: float | None = None,
              units_per_metre: float = 1.0, piece_size: float | None = None,
              cord_ends: str = "flat") -> Sewn:
    """An upholstered wing back: a back whose two sides bend forward into wings. Regions `face`
    (the front panel, which the sitter leans on, and the rear panel) and `band` (the strip
    between them all round the edge), and a cord on the front seam when `piping` (a cord radius)
    is given, its two ends "flat" or "round" (`cord_ends`, as `rolled_arm` has them).

    The cut. Each panel is cut flat, then bent about upright lines only, so it flattens again
    without stretch. The outline is the rear panel's flat cut: a trapezoid `width_foot` wide at
    its foot (y 0) and `width_top` wide at `height`, its two top corners rounded to `corner` and
    its two foot corners to `foot_corner` (None: `corner`). Both widths are measured on the rear
    panel, across the sharp corners before they are rounded. The top must be wider than the
    foot: the wings then come forward most at the top, and each column of the cut (one place
    along the bend) meets the outline once below and once above.

    The bend. The plan curve is the rear face: a straight back, then on each side a bend that
    turns the wing forward by `wing_deg` (more than 0, up to 90), then a straight wing. The outline
    is read along it by arc length, its middle at the back's middle. The bend is not a plain arc:
    its curvature rises in a straight line from 0 to 1 / `wing_radius` at its middle and falls
    back to 0 (two clothoids), so `wing_radius` is the rear face's tightest radius and the bend is
    2 x `wing_radius` x the turn (in radians) long. The front panel's cut is the rear's squeezed
    across by 1 - `thick` x the curvature; an arc's curvature jumps at its ends, so where the
    outline slopes there the front seam would turn a corner (up to 2 atan(sqrt k) - 90 degrees,
    k = `wing_radius` / (`wing_radius` - `thick`)) and the band would bend across it. The point of
    the bend is reached by Simpson's rule, split at the middle where the curvature has its
    corner, on steps half a facet of the tightest radius long (`cloth.facets`); against steps 16
    times finer the test shapes move by under 2 um, about a hundredth of the eye limit at 0.5 m.
    `wing` is how far forward the rear face's outline reaches at its farthest point (the wing's
    front edge, where the top corner is widest), in z from the rear face of the back; the length
    of the straight wing follows from it, and a `wing` under the bend's own reach is refused. A
    corner may run back over the bend: the cut still bends one way only. The front panel lies
    `thick` inside the rear one, square to it, so it bends no tighter than `wing_radius - thick`
    (at 0 or less it would fold) and its own flat cut is the rear's, shorter across each bend by
    `thick` times the turn; at each place along the bend both panels' edges stand at one height,
    and the band joins them square to both. `crown` pads the front panel toward the sitter: it
    stands out by `crown` at its middle and by nothing at its seam, as the product of a parabola
    across the cut (0 at the outline's two farthest points) and one up each column (0 at both
    seams), a membrane's bulge on a rectangle. Then the whole back tips backward about its foot
    by `lean_deg`: the top moves toward -z, and the foot stays square to the back.

    Seams. Each panel meets the band at a seam that turns past the crease angle all round, so each
    draws one whole line (`cloth._check_seam`). The band is smooth all round, the foot corners
    too, so it is one region: each round corner is cut by `cloth.facets` into joints that turn
    under the crease angle. Both seams share one list of places along the cut. The top corner's
    places are its even angles, mirrored about its farthest point, so the top and the foot of a
    column meet it at one angle. The foot corner's places are its even angles, but one that
    stands nearer a top-corner place, or a place where the bend's curvature has a corner (its
    start, middle and end), than the width of a foot-corner facet beside it is left out; a
    bend's own place is left out where it stands under half a step from a top-corner place.
    Each gap between two places is cut in even steps, the fewest that keep each step within the
    crown's step, a bend's facet on a bend and the foot corner's turn per facet; then steps are
    cut finer until a joint beside a step that runs over where a corner starts turns no more
    than that corner's facet, each step's chord stays within the eye limit of both seams' true
    curves (where a place was left out, one step spans two curves), and, by either diagonal of
    each quad, no edge of the band turns past the crease angle or stands off its curve by more
    than the eye limit. Each seam's height is read on its true curve at each place. Every column
    of the front panel has the same rows. No corner of one column may stand nearer the same
    row's corner in the next column, nor two rows of one column nearer each other, than the
    cover's clearance (`cloth.clearance`): nearer, the `topology` check's weld at the piece's
    size may close a face to no area. A cut that would need that is refused, naming the corner
    to grow, and a search (`_names_least`) names the least corner found that builds. A `corner`
    or `foot_corner` under `sight.gap` is refused: a corner smaller than the eye's limit at the
    nearest view cannot be told from a sharp one, and this maker does not cut sharp corners.
    The back as it ships (leaned, as built and in float32) is then read, with each quad cut by
    either diagonal, and an edge inside one region that turns past the crease angle is refused
    (`_check_smooth_in_float32`). A corner over a bend twists the band, and the seam there bends
    two ways at once, which the 1-D rules do not see; so the back is cut, measured as the
    `detail` check measures it (`cloth._blocky`, by either diagonal) and cut finer until no
    facet shows (`cloth.FIT_STEP`, `cloth.FIT_ROUNDS`). The cord runs on the front seam from one
    foot, up the side, round the top and down to the other foot, and stops where its section
    reaches the foot's plane: a cord along the foot would sink into the seat. It stands on the
    seam's outward bisector (`_seam_out_by_faces`), `piping` plus the cover's clearance out, so
    it stands clear of the seam's line. A face beside the seam that bends across its diagonal
    may still come into it; the fit cuts finer until that is less than the eye limit, and a
    back where finer cuts do not straighten it is refused, naming thick. Its sections are cut
    for the fitted sight, as the rest is. A corner that bends the cord tighter than its radius,
    or round which two of its sections stand closer than `cloth._rings_meet` allows once surplus
    points are dropped (`cloth._spaced`), is refused, naming the corner to grow, the least found
    that builds, and the cord's radius.

    Paint. Every face corner carries a UV in real metres. Each panel is laid as it was cut: its
    run along the bend (the chord lengths of the faceted plan curve) and its height, seen from
    outside, so a bare panel is exact on every edge. The padding moves the front panel's cloth
    off its cut inside the seam, as stuffing does a cut panel: up the crown's slope the cloth is
    longer than its UV, by under 1 %. Over a bend the padding pushes the cloth toward the bend's
    axis, where a concave panel cannot lie flat, so there the cloth is shorter than its UV along
    the run, by the factor (r - `thick` - pad) / (r - `thick`), r being the rear face's radius at
    that place. The worst is at the tightest place, 1 - pad / (`wing_radius` - `thick`), the pad
    there being `crown` x (1 - (its run / the outline's farthest run)^2) on the middle row, and
    never under 1 - `crown` / (`wing_radius` - `thick`); a facet averages the curvature's peak,
    so the cut stands a little above it. The weave is drawn that much denser across the run on
    the inside of each bend (by 14 % and 36 % at worst on the test shapes); less crown or a wider
    bend (a larger `wing_radius - thick`) lessens it. The band is laid along its run at its
    middle line (u) and across (v, exactly `thick`): where it lies on a straight back or a
    straight wing it is exact; over a bend its front edge is shorter than its middle and its rear
    edge longer, by their radii over the middle's. The cord's UV is `cloth._tube`'s.

    The frame: x across the back, y up from its foot, z toward the sitter. The origin is on the
    foot at the middle of the rear face. Lengths are in the pack's units; `units_per_metre` turns
    UVs to metres. `piece_size` is the size of the whole piece the back is part of, the diagonal
    of the box of all its parts, which sets the cover's clearance (`cloth.piece_of`; None: it is
    taken from the back's own size)."""
    _check_cord_ends("wing_back", cord_ends)
    foot = corner if foot_corner is None else foot_corner
    sizes = {"width_top": width_top, "width_foot": width_foot, "height": height, "thick": thick,
             "wing": wing, "wing_radius": wing_radius, "corner": corner, "foot_corner": foot}
    bad = [f"{k} {v!r}" for k, v in sizes.items() if not v > 0]
    if bad:
        raise ManifestError(f"wing_back: {', '.join(bad)}: each size must be above 0")
    if not 0.0 < wing_deg <= 90.0:
        raise ManifestError(f"wing_back: wing_deg {wing_deg!r} must be above 0 and at most 90")
    if not abs(lean_deg) < 90.0:
        raise ManifestError(f"wing_back: lean_deg {lean_deg!r} must be under 90 either way: at "
                            "90 the back lies on its rear face")
    if not crown >= 0.0:
        raise ManifestError(f"wing_back: crown {crown!r} must be 0 or more")
    if piping is not None and not piping > 0:
        raise ManifestError(f"wing_back: piping {piping!r} must be a cord radius above 0")
    small = [f"{k} {v}" for k, v in (("corner", corner), ("foot_corner", foot))
             if not v >= sight.gap]
    if small:
        raise ManifestError(f"wing_back: {', '.join(small)} under the eye's limit at the nearest "
                            f"view, {sight.gap:.3g}: a corner that small cannot be told from a "
                            "sharp one, and this maker cuts round corners only")
    if not wing_radius > thick:
        raise ManifestError(f"wing_back: wing_radius {wing_radius} must be more than thick "
                            f"{thick}: the front panel bends as tight as wing_radius - thick, "
                            "and at 0 or less it folds through itself")
    if not crown < wing_radius - thick:
        raise ManifestError(f"wing_back: crown {crown} must be less than wing_radius - thick, "
                            f"{wing_radius - thick:.4f}: padding that deep passes the axis of the "
                            "front panel's bend and folds it")
    if not width_top > width_foot:
        raise ManifestError(f"wing_back: width_top {width_top} must be more than width_foot "
                            f"{width_foot}: the cut is read in columns along the bend, and a side "
                            "that stands upright would hold a whole column")

    # The outline's right half, in the rear panel's flat cut (s along the bend, y up).
    half_f, slope = width_foot / 2.0, (width_top - width_foot) / 2.0
    side = math.hypot(slope, height)
    a_side = math.atan2(-slope, height)          # the side's outward normal, (cos, sin)
    top_c = np.array([half_f + ((height - corner) * slope - corner * side) / height,
                      height - corner])
    foot_c = np.array([half_f - foot * (side - slope) / height, foot])
    low_side = foot_c + foot * np.array([math.cos(a_side), math.sin(a_side)])
    high_side = top_c + corner * np.array([math.cos(a_side), math.sin(a_side)])
    if not (top_c[0] > 0.0 and foot_c[0] > 0.0 and high_side[1] > low_side[1]):
        raise ManifestError(f"wing_back: corner {corner} and foot_corner {foot} do not fit an "
                            f"outline {width_foot} wide at the foot, {width_top} at the top and "
                            f"{height} high")
    s_max = float(top_c[0] + corner)            # the outline's farthest point, on the top corner

    # The plan (x, z) of the rear face, by arc length from the back's middle.
    turn, radius = math.radians(wing_deg), wing_radius
    bend = 2.0 * radius * turn                   # the bend's length along the rear face
    h_most = bend / (2 * cloth.facets(radius, wing_deg, sight))

    def angle(u):
        """How far the rear face has turned `u` along the bend: its curvature rises in a straight
        line from 0 to 1 / radius at the middle and falls back, so the turn is two parabolas."""
        u = np.clip(u, 0.0, bend)
        return np.where(u <= bend / 2.0, u * u / (radius * bend),
                        turn - (bend - u) ** 2 / (radius * bend))

    def simpson(a: float, b: float) -> np.ndarray:
        """The integral of the unit direction (cos, sin) of `angle` from `a` to `b` along the bend,
        by Simpson's rule on an even count of steps no longer than `h_most`."""
        n = 2 * math.ceil((b - a) / (2.0 * h_most))
        if n == 0:
            return np.zeros(2)
        phi = angle(np.linspace(a, b, n + 1))
        w = np.ones(n + 1)
        w[1:-1:2], w[2:-1:2] = 4.0, 2.0
        return (b - a) / (3.0 * n) * np.array([w @ np.cos(phi), w @ np.sin(phi)])

    def along(u: float) -> np.ndarray:
        """The rear face's step (x, z) from the bend's start to `u` along it, in two pieces split
        at the middle, where the curvature has its corner: each piece's turn is smooth, so
        Simpson's rule keeps its full order."""
        mid = bend / 2.0
        return simpson(0.0, min(u, mid)) + simpson(mid, max(u, mid))

    reach_bend = float(along(bend)[1])
    straight = (wing - reach_bend) / math.sin(turn)
    if not straight >= 0.0:
        raise ManifestError(f"wing_back: wing {wing} is shorter than the bend alone reaches, "
                            f"{reach_bend:.4f} (wing_radius {radius} turned {wing_deg} degrees): "
                            f"the least wing is {reach_bend:.4f}")
    back = s_max - bend - straight               # half the straight back
    if not back > 0.0:
        raise ManifestError(f"wing_back: the wings take the whole cut: half of it is "
                            f"{s_max:.4f} across, and each bend and straight wing take "
                            f"{bend + straight:.4f} of that. Widen the top or shorten the wings.")
    bend_end = np.array([back, 0.0]) + along(bend)

    def plan(s: float) -> tuple[np.ndarray, np.ndarray]:
        """The rear face's point (x, z) at arc length `s` and its outward normal there."""
        a, sign = abs(s), math.copysign(1.0, s)
        if a <= back:
            return np.array([s, 0.0]), np.array([0.0, -1.0])
        phi = float(angle(a - back))
        if a <= back + bend:
            p = np.array([back, 0.0]) + along(a - back)
        else:
            p = bend_end + (a - back - bend) * np.array([math.cos(turn), math.sin(turn)])
        return p * [sign, 1.0], np.array([sign * math.sin(phi), -math.cos(phi)])

    def upper(s: np.ndarray) -> np.ndarray:
        """The outline's top at each place `s` (either side): the top edge, then the top corner."""
        a = np.abs(s)
        d = np.clip(a - top_c[0], 0.0, corner)
        return np.where(a <= top_c[0], height,
                        top_c[1] + np.sqrt(np.maximum(corner * corner - d * d, 0.0)))

    def lower(s: np.ndarray) -> np.ndarray:
        """The outline's foot at each place `s` (either side): the foot, the foot corner, the
        side, then the top corner below its farthest point."""
        a = np.abs(s)
        top = top_c[1] - np.sqrt(np.maximum(corner * corner - (a - top_c[0]) ** 2, 0.0))
        side = low_side[1] + ((a - low_side[0]) * (high_side[1] - low_side[1])
                              / (high_side[0] - low_side[0]))
        heel = foot_c[1] - np.sqrt(np.maximum(foot * foot - (a - foot_c[0]) ** 2, 0.0))
        return np.select([a >= high_side[0], a >= low_side[0], a > foot_c[0]],
                         [top, side, heel], 0.0)

    def heel_angle(s: np.ndarray) -> np.ndarray:
        """At each place `s` (0 to s_max, held to the foot corner's span), the angle at the foot
        corner's centre from the cut's s axis to the corner's point there: pi / 2 where the
        corner leaves the foot, less as it turns up the side. Its differences are the turns."""
        a = np.clip(s, foot_c[0], low_side[0])
        return np.arccos(np.clip((a - foot_c[0]) / foot, -1.0, 1.0))

    # The cover's clearance (`cloth.clearance`): unless the caller gives `piece_size`, the piece's
    # size comes from the extent of a box that holds the back as it
    # ships: across, no wider than its cut; up, its height; along z, the wing's reach and the
    # panel and padding in front of the rear face; leaned with the back.
    box = np.array(list(itertools.product((-s_max, s_max), (0.0, height),
                                          (0.0, wing + thick + crown))))
    piece = cloth.piece_of(cloth._extent(box @ cloth.pose(pitch_deg=-lean_deg)[:3, :3].T),
                           piece_size)
    clear = cloth.clearance(sight, piece)

    def crowded(on_foot: bool, message: str, twist: bool = False,
                either: bool = False) -> _Crowded:
        """A `_Crowded` refusal: of the foot corner when the fault is on it and it is given apart
        from the top corner, else of the top corner. With `either`, the search tries the other
        corner next when no larger one of the first builds. Places crowded by the band's twist may
        instead need thick less against wing_radius, which the search tries last."""
        name, value = ("foot_corner", foot) if on_foot and foot_corner is not None else (
            "corner", corner)
        other = (("corner", corner, 2.0) if name == "foot_corner" else
                 ("foot_corner", foot_corner, 2.0))
        more = f" Or give thick less than {thick:.6g}." if twist else ""
        return _Crowded(f"wing_back: {message}. Grow {name} {value:.6g}.{more}", name, value,
                        others=((other,) if either and foot_corner is not None else ())
                        + (("thick", thick, 0.5),))

    def cut(fine: Sight) -> tuple[Sewn, float]:
        """The back, upright, its curves cut for the eye limit `fine.gap`; `sight` still sets
        which corners are one, the seams' crease and the cord's place. With it, how far the cover
        comes inside the cord (0 with no cord)."""
        reach = 2.0 * piping if piping else 0.0
        # The most one step may turn on each round corner, cut for the cord's centre line too.
        top_n = cloth.facets(corner + reach, 90.0, fine)
        heel_turn = math.pi / 2.0 + a_side
        heel_step = heel_turn / cloth.facets(foot + reach, math.degrees(heel_turn), fine)
        bend_step = radius * turn / cloth.facets(radius, wing_deg, fine)  # at the tightest
        crown_step = 2.0 * s_max / (2 * cloth._parabola(crown, s_max, fine))

        # The places along the cut, one list for both seams (the docstring's "Seams"). The top
        # corner's places are its even angles, mirrored about its farthest point; s_max is the
        # last, where the column is one point. Where the corner starts nearer the middle than its
        # first facet is wide, that start is not a place: the first step then runs from the middle
        # over the start and one facet of the corner. A foot-corner place a facet's width or less
        # from a top-corner place, or a bend place under half a step from one, is left out.
        ends = top_c[0] + corner * np.cos(math.pi / 2.0 * np.arange(top_n, -1, -1) / top_n)
        ends[[0, -1]] = top_c[0], s_max
        ends = ends[1:] if ends[0] < ends[1] - ends[0] else ends
        heel_n = round(heel_turn / heel_step)
        heel = foot_c[0] + foot * np.sin(heel_step * np.arange(heel_n + 1))
        heel[-1] = low_side[0]
        wide = np.diff(heel)                   # each facet's width across the cut
        near = np.minimum(np.r_[wide[:1], wide], np.r_[wide, wide[-1:]])
        top = np.concatenate([[0.0], ends])
        # where the bend's curvature has a corner: its start, its tightest middle and its end,
        # each kept half a bend step or more from every corner's place
        kinks = np.array([back, back + bend / 2.0, back + bend])
        kinks = kinks[np.abs(kinks[:, None] - top[None, :]).min(axis=1)
                      >= min(crown_step, bend_step) / 2.0]
        top = np.sort(np.concatenate([top, kinks]))
        keep = np.flatnonzero(np.abs(heel[:, None] - top[None, :]).min(axis=1) >= near)
        ends = np.unique(np.concatenate([top, heel[keep]]))
        facet = {(heel[j], heel[j + 1]) for j in keep[:-1][np.diff(keep) == 1]
                 if not ((top > heel[j]) & (top < heel[j + 1])).any()}
        counts = []
        for p, q in itertools.pairwise(ends):
            on_bend = q > back and p < back + bend
            n = max(1, math.ceil((q - p) / (min(crown_step, bend_step) if on_bend else crown_step)))
            while (p, q) not in facet and np.abs(np.diff(heel_angle(
                    p + (q - p) * np.arange(n + 1) / n))).max() > heel_step:
                n += 1
            counts.append(n)
        # A step that runs over the place where a straight part of the outline meets a corner
        # puts the corner's part of it in one joint with the next step's turn: each joint beside
        # such a step must turn no more than the corner's facet, else both gaps it joins are cut
        # finer.
        # The band is ruled square to both panels, so where the outline slopes over a bend it
        # twists along the cut, and a quad of it bends across either diagonal by the twist over
        # its step; the steps beside such a quad are cut finer until, by either diagonal, each
        # edge's gap, as the `detail` check reads it (`edges.sagittas`), is within the eye limit
        # and no edge turns past the crease angle.
        def twisted(at: np.ndarray, cut_sight: Sight) -> list[tuple[int, float, bool]]:
            """The steps beside an edge of the band too blocky or creased, each with the
            edge's turn in degrees and whether it lies along the foot's seam line."""
            r, o = map(np.array, zip(*(plan(float(v)) for v in at), strict=True))
            f = r - thick * o
            over = []
            for low, ys in ((True, lower(at)), (False, upper(at))):
                ys = np.where(at >= s_max, lower(at), ys)
                rear3 = np.column_stack([r[:, 0], ys, r[:, 1]])
                front3 = np.column_stack([f[:, 0], ys, f[:, 1]])
                a, b, c, d = front3[:-1], rear3[:-1], rear3[1:], front3[1:]
                for one, two in (((a, b, c), (a, c, d)), ((a, b, d), (b, c, d))):
                    tris = np.concatenate([np.stack(one, axis=1), np.stack(two, axis=1)])
                    es = edges.interior_edges(tris, cloth.EDGE_WELD)
                    bad = (es.turn_deg >= cut_sight.crease_deg) | (
                        edges.sagittas(tris, es) > cut_sight.gap)
                    over.extend((int(t) % (len(at) - 1), float(turn), low)
                                for pair, turn in zip(es.faces[bad], es.turn_deg[bad],
                                                      strict=True) for t in pair)
            return over

        joins = ((upper, [(top_c[0], top_n)]),
                 (lower, [(foot_c[0], None), (low_side[0], None), (high_side[0], top_n)]))
        rows = 2 * cloth._parabola(crown, height / 2.0, fine)
        row_at = np.arange(rows + 1) / rows          # each row's share of its column
        # gaps cut finer for a band edge past the crease angle: its turn, and whether it lies
        # along the foot's seam line
        creased: dict[int, tuple[float, bool]] = {}
        while True:
            gap_of = np.repeat(np.arange(len(counts)), counts)       # each step's gap
            half = np.concatenate([[0.0]] + [
                p + (q - p) * np.arange(1, n + 1) / n
                for (p, q), n in zip(itertools.pairwise(ends), counts, strict=True)])
            finer = set()
            for line, corners in joins:
                d = np.diff(np.column_stack([half, line(half)]), axis=0)
                head = np.arctan2(d[:, 1], d[:, 0])
                for at, n in corners:
                    limit = math.pi / 2.0 / n if n else heel_step
                    for i in np.flatnonzero((half[:-1] < at) & (at < half[1:])):
                        for j in (i, i + 1):          # the joints at the step's two ends
                            if 0 < j < len(d) and abs(head[j] - head[j - 1]) > limit:
                                finer |= {gap_of[j - 1], gap_of[j]}
            # No corner of one column stands nearer than the cover's clearance to the same row's
            # corner in the next, on the rear panel or the front (squeezed across a bend): nearer,
            # a weld at the piece's size may close a face between them to no area. A cut that
            # only grows finer stops here, on a corner with a refusal that names the least corner
            # that builds.
            ys = [np.where(half >= s_max, lower(half), line(half)) for line in (lower, upper)]
            rise = np.diff(ys[0])[:, None] + np.diff(ys[1] - ys[0])[:, None] * row_at[None]
            r, o = map(np.array, zip(*(plan(float(v)) for v in half), strict=True))
            across = np.minimum(*(np.linalg.norm(np.diff(xz, axis=0), axis=1)
                                  for xz in (r, r - thick * o)))
            apart = np.hypot(across[:, None], rise)
            step = apart.min(axis=1)
            # a step cut finer for a creased band edge stops there too, though its corners stand
            # apart: the rise up a column can keep them so however short the step
            worn = [k for k in np.flatnonzero(across < clear) if gap_of[k] in creased]
            i = int(worn[0]) if worn else int(np.argmin(step))
            if worn or step[i] < clear:
                ends_i = half[i:i + 2]
                why = (f"an edge of the band still turns {creased[gap_of[i]][0]:.1f} degrees, over "
                       f"the crease angle {sight.crease_deg}, at {ends_i[1]:.4f} along the cut, "
                       "where its places already stand as near as the cover's clearance "
                       f"{clear:.3g} allows (`cloth.clearance`)" if gap_of[i] in creased else
                       f"two corners of the cut stand {step[i]:.3g} apart at {ends_i[1]:.4f}, "
                       f"nearer than the cover's clearance {clear:.3g} (`cloth.clearance`), so "
                       "a weld could close a face between them")
                # whose corner: a crease by the seam line it lies on, two corners by whose places
                # they stand at
                heel_span = bool(((ends_i >= foot_c[0]) & (ends_i <= low_side[0])).any())
                low = creased[gap_of[i]][1] if gap_of[i] in creased else heel_span
                if low and heel_span:
                    raise crowded(True, why, gap_of[i] in creased)
                if ends_i[1] >= (high_side[0] if low else top_c[0]):
                    raise crowded(False, why, gap_of[i] in creased)
                raise _Crowded(f"wing_back: {why}. The band is one strip of quads from seam to "
                               "seam, and it twists with the outline's slope over the bend and "
                               f"with thick against wing_radius: give thick less than {thick:.6g} "
                               "or wing_radius more.", "thick", thick, 0.5)
            for k, bent, low in twisted(half, fine):
                g = gap_of[min(k, len(gap_of) - 1)]
                finer.add(g)
                if bent >= fine.crease_deg and bent > creased.get(g, (0.0,))[0]:
                    creased[g] = (bent, low)
            # each step's chord stays within the eye limit of both seams' true curves, as
            # `cloth.facets` keeps an arc's: where a place is left out, a step spans two curves
            t = np.linspace(0.0, 1.0, SAG_SAMPLES)
            ds = np.diff(half)[:, None]
            for line in (lower, upper):
                ys = line(half[:-1, None] + ds * t)
                rise = ys[:, -1:] - ys[:, :1]
                sag = (np.abs(ys - ys[:, :1] - rise * t).max(axis=1)
                       * (ds / np.hypot(ds, rise))[:, 0])
                finer |= set(gap_of[sag > fine.gap].tolist())
            if not finer:
                break
            for g in finer:
                counts[g] += 1
        s = np.concatenate([-half[::-1], half[1:]])
        y_lo, y_hi = lower(s), upper(s)
        y_hi[[0, -1]] = y_lo[[0, -1]]
        rear, out = map(np.array, zip(*(plan(float(v)) for v in s), strict=True))
        front, middle = rear - thick * out, rear - 0.5 * thick * out

        def run(p: np.ndarray) -> np.ndarray:  # the cut's length along a plan, from the middle
            u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            return u - u[int(np.argmin(np.abs(s)))]

        u_rear, u_front = run(rear), run(front)
        last = len(s) - 1
        bld = cloth._Builder()

        def vert(xz, y: float) -> int:
            return bld.vert((xz[0], y, xz[1]))

        rear_lo, rear_hi, grid, flat_y = [], [], [], []
        for k in range(last + 1):
            rear_lo.append(vert(rear[k], y_lo[k]))
            rear_hi.append(rear_lo[-1] if k in (0, last) else vert(rear[k], y_hi[k]))
            t = np.arange(rows + 1) / rows
            ys = y_lo[k] + (y_hi[k] - y_lo[k]) * t
            pad = crown * (1.0 - (s[k] / s_max) ** 2) * 4.0 * t * (1.0 - t)
            if k in (0, last):
                grid.append([vert(front[k], ys[0])] * (rows + 1))
            else:
                grid.append([vert(front[k] - p * out[k], y) for p, y in zip(pad, ys, strict=True)])
            flat_y.append(ys)

        # each laid as seen from outside: the front from the sitter, the rear from behind
        for k in range(last):
            for j in range(rows):
                quad = [(k, j), (k + 1, j), (k + 1, j + 1), (k, j + 1)]
                if k == 0:
                    quad = quad[1:3] + quad[:1]      # a triangle to the point at the left
                elif k + 1 == last:
                    quad = [quad[0], quad[1], quad[3]]
                bld.face([grid[a][b] for a, b in quad],
                         [(u_front[a], flat_y[a][b]) for a, b in quad],
                         "face", units_per_metre)
            quad = [(k, rear_lo, y_lo), (k, rear_hi, y_hi), (k + 1, rear_hi, y_hi),
                    (k + 1, rear_lo, y_lo)]
            if k == 0:
                quad = quad[:1] + quad[2:]
            elif k + 1 == last:
                quad = quad[:3]
            bld.face([ids[a] for a, ids, _ in quad], [(-u_rear[a], ys[a]) for a, _, ys in quad],
                     "face", units_per_metre)

        # the band, round the outline: along the foot's side left to right, back over the top
        loop = [(k, 0) for k in range(last + 1)] + [(k, 1) for k in range(last - 1, 0, -1)]
        front_seam = [grid[k][rows * hi] for k, hi in loop]
        rear_seam = [(rear_hi if hi else rear_lo)[k] for k, hi in loop]
        heights = np.array([(y_hi if hi else y_lo)[k] for k, hi in loop])
        mid = np.column_stack([middle[[k for k, _ in loop]][:, 0], heights,
                               middle[[k for k, _ in loop]][:, 1]])
        u_band = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
            np.diff(np.vstack([mid, mid[:1]]), axis=0), axis=1))])
        for i in range(len(loop)):
            a, b = i, (i + 1) % len(loop)
            bld.face([front_seam[a], rear_seam[a], rear_seam[b], front_seam[b]],
                     [(u_band[i], thick), (u_band[i], 0.0), (u_band[i + 1], 0.0),
                      (u_band[i + 1], thick)], "band", units_per_metre)
        body = bld.done()
        # nor two rows of one column (the shortest columns end the top corner)
        tall = (y_hi - y_lo)[1:-1] / rows
        if len(tall) and tall.min() < clear:
            raise crowded(False, f"two rows of one column stand {tall.min():.3g} apart, nearer "
                          f"than the cover's clearance {clear:.3g} (`cloth.clearance`)")
        # nor may a face be one the `topology` check reads as of no area, by either diagonal: a
        # column whose places on both seams run up one line, where a small corner meets the side
        column = np.zeros(len(body.verts), dtype=int)      # each corner's place along the cut
        for k in range(last + 1):
            column[[rear_lo[k], rear_hi[k], *grid[k]]] = k
        of = np.repeat(np.arange(len(body.faces)), [len(f) - 2 for f in body.faces])
        for diagonal in (0, 1):
            tris = body.tris(diagonal)
            edge = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
            area = face_areas(tris)
            flat = np.flatnonzero(area < ZERO_AREA_OF_LONGEST_EDGE_SQUARED * edge ** 2)
            if len(flat):
                at = tris[flat[0]].mean(axis=0)
                # whose corner: by the two columns the face runs between, never by its height, as
                # a rear face runs from the foot to the top. A face that reaches the top corner's
                # first place or past it is thin because the column there is as short as that
                # corner is small.
                near, far = np.sort(np.abs(s[column[list(body.faces[of[flat[0]]])]]))[[0, -1]]
                on_foot = far < top_c[0] and near <= low_side[0] and far >= foot_c[0]
                raise crowded(bool(on_foot),
                              f"a face of the cover at {np.round(at, 4).tolist()} has no area, as "
                              "the `topology` check reads it", either=True)

        for what, seam in (("the front seam", front_seam), ("the rear seam", rear_seam)):
            turns = _edge_turns(body, seam)
            cloth._check_seam(f"wing_back, {what}", turns, sight)
            if turns.max() < sight.crease_deg:
                raise ManifestError(f"wing_back: {what} turns only {turns.max():.1f} degrees, "
                                    f"under the crease angle {sight.crease_deg}: it would draw no "
                                    "line")
        if piping is None:
            return Sewn(body, None), 0.0

        path = body.verts[front_seam] + (piping + clear) * _seam_out_by_faces(body, front_seam)
        keep = path[:, 1] > piping                   # where the cord stands clear of the foot
        first = 0
        while keep[first - 1]:                       # back from the left point, round the top
            first -= 1
        end = 0
        while keep[end + 1]:                         # on from it down the left side
            end += 1
        # with the first point dropped at each end, so the cord's end is cut back along a chord of
        # its own path: carried on past the last kept point, a straight end leaves the bend's
        # curve and closes on the front panel (by 0.12 mm over a 4 mm step on `shallow`)
        path = path[[i % len(loop) for i in range(first - 1, end + 2)]]
        sides = cloth.ring_sides(piping, fine)   # the section cut finer with the rest
        path = _trim(_trim(path, piping, 1, 0, sight, piece, sides), piping, 1, -1, sight, piece,
                     sides)
        tightest = _bend_radius(path)
        if not tightest > piping:
            at = min(range(1, len(path) - 1), key=lambda i: _bend_radius(path[i - 1:i + 2]))
            raise crowded(bool(path[at, 1] < height / 2.0), f"the cord's centre line bends at a radius of {tightest:.6f}, not "
                          f"above the cord's radius {piping}: it would pass through itself. Or "
                          f"give piping less than {piping}")
        path = cloth._spaced(path, piping, sight, closed=False, piece=piece, sides=sides)
        meet = np.flatnonzero(cloth._rings_meet(path, piping, sight, closed=False, piece=piece,
                                                sides=sides))
        if len(meet):
            raise crowded(bool(path[meet[0], 1] < height / 2.0), f"two of the cord's sections cross, or stand closer than its "
                          f"clearance {clear:.3g}, on the inside of a turn, so a cord of radius "
                          f"{piping} would fold there. Or give piping less than {piping}")
        cord = cloth._Builder()
        path, wide = cloth._tube(cord, path, piping, sight, units_per_metre, "piping",
                                 closed=False, piece=piece, sides=sides,
                                 round_ends=cord_ends == "round")
        # how far the cover comes inside the cord, by either diagonal of its quads: at each
        # section and halfway between two
        centres = np.vstack([path, (path[1:] + path[:-1]) / 2.0])
        tris = np.concatenate([body.tris(0), body.tris(1)])
        wide = np.concatenate([wide, (wide[1:] + wide[:-1]) / 2.0])
        press = float((wide - geom.closest_points(tris, centres).dist).max())
        return Sewn(body, cord.done()), press

    # The 1-D rules that space the cut read one curve at a time; where a corner runs over a bend
    # the band twists and the front seam bends both ways at once, so the back is measured as the
    # `detail` check measures it (`cloth._blocky`) and cut finer until the eye reads it smooth.
    # The cord may come into the cover by less than the eye limit: a finer cut brings the
    # cover's facets nearer its true curves.
    fine = 1.0
    for _ in range(cloth.FIT_ROUNDS):
        sewn, press = cut(Sight(sight.gap * fine, sight.crease_deg, sight.round))
        blocky = any(any(cloth._blocky(m, sight)) for m in (sewn.body, sewn.piping) if m)
        if press <= sight.gap and not blocky:
            shipped = sewn.posed(cloth.pose(pitch_deg=-lean_deg))
            try:
                _check_smooth_in_float32(shipped.body, sight)
            except _Creased as crease:
                # the bands of the padding turn against each other; flat, the panel only bends
                if crease.region == "face" and crown > 0.0:
                    raise _Crowded(f"{crease}. Give crown less than {crown:.6g}.", "crown", crown,
                                   0.5) from None
                raise
            return shipped
        fine *= cloth.FIT_STEP
    if blocky:
        raise ManifestError(f"wing_back: {cloth.FIT_ROUNDS} fitting rounds still leave a facet "
                            f"the eye sees at {sight.gap}")
    raise _Crowded(f"wing_back: after {cloth.FIT_ROUNDS} fitting rounds the cover still comes "
                   f"{press:.3g} inside the cord, over the eye limit {sight.gap:.3g}: a face "
                   "beside the front seam bends across its diagonal into the cord, and a finer "
                   f"cut does not straighten it; a thinner back bends it less. Give thick less "
                   f"than {thick:.6g}.", "thick", thick, 0.5)


# --- hung cloth ----------------------------------------------------------------------------------

FOLD_SPREAD = 0.25
"""CHOICE: how far each fold's cloth, and its share of the gathered width for its cloth, may stray
from the mean, as a share either way, drawn evenly by the seed. The folds in the look differ from
each other at a glance. A quarter either way keeps the longest fold's cloth under 1.25 / 0.75
(5/3) times the shortest's. A fold's width takes a second draw, for its share, so the widest stays
under (1.25 / 0.75) ** 2 (25/9, about 2.8) times the narrowest: on seeds 1 to 6 at 3, 8 and 30
folds, measured, 1.65 for the cloth and 2.48 for the width."""


WIDTH_KEPT = 1e-3
"""REQUIREMENT: hung cloth keeps its width at every height, as the maker states it: each row's
length, and the straight blend halfway between two rows, is `cloth_width` to this share. The
fitting rounds cut more rows until the blend keeps it; no check compares a measured value with
it."""


def _bisect(below, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per item, the value in [`lo`, `hi`] where the test `below(x)` (True while x is under the
    root, False past it) turns, halved until no float lies between the two ends."""
    while True:
        mid = (lo + hi) / 2.0
        open_ = (lo < mid) & (mid < hi)
        if not open_.any():
            return mid
        under = below(mid)
        lo = np.where(open_ & under, mid, lo)
        hi = np.where(open_ & ~under, mid, hi)


def _neck(p: np.ndarray) -> np.ndarray:
    """Per row of the polylines `p` (R, C, 2), the narrowest neck: the shortest distance from a
    point to a segment of the line (not one of its own two) that is a local least as both move
    along the line (a double normal: square to the line at both ends). A point near a segment
    beside it along a smooth line is never one, so only a wall that comes back toward another
    counts. The distance is to the segment, not its ends, so it does not depend on how finely the
    line is cut. inf where none."""
    out = np.full(len(p), np.inf)
    for r, q in enumerate(p):
        a, ab = q[:-1], q[1:] - q[:-1]
        t = np.clip(((q[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
        d = np.linalg.norm(q[:, None] - a - t[..., None] * ab, axis=-1)    # (point, segment)
        inner = d[1:-1, 1:-1]
        i, j = np.indices(inner.shape)
        least = (j > i) | (j < i - 2)                  # a segment not through the point
        for di, dj in itertools.product((0, 1, 2), repeat=2):
            if (di, dj) != (1, 1):
                least &= inner <= d[di:di + inner.shape[0], dj:dj + inner.shape[1]]
        out[r] = inner[least].min(initial=np.inf)
    return out


def hung_cloth(*, cloth_width: float, drop: float, gathered_top: float, gathered_hem: float,
               folds: int, thick: float, seed: int, sight: Sight,
               units_per_metre: float = 1.0) -> cloth.ClothMesh:
    """Hung cloth in deep folds, as a curtain falls: one closed shell, regions `face` (the front
    and the rear face) and `band` (the hem, the top and the two side edges: the cloth's
    thickness).

    The cut. A flat cloth `cloth_width` wide hangs `drop` from its top to its hem, gathered at the
    top into `gathered_top` across and falling open to `gathered_hem` at the hem, the width
    between in a straight line down the drop. The cloth is `folds` folds side by side, each of
    its own cloth length, drawn from `seed` once for the whole drop (`FOLD_SPREAD` either way), so
    the cloth keeps its width at every height. Each row (one height) is drawn by its run along
    the cloth: at run s of a fold of length L the cloth heads `turn x sin(2 pi s / L)` from the
    rod's direction, the sine-generated curve (Langbein and Leopold 1966, "River meanders: theory
    of minimum variance", USGS Professional Paper 422-H, doi:10.3133/pp422H: the bend of least
    variance of curvature for its length). A fold starts and ends at a trough heading along the
    rod, stands out to its crest toward the room, and joins the next with no corner; its walls
    stand upright, and past a turn of 90 degrees they lean back over the trough, so the crest
    bulges. Each fold's share of the gathered width, for its cloth, is drawn from `seed` once at
    the top and once at the hem and moves in a straight line between, so a fold changes slowly
    down the drop. Per row and fold, `turn` is found by halving (`_bisect`; the width falls as it
    grows) at which the fold, through the mesh's own columns, spans its share.

    Thickness. The front face stands `thick / 2` out from the middle line and the rear face as far
    in, along the row's normal (square to the row, level), so the hem and the top are flat and
    level and the side edges flat. The width is kept on the middle line, exactly: each step of a
    row is its run along the cloth, laid in the direction the curve has at the step's middle.
    Each face's row is longer than the middle over a crest and shorter in a trough, by `thick /
    2` over the bend's radius, and these cancel along a row, which starts and ends heading along
    the rod. The faces stay apart while the middle line's reach (Federer 1959, "Curvature
    measures") is at least `thick / 2`: the least of its tightest bend radius, L / (2 pi turn) at
    a crest or a trough, and half its narrowest neck (`_neck`). A row under it is refused: its
    inner face would fold through itself at the bend, or two walls would touch at the neck. The
    refusal names each such row (the top, the hem or a height between), its gathered width and
    which of the two; then the least gathered widths at the top and at the hem (to 0.1 mm, up)
    at which every row of the finest cut fits: each end on its own row first, then both raised
    together while a row between is tighter than both ends. When none fits short of a fold laid
    flat it says so: fewer folds or a thinner cloth. A fold given more of the gathered width than
    its cloth would hang flat and is refused too, naming the widths at the top and at the hem
    under which none does. So the limit is a row's reach, not its shape: a fold may lean over its
    trough as far as its walls stay a thickness apart.

    Facets. Each fold is cut in even steps of run, the same runs on every row, so a thread stays
    at one run of the middle line, with a crest and a trough on a column. A step is the chord of
    the fold's tightest bend's circle, on the row of the finest cut where it is gathered most for
    its cloth, cut through the angle at which `cloth.facets` cuts the outer face's circle there
    (the middle line's radius plus `thick / 2`); with steps of one length no joint has more gap
    or turn than at the tightest bend. `turn` is solved on the steps and the steps on `turn`,
    from two a fold, until the steps that a turn asks are no more than it was solved on. So the
    columns, and each row's shape, do not depend on how many rows are cut. The front and the
    rear face are cut as triangles on one diagonal of each quad, so that the two faces, a
    thickness apart, do not fold toward each other across twisted quads. Rows are cut evenly
    from the hem to the top: one, then twice as many until the eye reads the cloth smooth as the
    `detail` check measures it (`cloth._blocky`) and the straight blend halfway between two rows
    lies within `sight.gap` of the cut made at that height and keeps `cloth_width` to
    `WIDTH_KEPT`, within `cloth.FIT_ROUNDS` rounds. A fold that lies almost flat at an end grows
    its depth as the square root of its slack, faster than straight rows can follow, so it is
    refused by name: gather the cloth more there, or change the seed.

    Paint. Every face corner carries a UV in real metres. On each face u is the run along its own
    row from the left edge, and v the run up its own column (a thread) from the hem, so each is
    exact on its own edges. On the middle line u is the same up a thread; a face's run differs
    from row to row by its offset round the bends, and two threads beside each other differ in
    length, which v lays as it is: a thread that moves sideways down the drop is longer than the
    drop. Measured on the test sizes (seeds 1 to 6, the eye limit at 0.5 m and at 1.08 m), not
    derived: a thread is up to 0.05 % longer than the drop, a thread edge's UV under 1e-7 longer
    than the edge, a row edge's up to 0.01 %, and the UV's angle between a row and a thread up to
    2.1 degrees off the mesh's, as the threads lean while the folds widen. The hem, the top and
    the side edges are flat and laid as they lie. Each is seen from outside: the rear face
    mirrored, the hem from below, the top from above.

    The frame: x along the rod, y up from the hem (0) to the top (`drop`), z toward the room.
    The origin is on the hem at the middle of the gathered width, at the troughs' middle line.
    Lengths are in the pack's units; `units_per_metre` turns UVs to metres."""
    sizes = {"cloth_width": cloth_width, "drop": drop, "gathered_top": gathered_top,
             "gathered_hem": gathered_hem, "folds": folds, "thick": thick}
    bad = [f"{k} {v!r}" for k, v in sizes.items() if not v > 0]
    if bad:
        raise ManifestError(f"hung_cloth: {', '.join(bad)}: each size must be above 0")
    rng = np.random.default_rng(seed)
    length = 1.0 + FOLD_SPREAD * rng.uniform(-1.0, 1.0, folds)
    length *= cloth_width / length.sum()            # each fold's cloth, the whole drop
    share = length * (1.0 + FOLD_SPREAD * rng.uniform(-1.0, 1.0, (2, folds)))  # [top, hem]
    given = np.array([gathered_top, gathered_hem])
    flat = (length * share.sum(axis=1, keepdims=True) / share).min(axis=1)  # [top, hem]
    end_names = ("at the top", "at the hem")
    finest = 2 ** (cloth.FIT_ROUNDS - 1)            # rows in the finest cut the rounds reach
    fine = drop * np.arange(finest + 1) / finest

    def at(y: np.ndarray, ends: np.ndarray):
        """Per row at heights `y` (R,): the gathered width (R, 1) and each fold's width
        (R, folds), with `ends` the gathered widths [top, hem]."""
        top = (y / drop)[:, None]
        raw = share[1] + (share[0] - share[1]) * top
        g = ends[1] + (ends[0] - ends[1]) * top
        return g, g * raw / raw.sum(axis=1, keepdims=True)

    def steps(n: np.ndarray):
        """`n` (folds,) even steps per fold: each step's fold, its run and the share of its
        fold's run at its middle, and each column's fold and share of run (the last fold's far
        end last)."""
        k = np.repeat(np.arange(folds), n)
        t = np.concatenate([np.arange(m) / m for m in n])
        return k, (length / n)[k], t + 0.5 / n[k], np.append(k, folds - 1), np.append(t, 1.0)

    def middle(turn, k, run, mid, g):
        """The middle line's points (R, C, 2) as (x, z), per row of `turn` (R, folds)."""
        head = turn[:, k] * np.sin(2.0 * np.pi * mid)
        step = run[:, None] * np.stack([np.cos(head), np.sin(head)], axis=-1)
        start = np.concatenate([-g / 2.0, np.zeros_like(g)], axis=1)[:, None]
        return np.concatenate([start, start + np.cumsum(step, axis=1)], axis=1)

    def turns(w, k, run, mid) -> np.ndarray:
        """Per row and fold, the turn at which the fold, through these steps, is `w` wide. Each
        step's width falls as the turn grows to half a turn, where every fold is narrower than
        nothing."""
        starts = np.searchsorted(k, np.arange(folds))

        def below(turn):
            head = turn[:, k] * np.sin(2.0 * np.pi * mid)
            return np.add.reduceat(run * np.cos(head), starts, axis=1) > w

        return _bisect(below, np.zeros_like(w), np.full_like(w, np.pi))

    def solve(y: np.ndarray, ends: np.ndarray):
        """The rows at heights `y`: the steps, solved with the turn on each fold's tightest row
        of the finest cut (its least width for its cloth), each on the other from two steps a
        fold, so that a row's shape does not depend on how many rows are cut; then per row and
        fold the turn, and per row the middle line's tightest bend radius and half its narrowest
        neck (a fold laid flat, turn 0, has no bend)."""
        _, w = at(fine, ends)
        _, w = at(fine[np.unique(np.argmin(w / length, axis=0))], ends)
        n = np.full(folds, 2)
        while True:
            k, run, mid, kc, tc = steps(n)
            turn = turns(w, k, run, mid)
            with np.errstate(divide="ignore"):
                r = length / (2.0 * np.pi * turn)
            sides = np.vectorize(lambda rr: cloth.facets(rr, 360.0, sight) if rr < np.inf
                                 else 2)(r + thick / 2.0)     # a fold laid flat: no bend
            chord = 2.0 * r * np.sin(np.pi / sides)     # the outer face's facets, on the middle
            need = 2 * np.ceil((length / chord).max(axis=0) / 2.0).astype(int)
            if (need <= n).all():
                break
            n = np.maximum(n, need)
        g, w = at(y, ends)
        turn = turns(w, k, run, mid)
        with np.errstate(divide="ignore"):
            r = length / (2.0 * np.pi * turn)
        p = middle(turn, k, run, mid, g)
        return g, p, turn[:, kc] * np.sin(2.0 * np.pi * tc), r.min(axis=1), _neck(p) / 2.0, (
            k, run, mid, kc, tc)

    def fits(y: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Per row at `y`, True when its faces stay apart."""
        _, _, _, bend, half_neck, _ = solve(y, ends)
        return np.minimum(bend, half_neck) >= thick / 2.0

    def least(y: np.ndarray, ends: np.ndarray, end: int | None) -> np.ndarray | None:
        """`ends` with the least gathered width at `end` (both ends, scaled together, when None)
        at which the rows at `y` fit, as the message prints it (to 0.1 mm, up), found by halving
        on that grid; None when none fits short of a fold laid flat."""
        def put(step: int) -> np.ndarray:
            if end is None:
                return np.ceil(ends * (1.0 + step * 1e-4) * 1e4) / 1e4
            return np.where(np.arange(2) == end, np.ceil(ends[end] * 1e4) / 1e4 + step * 1e-4,
                            ends)
        if fits(y, ends).all():
            return ends
        lo, hi = -1, int(((flat[end] - ends[end]) if end is not None
                          else ((flat / ends).min() - 1.0)) * 1e4)
        if not fits(y, put(hi)).all():
            return None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if fits(y, put(mid)).all() else (mid, hi)
        return put(hi)

    def refuse(y: np.ndarray, g, bend, half_neck) -> None:
        """Refuse the rows at `y` whose faces would cross, each named, with the least gathered
        widths at both ends at which every row of the finest cut fits, or that none does."""
        said = []
        for i in np.flatnonzero(np.minimum(bend, half_neck) < thick / 2.0):
            where = (end_names[0] if y[i] == drop else end_names[1] if y[i] == 0.0
                     else f"at height {y[i]:.4f}")
            what = (f"bends at a radius of {bend[i]:.6f}" if bend[i] <= half_neck[i]
                    else f"has two walls {2.0 * half_neck[i]:.6f} apart")
            said.append(f"{where}, gathered to {g[i, 0]:.4f}, it {what}")
        named = given
        for e, ye in enumerate((drop, 0.0)):
            named = least(np.array([ye]), named, e)
            if named is None:
                break
        else:           # a row between may be tighter than both ends: raise both, row by row
            seen = np.array([0.0, drop])
            while named is not None and not (ok := fits(fine, named)).all():
                seen = np.union1d(seen, fine[~ok])
                named = least(seen, named, None)
        tail = (f"The least gathered widths that fit are {named[0]:.4f} at the top and "
                f"{named[1]:.4f} at the hem." if named is not None else
                "No gathered width fits: at every width up to the one where a fold hangs flat "
                f"({flat[0]:.4f} at the top, {flat[1]:.4f} at the hem) its faces cross. Use "
                "fewer folds or a thinner cloth.")
        raise ManifestError(f"hung_cloth: under thick {thick} (half of it for a bend) its faces "
                            f"would cross: {'; '.join(said)}. {tail}")

    def cut(rows: int):
        """The mesh cut in `rows` rows, and how far the straight blend halfway between two rows
        lies from the cut made at that height, at most."""
        y = drop * np.arange(rows + 1) / rows
        g, w = at(y, given)
        over = w >= length
        if over.any():
            i = int(np.argmax(over.any(axis=1)))
            most = np.floor(flat * 1e4) / 1e4
            raise ManifestError(f"hung_cloth: at height {y[i]:.4f}, gathered to {g[i, 0]:.4f}, a "
                                f"fold of {length[over[i]][0]:.4f} cloth is given "
                                f"{w[i][over[i]][0]:.4f} of the width: a fold no narrower than "
                                f"its cloth hangs flat. No fold hangs flat while the gathered "
                                f"width is under {most[0]:.4f} at the top and {most[1]:.4f} at "
                                "the hem.")
        g, p, head, bend, half_neck, cols = solve(y, given)
        if not (np.minimum(bend, half_neck) >= thick / 2.0).all():
            refuse(y, g, bend, half_neck)

        def faces(p, head):                             # the front face, then the rear
            normal = np.stack([-np.sin(head), np.cos(head)], axis=-1)
            return [p + side * thick / 2.0 * normal for side in (1.0, -1.0)]

        q = faces(p, head)
        k, run, mid, kc, tc = cols
        gh, wh = at((y[:-1] + y[1:]) / 2.0, given)
        turn_h = turns(wh, k, run, mid)
        q_h = faces(middle(turn_h, k, run, mid, gh), turn_h[:, kc] * np.sin(2.0 * np.pi * tc))
        blend = max(float(np.linalg.norm((a[:-1] + a[1:]) / 2.0 - b, axis=-1).max())
                    for a, b in zip(q, q_h, strict=True))
        half = np.linalg.norm(np.diff((p[:-1] + p[1:]) / 2.0, axis=1), axis=2).sum(axis=1)
        short = float(np.abs(half / cloth_width - 1.0).max())   # the blend's middle line
        bld = cloth._Builder()
        grids, uvs = [], []
        for side, qs in zip((1.0, -1.0), q, strict=True):
            grids.append([[bld.vert((qs[i, j, 0], y[i], qs[i, j, 1])) for j in range(qs.shape[1])]
                          for i in range(rows + 1)])
            u = np.cumsum(np.linalg.norm(np.diff(qs, axis=1), axis=2), axis=1)
            v = np.cumsum(np.sqrt(np.diff(qs[..., 0], axis=0) ** 2 + np.diff(y)[:, None] ** 2
                                  + np.diff(qs[..., 1], axis=0) ** 2), axis=0)
            uvs.append((side * np.pad(u, ((0, 0), (1, 0))), np.pad(v, ((1, 0), (0, 0)))))
        (front, rear), last = grids, q[0].shape[1] - 1
        for grid, (u, v), turned in ((front, uvs[0], False), (rear, uvs[1], True)):
            for i in range(rows):               # each seen from outside: the rear mirrored
                for j in range(last):           # both faces cut on one diagonal, as triangles
                    for tri in ([(i, j), (i, j + 1), (i + 1, j + 1)],
                                [(i, j), (i + 1, j + 1), (i + 1, j)]):
                        tri = tri[::-1] if turned else tri
                        bld.face([grid[a][b] for a, b in tri],
                                 [(u[a, b], v[a, b]) for a, b in tri], "face", units_per_metre)
        at_ = np.array(bld.verts)
        for i, see in ((0, 1.0), (rows, -1.0)):        # the hem from below, the top from above
            for j in range(last):
                quad = [front[i][j], rear[i][j], rear[i][j + 1], front[i][j + 1]]
                quad = quad if i == 0 else quad[::-1]
                bld.face(quad, [(at_[c][0], see * at_[c][2]) for c in quad], "band",
                         units_per_metre)
        up = uvs[0][1]
        for j, sign in ((0, 1.0), (last, -1.0)):       # the left side from -x, the right from +x
            for i in range(rows):
                quad = [(rear, i, 0.0), (front, i, thick), (front, i + 1, thick),
                        (rear, i + 1, 0.0)]
                quad = quad if j == 0 else quad[::-1]
                bld.face([g_[a][j] for g_, a, _ in quad],
                         [(sign * s, up[a, j]) for _, a, s in quad], "band", units_per_metre)
        return bld.done(), blend, short

    rows = 1
    for _ in range(cloth.FIT_ROUNDS):
        mesh, blend, short = cut(rows)
        if blend <= sight.gap and short <= WIDTH_KEPT and not any(cloth._blocky(mesh, sight)):
            return mesh
        rows *= 2
    end = int(np.argmax(given / flat))
    fold = int(np.argmin(length * share[end].sum() / share[end]))
    raise ManifestError(f"hung_cloth: {cloth.FIT_ROUNDS} fitting rounds still leave a facet the eye "
                        f"sees at {sight.gap}" + (
                            f", or a straight blend between two rows {blend:.6f} from the cut made "
                            f"there and {short:.2%} short of the cloth's width: fold {fold + 1} of "
                            f"{folds} lies almost flat {end_names[end]}, gathered to "
                            f"{given[end]:.4f} where it lies flat at {flat[end]:.4f}, and its "
                            "depth changes faster than straight rows can follow. Gather the cloth "
                            "more there, or change the seed." if blend > sight.gap
                            or short > WIDTH_KEPT else ""))
