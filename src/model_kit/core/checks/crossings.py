"""Check crossings, part crossings: two parts of one piece must not sink into each other.

For each piece of a kind in `kinds` (assembly), every pair of its parts whose boxes overlap is
measured by `_contact.measure`, the kit's one reading of whether two parts are in contact and how
deep they share space. The pair fails when that depth is over `CROSS_OF_PART_THICKNESS` times the
thinner part's thickness where they overlap: a part sunk more than halfway into another is
embedded and not resting (a design call of this kit). The limit follows the parts and not the
pack. Flush contact (a foot on a deck) shares no space, and neither do two parts that meet on one
curve and cross only because their facets do not line up: `_contact.measure` lets a pair go whose
samples cross by no more than the facets lie off their curve. `bearing` and `clearance` read the
facets as drawn and let nothing go. Parts printed on a surface (role `eyes` or `decal`) are left
out.

A style with no `crease_deg` cannot say which edges are smooth or which faces look the same way:
nothing is excused, and each pair that fails has an `Unmeasured` line saying its facet band was not
read.

A solid part that is open, or has no thickness at its centre, cannot be measured: it is an
`Unmeasured` line (its shape is topology's finding) and its pairs are left out. A pair whose
thickness cannot be read at the middle of its shared region (`geom.thinner_thickness` raises
`Unmeasurable`) is an `Unmeasured` line for that pair, and the run goes on. There is no fall-back
to a thickness read elsewhere on the part.

The item is `<pack>:<piece> <a> x <b>`, the two part names sorted, so one allowlist line names
one pair. A designed join (a pin through its socket, a tenon in a mortise, a bolt through a plate)
is an allowlist line with a reason; the allowlist fails a line with no reason and a line that
matched nothing.

The plant is one unit per piece with two or more measurable solid parts, built from the
geometry alone (never from `measure`). Each part has a host: the part whose box lies nearest it
(or overlaps it; the first in part order on a tie). A part costs the estimated sample count of
its surface: its area over the square of the finer of its own and its host's sample spacing,
which a part under the kit's sample cap is sampled at whole. (A part over the cap is sampled
only where it meets the other part, so for it the cost is an upper bound: it ranks as a dear
copy.) The plant copies the part of least cost (the first in part order on a tie) and sinks the
copy into its host by `CALIBRATION_FAIL` limits, going toward the host's centre, then along each
axis, then right onto its centre. The centre of a tube, a ring or a folded cloth lies in the air,
so two last moves reach the host's matter however far apart the pair lies: each takes the copy's
nearest corner to a point of the host's surface and on that depth into the host, first at the
point nearest the copy, then at the point nearest the host's centre (away from the host's edges,
which a copy sunk by an edge can leave sideways). The copy is a new part, so the unit's item is
new and the pair itself may fail or pass. When the copy and its host would pass the cap where
they meet in any of those moves, the next pair is taken: the copies by cost, and each copy's
hosts nearest first. Two parts whose whole surfaces stay under the cap always fit. A piece where
no pair stays under the cap in every move has no plant, and an `Unmeasured` line says so: a
check not proven on a piece never passes it.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

from model_kit.core import memo
from model_kit.core.checks import pieces
from model_kit.core.checks._contact import (
    Cross,
    Made,
    Solid,
    at_rest,
    fits,
    made_of,
    measure,
)
from model_kit.core.checks._piece_key import view_identity
from model_kit.core.checks.pieces import PieceView, item_of
from model_kit.core.errors import Unmeasurable
from model_kit.core.geom import NO_DIRECTION, Nearest, surface_area
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import CALIBRATION_FAIL, CROSS_OF_PART_THICKNESS

NAME = "crossings"
PRINCIPLE = ("Two solid parts cannot share space: a part sunk more than halfway into its "
             "neighbour is embedded, and what looks wrong is the size of the dent against the "
             "size of the thing dented; a faceted surface stands for its curve to within its "
             "facets' sagitta, so two surfaces that cross by no more than that meet on the curve.")
SOURCE = ("A part sunk more than halfway into another is embedded (a design call of this kit); "
          "local thickness is the "
          "shape diameter of Shapira et al. 2008, \"Consistent mesh partitioning and "
          "skeletonisation using the shape diameter function\", The Visual Computer 24. A tessellated "
          "surface lies off the true surface by up to its chord height, \"the maximum distance "
          "between a chord and a surface\" (PTC Creo help, \"Controlling the Quality of "
          "Export\", https://support.ptc.com/help/creo/creo_plus/usascii/data_exchange/"
          "interface/Controlling_the_Quality_of_Export.html); for a facet that is the sagitta "
          "(w / 2) tan(turn / 4), r (1 - cos(pi / n)) for an n-sided polygon (`detail`).")


def cuts_of(view: PieceView, crease: float | None
            ) -> tuple[list[tuple[Cross, str]], list[tuple[str, str]]]:
    """`_cuts` of the whole piece, once per gate run for the same view inputs (`view_identity`),
    so coverage's planted copy of the scene reuses the real pieces' pairs."""
    key, hold = view_identity(view)
    return memo.cached("crossings.cuts", (key, crease),
                       lambda: _cuts(view, made_of(view, crease), None), hold=hold)


def _cuts(view: PieceView, made: Made, only: Collection[str] | None
          ) -> tuple[list[tuple[Cross, str]], list[tuple[str, str]]]:
    """`([(cross, item)], [(item, why)])` for the piece's measurable solid parts: each pair that
    sinks too deep, and each pair whose thickness cannot be read where it is measured."""
    cuts, lost = [], []
    for i, j in pieces.box_overlaps(made.parts):
        a, b = made.parts[i], made.parts[j]
        item = item_of(view, a.name, b.name)
        if only is not None and item not in only:
            continue
        try:
            cross = at_rest(measure, made.solids[a.name], made.solids[b.name])
        except Unmeasurable as err:
            lost.append((item, str(err)))
            continue
        if cross.over:
            cuts.append((cross, item))
    return cuts, lost


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return None if n < NO_DIRECTION else v / n


def _moves(made: Made, i: int, j: int) -> list[np.ndarray]:
    """The moves the plant tries, in order, for a copy of part `i` sunk into its host `j`:
    `CALIBRATION_FAIL` limits toward the host's centre, then along each axis, then right onto the
    host's centre, then onto the host's matter twice (`_onto`): at its surface point nearest the
    copy, and at its surface point nearest its own centre."""
    a, b = made.parts[i], made.parts[j]
    copy, host = made.solids[a.name], made.solids[b.name]
    depth = CALIBRATION_FAIL * CROSS_OF_PART_THICKNESS * min(copy.thickness, host.thickness)
    centre_b = pieces.centroid(b.tris)
    to_b = centre_b - pieces.centroid(a.tris)
    toward = _unit(to_b)
    moves = [toward * depth] if toward is not None else []
    by_copy = host.nearest(copy.corners)
    by_centre = host.nearest(centre_b[None])
    return (moves + [axis * depth for axis in np.vstack([np.eye(3), -np.eye(3)])] + [to_b]
            + [_onto(copy, host, by_copy, int(by_copy.dist.argmin()), depth),
               _onto(copy, host, by_centre, 0, depth)])


def _onto(copy: Solid, host: Solid, near: Nearest, k: int, depth: float) -> np.ndarray:
    """The move that takes the copy's corner nearest the host's surface point `near.point[k]` to
    that point, and on `depth` into the host there. A corner is the copy's matter and the point is
    the host's, so the two share space even where the host's centre lies in the air (a tube, a
    ring, a folded cloth). Into is against the surface's normal, or along it when half the depth
    that way does not land inside the host (a face wound inwards). The point nearest the copy may
    lie by an edge of the host, which the copy can leave sideways; the point nearest the host's
    centre lies inside its surface, away from its edges."""
    point, corners = near.point[k], copy.corners
    corner = corners[int(np.linalg.norm(corners - point, axis=1).argmin())]
    step = -near.normal[k] * depth
    if not host.contains((point + step / 2)[None])[0]:
        step = -step
    return point + step - corner


def _plant_pair(made: Made) -> tuple[int, int] | None:
    """The part to copy and its host: the first pair, copies by least cost and each copy's hosts
    nearest first, whose samples stay under the kit's cap where they meet in every move
    (`_moves`, `fits` both ways). Two parts whose whole surfaces stay under it always do. None
    when no pair does. Read from the parts' boxes, centres, areas, thickness and triangles;
    `measure` is never called."""
    parts, solids = made.parts, made.solids
    lo, hi = np.array([p.lo for p in parts]), np.array([p.hi for p in parts])
    # how far each two parts' boxes lie apart (0 for boxes that overlap); a part is not its host
    gap = np.maximum(0.0, np.maximum(lo[:, None] - hi[None], lo[None] - hi[:, None]))
    apart = np.linalg.norm(gap, axis=2)
    np.fill_diagonal(apart, np.inf)

    def hosts(i: int) -> list[int]:
        return [int(j) for j in np.argsort(apart[i], kind="stable")[:-1]]

    def cost(i: int) -> float:
        spacing = min(solids[parts[i].name].spacing, solids[parts[hosts(i)[0]].name].spacing)
        return surface_area(parts[i].tris) / spacing ** 2

    for i in sorted(range(len(parts)), key=lambda i: (cost(i), i)):
        for j in hosts(i):
            a, b = solids[parts[i].name], solids[parts[j].name]
            if a.whole and b.whole:
                return i, j
            if all(fits(a.moved(m), b) and fits(b, a.moved(m)) for m in _moves(made, i, j)):
                return i, j
    return None


def _sinks(ctx: SceneCtx, view: PieceView, made: Made, pair: tuple[int, int]) -> PlantUnit:
    """The piece's plant unit: a copy of part `i` sunk into its host `j` by each move of
    `_moves` in turn (`_plant_pair`)."""
    i, j = pair
    a, b = made.parts[i], made.parts[j]
    moves = _moves(made, i, j)
    name = pieces.free_name([p.name for p in view.parts], a.name)
    item = item_of(view, name, b.name)
    geometry = {p.name: p.tris for p in view.parts}
    return PlantUnit(item, tuple(
        Plant(f"sunk: {item}", item, pieces.with_geometry(ctx, view, geometry | {name: a.tris + m}))
        for m in moves))


class Crossings:
    name = NAME
    kinds: frozenset[str] = frozenset({"assembly"})
    scope = "piece"
    principle = PRINCIPLE
    source = SOURCE

    def __init__(self) -> None:
        self._seen: tuple[SceneCtx, dict[str, tuple[list, list]]] | None = None

    def _all(self, ctx: SceneCtx) -> dict[str, tuple[list, list]]:
        """Every piece's cuts and lost pairs, kept for the scene they were made for, so the run
        and the coverage lines measure each pair once."""
        if self._seen is None or self._seen[0] is not ctx:
            self._seen = (ctx, {v.key: cuts_of(v, ctx.style.crease_deg)
                                for v in pieces.measured_pieces(ctx, self.kinds)})
        return self._seen[1]

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        units = []
        for view in pieces.measured_pieces(ctx, self.kinds):
            made = made_of(view, ctx.style.crease_deg)
            pair = _plant_pair(made) if len(made.parts) >= 2 else None
            if pair is not None:
                units.append(_sinks(ctx, view, made, pair))
        return units

    def measured(self, ctx: SceneCtx) -> set[str]:
        """Every solid part that can be measured, of a piece that has two or more: each is tested
        against all the others. A lone part, a printed part, an empty part and an open part have
        no pair."""
        out: set[str] = set()
        for view in pieces.measured_pieces(ctx, self.kinds):
            made = made_of(view, ctx.style.crease_deg)
            if len(made.parts) >= 2:
                out |= {item_of(view, p.name) for p in made.parts}
        return out

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        found = []
        for view in pieces.measured_pieces(ctx, self.kinds, only):
            cuts = self._all(ctx)[view.key][0] if only is None else _cuts(
                view, made_of(view, ctx.style.crease_deg), only)[0]
            found += [(cross.depth, Finding(
                NAME, item, f"surfaces share {cross.depth:.3g} of depth "
                            f"(limit {cross.limit:.3g}, {CROSS_OF_PART_THICKNESS} x the "
                            f"thinner part's thickness {cross.thickness:.3g})"))
                      for cross, item in cuts]
        return [f for _, f in sorted(found, key=lambda row: (-row[0], row[1].item))]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        views = list(pieces.measured_pieces(ctx, self.kinds))
        mades = {v.key: made_of(v, ctx.style.crease_deg) for v in views}
        lone = [f"{NAME}: not applicable (fewer than two solid parts): {v.key}"
                for v in views if len([p for p in v.solids() if len(p.tris)]) < 2]
        skipped = [Unmeasured(f"{NAME}: skipped ({why}): {v.key} {name}")
                   for v in views for name, why in mades[v.key].skipped.items()]
        lost = [Unmeasured(f"{NAME}: skipped ({why}): {item}")
                for v in views for item, why in sorted(self._all(ctx)[v.key][1])]
        unplanted = [Unmeasured(f"{NAME}: skipped (no plant can be measured: every part and "
                                f"host would pass the kit's sample cap where they meet in a move "
                                f"the plant tries): {v.key}")
                     for v in views if len(mades[v.key].parts) >= 2
                     and _plant_pair(mades[v.key]) is None]
        flat = [] if ctx.style.crease_deg is not None else [
            Unmeasured(f"{NAME}: skipped (the style has no crease_deg in dials.edges, so its "
                       f"facet band was not read): {item}")
            for v in views for _, item in self._all(ctx)[v.key][0]]
        return (pieces.coverage(ctx, NAME, self.kinds, printed=True) + lone + skipped + lost
                + unplanted + flat)
