"""Take-apart: each group of a piece must come away from the others without cutting them.

A piece's parts belong to groups, and the groups are listed in build order: the order their first
part appears in (`group_order`). Taking apart reverses putting together, so the check takes the
piece apart in the reverse of that order: the last group made comes off first. A part taken off
earlier no longer exists for the parts taken off after it, as in a real teardown: the moving
group is measured only against the groups still on the piece, those that come off after it, as
built.

A group is tried first along its pull, the line from the piece's centre to its own centre. If
that cuts, it is tried along each of the 26 ways of `geom.DEPTH_WAYS` (the 13 directions of
`geom.DEPTH_DIRECTIONS`, both signs; crossings and bearing read the same set), the ways
nearest its pull first. A group at the piece's centre has no pull and goes straight to the 26
ways. Along each way it moves out through `TAKE_APART_STEPS` shares of the piece size from 0 to
1. At each share its parts and theirs are measured by `_contact.measure`, which gives the depth
of the space the two parts share and the limit there: `CROSS_OF_PART_THICKNESS` times the thinner
part's thickness, the same rule `crossings` applies. That rule includes its facet band, read at
the style's crease angle: a sleeve that meets its pole on one curve is contact, at rest and
while it slides, and with no crease angle nothing is excused. A way is clear when no pair cuts
along it.
The group comes away when any way is clear, and then it has no finding. So the check is never
stricter than the pull alone, for a group that has one. When every way cuts, the finding names
the way that cuts least deep, as a unit vector, and reports the group pairs that cut along it.

The ways are read side by side, one reading at a time, and the way that cuts least so far is read
on (`_leaves`): only the least deep way is read to its end. Along a way the group pairs are tried
cheapest first (`_cheapest_first`), so a losing way is mostly left before a large thin part, the
dearest to measure, is read at all. A way that is left is not read further, so a pair whose
thickness could not be read later on it has no line.

A part that bends (`Part.bends`, a cable) neither moves nor blocks: a cable can be pushed aside,
so only its rigid plugs are tried and the cable never blocks them or any other group. It is left
out of the piece's centre and size too, and says so in a `not applicable` line. Parts printed on
a surface (role `eyes` or `decal`) are left out, and so is a part that cannot be measured (open,
or with no thickness at its centre): an `Unmeasured` line, as in `crossings`, except on a piece
with fewer than two groups, which has nothing to take apart and says so in one `not applicable`
line. A part whose whole surface would pass the kit's sample cap (a hung cloth) is not left out:
as in `crossings` it is sampled for each pair alone, at each share, on its triangles (moved there)
that meet the other part's box (`_contact.Solid.samples_in`). A part pair whose samples there
still pass the cap is not measured at that share: only that part pair, never its group, has an
`Unmeasured` line naming it and where it was met ("at rest", or the share and the way). A way
along which a pair was not measured is not clear: with no cut found on it, its group gets no
finding, only that line. A group pair whose parts' thickness cannot be read where they overlap
(`geom.thinner_thickness` raises `Unmeasurable`) along a way is not judged along it, and a group
whose every way is cut or unreadable and has an unreadable one gets no finding, only an
`Unmeasured` line, and the run goes on.

A pair of parts cuts when the sweep's depth is over the limit and, for a pair that shares space at
rest, deeper than at rest by more than the finer sample spacing (`Cross.beyond`). A seated pair (a pin in its socket) that
the sweep drives deeper cuts along that way, while one that comes straight out does not; the seat
at rest is `crossings`' to judge and to allow, and take-apart has no allowlist line for it. The
item is `<pack>:<piece> <a> x <b>`, the two group names sorted. A part with no group in the
manifest is `Unmeasured` ("no group"), and a piece in one group has nothing to take apart.

The plant is one unit per piece with two or more swept groups, built from the groups' geometry
alone (never from the sweep). It takes the group with the least estimated sample count (the sum of
`Solid.sample_estimate` over its parts), because its sweeps hold the fewest points, and boxes it
in: six slabs around the box of its parts, a gap clear of it, each as thick as the piece is
large, in a group of its own that is built first and so comes off last. No way out is free, so the
check must flag the pair. The group is the least one whose parts the check can measure against
every slab in every move of the sweep without passing the cap (`_contact.measurable`, read from
the triangles alone); when no group can, there is no plant and an `Unmeasured` line says so.
"""

from __future__ import annotations

import dataclasses
import heapq
from collections.abc import Collection, Generator
from dataclasses import dataclass

import numpy as np

from model_kit.core import memo
from model_kit.core.checks import _contact, pieces
from model_kit.core.checks._contact import Solid, made_of, measurable, measure, solid_of
from model_kit.core.checks._piece_key import view_identity
from model_kit.core.checks.pieces import NO_GROUP, PartMesh, PieceView, item_of
from model_kit.core.errors import TooManySamples, Unmeasurable
from model_kit.core.geom import DEPTH_WAYS, NO_DIRECTION
from model_kit.core.manifest import Piece
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import CAGE_GAP_OF_GROUP, CAGE_WALL_OF_PIECE, TAKE_APART_STEPS

NAME = "take-apart"
PRINCIPLE = ("A part comes out of an assembly along a direction in which no other part blocks "
             "it, and a fixed set of directions is a stated sample of all of them.")
SOURCE = ("Wilson and Latombe 1994, \"Geometric reasoning about mechanical assembly\", "
          "Artificial Intelligence 71, 371-396: the non-directional blocking graph (p. 372; in "
          "3D p. 382) partitions all translation directions into finitely many regions over "
          "which the blocking between parts is constant; section 5.3 (p. 384) calls a part "
          "blocked along a direction when the volume it sweeps along it meets another part. The "
          "kit does not build that arrangement or sweep to infinity: it moves a group out by "
          "up to one piece size, in 21 samples, along a fixed set of directions (its pull and "
          "26 ways). A free region narrower than that set's spacing can be missed, and the "
          "group is then reported as stuck (a false finding); and a blocker thinner than a "
          "sample step can be passed between two samples, so a finding can also be missed.")


def shares() -> np.ndarray:
    """The shares of the piece size a group moves out by."""
    return np.linspace(0.0, 1.0, TAKE_APART_STEPS)


def group_order(piece: Piece) -> list[str]:
    """The piece's groups in build order: first seen among its parts. The sweep walks it reversed."""
    return list(dict.fromkeys(part.group for part in piece.parts))


def _rigid(view: PieceView) -> PieceView:
    """The piece without its cables: a part that bends neither moves nor blocks."""
    return dataclasses.replace(view, parts=tuple(p for p in view.parts if not p.bends))


def _one_group(view: PieceView) -> bool:
    """The piece's rigid solid parts fall in fewer than two groups: nothing to take apart."""
    return len({p.group for p in _rigid(view).solids() if p.group != NO_GROUP}) < 2


@dataclass(frozen=True)
class _Layout:
    parts: list[PartMesh]  # the parts that are swept: rigid, solid, measurable, with a group
    solids: list[Solid]  # the same parts, ready to be measured
    order: list[str]  # their groups, in take-apart order (the reverse of the build order)
    toward: dict[str, np.ndarray]  # each group's unit pull (zero at the centre)
    size: float  # the piece size: the diagonal of the swept parts' box
    stage: np.ndarray  # each part's place in `order`
    lo: np.ndarray  # (N, 3) each part's box
    hi: np.ndarray
    samples: np.ndarray  # each part's estimated sample count (`Solid.sample_estimate`)


def _layout(view: PieceView, crease: float | None) -> _Layout | None:
    """None when fewer than two groups are swept. `crease` is the style's crease angle, which
    `_contact.made_of` reads for each face's sagitta. Laid out once per gate run for the same
    view inputs (`view_identity`)."""
    key, hold = view_identity(view)
    return memo.cached("take_apart.layout", (key, crease), lambda: _lay_out(view, crease),
                       hold=hold)


def _lay_out(view: PieceView, crease: float | None) -> _Layout | None:
    made = made_of(_rigid(view), crease)
    parts = [p for p in made.parts if p.group != NO_GROUP]
    order = [g for g in reversed(group_order(view.piece)) if any(p.group == g for p in parts)]
    if len(order) < 2:
        return None
    every = np.concatenate([p.tris for p in parts]).reshape(-1, 3)
    centre = pieces.centroid(every.reshape(-1, 3, 3))
    toward = {}
    for group in order:
        tris = np.concatenate([p.tris for p in parts if p.group == group])
        away = pieces.centroid(tris) - centre
        length = float(np.linalg.norm(away))
        toward[group] = away / length if length >= NO_DIRECTION else np.zeros(3)
    size = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))
    solids = [made.solids[p.name] for p in parts]
    return _Layout(parts, solids, order, toward, size,
                   np.array([order.index(p.group) for p in parts]),
                   np.array([p.lo for p in parts]), np.array([p.hi for p in parts]),
                   np.array([s.sample_estimate for s in solids]))


def _vector(way: np.ndarray) -> str:
    return "(" + ", ".join(f"{c:+.3f}" for c in way) + ")"


def _ways(pull: np.ndarray) -> list[np.ndarray]:
    """The ways a group is tried along, in order: its pull (none at the centre), then the 26
    ways of `DEPTH_WAYS`, nearest the pull first."""
    ranked = [w for w in DEPTH_WAYS[np.argsort(-(DEPTH_WAYS @ pull), kind="stable")]
              if not pull.any() or np.linalg.norm(w - pull) >= NO_DIRECTION]
    return [pull, *ranked] if pull.any() else ranked


@dataclass(frozen=True)
class _Way:
    """What a group cuts while it moves out along one way."""

    direction: np.ndarray
    cuts: dict[str, tuple[float, float, float]]  # item -> (deepest, limit, first share that cuts)
    lost: dict[str, str]  # item -> why its thickness could not be read
    unsampled: dict[str, str]  # part pair item -> why its samples could not be made


def _meetings(view: PieceView, lay: _Layout, stage: int, way: np.ndarray
              ) -> dict[str, list[tuple[int, int, int]]]:
    """Each group pair's part pairs whose boxes meet while the group at `stage` moves out along
    `way`, as `(step, part, other part)`, in the order of the sweep."""
    mover = np.flatnonzero(lay.stage == stage)
    others = np.flatnonzero(lay.stage > stage)
    met: dict[str, list[tuple[int, int, int]]] = {}
    for n, share in enumerate(shares()):
        off = way * share * lay.size
        near = ((lay.lo[mover] + off)[:, None, :] <= lay.hi[others][None, :, :]) & (
            lay.lo[others][None, :, :] <= (lay.hi[mover] + off)[:, None, :])
        for a, b in np.argwhere(near.all(axis=2)):
            i, j = int(mover[a]), int(others[b])
            item = item_of(view, lay.parts[i].group, lay.parts[j].group)
            met.setdefault(item, []).append((n, i, j))
    return met


def _along(view: PieceView, lay: _Layout, stage: int, way: np.ndarray, at_rest
           ) -> Generator[float, None, _Way]:
    """The group at `stage` moved out along `way`, through the shares of the piece size, against
    the groups that come off after it. It stops after each reading and yields how deep the way cuts
    so far, so `_leaves` can leave a way that is losing; the finished way is what it returns.

    A group pair with a reading that fails is lost, and what it cut before is dropped."""
    met = _meetings(view, lay, stage, way)
    cuts: dict[str, tuple[float, float, float]] = {}
    lost: dict[str, str] = {}
    unsampled: dict[str, str] = {}
    for item in _cheapest_first(lay, met):
        step, moved = None, {}  # the parts at one share: a way left half read holds no more
        for n, i, j in met[item]:
            share = shares()[n]
            if n != step:
                step, moved = n, {}
            if i not in moved:
                moved[i] = lay.solids[i].moved(way * share * lay.size)
            where = "at rest"
            try:
                rest = at_rest(i, j)  # 0 for a pair that is clean at rest
                if not share:  # nothing has moved: this reading is `rest`, never deeper than it
                    yield max((depth for depth, _, _ in cuts.values()), default=0.0)
                    continue
                where = f"at share {share:.2f} of the piece size along {_vector(way)}"
                cross = measure(moved[i], lay.solids[j])
            except TooManySamples as err:  # this part pair there, not the group pair
                unsampled.setdefault(item_of(view, lay.parts[i].name, lay.parts[j].name),
                                     f"{err}, {where}")
                continue
            except Unmeasurable as err:  # the whole group pair: the rest of it is not measured
                lost[item] = str(err)
                cuts.pop(item, None)
                break
            if cross.beyond(rest):
                deepest, limit, first = cuts.get(item, (0.0, 0.0, float(share)))
                if cross.depth > deepest:
                    deepest, limit = cross.depth, cross.limit
                cuts[item] = (deepest, limit, first)
            yield max((depth for depth, _, _ in cuts.values()), default=0.0)
    return _Way(way, cuts, lost, unsampled)


def _cheapest_first(lay: _Layout, met: dict[str, list[tuple[int, int, int]]]) -> list[str]:
    """The group pairs in the order to try them: by how many samples their readings may take. A
    large thin part costs hundreds of times what a small one does, and on most ways a small one
    shows that the way has lost."""
    return sorted(met, key=lambda item: float(sum(lay.samples[i] + lay.samples[j]
                                                  for _, i, j in met[item])))


def _leaves(view: PieceView, lay: _Layout, stage: int, at_rest
            ) -> tuple[list[tuple[str, float, float, str, float, np.ndarray]], dict[str, str]]:
    """`(hits, lost)` for the group at `stage`: nothing when some way is clear (no cut, nothing
    lost, nothing in `unsampled`). When none is, and each has a cut, the pairs that cut along the
    least deep way. When a way has no cut but a pair on it was lost or `unsampled` (a part pair
    over the cap), no hit, only what could not be read: such a way is never read as clear. `lost`
    (a group pair) and `unsampled` (a part pair, at a share) are returned together.

    The way that cuts least so far is always the one read on, and of equal ways the first. So the
    first way read to its end with a cut is the least deep of all: every other one cuts as deep
    already. Ways with no cut yet are read before any that cuts."""
    mover = lay.order[stage]
    ways = [_along(view, lay, stage, way, at_rest) for way in _ways(lay.toward[mover])]
    running = [(0.0, k) for k in range(len(ways))]  # a heap: how deep each way cuts so far
    unread = None
    while running:
        deepest, k = running[0]
        if unread is not None and deepest > 0:  # every way left has a cut, so none is clear
            break
        try:
            heapq.heapreplace(running, (next(ways[k]), k))
        except StopIteration as end:
            heapq.heappop(running)
            got = end.value
            if got.cuts:
                return ([(item, depth, limit, mover, first, got.direction)
                         for item, (depth, limit, first) in got.cuts.items()],
                        got.lost | got.unsampled)
            if not got.lost and not got.unsampled:
                return [], {}
            unread = unread or got
    if unread is not None:
        return [], unread.lost | unread.unsampled
    return [], {}  # no way to try


def _sweep(view: PieceView, only: Collection[str] | None, crease: float | None
           ) -> tuple[list[tuple[str, float, float, str, float, np.ndarray]], list[tuple[str, str]]]:
    """`([(item, deepest, limit, mover, first share, way)], [(item, why)])`: each group pair that
    cuts along the least deep way of a group that has no clear way, and each group pair whose
    thickness cannot be read where a part pair overlaps (`_contact.measure` raises
    `Unmeasurable`), or whose part pair at some share passes the sample cap (`_Way.unsampled`).
    Such a pair gets no hit, only the `Unmeasured` item: a verdict on part of its pairs would
    hide the rest. With `only`, just the groups whose items are named are swept,
    whole (a group's way out depends on every group left on the piece). The whole sweep is
    made once per gate run for the same view inputs (`view_identity`)."""
    if only is None:
        key, hold = view_identity(view)
        return memo.cached("take_apart.sweep", (key, crease),
                           lambda: _swept(view, None, crease), hold=hold)
    return _swept(view, only, crease)


def _swept(view: PieceView, only: Collection[str] | None, crease: float | None
           ) -> tuple[list[tuple[str, float, float, str, float, np.ndarray]], list[tuple[str, str]]]:
    lay = _layout(view, crease)
    if lay is None:
        return [], []
    rest_depth: dict[tuple[int, int], float | Unmeasurable] = {}

    def read(i: int, j: int) -> float | Unmeasurable:
        """The depth the pair shares where it stands, in the piece's part order, as `crossings`
        reads it. An answer that could not be read says which part is the first, so that one is
        read again in the order of the sweep."""
        for a, b in dict.fromkeys(((min(i, j), max(i, j)), (i, j))):
            try:
                return _contact.at_rest(measure, lay.solids[a], lay.solids[b]).depth
            except Unmeasurable as err:
                why = err
        return why

    def at_rest(i: int, j: int) -> float:
        if (i, j) not in rest_depth:
            rest_depth[i, j] = read(i, j)
        got = rest_depth[i, j]
        if isinstance(got, Unmeasurable):
            raise got
        return got

    hits, lost = [], {}
    for stage, mover in enumerate(lay.order[:-1]):
        if only is not None and not any(
                item_of(view, mover, other) in only for other in lay.order[stage + 1:]):
            continue
        got, why = _leaves(view, lay, stage, at_rest)
        hits += got
        lost |= why
    return ([h for h in hits if only is None or h[0] in only],
            [(item, why) for item, why in lost.items() if only is None or item in only])


def _cage(lay: _Layout, mover: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Six slabs, as (low corner, high corner), that tile a shell around the box of the mover's
    parts: a gap clear of the box (`CAGE_GAP_OF_GROUP` of its least extent) and `CAGE_WALL_OF_PIECE`
    of the piece size thick."""
    mine = lay.stage == lay.order.index(mover)
    lo, hi = lay.lo[mine].min(axis=0), lay.hi[mine].max(axis=0)
    centre, inner = (lo + hi) / 2, (hi - lo) / 2 + CAGE_GAP_OF_GROUP * float((hi - lo).min())
    outer = inner + CAGE_WALL_OF_PIECE * lay.size
    slabs = []
    for axis in range(3):  # x slabs span the whole shell; y and z slabs only what the x slabs leave
        for sign in (1.0, -1.0):
            low, high = -outer.copy(), outer.copy()
            for other in range(axis):
                low[other], high[other] = -inner[other], inner[other]
            low[axis], high[axis] = sorted((sign * inner[axis], sign * outer[axis]))
            slabs.append((centre + low, centre + high))
    return slabs


def _caged(lay: _Layout, mover: str) -> bool:
    """True when every part of the group is sure to be measured against every slab of its cage
    without passing the kit's sample cap (`_contact.measurable`, a sufficient test), at every
    share along the pull and each of the 26 ways, the piece size being the caged piece's, as in
    the plant's own sweep. The cage moves the piece's centre a little, so the plant's pull may
    differ from the one tried here. A part and slabs whose whole surfaces are under the cap always
    are measured."""
    cage = _cage(lay, mover)
    slabs = [solid_of(pieces.box_mesh(lo, hi)) for lo, hi in cage]
    corners = np.vstack([lay.lo, lay.hi, *(np.stack(box) for box in cage)])
    size = float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)))
    pull = lay.toward[mover]
    ways = np.vstack([DEPTH_WAYS, pull]) if pull.any() else DEPTH_WAYS
    offsets = (ways[:, None, :] * (shares() * size)[None, :, None]).reshape(-1, 3)
    return all(measurable(lay.solids[k].moved(off), slab)
               for k, p in enumerate(lay.parts) if p.group == mover
               and not (lay.solids[k].whole and all(slab.whole for slab in slabs))
               for slab in slabs for off in offsets)


def _plant_group(lay: _Layout) -> str | None:
    """The group the plant boxes in: the one with the least estimated sample count (its sweeps
    hold the fewest points, and a boxed group is swept in all 27 ways) that `_caged` can be
    measured against its cage. None when no group can. Read from the layout alone."""
    def samples(group: str) -> float:
        return sum(lay.samples[k] for k, p in enumerate(lay.parts) if p.group == group)

    return next((g for g in sorted(lay.order, key=lambda g: (samples(g), lay.order.index(g)))
                 if _caged(lay, g)), None)


def _unit(ctx: SceneCtx, view: PieceView, lay: _Layout, mover: str) -> PlantUnit:
    """The piece's plant unit: the group `mover` (`_plant_group`) boxed in by a cage. The cage
    is a group of its own, built first, so it is the last to come off and stays on the piece for
    every group. Its item is new, so no real pair of the piece (one that fails already, or cannot
    be read) stands in for it. Read from the layout alone; `_sweep` is never called."""
    donor = next(p for p in lay.parts if p.group == mover)
    record = next(r for r in view.piece.parts if r.name == donor.name)
    taken = [p.name for p in view.parts]
    group = pieces.free_name(group_order(view.piece), f"{mover}_cage")
    geometry = {p.name: p.tris for p in view.parts}
    records = []
    for k, (lo, hi) in enumerate(_cage(lay, mover)):
        name = pieces.free_name(taken, f"{donor.name}_cage{k}")
        taken.append(name)
        geometry[name] = pieces.box_mesh(lo, hi)
        records.append(dataclasses.replace(record, name=name, group=group, on=None, retains=(),
                                           rests_on=(), fastener=False))
    piece = dataclasses.replace(view.piece, parts=(*records, *view.piece.parts))
    planted = pieces.with_geometry(pieces.with_piece(ctx, view.pack, view.name, piece), view,
                                   geometry)
    item = item_of(view, mover, group)
    return PlantUnit(item, (Plant(f"boxed in: {item}", item, planted),))


class TakeApart:
    name = NAME
    kinds: frozenset[str] = frozenset({"assembly"})
    scope = "piece"
    principle = PRINCIPLE
    source = SOURCE

    def __init__(self) -> None:
        self._seen: tuple[SceneCtx, dict[str, tuple[list, list]]] | None = None

    def _all(self, ctx: SceneCtx) -> dict[str, tuple[list, list]]:
        """Every piece's full sweep, kept for the scene it was made for, so the run and the
        coverage lines sweep each piece once."""
        if self._seen is None or self._seen[0] is not ctx:
            self._seen = (ctx, {v.key: _sweep(v, None, ctx.style.crease_deg)
                                for v in pieces.measured_pieces(ctx, self.kinds)})
        return self._seen[1]

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        units = []
        for view in pieces.measured_pieces(ctx, self.kinds):
            lay = _layout(view, ctx.style.crease_deg)
            mover = None if lay is None else _plant_group(lay)
            if mover is not None:
                units.append(_unit(ctx, view, lay, mover))
        return units

    def measured(self, ctx: SceneCtx) -> set[str]:
        """The swept parts (solid, with triangles and a group) of each piece in two or more
        groups. A piece in one group has nothing to take apart."""
        out: set[str] = set()
        for view in pieces.measured_pieces(ctx, self.kinds):
            lay = _layout(view, ctx.style.crease_deg)
            if lay is not None:
                out |= {item_of(view, p.name) for p in lay.parts}
        return out

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        found = []
        for view in pieces.measured_pieces(ctx, self.kinds, only):
            hits = self._all(ctx)[view.key][0] if only is None else _sweep(
                view, only, ctx.style.crease_deg)[0]
            found += [(depth, Finding(
                NAME, item, f"groups cut through each other while {mover} moves out along "
                            f"{_vector(way)}, the least deep way of those tried, from share "
                            f"{share:.2f} of the piece size, deepest {depth:.4f} "
                            f"(limit {limit:.4f})"))
                      for item, depth, limit, mover, share, way in hits]
        return [f for _, f in sorted(found, key=lambda row: (-row[0], row[1].item))]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        views = list(pieces.measured_pieces(ctx, self.kinds))
        ungrouped = [Unmeasured(f"{NAME}: skipped (no group): {v.key} {p.name}")
                     for v in views for p in v.parts if p.solid and p.group == NO_GROUP]
        cables = [f"{NAME}: not applicable (cable part, it bends: it neither moves nor blocks): "
                  f"{v.key} {p.name}" for v in views for p in v.parts if p.solid and p.bends]
        unmeasurable = [Unmeasured(f"{NAME}: skipped ({why}): {v.key} {name}")
                        for v in views if not _one_group(v)
                        for name, why in made_of(_rigid(v), ctx.style.crease_deg).skipped.items()]
        lost = [Unmeasured(f"{NAME}: skipped ({why}): {item}")
                for v in views for item, why in sorted(self._all(ctx)[v.key][1])]
        lays = {v.key: _layout(v, ctx.style.crease_deg) for v in views}
        needs = {key for key, lay in lays.items() if lay is not None}
        lone = [f"{NAME}: not applicable (fewer than two swept groups): {v.key}"
                for v in views if v.key not in needs]
        unplanted = [Unmeasured(f"{NAME}: skipped (no plant can be measured: every group's parts "
                                f"would pass the kit's sample cap where they meet its cage in a "
                                f"move the sweep makes): {v.key}")
                     for v in views if v.key in needs and _plant_group(lays[v.key]) is None]
        return (pieces.coverage(ctx, NAME, self.kinds, printed=True) + ungrouped + cables
                + unmeasurable + lost + lone + unplanted)
