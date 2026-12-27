"""Check floaters: a part must reach something that stands.

Two rules, over each piece of a kind in `kinds` (assembly). A part with `on` must touch its `on`
part: the surfaces come within the piece's contact length, or cross. A part with `on: null` must
rest on the piece's floor within that same length, or be an anchor. The floor is the lowest y of
the parts that can carry the piece: a cable hangs past the edge of a table and a printed part has
no thickness, so neither sets it (a cloth does). An anchor is named in the piece's `measured.hosts`, a
part that stands on something outside the piece. A `hosts` name that is no part of the piece raises, and so does an
`on` part with no geometry, and so does an `on` cycle (a part on itself, or parts on each
other), since no chain of touches would then reach the floor.

A part with `rests_on` (a part that rests on two or more supports, a tabletop on its legs) must
touch each support it names, judged the same way as an `on` part. Its `on` is null, and the floor
rule does not apply to it: its supports carry it. A support with no geometry raises, and so does a
cycle through a `rests_on` name. Each support it misses is its own finding.

The item is `<pack>:<piece> <part>`, and for a part with `rests_on` one per missed support,
`<pack>:<piece> <part> off <support>`.

The contact length is the piece's seen floor (`sight.contact_length`): one arcminute at
`view.nearest_m`, so a gap a viewer can tell apart is a float and a smaller one touches. A gap
equal to it touches too, the float32 rounding of a built decal's coordinates (`COMPARE_TOL`)
aside. A side the view lists as `hidden` changes nothing here: a float is a physical fault, and
an unseen part still falls. A piece with no `view` has no contact length: it is `Unmeasured` and
judged on nothing.

Each hold is a rule of its own (the `on` part, a named support, the floor), and so is `empty`, a part
with no triangles, which has nothing to judge.

Plants, for each piece of two or more parts, built from the geometry and the manifest only (never
from the check's own verdict). For each of the three holds, the piece's smallest part held that way
that a lift can free is lifted in each of six directions in turn, by `CALIBRATION_FAIL` times the
contact length, away from what holds it. The only part at the floor stays the floor when lifted,
so no lift frees it, and an anchor is never lifted. Where no part can be lifted for a hold, the fault
goes in the record of a real part: it names a part it does not touch as its `on` part, or as one more
support, or it loses its hold while it stands clear of the floor. Where no part can carry that fault
either, a plain `not applicable` line says so. The gate skips a unit when the real run already reports that part by
that rule. The smallest part that holds no other loses its triangles. A piece of one part needs no
plant and says so.

A piece with a part that has `rests_on` gets two more units, on its smallest such part, also built
from the geometry and the manifest alone. The tilt turns the part about the outer edge of the
support farthest from the one it shares least contact with, until it clears that support by
`CALIBRATION_FAIL` times the contact length: `<part> off <that support>`. The phantom names a part
it does not touch and does not rest on, even through other parts, as one more support:
`<part> off <that part>`.

A joint can cancel a lift or a tilt: a panel lifted along its slot, or a rail raised between the two
posts it butts against, still touches. So the lift and the tilt each carry a dummy, tried only when
no move of the real part is caught: boxes added beside the piece, with the same rule's gap
(`on`, `rests_on` or the floor) built in at `CALIBRATION_FAIL` contact lengths. The gate then says the
self-test was proved on a dummy and not on that part.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable
from typing import NamedTuple

import numpy as np

from model_kit.core import geom
from model_kit.core.checks import pieces
from model_kit.core.checks.pieces import PartMesh, PieceView, Y, item_of, touch_of
from model_kit.core.errors import ManifestError
from model_kit.core.geom import nearest_gap, surface_area
from model_kit.core.metagate import Finding, Plant, PlantUnit
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    COMPARE_TOL,
    WELD_OF_PIECE_SIZE,
)

NAME = "floaters"
# Its rules: a part is off its `on` part, off a support it names, over the floor, or has no triangles.
ON, SUPPORT, FLOOR, EMPTY = "on part", "support", "floor", "empty"


def _check_chains(view: PieceView) -> None:
    """Every chain of `on` and `rests_on` names must end at a part with neither. A part on itself,
    or parts resting on each other, would pass as touching and never reach the floor, so a cycle
    raises. A loop of `on` edges alone says `on`; one through a `rests_on` edge says `rests_on`."""
    edges = {p.name: [(p.on, "on")] if p.on is not None else [(s, "rests_on") for s in p.rests_on]
             for p in view.parts}
    done: set[str] = set()

    for start, first in edges.items():
        if start in done:
            continue
        path, kinds = [start], []
        stack = [iter(first)]
        while stack:
            step = next(stack[-1], None)
            if step is None:
                done.add(path.pop())
                stack.pop()
                if kinds:
                    kinds.pop()
                continue
            nxt, kind = step
            if nxt in path:
                at = path.index(nxt)
                word = "on" if {*kinds[at:], kind} == {"on"} else "rests_on"
                loop = " -> ".join([*path[at:], nxt])
                raise ManifestError(f"{view.key}: `{word}` makes a cycle: {loop}")
            if nxt in edges and nxt not in done:
                path.append(nxt)
                kinds.append(kind)
                stack.append(iter(edges[nxt]))


def _hosts(view: PieceView) -> frozenset[str]:
    _check_chains(view)
    hosts = view.piece.measured.get("hosts") or ()
    stray = sorted(set(hosts) - {p.name for p in view.parts})
    if stray:
        raise ManifestError(f"{view.key}: measured.hosts names {stray}, which are no parts of "
                            f"the piece; it has {sorted(p.name for p in view.parts)}")
    return frozenset(hosts)


def _carries(part: PartMesh) -> bool:
    """Whether the piece can stand on the part: a solid that is no cable. A cable hangs past
    the edge of what the piece stands on, and a printed part has no thickness."""
    return part.solid and not part.bends and len(part.tris) > 0


def _stands(view: PieceView) -> list[PartMesh]:
    """The parts whose lowest point is the piece's floor (`_floor`)."""
    return [p for p in view.parts if _carries(p)] or [p for p in view.parts if len(p.tris)]


def _floor(view: PieceView) -> float:
    """The lowest y of the parts that can carry the piece (`_carries`), or of any part when none
    can; 0 for a piece with no triangles, whose parts are all empty."""
    return min((float(p.lo[Y]) for p in _stands(view)), default=0.0)


def _gap(part: PartMesh, host: PartMesh, touch: float) -> float:
    """The distance between the part and its host. The search starts at `touch`, which is cheap
    and exact whenever the part touches, and widens only as far as the gap needs."""
    return nearest_gap(part.tris, host.tris, touch)


class _Float(NamedTuple):
    """Which rule says a part floats, why and by how much: `size` is the gap to its `on` part or its
    height over the floor, None for a part with no triangles."""

    rule: str
    why: str
    size: float | None


def _problem(view: PieceView, part: PartMesh, floor: float, hosts: frozenset[str],
             support: str | None = None) -> _Float | None:
    """How this part floats, or None when it stands. With `support`, the gap to that one support
    of a part that rests on several."""
    touch = touch_of(view)
    if len(part.tris) == 0:
        return _Float(EMPTY, "has no triangles", None)
    named = support or part.on
    if named is not None:
        host = next((p for p in view.parts if p.name == named), None)
        if host is None or len(host.tris) == 0:
            word = "rests on" if support else "on"
            raise ManifestError(f"{view.key} {part.name}: {word} {named!r}, which has no "
                                f"geometry in the scene; the scene has "
                                f"{sorted(p.name for p in view.parts)}")
        # A decal stands off its host by exactly the contact length (`sight.decal_lift`), and the
        # build's float32 coordinates round that gap by up to `COMPARE_TOL`: a gap equal to the
        # touch touches. The allowance applies to every part with an `on` host, not only decals.
        gap = _gap(part, host, touch)
        if gap > touch + COMPARE_TOL:
            if support:
                return _Float(SUPPORT, f"{gap:.4f} from its support {support} (limit "
                                       f"{touch:.4f})", gap)
            return _Float(ON, f"{gap:.4f} from its `on` part {part.on} (limit {touch:.4f})", gap)
        return None
    if part.name in hosts:
        return None
    above = float(part.lo[Y]) - floor
    if above > touch:
        return _Float(FLOOR, f"rests on nothing: its lowest point is {above:.4f} above the "
                             f"piece's floor (limit {touch:.4f})", above)
    return None


def _findings(view: PieceView, only: Collection[str] | None):
    hosts, floor = _hosts(view), _floor(view)
    for part in view.parts:
        item = item_of(view, part.name)
        if only is not None and not any(i == item or i.startswith(f"{item} ") for i in only):
            continue
        if part.rests_on and len(part.tris):
            for support in part.rests_on:
                found = _problem(view, part, floor, hosts, support)
                found_item = f"{item} off {support}"
                if found is not None and (only is None or found_item in only):
                    yield Finding(NAME, found_item, found.why, found.rule)
            continue
        found = None if only is not None and item not in only else _problem(
            view, part, floor, hosts)
        if found is None:
            continue
        yield Finding(NAME, item, found.why, found.rule)


# The directions a plant tries to lift a part: up first, then the other axes, both ways.
LIFTS = (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]),
         np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]))


def _free_to_lift(view: PieceView, part: PartMesh, hosts: frozenset[str]) -> bool:
    """Whether a lift can float the part: it is no anchor, and it either rests on an `on` part or
    leaves the floor where it is. The only part at the floor that sets it stays the floor when
    lifted, and a cable that hangs below the floor is lifted off nothing."""
    if len(part.tris) == 0 or part.name in hosts:
        return False
    if part.on is not None or part.rests_on:
        return True
    others = [float(q.lo[Y]) for q in _stands(view) if q is not part]
    return bool(others) and min(others) <= float(part.lo[Y])


def _hold(part: PartMesh) -> str:
    """The rule that judges how the part is held."""
    return SUPPORT if part.rests_on else ON if part.on is not None else FLOOR


def _by_size(parts: Iterable[PartMesh]) -> list[PartMesh]:
    return sorted(parts, key=lambda p: float(np.linalg.norm(p.hi - p.lo)))


# Why a hold is not planted on a piece: no part is held that way, and none can be said to be.
NOT_HELD = {
    ON: "no part is `on` another, and every two parts lie within reach of each other",
    SUPPORT: "no part rests on several supports, and every two parts lie within reach of each other",
    FLOOR: "every part that stands on the floor is an anchor, and no other part stands clear of it",
}


LONE = "fewer than two parts with triangles, so none holds another"


def _lone(view: PieceView) -> bool:
    return sum(len(p.tris) > 0 for p in view.parts) < 2


def _hold_unit(ctx: SceneCtx, view: PieceView, rule: str) -> PlantUnit:
    """The unit of one hold: the piece's smallest part held that way that a lift can float, lifted six
    ways; else a real part whose record says it is held that way and is not (`_misnamed`); else the
    dummy alone where the rule judges a part, and not applicable where it judges none."""
    hosts = frozenset(view.piece.measured.get("hosts") or ())
    held = _by_size(p for p in view.parts if len(p.tris) and _hold(p) == rule
                    and (rule != FLOOR or p.name not in hosts))
    part = next((p for p in held if _free_to_lift(view, p, hosts)), None)
    if part is None:
        unit = _misnamed(ctx, view, rule, hosts)
        if unit is not None:
            return unit
        if not held:
            return PlantUnit(view.key, (), not_applicable=NOT_HELD[rule], rules=(rule,))
        return PlantUnit(item_of(view, held[0].name), (), dummy=_dummy(ctx, view, rule))
    item = item_of(view, part.name)
    if rule == SUPPORT:
        item = f"{item} off {part.rests_on[0]}"
    geometry = {p.name: p.tris for p in view.parts}
    push = CALIBRATION_FAIL * touch_of(view)
    return PlantUnit(item, tuple(
        Plant(f"lifted: {item}", item, pieces.with_geometry(
            ctx, view, geometry | {part.name: part.tris + direction * push}), rule=rule)
        for direction in LIFTS), dummy=_dummy(ctx, view, rule))


def _misnamed(ctx: SceneCtx, view: PieceView, rule: str, hosts: frozenset[str]) -> PlantUnit | None:
    """The unit of a real part, the smallest that will do, whose record alone is at fault: it names a
    part it does not touch as its `on` part or as one more support, or, clear of the floor, it loses
    what holds it. The gap is over `CALIBRATION_FAIL` contact lengths by the choice of the part. None
    when no part will do. A printed part can only be `on` one host, so it is asked for nothing else."""
    recorded = {r.name for r in view.piece.parts}
    reach = CALIBRATION_FAIL * touch_of(view)
    floor = _floor(view)
    for part in _by_size(p for p in view.parts if len(p.tris) and p.name in recorded
                         and (rule == ON or not p.printed)):
        item = item_of(view, part.name)
        if rule == FLOOR:
            if part.name in hosts or float(part.lo[Y]) - floor <= reach:
                continue
            facts, how = {"on": None, "rests_on": ()}, "named with no hold"
        else:
            other = _phantom(view, part, reach)
            if other is None:
                continue
            how = f"named {rule} {other}"
            if rule == ON:
                facts = {"on": other, "rests_on": ()}
            else:
                kept = part.rests_on or (part.on or _second(view, part, other),)
                if None in kept:
                    continue
                facts, item = {"on": None, "rests_on": (*kept, other)}, f"{item} off {other}"
        return PlantUnit(item, (Plant(f"{how}: {item}", item, _recorded(
            ctx, view, part.name, **facts), rule=rule),))
    return None


def _second(view: PieceView, part: PartMesh, other: str) -> str | None:
    """A part to name beside `other` as a support, as a part names two or more: any with triangles
    whose own chain does not reach the part."""
    return next((p.name for p in view.parts if p is not part and p.name != other and len(p.tris)
                 and not _reaches(view, p.name, part.name)), None)


def _recorded(ctx: SceneCtx, view: PieceView, name: str, **facts) -> SceneCtx:
    """The scene with these fields of one part's record changed."""
    records = tuple(dataclasses.replace(r, **facts) if r.name == name else r
                    for r in view.piece.parts)
    return pieces.with_piece(ctx, view.pack, view.name,
                             dataclasses.replace(view.piece, parts=records))


def _empty_unit(ctx: SceneCtx, view: PieceView) -> PlantUnit:
    """The smallest part that no other names as its hold, with its triangles taken out (a part held by
    an empty one raises)."""
    named = {n for p in view.parts for n in (p.on, *p.rests_on)}
    part = _by_size(p for p in view.parts if p.name not in named and len(p.tris))[0]
    item = item_of(view, part.name)
    geometry = {p.name: p.tris for p in view.parts} | {part.name: part.tris[:0]}
    return PlantUnit(item, (Plant(f"every triangle taken out: {item}", item,
                                  pieces.with_geometry(ctx, view, geometry), rule=EMPTY),))


def _dummy(ctx: SceneCtx, view: PieceView, rule: str) -> Plant:
    """Boxes added beside the piece that float by this rule: one held over its
    `on` part, one that touches the first of its two supports and not the second, or one held over
    the piece's floor. The gap is `CALIBRATION_FAIL` contact lengths by construction, whatever
    holds the real part."""
    gap = CALIBRATION_FAIL * touch_of(view)
    side = pieces.DUMMY_SIDE * touch_of(view)
    name, host, short = pieces.dummy_names(view, "part", "host", "short_host")
    item = item_of(view, name)
    lo = pieces.beside(view, side)

    def block(x: float, y: float, wide: float, high: float) -> np.ndarray:
        at = lo + np.array([x, y, 0.0])
        return pieces.box_mesh(at, at + np.array([wide, high, side]))

    if rule == SUPPORT:
        item = f"{item} off {short}"
        meshes = {host: block(0.0, 0.0, side, side), short: block(2 * side, 0.0, side, side - gap),
                  name: block(0.0, side, 3 * side, side)}
        facts = {name: {"rests_on": (host, short)}}
    elif rule == ON:
        meshes = {host: block(0.0, 0.0, side, side), name: block(0.0, side + gap, side, side)}
        facts = {name: {"on": host}}
    else:
        lo[Y] = _floor(view)  # not the lowest point of a cable that hangs below it
        meshes, facts = {name: block(0.0, gap, side, side)}, {}
    return Plant(f"dummy: {item}", item, pieces.with_dummy(ctx, view, meshes, facts), rule=rule)


def _contact(part: PartMesh, support: PartMesh, touch: float) -> np.ndarray:
    """The support's faces that bear on the part, clipped to the part's box: `contact_faces` keeps
    whole triangles, and a support face that runs past the part would move the centroid and the
    pivot edge."""
    tris = support.tris[geom.contact_faces(part.tris, support.tris, touch)[1]]
    if len(tris) == 0:
        return tris
    return geom.clip_to_box(tris, (part.lo, part.hi))


def _tilted(part: PartMesh, target: np.ndarray, pivot: np.ndarray, touch: float,
            noise: float = 0.0) -> np.ndarray | None:
    """The part turned about the pivot contact's outer edge, so its side over the target contact
    rises by `CALIBRATION_FAIL` times the touch at the target's nearest point. None when the two
    contacts share a centre in the floor plane or the target does not lie on the near side of that
    edge (no lever)."""
    up = np.array([0.0, 1.0, 0.0])
    d = pieces.centroid(pivot) - pieces.centroid(target)
    d[Y] = 0.0
    if np.linalg.norm(d) <= noise:
        return None
    d /= np.linalg.norm(d)
    edge = float((pivot.reshape(-1, 3) @ d).max())
    lever = edge - float((target.reshape(-1, 3) @ d).max())
    if lever <= 0.0:
        return None
    theta = np.arcsin(min(1.0, CALIBRATION_FAIL * touch / lever))
    axis = np.cross(up, d)
    axis /= np.linalg.norm(axis)
    origin = d * edge
    origin[Y] = float(pivot.reshape(-1, 3)[:, Y].min())
    rel = part.tris - origin
    turned = (rel * np.cos(theta) + np.cross(axis, rel) * np.sin(theta)
              + axis * (rel @ axis)[..., None] * (1.0 - np.cos(theta)))
    return turned + origin


def _reaches(view: PieceView, start: str, goal: str) -> bool:
    """Whether the `on`/`rests_on` chain of `start` reaches `goal`. A visited set keeps a cycle
    from looping: `plants` can run on a manifest with one before `run` raises."""
    edges = {p.name: ([p.on] if p.on is not None else list(p.rests_on)) for p in view.parts}
    seen: set[str] = set()
    stack = [start]
    while stack:
        name = stack.pop()
        if name == goal:
            return True
        if name not in seen:
            seen.add(name)
            stack.extend(edges.get(name, ()))
    return False


def _phantom(view: PieceView, part: PartMesh, reach: float) -> str | None:
    """A part to name as a support the given part does not have: the first solid part with
    triangles, in the piece's order, that is not a support of it, is clear of it by `reach`, and
    whose own chain does not reach it (naming it would make a cycle)."""
    for other in view.parts:
        if (other is part or other.name in (part.on, *part.rests_on) or not other.solid
                or len(other.tris) == 0 or _reaches(view, other.name, part.name)):
            continue
        if not list(pieces.box_overlaps([part, other], reach)):
            return other.name
    return None


def _bridge_units(ctx: SceneCtx, view: PieceView) -> list[PlantUnit]:
    """The tilt and the phantom units of the piece's smallest part that rests on several
    supports, built from the geometry and the manifest alone. None when no part has `rests_on`."""
    bridging = _by_size(p for p in view.parts if p.rests_on and len(p.tris))
    if not bridging:
        return []
    part, touch = bridging[0], touch_of(view)
    base = item_of(view, part.name)
    geometry = {p.name: p.tris for p in view.parts}
    by_name = {p.name: p for p in view.parts}
    noise = WELD_OF_PIECE_SIZE * view.size

    # The tilt: lift the part off the support it shares least contact with, about the edge of the
    # support farthest from that one. Areas tie within the float noise along a contact's edge.
    contacts = {s: _contact(part, by_name[s], touch) for s in part.rests_on if s in by_name}
    areas = {s: surface_area(t) if len(t) else 0.0 for s, t in contacts.items()}
    target = next(iter(contacts), None)
    for s in contacts:
        a, b = areas[s], areas[target]
        if a < b and abs(a - b) > noise * (np.sqrt(a) + np.sqrt(b)):
            target = s
    turned = None
    others = [s for s in contacts if s != target and len(contacts[s])]
    if target is not None and len(contacts[target]) and others:
        c_target = pieces.centroid(contacts[target])
        pivot = max(others, key=lambda s: float(np.linalg.norm(
            (pieces.centroid(contacts[s]) - c_target)[[0, 2]])))
        turned = _tilted(part, contacts[target], contacts[pivot], touch, noise)
    item = f"{base} off {target or part.rests_on[0]}"
    tilt = PlantUnit(item, () if turned is None else (
        Plant(f"tilted: {item}", item, pieces.with_geometry(
            ctx, view, geometry | {part.name: turned}), rule=SUPPORT),),
                     dummy=_dummy(ctx, view, SUPPORT))

    # The phantom: name a part it does not touch as one more support.
    named = _phantom(view, part, CALIBRATION_FAIL * touch)
    if named is None:
        phantom = PlantUnit(base, (), not_applicable="every other part is a support of it, within "
                                                    "reach of it, or rests on it: no support it "
                                                    "does not touch can be named",
                            rules=(SUPPORT,))
    else:
        item = f"{base} off {named}"
        phantom = PlantUnit(item, (Plant(f"phantom support: {item}", item, _recorded(
            ctx, view, part.name, rests_on=(*part.rests_on, named)), rule=SUPPORT),))
    return [tilt, phantom]


class Floaters:
    name = NAME
    kinds: frozenset[str] = frozenset({"assembly"})
    scope = "piece"
    rules = (ON, SUPPORT, FLOOR, EMPTY)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        units: list[PlantUnit] = []
        for view in pieces.contact_pieces(ctx, self.kinds):
            if _lone(view):
                units.append(PlantUnit(view.key, (), not_applicable=LONE, rules=self.rules))
            else:
                units += [*(_hold_unit(ctx, view, rule) for rule in (ON, SUPPORT, FLOOR)),
                          *_bridge_units(ctx, view), _empty_unit(ctx, view)]
        return units

    def measured(self, ctx: SceneCtx) -> set[str]:
        """Every part with triangles of a measured piece. A part with none is reported as a
        finding but has no surface to judge."""
        return {item_of(view, p.name) for view in pieces.contact_pieces(ctx, self.kinds)
                for p in view.parts if len(p.tris)}

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return [f for view in pieces.contact_pieces(ctx, self.kinds, only)
                for f in _findings(view, only)]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        views = list(pieces.contact_pieces(ctx, self.kinds))
        lone = [f"{NAME}: not applicable ({LONE}): {v.key}" for v in views if _lone(v)]
        return (pieces.coverage(ctx, NAME, self.kinds) + pieces.unviewed(ctx, NAME, self.kinds)
                + lone)
