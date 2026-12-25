"""Branching check: floor-organic. Rooted limbs stand in the soil, buried limbs grow from them
into it, and nothing else dips below it by more than a tube thickness.

The soil is y = 0 in the piece frame. `tol` is `FLOOR_OF_THICKNESS` x the piece's tube
thickness base. Read from the skeleton and the leaves' triangles (item `<pack>:<piece> <limb id>`
or `<pack>:<piece> leaf.<n>`):
- a rooted limb must have no parent; its base must not be above the soil, nor sunk more than
  `ROOTED_DEPTH_OF_RADIUS` x its own base radius below it (the `depth`); the ring at each of its
  points past the first `depth` of its arc length (the stub that may stand in the soil) must not
  dip below `-tol`. A ring of radius r perpendicular to a unit direction d reaches
  r x sqrt(1 - d_y^2) below its point, so an upright trunk point at y = 0 lies at 0, not at -r.
  Each point's ring is read on its adjacent segments' directions and, at a joint, on the
  central difference the mesh draws it on; the lowest is taken (`grow.skeleton.ring_lows`).
  The grower reads its wood the same way (`grow.skeleton.wood_lows`);
- a buried limb must grow from a rooted limb, seated no higher than `BURIED_SEAT_OF_RADIUS` x
  that limb's radius there, and its tip must be in the soil;
- any other limb, past its seat part (`grow.segments`: the part buried in its parent's wood),
  less its radius, must not dip below `-tol`;
- no vertex of a leaf's triangles may dip below `-tol`.

A card piece (`Piece.cards_of`) is judged on its limbs as above, read from its skeleton. Its leaves
are the triangles of its shipped `Cards_<shade>` part: each card is two triangles, item
`<pack>:<piece> card.<n>` with n the triangle index // 2, and no corner of it may dip below
`-tol`. A card piece with no geometry has no cards to read.

Plants, one unit for each rule on every grown piece, built from the skeleton's points and the
leaves' triangles alone (never `_limb_findings`, `_low_past` or `_leaf_low`). `far` is
`CALIBRATION_FAIL` x the limit the rule reads:
- on the deepest rooted limb: a parent given to it; the whole skeleton lifted until the base sits
  `far` above the soil, and sunk until it sits `far` below; and its last point moved out sideways,
  past the stub that may stand in the soil, and down to `far` below it;
- on the first buried limb that grows from a rooted one: its parent taken away; its first point
  raised `far` over the seat's limit; and its last point raised `far` above the soil;
- the free limb whose lowest point is lowest sunk until that point sits `far` below the soil, then
  sunk until its highest point does;
- the leaf whose node is lowest sunk until its lowest vertex sits `far` below the soil, or, on a card
  piece, the shipped card whose lowest corner is lowest. The leaf rule is not applicable with no
  leaves, nor the card rule in a scene with no shipped cards.

A piece with no rooted, no buried or no free limb still has that kind of limb judged when one is
grown, so the plant is a dummy: a small limb of that kind added beside the trunk, with the same fault.
The free limb's unit carries one on every piece, for a limb that never leaves its seat.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection

import numpy as np

from model_kit.core.checks.branching._pairs import Zones
from model_kit.core.checks.branching._pieces import KINDS, Grown, coverage, grown, tube_base
from model_kit.core.checks.pieces import free_name
from model_kit.core.grow.cards import CARDS_PREFIX
from model_kit.core.grow.mesh import leaf_tris
from model_kit.core.grow.shape import SEGMENT_EPS, UP
from model_kit.core.grow.skeleton import Skeleton, arc_lengths, wood_lows
from model_kit.core.metagate import Finding, Plant, PlantUnit
from model_kit.core.scene import PieceGeom, SceneCtx
from model_kit.core.tolerances import (
    BURIED_SEAT_OF_RADIUS,
    CALIBRATION_FAIL,
    FLOOR_OF_THICKNESS,
    ROOTED_DEPTH_OF_RADIUS,
    SEAT_ZONE_OPENS_OF_RADIUS,
)

NAME = "floor-organic"
# Its rules, all of them in `RULES`. A rooted limb: it has a parent, its base is above the soil, sunk too deep, or it dips
# past its base. A buried limb: it grows from no rooted limb, is seated too high, or its tip is out of
# the soil. Any other limb, leaf or card dips below the soil.
ROOTED_PARENT, ROOTED_ABOVE, ROOTED_SUNK, ROOTED_DIPS = (
    "rooted with a parent", "rooted above", "rooted sunk", "rooted dips")
BURIED_ROOT, BURIED_SEAT, BURIED_TIP = "buried off a root", "buried seat", "buried tip"
FREE_LIMB, LEAF, CARD = "free limb", "leaf", "card"
RULES = (ROOTED_PARENT, ROOTED_ABOVE, ROOTED_SUNK, ROOTED_DIPS, BURIED_ROOT, BURIED_SEAT,
         BURIED_TIP, FREE_LIMB, LEAF, CARD)


def _free(sk: Skeleton) -> np.ndarray:
    return np.flatnonzero(~sk.rooted & ~sk.buried)


def _leaf_reach(sk: Skeleton) -> float:
    """How far any leaf vertex lies from the leaf's base, in blade lengths: the outline folded
    up, the blade centre, and the petiole's end."""
    x, y = sk.outline[:, 0], sk.outline[:, 1]
    rim = np.sqrt(x * x + y * y + (sk.fold * x) ** 2)
    return float(max(rim.max(), np.linalg.norm(sk.blade_centre), sk.petiole_tip))


def _leaf_bounds(sk: Skeleton) -> np.ndarray:
    """(F,) a floor under each leaf's vertices, from its node, base and size alone."""
    low = np.minimum(sk.node[:, 1], sk.base[:, 1])
    return low - sk.length * _leaf_reach(sk) - sk.petiole_width


def _leaf_low(sk: Skeleton, f: int) -> float:
    return float(leaf_tris(sk, f)[..., 1].min())


def _low_past(pts: np.ndarray, radii: np.ndarray, start: float) -> float:
    """The lowest y less radius along a limb past arc length `start` (the point at `start`
    included)."""
    cum = arc_lengths(pts)
    if start >= cum[-1]:
        return np.inf
    k = int(np.searchsorted(cum, start, side="right"))  # the first point past start
    f = (start - cum[k - 1]) / max(cum[k] - cum[k - 1], SEGMENT_EPS)
    lows = wood_lows(pts, radii, rooted=False)
    return float(min(lows[k - 1] + (lows[k] - lows[k - 1]) * f, lows[k:].min()))


def _card_parts(ctx: SceneCtx, g: Grown) -> list[str]:
    """The names of the shipped card parts of a card piece, in name order."""
    geom = ctx.pieces.get(g.key)
    return [] if geom is None else sorted(n for n in geom.parts if n.startswith(CARDS_PREFIX))


def _card_lows(tris: np.ndarray) -> np.ndarray:
    """(cards,) the lowest y of each card: two consecutive triangles."""
    return np.asarray(tris, dtype=float)[..., 1].reshape(-1, 6).min(axis=1)


def _card_findings(ctx: SceneCtx, g: Grown, tol: float, only) -> list[Finding]:
    found = []
    for name in _card_parts(ctx, g):
        lows = _card_lows(ctx.pieces[g.key].parts[name])
        for n in np.flatnonzero(lows < -tol):
            item = g.item(f"card.{int(n)}")
            if g.wants(only, item):
                found.append(Finding(NAME, item, f"a card corner dips to {lows[n]:.4f}, below "
                                                 f"{-tol:.4f}", CARD))
    return found


def _limb_findings(g: Grown, i: int, tol: float, zones: Zones) -> list[Finding]:
    sk, item, found = g.skeleton, g.limb(i), []
    pts, radii, p = sk.limb_points(i), sk.limb_radii(i), int(sk.parent[i])
    if sk.rooted[i]:
        if p >= 0:
            found.append(Finding(NAME, item, f"rooted, but it grows from {sk.limb_id[p]}",
                                 ROOTED_PARENT))
        depth = ROOTED_DEPTH_OF_RADIUS * float(radii[0])
        if pts[0, 1] > 0.0:
            found.append(Finding(NAME, item, f"rooted, but its base is {pts[0, 1]:.4f} above "
                                             "the soil", ROOTED_ABOVE))
        elif pts[0, 1] < -depth:
            found.append(Finding(NAME, item, f"rooted base sunk to {pts[0, 1]:.4f}, below "
                                             f"{-depth:.4f}", ROOTED_SUNK))
        past = arc_lengths(pts) > depth  # the stub that may stand in the soil is not read
        low = float(wood_lows(pts, radii, rooted=True)[past].min()) if past.any() else np.inf
        if low < -tol:
            found.append(Finding(NAME, item, f"past its base it dips to {low:.4f}, below "
                                             f"{-tol:.4f}", ROOTED_DIPS))
        return found
    if sk.buried[i]:
        if p < 0 or not sk.rooted[p]:
            found.append(Finding(NAME, item, "buried, but it does not grow from a rooted limb",
                                 BURIED_ROOT))
        else:
            _, r = sk.nearest(p, pts[:1])
            high = BURIED_SEAT_OF_RADIUS * float(r[0])
            if pts[0, 1] > high:
                found.append(Finding(NAME, item, f"buried, but seated {pts[0, 1]:.4f} above the "
                                                 f"soil, over {high:.4f}", BURIED_SEAT))
        if pts[-1, 1] > 0.0:
            found.append(Finding(NAME, item, f"buried, but its tip is {pts[-1, 1]:.4f} above "
                                             "the soil", BURIED_TIP))
        return found
    start = zones.seat(i) if p >= 0 else 0.0
    low = _low_past(pts, radii, start)
    if low < -tol:
        found.append(Finding(NAME, item, f"dips to {low:.4f}, below {-tol:.4f}", FREE_LIMB))
    return found


def _findings(ctx: SceneCtx, g: Grown, only) -> list[Finding]:
    sk = g.skeleton
    tol = FLOOR_OF_THICKNESS * tube_base(ctx, g.piece)
    zones = Zones(sk, SEAT_ZONE_OPENS_OF_RADIUS)
    found = [f for i in range(len(sk.limb_id)) if g.wants(only, g.limb(i))
             for f in _limb_findings(g, i, tol, zones)]
    if g.card:
        return found + _card_findings(ctx, g, tol, only)
    candidates = np.flatnonzero(_leaf_bounds(sk) < -tol) if len(sk.host) else []
    for f in candidates:
        item = g.leaf(int(f))
        if g.wants(only, item) and (low := _leaf_low(sk, int(f))) < -tol:
            found.append(Finding(NAME, item, f"a leaf vertex dips to {low:.4f}, below "
                                             f"{-tol:.4f}", LEAF))
    return found


def _lift(sk: Skeleton, by: np.ndarray) -> Skeleton:
    return dataclasses.replace(sk, pts=sk.pts + by, node=sk.node + by, base=sk.base + by)


def _with_limb(sk: Skeleton, tol: float, *, rooted: bool, buried: bool) -> tuple[Skeleton, int]:
    """The skeleton with a small limb added beside its deepest rooted limb (else its first limb),
    and the limb's index: rooted, buried or free, and clean by construction for its kind. It is as
    thick as `tol`, so it depends on no limb of the tree. A buried one grows from the limb it stands
    beside; the others have no parent."""
    beside = _deepest(sk) if sk.rooted.any() else 0
    base = sk.limb_points(beside)[0] * np.array([1.0, 0.0, 1.0])
    out = np.array([1.0, 0.0, 0.0]) * (tol + float(sk.limb_radii(beside)[0]))
    ends = {"buried": (base, base + out - 2.0 * tol * UP),
            "rooted": (base + 2.0 * out, base + 2.0 * out + ROOTED_DEPTH_OF_RADIUS * tol * UP),
            "free": (base + 2.0 * out + 2.0 * tol * UP, base + 3.0 * out + 2.0 * tol * UP)}[
                "buried" if buried else "rooted" if rooted else "free"]
    name = free_name(set(sk.limb_id.tolist()), "dummy_limb")
    return dataclasses.replace(
        sk, limb_id=np.array([*sk.limb_id.tolist(), name]), level=np.append(sk.level, sk.level[beside]),
        parent=np.append(sk.parent, beside if buried else -1), t=np.append(sk.t, 0.0),
        tip=np.append(sk.tip, sk.tip[beside]), rooted=np.append(sk.rooted, rooted),
        buried=np.append(sk.buried, buried), start=np.append(sk.start, sk.start[-1] + 2),
        pts=np.concatenate([sk.pts, ends]), radii=np.append(sk.radii, [tol, tol])), len(sk.limb_id)


def _deepest(sk: Skeleton) -> int:
    """The rooted limb whose base is deepest."""
    rooted = np.flatnonzero(sk.rooted)
    return int(rooted[np.argmin(sk.pts[sk.start[rooted], 1])])


def _limb_plants(ctx: SceneCtx, g: Grown, sk: Skeleton, i: int, dummy: bool,
                 faults: list[tuple[str, str, Skeleton]]) -> list[PlantUnit]:
    """A unit for each (label, rule, faulted skeleton) on limb `i` of `sk`: on the real limb, or as a
    dummy when that limb was added."""
    item, units = g.item(str(sk.limb_id[i])), []
    for label, rule, faulted in faults:
        plant = Plant(f"{label}: {item}", item, g.with_skeleton(ctx, faulted), rule=rule)
        units.append(PlantUnit(item, (), dummy=plant) if dummy else PlantUnit(item, (plant,)))
    return units


def _with(sk: Skeleton, field: str, i: int, value) -> Skeleton:
    """The skeleton with entry `i` of one of its arrays set to `value`."""
    edited = np.array(getattr(sk, field))
    edited[i] = value
    return dataclasses.replace(sk, **{field: edited})


def _rooted_units(ctx: SceneCtx, g: Grown, tol: float) -> list[PlantUnit]:
    """The four rooted rules on the deepest rooted limb, or on a dummy when the piece has none."""
    sk, dummy = g.skeleton, not g.skeleton.rooted.any()
    if dummy:
        sk, _ = _with_limb(sk, tol, rooted=True, buried=False)
    i = _deepest(sk)
    base, last = sk.limb_points(i)[0], int(sk.start[i + 1]) - 1
    limit = ROOTED_DEPTH_OF_RADIUS * float(sk.limb_radii(i)[0])
    # Straight out from the base by over the stub's length, so its arc length is over it as well.
    out = base + np.array([CALIBRATION_FAIL * limit, 0.0, 0.0])
    out[1] = -CALIBRATION_FAIL * tol
    lifted = _lift(sk, np.array([0.0, -float(base[1]) + CALIBRATION_FAIL * tol, 0.0]))
    sunk = _lift(sk, np.array([0.0, -float(base[1]) - CALIBRATION_FAIL * limit, 0.0]))
    other = 0 if i else len(sk.limb_id) - 1  # the rule reads only that there is a parent
    return _limb_plants(ctx, g, sk, i, dummy, [
        ("lift", ROOTED_ABOVE, lifted), ("sunk", ROOTED_SUNK, sunk),
        ("given a parent", ROOTED_PARENT, _with(sk, "parent", i, other)),
        ("bent down", ROOTED_DIPS, _with(sk, "pts", last, out))])


def _buried_units(ctx: SceneCtx, g: Grown, tol: float) -> list[PlantUnit]:
    """The three buried rules on the first buried limb of a rooted one, or on a dummy when the
    piece has none."""
    sk = g.skeleton
    if not sk.rooted.any():
        sk, _ = _with_limb(sk, tol, rooted=True, buried=False)
    held = [int(i) for i in np.flatnonzero(sk.buried & ~sk.rooted)
            if sk.parent[i] >= 0 and sk.rooted[sk.parent[i]]]
    if held:
        i = held[0]
    else:
        sk, i = _with_limb(sk, tol, rooted=False, buried=True)
    first, last = int(sk.start[i]), int(sk.start[i + 1]) - 1
    # over the limit at the parent's thickest, so over it wherever along the parent it is read
    high = BURIED_SEAT_OF_RADIUS * float(sk.limb_radii(int(sk.parent[i])).max())
    return _limb_plants(ctx, g, sk, i, not held, [
        ("cut off", BURIED_ROOT, _with(sk, "parent", i, -1)),
        ("seat raised", BURIED_SEAT, _with(sk, "pts", (first, 1), CALIBRATION_FAIL * high)),
        ("tip raised", BURIED_TIP, _with(sk, "pts", (last, 1), CALIBRATION_FAIL * tol))])


def _leaf_unit(ctx: SceneCtx, g: Grown, tol: float) -> PlantUnit:
    """The leaf whose node is lowest, sunk until its lowest triangle corner sits at
    `-CALIBRATION_FAIL` x tol."""
    sk = g.skeleton
    f = int(np.argmin(sk.node[:, 1]))
    drop = np.array([0.0, float(leaf_tris(sk, f)[..., 1].min()) + CALIBRATION_FAIL * tol, 0.0])
    node, base = np.array(sk.node), np.array(sk.base)
    node[f] -= drop
    base[f] -= drop
    item = g.leaf(f)
    plant = Plant(f"sink leaf: {item}", item,
                  g.with_skeleton(ctx, dataclasses.replace(sk, node=node, base=base)), rule=LEAF)
    return PlantUnit(item, (plant,))


def _card_unit(ctx: SceneCtx, g: Grown, tol: float) -> PlantUnit:
    """The shipped card whose lowest corner is lowest, moved down until that corner sits at
    `-CALIBRATION_FAIL` x tol."""
    geom = ctx.pieces[g.key]
    best = None
    for name in _card_parts(ctx, g):
        tris = np.asarray(geom.parts[name], dtype=float)
        lows = tris[..., 1].reshape(-1, 6).min(axis=1)
        n = int(np.argmin(lows))
        if best is None or lows[n] < best[0]:
            best = (float(lows[n]), name, n)
    low, name, n = best
    tris = np.array(geom.parts[name], dtype=float)
    tris[2 * n:2 * n + 2, :, 1] -= low + CALIBRATION_FAIL * tol
    moved = PieceGeom(geom.name, {**geom.parts, name: tris})
    item = g.item(f"card.{n}")
    plant = Plant(f"sink card: {item}", item,
                  dataclasses.replace(ctx, pieces={**ctx.pieces, g.key: moved}), rule=CARD)
    return PlantUnit(item, (plant,))


def _free_unit(ctx: SceneCtx, g: Grown, tol: float) -> PlantUnit:
    """The free limb whose lowest point (less its radius) is lowest, sunk until that point sits
    at `-CALIBRATION_FAIL` x tol; the second candidate sinks it until its highest point (plus its
    radius) sits there, so no part of it is left above the soil. The dummy is a free limb with no parent, so no part of it
    is a seat, lying at `-CALIBRATION_FAIL` x tol."""
    sk, j = _with_limb(g.skeleton, tol, rooted=False, buried=False)
    below = _with(sk, "pts", (slice(int(sk.start[j]), None), 1), -CALIBRATION_FAIL * tol)
    (alone,) = _limb_plants(ctx, g, sk, j, True, [("sink limb", FREE_LIMB, below)])
    sk = g.skeleton
    free = _free(sk)
    if not len(free):
        return alone
    lows = [float((sk.limb_points(i)[:, 1] - sk.limb_radii(i)).min()) for i in free]
    i = int(free[int(np.argmin(lows))])
    highest = float((sk.limb_points(i)[:, 1] + sk.limb_radii(i)).max())
    item = g.limb(i)
    plants = []
    for lowering in (min(lows) + CALIBRATION_FAIL * tol, highest + CALIBRATION_FAIL * tol):
        pts = np.array(sk.pts)
        pts[sk.start[i]:sk.start[i + 1], 1] -= lowering
        plants.append(Plant(f"sink limb: {item}", item,
                            g.with_skeleton(ctx, dataclasses.replace(sk, pts=pts)),
                            rule=FREE_LIMB))
    return PlantUnit(item, tuple(plants), dummy=alone.dummy)


def _units(ctx: SceneCtx, g: Grown) -> list[PlantUnit]:
    tol = FLOOR_OF_THICKNESS * tube_base(ctx, g.piece)
    if not len(g.skeleton.limb_id):
        return [PlantUnit(g.key, (), not_applicable="no limb", rules=RULES)]
    units = [*_rooted_units(ctx, g, tol), *_buried_units(ctx, g, tol), _free_unit(ctx, g, tol)]
    if g.card and _card_parts(ctx, g):
        units.append(_card_unit(ctx, g, tol))
    elif len(g.skeleton.host) and not g.card:
        units.append(_leaf_unit(ctx, g, tol))
    return units


def _absent(ctx: SceneCtx) -> list[PlantUnit]:
    """A not-applicable unit for the leaf rule or the card rule, when no piece has what it reads."""
    trees = list(grown(ctx, cards=True))
    if not trees:
        return []
    out = []
    if not any(len(g.skeleton.host) and not g.card for g in trees):
        out.append(PlantUnit("leaf rule", (), not_applicable="no piece has leaves of its own",
                             rules=(LEAF,)))
    if not any(g.card and _card_parts(ctx, g) for g in trees):
        out.append(PlantUnit("card rule", (), not_applicable="no piece ships cards", rules=(CARD,)))
    return out


class FloorOrganic:
    name = NAME
    kinds: frozenset[str] = KINDS
    scope = "piece"
    rules = RULES

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return [u for g in grown(ctx, cards=True) for u in _units(ctx, g)] + _absent(ctx)

    def measured(self, ctx: SceneCtx) -> set[str]:
        """The tube and leaf parts of each grown piece: its limbs and its leaves are read. A card
        piece with geometry: the tube parts it ships and its card parts."""
        out: set[str] = set()
        for g in grown(ctx, cards=True):
            if g.card and g.key in ctx.pieces:
                out |= {g.item(n) for n in ctx.pieces[g.key].parts
                        if n in g.skeleton.level_names or n.startswith(CARDS_PREFIX)}
            elif g.card:
                out |= g.limb_parts()
            else:
                out |= g.limb_parts() | g.leaf_parts()
        return out

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return [f for g in grown(ctx, only, cards=True) for f in _findings(ctx, g, only)]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        return coverage(ctx, NAME, judges_cards=True)
