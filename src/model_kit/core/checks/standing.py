"""Check standing, layout standing: a placed piece has something under it, or it is held.

`floaters` asks the same of a part inside a piece: a part with no `on` and no `rests_on` must rest
on the piece's floor. This check asks it one level up, of a placement inside a layout. A placement
with no `on` and no `rests_on` (one hung on a wall is `on` a mount of the wall's piece, and one
set on another has `rests_on`) is free, and must have its lowest point within its own contact
length (`sight.contact_length`) of the layout's floor: the lowest point of any free placement, at
its placed transform. Its `against` names a meant contact and carries nothing, so a placement with
only `against` is free. The item is `<layout> <placement> stands on nothing`, and the finding names
the free placement that sets the floor.

Only free placements set the floor. A held placement hangs from a chain of `on` and `rests_on`
that ends at a free one, so its own height says nothing about the floor: a curtain whose hem dips
below the room's floor does not make the room float. That a held placement is really carried is
measured elsewhere: `clearance` asks that the host in `rests_on` lies under it, and `receiver` that
it seats on the mount in `on`.

A body at rest has no net force on it, so something under it carries its weight; a piece with
nothing under it is in the air. The lowest point is read over the placement's solid parts that are
not cables: a cable runs where it must, and a printed part lies on a body.

Left out, each in a plain line: a placement of a `branching` piece (its roots go into the soil; the
line names the piece), a placement of a rigged piece (a clip moves it, so its rest pose is not
where it stands), and one whose piece has no solid part with triangles. None of them sets the
floor. A placement of an assembly piece the scene has no geometry for is `Unmeasured`, and so is a
free one whose piece declares no `view`: it has no contact length, so it cannot be judged.

A layout whose placements hold each other up in a circle never reaches the floor; `load_layout`
refuses it, so this check never sees one.

Plants, per layout, one unit for each of two kinds, built from the manifest and the geometry alone
and never from the check's own verdict. The first lifts the smallest placement with `rests_on`
after dropping that field; the second lifts the smallest free placement that is not the only one
at the layout's floor. Each is raised until its lowest point is `CALIBRATION_FAIL` times its
contact length over the lowest point of the other free placements, or left where it is when it
already stands higher. A layout with neither has no plant and says so in a plain line; when its
one free placement is the floor itself, the line says that. A resting placement whose piece has no
`view` cannot be lifted, so when that leaves the layout with no plant at all, the line is
`Unmeasured`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection

from model_kit.core import kinds as recipe_kinds
from model_kit.core.checks.floaters import Y
from model_kit.core.checks.pieces import PieceView, measured_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Placement
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx, part_key, piece_key
from model_kit.core.tolerances import CALIBRATION_FAIL

NAME = "standing"
KINDS = frozenset({"assembly"})
PRINCIPLE = ("A body at rest has something under it that carries its weight, so a placed piece "
             "with nothing under it, and not held by a mount, floats.")
SOURCE = (
    "Baraff, 'An Introduction to Physically Based Modeling: Rigid Body Simulation II, "
    "Nonpenetration Constraints', SIGGRAPH '97 Course Notes, https://www.cs.cmu.edu/~baraff/"
    "sigcourse/notesd2.pdf: section 6 (page D32), a body in resting contact on the floor has a "
    "contact force that is its weight, and section 9, Resting Contact (page D50), a block resting "
    "on a table has a force at each contact point that stops it accelerating downward under "
    "gravity (the same notes `bearing` cites for its rule 5). The rule states a consequence of "
    "that, not a sentence of the notes: a placement that is not carried has no contact force "
    "under it, so it falls.")


def _lowest(view: PieceView, p: LayoutPlacement) -> float | None:
    """The lowest y of the placement's solid parts that are not cables, at its placed transform;
    None with no such part."""
    placed = Placement(p.id, p.piece, p.pack, p.position, p.quaternion)
    return min((float(placed.to_world(part.tris.reshape(-1, 3))[:, Y].min())
                for part in view.solids() if not part.bends and len(part.tris)), default=None)


def _floor(layout: Layout, lows: dict[str, float]) -> str | None:
    """The id of the placement that sets the layout's floor: the free one with the lowest point,
    None with no free placement. A held placement hangs from a chain that ends at a free one, so
    its own height says nothing about where the floor is."""
    return min((i for i in lows if _free(layout.placements[i])), key=lows.__getitem__,
               default=None)


def _above(lows: dict[str, float], floor: str, pid: str) -> float:
    """How far the placement's lowest point stands over the lowest point of the floor placement."""
    return lows[pid] - lows[floor]


def _item(layout: Layout, pid: str) -> str:
    return f"{layout.name} {pid} stands on nothing"


def _free(p: LayoutPlacement) -> bool:
    return p.on is None and p.rests_on is None


class _Scan:
    """One scene's layouts: each placement's lowest point and what can be judged or planted."""

    def __init__(self, ctx: SceneCtx) -> None:
        self.ctx = ctx
        self.views = {v.key: v for v in measured_pieces(ctx, KINDS)}

    def view(self, p: LayoutPlacement) -> PieceView | None:
        return self.views.get(piece_key(p.pack, p.piece))

    def lows(self, layout: Layout) -> dict[str, float]:
        """The lowest point of each placement that can set the floor: a piece of an assembly with
        geometry and a solid part, and not rigged."""
        lows: dict[str, float] = {}
        for pid, p in layout.placements.items():
            view = self.view(p)
            if view is not None and recipe_kinds.piece_class(view.piece) != "rigged":
                low = _lowest(view, p)
                if low is not None:
                    lows[pid] = low
        return lows

    def touch(self, layout: Layout, pid: str) -> float | None:
        return self.view(layout.placements[pid]).contact

    def judged(self, layout: Layout, lows: dict[str, float]) -> list[str]:
        """The free placements that have a contact length."""
        return [i for i in lows if _free(layout.placements[i])
                and self.touch(layout, i) is not None]

    def findings(self, only: Collection[str] | None) -> list[Finding]:
        found: list[Finding] = []
        for layout in self.ctx.layouts.values():
            lows = self.lows(layout)
            floor = _floor(layout, lows)
            for pid in self.judged(layout, lows):
                item = _item(layout, pid)
                touch, above = self.touch(layout, pid), _above(lows, floor, pid)
                if (only is None or item in only) and above > touch:
                    p = layout.placements[pid]
                    found.append(Finding(NAME, item, (
                        f"{piece_key(p.pack, p.piece)} has no `on` or `rests_on` and nothing "
                        f"under it: its lowest point is {above:.4f} above the layout's floor, "
                        f"the lowest point of `{floor}` (limit {touch:.4f})")))
        return found

    def measured(self) -> set[str]:
        keys: set[str] = set()
        for layout in self.ctx.layouts.values():
            for pid in self.judged(layout, self.lows(layout)):
                view = self.view(layout.placements[pid])
                keys |= {part_key(view.pack, view.name, p.name) for p in view.solids()
                         if not p.bends and len(p.tris)}
        return keys

    # --- plants ---

    def carriers(self, layout: Layout, lows: dict[str, float]) -> list[str]:
        """The placements a plant lifts, as ids: the smallest that rests on another, then the
        smallest free one that is not the only one at the floor. Each needs a contact length, and
        a free placement besides itself to stand over."""
        free_lows = {i: v for i, v in lows.items() if _free(layout.placements[i])}
        viewed = [i for i in lows if self.touch(layout, i) is not None]
        resting = [i for i in viewed if layout.placements[i].rests_on is not None and free_lows]
        free = [i for i in self.judged(layout, lows)
                if any(j != i and v <= lows[i] for j, v in free_lows.items())]
        return [min(ids, key=lambda i: self.view(layout.placements[i]).size)
                for ids in (resting, free) if ids]

    def units(self) -> list[PlantUnit]:
        units: list[PlantUnit] = []
        for layout in self.ctx.layouts.values():
            lows = self.lows(layout)
            carriers = self.carriers(layout, lows)
            units += [self._lift(layout, lows, pid) for pid in carriers]
            if not carriers:
                units.append(PlantUnit(layout.name, (), self._no_plant(layout, lows)[0]))
        return units

    def _lift(self, layout: Layout, lows: dict[str, float], pid: str) -> PlantUnit:
        """The placement with no `rests_on`, raised until it stands `CALIBRATION_FAIL` contact
        lengths over the lowest of the other free placements (or not moved, when it already
        does)."""
        p = layout.placements[pid]
        others = min(v for i, v in lows.items() if i != pid and _free(layout.placements[i]))
        lift = max(0.0, others + CALIBRATION_FAIL * self.touch(layout, pid) - lows[pid])
        x, y, z = p.position
        moved = dataclasses.replace(p, position=(x, y + lift, z), rests_on=None)
        layout = dataclasses.replace(layout, placements={**layout.placements, pid: moved})
        item = _item(layout, pid)
        ctx = dataclasses.replace(self.ctx, layouts={**self.ctx.layouts, layout.name: layout})
        return PlantUnit(item, (Plant(f"lifted off the floor: {item}", item, ctx),))

    # --- coverage ---

    def coverage(self) -> list[str]:
        if not self.ctx.layouts:
            return [f"{NAME}: not applicable (no layout): nothing to measure"]
        lines: list[str] = []
        for layout in self.ctx.layouts.values():
            lows = self.lows(layout)
            for pid, p in layout.placements.items():
                lines += self._placement_lines(layout, pid, p, lows)
            if not self.carriers(layout, lows):
                why, lost = self._no_plant(layout, lows)
                text = f"{NAME}: {'skipped' if lost else 'not applicable'} ({why}): {layout.name}"
                lines.append(Unmeasured(text) if lost else text)
        return lines

    def _no_plant(self, layout: Layout, lows: dict[str, float]) -> tuple[str, bool]:
        """(why the layout has no plant, whether that leaves the check unproven here). A resting
        placement that no contact length lets us lift does; otherwise there is nothing to plant."""
        unviewed = [i for i, p in layout.placements.items()
                    if i in lows and p.rests_on is not None and self.touch(layout, i) is None]
        free = [i for i in lows if _free(layout.placements[i])]
        if unviewed:
            return (f"no plant can be built: {', '.join(unviewed)} rests on another, but its piece "
                    "declares no view, so it has no contact length"), True
        if len(free) == 1:
            return (f"nothing to plant: `{free[0]}` is the layout's only free placement, so it is "
                    "the floor itself and is not judged"), False
        return "nothing to plant: no placement to lift", False

    def _placement_lines(self, layout: Layout, pid: str, p: LayoutPlacement,
                         lows: dict[str, float]) -> list[str]:
        piece = self.ctx.packs[p.pack].pieces[p.piece]
        where = f"{layout.name} {pid}"
        kind = recipe_kinds.piece_class(piece)
        view = self.view(p)
        if kind == "rigged":
            return [f"{NAME}: not applicable (rigged piece: a clip moves it): {where}"]
        if kind == "branching":
            return []  # `skipped_kinds` names the piece
        if view is None:
            return [Unmeasured(f"{NAME}: skipped (no geometry): {where}")]
        if pid not in lows:
            return [f"{NAME}: not applicable (no solid part): {where}"]
        if _free(p) and view.contact is None:
            return [Unmeasured(f"{NAME}: skipped (the piece declares no view, so it has no "
                               f"contact length): {where}")]
        return []


class Standing:
    name = NAME
    kinds: frozenset[str] = KINDS
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return _Scan(ctx).units()

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return _Scan(ctx).findings(only)

    def measured(self, ctx: SceneCtx) -> set[str]:
        """The solid parts (not cables) with triangles of each placement the check judges."""
        return _Scan(ctx).measured()

    def coverage(self, ctx: SceneCtx) -> list[str]:
        return list(recipe_kinds.skipped_kinds(ctx, NAME, KINDS)) + _Scan(ctx).coverage()
