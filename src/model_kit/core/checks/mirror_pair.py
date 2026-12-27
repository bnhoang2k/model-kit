"""Check mirror-pair: a mirrored clip uses the side-swapped holds of its source.

For a clip with `mirror_of`, every hold and every target of the source clip must have its mirror
on the mirrored clip. The rig's mirror pairs give the swap (`solve.other_side`: `hand.R` to
`hand.L`; a name in no pair, such as a prop, is its own).

- **Holds.** Source hold `i` maps to a hold of the mirrored clip with the swapped `who`, the same
  `when`, and on the same placement a hold of the piece that is the source hold's mirror. For a
  hold of side `R` or `L` that is a hold of the other side whose point lies within the piece's
  contact length (`sight.contact_length`) of the source point reflected through the use
  station's centre plane. A piece with no `view` has no contact length, so the hold of a side is
  `Unmeasured` (a `both` hold needs none). A `both` hold maps to itself: the same hold, with the
  swapped
  `who`. Item `<mirrored> mirror-of <source> holds[<i>]`.
- **Targets.** Source target `j` maps to a mirrored target at the same key, on the mirrored chain and
  with the mirrored `tool`, that aims at the mirrored place. The mirrored tool is a prop that the
  mirrored clip carries on the mirrored bone, whatever its id, so each hand may have its own (a stick
  per hand); where that bone carries the source tool's piece too, it is that one. A target aims at its ref's point plus
  its offset, read in the piece's own frame. The mirrored one is on the same placement and lies
  within the piece's contact length of the source's aim reflected through the use station's centre
  plane (the station of the hold or the seat; for a mount or a use, the piece's only one). A `both`
  hold, a seat, a mount and a use name no side, so each is also its own mirror, as in the hold rule:
  the same one with the offset reflected is right too (a lever that stands to one side is worked by
  either hand). So where a piece has a pair of them (the two seats of a bench), an arm that should aim
  at the other one and aims at the same one is not found. A target
  on `rig:<bone>` maps to the mirrored bone. Item `<mirrored> mirror-of <source> targets[<j>]`. Its aim
  is `Unmeasured` where no mirror can be read: a piece with no `view` (it has no contact length) or
  with several stations and none named, a carried prop, and a bone with an offset, whose frame the
  rig's mirror map does not give. The key, the chain, the tool and the ref's piece are still judged.

A scene with a rigged clip, rigs that all have a mirror map and no clip that mirrors another prints
one not-applicable line, so a body with a mirror map and no
mirrored clip is not a silent pass.

A rig with no `mirror` has no left and right to swap: the check prints
`not applicable (the rig has no mirror map)` for it, and measures no clip on it.

Only the source's holds and targets are mapped; a mirrored clip may hold more. The plants are one
unit per item, built from the clips alone (never from which hold or target the check matches):
each drops one swap on every hold (or every target) of a copy of the mirrored clip. For a hold:
the `who` is left unswapped, the hold is left unswapped, the `when` becomes one inside the clip's
frames that no hold of the two clips has, and last the mirrored clip loses its holds. For a target:
the chain is left unswapped, and the keys move past every key of the two clips. A target whose aim
can be read has a second unit: every ref is the source's own, unmirrored, and, for an aim on the
centre plane, every offset is moved to one side, then to the other, by `CALIBRATION_FAIL` contact
lengths. The gate tries
them in order and stops the run when the check catches none.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterator

import numpy as np

from model_kit.core.checks.entries import Entry, unit
from model_kit.core.checks.sides import OTHER, right_of, use_of
from model_kit.core.errors import ManifestError
from model_kit.core.manifest import (
    Anchor,
    Clip,
    ClipHold,
    MirrorSpec,
    Target,
    Use,
    Window,
    anchor,
)
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx, piece_key, rig_spec
from model_kit.core.sight import contact_length
from model_kit.core.solve import other_side
from model_kit.core.tolerances import CALIBRATION_FAIL

NAME = "mirror-pair"
HOLD, TARGET, AIM = "hold", "target", "target aim"  # its rules


def _with_clip(ctx: SceneCtx, clip: Clip) -> SceneCtx:
    return dataclasses.replace(ctx, clips={**ctx.clips, clip.name: clip})


def _hold_of(ctx: SceneCtx, source: Clip, i: int, item: str):
    """The source hold `i`'s anchor, which must name a hold."""
    found = anchor(ctx.packs, source.holds[i].ref, clip=source)
    if found.kind != "hold":
        raise ManifestError(f"{item}: {source.holds[i].ref} names a {found.kind}, not a hold")
    return found


def _reach_of(ctx: SceneCtx, source: Clip, i: int) -> float | None:
    """How far a mirrored hold's point may sit from the reflected source point: the contact length
    of the source hold's piece, None when the piece declares no view."""
    found = anchor(ctx.packs, source.holds[i].ref, clip=source)
    return contact_length(found.piece, ctx.packs[source.holds[i].ref.pack].units_per_metre)


def _unread(ctx: SceneCtx, source: Clip, i: int, item: str) -> str | None:
    """Why source hold `i` cannot be judged, or None when it can. A hold of a side needs the
    piece's contact length; a `both` hold needs none."""
    if _hold_of(ctx, source, i, item).item.side != "both" and _reach_of(ctx, source, i) is None:
        return "the piece declares no view, so it has no contact length"
    return None


def _flipped(step, use: Use, item: str) -> np.ndarray:
    """An offset with its part along the user's right turned round."""
    right = right_of(use, item)
    step = np.asarray(step, dtype=float)
    return step - 2.0 * float(step @ right) * right


def _reflected(point, use: Use, item: str) -> np.ndarray:
    """A point of a piece on the other side of its use station's centre plane."""
    middle = np.asarray(use.point, dtype=float)
    return middle + _flipped(np.asarray(point, dtype=float) - middle, use, item)


def _hold_entry(ctx: SceneCtx, source: Clip, mirrored: Clip, i: int, mirror, item: str
                ) -> Entry | str:
    """The hold's entry, or why it cannot be read (`_unread`)."""
    if (why := _unread(ctx, source, i, item)) is not None:
        return why
    src = source.holds[i]
    found = _hold_of(ctx, source, i, item)
    spot = found.item
    use = use_of(found.piece, spot.use, item)
    if spot.side == "both":
        partners = [spot.id]
    else:
        reflected = _reflected(spot.point, use, item)
        tol = _reach_of(ctx, source, i)
        partners = [h.id for h in found.piece.holds if h.side == OTHER[spot.side]
                    and float(np.linalg.norm(np.asarray(h.point, dtype=float) - reflected)) <= tol]
    who = other_side(src.who, mirror)

    def matches(h: ClipHold) -> bool:
        return (h.who == who and h.when == src.when and h.ref.pack == src.ref.pack
                and h.ref.piece == src.ref.piece and h.ref.id in partners)

    hits = [k for k, h in enumerate(mirrored.holds) if matches(h)]
    if partners:
        detail = (f"no hold of {mirrored.name} has who {who!r}, when {[list(w) for w in src.when]}"
                  f" and a ref on {src.ref.pack}:{src.ref.piece} naming {sorted(partners)}")
    else:
        detail = (f"{src.ref.pack}:{found.piece.name} has no hold of side {OTHER[spot.side]} "
                  f"within reach of {src.ref}'s point reflected through station {use.id!r}")

    return Entry(item, bool(hits), detail, HOLD)


@dataclasses.dataclass(frozen=True)
class _Plane:
    """What the aim of a target on a piece is mirrored by."""

    found: Anchor
    use: Use  # the station whose centre plane is the mirror
    reach: float  # how far a mirrored aim may lie from the reflected one: the contact length


def _plane(ctx: SceneCtx, source: Clip, target: Target, item: str) -> _Plane | str | None:
    """The mirror of a source target's aim, why it has none, or None for a bone."""
    if target.ref.is_bone:
        return None
    found = anchor(ctx.packs, target.ref, clip=source)
    if found.placed_by.startswith("prop:"):
        return "its ref is on a carried prop, whose pose the clip gives"
    if found.kind in ("hold", "seat"):
        use = use_of(found.piece, found.item.use, item)
    elif len(found.piece.uses) == 1:
        use = found.piece.uses[0]
    else:
        return f"the piece has {len(found.piece.uses)} use stations and the ref names none"
    reach = contact_length(found.piece, ctx.packs[target.ref.pack].units_per_metre)
    if reach is None:
        return "the piece declares no view, so it has no contact length"
    return _Plane(found, use, reach)


def _aims(plane: _Plane, offset, item: str) -> list[np.ndarray]:
    """The places that mirror a source target's aim."""
    spot = plane.found.item
    across = _reflected(np.add(spot.point, offset), plane.use, item)
    if plane.found.kind == "hold" and spot.side != "both":
        return [across]
    return [across, np.add(spot.point, _flipped(offset, plane.use, item))]


def _tools(source: Clip, mirrored: Clip, tool: str | None, mirror: MirrorSpec, item: str
           ) -> tuple[str | None, ...]:
    """The tools a mirrored target may have for the source's `tool`."""
    if tool is None:
        return (None,)
    prop = source.props.get(tool)
    if prop is None:
        raise ManifestError(f"{item}: tool {tool!r} names no prop of {source.name}")
    bone = other_side(prop.bone, mirror)
    held = [p for p in mirrored.props.values() if p.bone == bone]
    same = [p for p in held if (p.pack, p.piece) == (prop.pack, prop.piece)]
    return tuple(p.id for p in same or held)


def _aim_unread(ctx: SceneCtx, source: Clip, mirrored: Clip, target: Target, mirror: MirrorSpec,
                item: str) -> str | None:
    """Why the aim of a source target cannot be judged, or None when it can."""
    plane = _plane(ctx, source, target, item)
    if plane is None:
        partners = [t for t in mirrored.targets if t.key == target.key
                    and t.chain == other_side(target.chain, mirror)]
        moved = any(any(t.offset) for t in (target, *partners))
        return "a bone's own frame has no mirror in the rig's map" if moved else None
    return plane if isinstance(plane, str) else None


def _target_entry(ctx: SceneCtx, source: Clip, mirrored: Clip, j: int, mirror: MirrorSpec, item: str
                  ) -> Entry:
    src = source.targets[j]
    chain, tools = other_side(src.chain, mirror), _tools(source, mirrored, src.tool, mirror, item)
    there = [t for t in mirrored.targets if t.key == src.key and t.chain == chain]
    if not there:
        return Entry(item, False, f"{mirrored.name} has no target at key {src.key} on chain {chain!r} "
                                  f"(the mirror of {src.chain!r})", TARGET)
    if not (there := [t for t in there if t.tool in tools]):
        want = ("no tool" if src.tool is None else
                " or ".join(map(repr, tools)) or "a prop on the mirrored bone, and the clip has none")
        return Entry(item, False, f"{mirrored.name}'s target at key {src.key} on chain {chain!r} has "
                                  f"not the mirror of the tool {src.tool!r} ({want})", TARGET)
    if src.ref.is_bone:
        bone = other_side(src.ref.id, mirror)
        return Entry(item, any(t.ref.is_bone and t.ref.id == bone for t in there),
                     f"{mirrored.name}'s target at key {src.key} on chain {chain!r} is on "
                     f"{there[0].ref}, not on bone {bone!r}", AIM)
    there = [t for t in there if (t.ref.pack, t.ref.piece) == (src.ref.pack, src.ref.piece)]
    if not there:
        return Entry(item, False, f"{mirrored.name}'s target at key {src.key} on chain {chain!r} is not "
                                  f"on {src.ref.pack}:{src.ref.piece}", AIM)
    plane = _plane(ctx, source, src, item)
    if not isinstance(plane, _Plane):
        return Entry(item, True, "", AIM)  # the coverage says why its aim is not judged
    wanted = _aims(plane, src.offset, item)
    off = min(float(np.linalg.norm(np.add(
        anchor(ctx.packs, t.ref, clip=mirrored).item.point, t.offset) - want))
              for t in there for want in wanted)
    return Entry(item, off <= plane.reach, (
        f"{mirrored.name}'s target at key {src.key} on chain {chain!r} aims {off:.4g} from "
        f"{src.ref}'s aim reflected through station {plane.use.id!r} (limit {plane.reach:.4g})"), AIM)


def _mirrored(ctx: SceneCtx) -> Iterator[tuple[Clip, Clip, MirrorSpec, str]]:
    """Each clip with `mirror_of` whose rig has a mirror map: it, its source, the map and the
    head of its items."""
    for mirrored in ctx.clips.values():
        if mirrored.mirror_of is None:
            continue
        source = ctx.clips.get(mirrored.mirror_of)
        if source is None:
            raise ManifestError(f"clip {mirrored.name!r}: mirror_of names no clip "
                                f"{mirrored.mirror_of!r}")
        mirror = rig_spec(ctx, mirrored.name).mirror
        if mirror is None:
            continue
        yield mirrored, source, mirror, f"{mirrored.name} mirror-of {source.name}"


def _entries(ctx: SceneCtx, only: Collection[str] | None) -> Iterator[Entry]:
    for mirrored, source, mirror, head in _mirrored(ctx):
        for i in range(len(source.holds)):
            if only is None or f"{head} holds[{i}]" in only:
                entry = _hold_entry(ctx, source, mirrored, i, mirror, f"{head} holds[{i}]")
                if isinstance(entry, Entry):
                    yield entry
        for j in range(len(source.targets)):
            if only is None or f"{head} targets[{j}]" in only:
                yield _target_entry(ctx, source, mirrored, j, mirror, f"{head} targets[{j}]")


# --- plants -----------------------------------------------------------------------------------


def _past(*spans: tuple[float, float]) -> float:
    """A shift that takes every span clear of where the spans were: the length they cover, and
    one more."""
    return max(b for _, b in spans) - min(a for a, _ in spans) + 1.0


def _free_when(frames: tuple[int, int], used: list[tuple[Window, ...]]) -> tuple[Window, ...]:
    """A `when` of one instant inside `frames` that is not in `used`. Of one more instant than
    there are used ones, at least one is free."""
    start, end = frames
    count = len(used) + 1
    instants = (start + (end - start) * k / count for k in range(count))
    return next(when for t in instants if (when := ((t, t),)) not in used)


def _hold_units(ctx: SceneCtx, source: Clip, mirrored: Clip, head: str) -> Iterator[PlantUnit]:
    """Per source hold, copies of the mirrored clip with a swap dropped on every one of its holds,
    so whichever hold the check matches is broken."""
    def edit(change) -> SceneCtx:
        holds = tuple(dataclasses.replace(h, **change(h)) for h in mirrored.holds)
        return _with_clip(ctx, dataclasses.replace(mirrored, holds=holds))

    free = _free_when(mirrored.frames, [h.when for h in (*source.holds, *mirrored.holds)])
    for i, src in enumerate(source.holds):
        if _unread(ctx, source, i, f"{head} holds[{i}]") is not None:
            continue  # no contact length: the coverage line says so
        yield unit(f"{head} holds[{i}]", [
            ("unswapped who", edit(lambda h, src=src: {"who": src.who})),
            ("unswapped hold", edit(lambda h, src=src: {"ref": src.ref})),
            ("other when", edit(lambda h: {"when": free})),
            ("no holds", _with_clip(ctx, dataclasses.replace(mirrored, holds=())))],
                   rule=HOLD)


def _target_units(ctx: SceneCtx, source: Clip, mirrored: Clip, head: str
                  ) -> Iterator[PlantUnit]:
    def edit(change) -> SceneCtx:
        targets = tuple(dataclasses.replace(t, **change(t)) for t in mirrored.targets)
        return _with_clip(ctx, dataclasses.replace(mirrored, targets=targets))

    keys = [t.key for t in (*source.targets, *mirrored.targets)]
    by = int(_past(*[(k, k) for k in keys])) if keys else 0
    for j, src in enumerate(source.targets):
        yield unit(f"{head} targets[{j}]", [
            ("unswapped chain", edit(lambda t, src=src: {"chain": src.chain})),
            ("moved key", edit(lambda t: {"key": t.key + by}))], rule=TARGET)
        plane = _plane(ctx, source, src, f"{head} targets[{j}]")
        if not isinstance(plane, _Plane):
            continue
        aside = CALIBRATION_FAIL * plane.reach * right_of(plane.use, head)
        yield unit(f"{head} targets[{j}]", [
            ("unmirrored aim", edit(lambda t, src=src: {"ref": src.ref, "offset": src.offset})),
            *((f"aim moved to the {side}", edit(lambda t, to=to: {
                "offset": tuple((np.asarray(t.offset, dtype=float) + to).tolist())}))
              for side, to in (("right", aside), ("left", -aside)))], rule=AIM)


def _units(ctx: SceneCtx) -> Iterator[PlantUnit]:
    for mirrored, source, _, head in _mirrored(ctx):
        holds = list(_hold_units(ctx, source, mirrored, head))
        targets = list(_target_units(ctx, source, mirrored, head))
        yield from (*holds, *targets)
        if not holds:
            yield PlantUnit(f"{head} holds", (), rules=(HOLD,), not_applicable=(
                "no hold of the source can be judged" if source.holds else "the source has no hold"))
        if not targets:
            yield PlantUnit(f"{head} targets", (), rules=(TARGET, AIM),
                            not_applicable="the source has no key target")
        elif not any(u.rule == AIM for u in targets):
            yield PlantUnit(f"{head} targets", (), rules=(AIM,), not_applicable=(
                "no target of the source has an aim that a mirror can be read for"))


def _findings(ctx: SceneCtx, only: Collection[str] | None) -> list[Finding]:
    return [Finding(NAME, e.item, e.detail, e.rule) for e in _entries(ctx, only) if not e.ok]


def _not_applicable(ctx: SceneCtx) -> Iterator[str]:
    """One line for each rigged piece in the scene that has no mirror map. A body with no sides
    is fine by design."""
    for pack_name, pack in sorted(ctx.packs.items()):
        for piece in pack.pieces.values():
            if piece.rig is not None and piece.rig.mirror is None:
                yield (f"{NAME}: not applicable (the rig has no mirror map): "
                       f"{piece_key(pack_name, piece.name)}")


class MirrorPair:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a clip check: it measures no piece's recipe
    reads = "clips"
    rules = (HOLD, TARGET, AIM)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return list(_units(ctx))

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return _findings(ctx, only)

    def coverage(self, ctx: SceneCtx) -> list[str]:
        no_map = list(_not_applicable(ctx))
        rigged = any(name in ctx.rig_of_clip for name in ctx.clips)
        # Say it once: a rig with no mirror map already explains why nothing is mirrored.
        none = [f"{NAME}: not applicable (no clip has mirror_of): {ctx.folder or 'the scene'}"
                ] if rigged and not no_map and not any(
                    c.mirror_of for c in ctx.clips.values()) else []
        unread = [Unmeasured(f"{NAME}: skipped ({why}): {head} holds[{i}]")
                  for mirrored, source, mirror, head in _mirrored(ctx)
                  for i in range(len(source.holds))
                  if isinstance(why := _hold_entry(ctx, source, mirrored, i, mirror,
                                                   f"{head} holds[{i}]"), str)]
        unread += [Unmeasured(f"{NAME}: skipped (where the target aims: {why}): {head} targets[{j}]")
                   for mirrored, source, mirror, head in _mirrored(ctx)
                   for j, src in enumerate(source.targets)
                   if (why := _aim_unread(ctx, source, mirrored, src, mirror,
                                          f"{head} targets[{j}]")) is not None]
        return [*no_map, *none, *unread]
