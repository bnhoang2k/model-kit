"""Check pattern-blank: a pattern picture that holds one value draws nothing.

A patterned material carries up to three pictures in a `.glb` (`base`, `roughness`, `normal`). A
build tool can write a picture that holds one value without any error: Blender's Bump node
defaults its distance to 0.001, and a normal map baked from it is flat. The scene folder keeps the
statistics of each 8-bit PNG (`core.pictures`); a picture is blank when every channel its role
reads spans at most one stored code (`core.pictures.blank`). A roughness picture is read by its
green channel only, because the exporter rewrites red and blue.

One item per picture: `picture <where> <name> <role> blank`. Two primitives of a node that carry
one key are each judged; the item is reported once if any is blank. `<where>` is `<pack>:<piece> <part>`
for the pack's file and `bake <placement>/<part>` for the baked layout file; `<name>` is the
material's key (`extras["material"]`), never the file's own name. The pictures of a keyed material
are read whether or not the pack's part declares a pattern for it. The two files are walked as
`material-export` walks them (`checks.material_spots`): a material is found by key among a node's
primitives, and a placement id that two layouts give to different pieces is `Unmeasured`.

`Unmeasured` too: a picture with no statistics (it is not an 8-bit PNG; it says so even when a
sibling primitive's picture is found blank), and a primitive that
carries a picture but no key, which has no name to report it under. A scene whose files carry no
picture has no finding, no plant and no coverage line.

The plant is built from the tables alone, never from the check's own verdict: one unit per file,
at the first picture that has statistics and spans more than one code, with that picture's `lo`
and `hi` replaced by one code.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection
from dataclasses import dataclass

from model_kit.core.checks.entries import unit
from model_kit.core.checks.material_spots import Spot, material_spots, put_entries, remade
from model_kit.core.glb import PICTURE_ROLES, GlbMaterial, GlbPicture
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.pictures import PictureStats, blank
from model_kit.core.scene import SceneCtx

NAME = "pattern-blank"
PRINCIPLE = ("A picture that holds one value draws nothing, and a build tool can write one "
             "without an error.")
SOURCE = ("measured in Blender 5.2.2: a new Bump node's Distance input reads 0.001 "
          "(`nodes.new('ShaderNodeBump').inputs['Distance'].default_value`), so a height written "
          "in metres is scaled by 0.001 (not measured: that a normal map baked through it is "
          "flat) ; "
          "Blender 5.2 manual, Bump node (it describes the node, not the default): "
          "https://docs.blender.org/manual/en/5.2/render/shader_nodes/displacement/bump.html")

FILES = ("pack", "bake")  # the two files a part's materials are read in


@dataclass(frozen=True, eq=False)
class Picture:
    """One picture of a keyed material, in one file, with the statistics the table holds."""

    spot: Spot
    role: str
    picture: GlbPicture

    @property
    def stats(self) -> PictureStats | None:
        return self.picture.stats

    @property
    def words(self) -> str:
        return f"{self.spot.where} {self.spot.name} {self.role}"

    @property
    def item(self) -> str:
        return f"picture {self.words} blank"


def _file(spot: Spot) -> str:
    return "baked layout file" if spot.file == "bake" else "packed file"


def _pictures(ctx: SceneCtx) -> tuple[list[Picture], list[Unmeasured]]:
    """Every picture of a keyed material a part names (one for each primitive that carries the
    key), and a coverage line for each file the walk could not read, for each primitive with a
    picture and no key, and for each item with a picture that has no statistics."""
    spots, notes = material_spots(ctx, NAME)
    found: list[Picture] = []
    unkeyed: dict[tuple[str, str], str] = {}
    for spot in spots:
        for m in spot.carried:
            found += [Picture(spot, role, picture) for role in PICTURE_ROLES
                      if (picture := m.picture(role)) is not None]
        for m in spot.entries:
            if m is not None and m.key is None and m.pictures:
                unkeyed.setdefault((spot.file, spot.node), (
                    f"{NAME}: skipped (a material of node {spot.node!r} in the {_file(spot)} "
                    "carries a picture and no key, so it has no name to report under)"))
    notes = notes + [Unmeasured(line) for line in unkeyed.values()]
    unread = {p.item: p for p in found if p.stats is None}
    notes += [Unmeasured(f"{NAME}: skipped (picture {p.words} in the {_file(p.spot)} has no "
                         "statistics: it is not an 8-bit PNG)") for p in unread.values()]
    return found, notes


def _blank_pictures(pictures: list[Picture]) -> list[tuple[str, str]]:
    """One finding per item: the first picture of it that is blank. Every primitive that carries
    the key is judged."""
    found: dict[str, str] = {}
    for p in pictures:
        if p.stats is not None and blank(p.stats):
            found.setdefault(p.item, (
                f"the {_file(p.spot)} holds a {p.role} picture of {p.spot.name!r} whose channels "
                f"span at most one code (lowest {p.stats.lo}, highest {p.stats.hi}): it draws "
                "nothing"))
    return list(found.items())


def _one_code(stats: PictureStats) -> PictureStats:
    """The statistics of a picture that holds one code in every channel."""
    code = stats.lo[0]
    return dataclasses.replace(stats, lo=(code,) * len(stats.lo), hi=(code,) * len(stats.hi))


def _flatten(role: str):
    def change(m: GlbMaterial) -> GlbMaterial:
        p = m.picture(role)
        if p is None or p.stats is None:
            return m
        return m.with_picture(role, dataclasses.replace(p, stats=_one_code(p.stats)))
    return change


def _drawn(stats: PictureStats | None) -> bool:
    """The picture spans more than one code in some channel: it can be flattened."""
    return stats is not None and any(a != b for a, b in zip(stats.lo, stats.hi, strict=True))


class PatternBlank:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a scene check: it measures no piece's recipe
    reads = "materials"
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        pictures, _notes = _pictures(ctx)
        units = []
        for file in FILES:
            here = [p for p in pictures if p.spot.file == file]
            if not here:
                continue
            target = next((p for p in here if _drawn(p.stats)), None)
            if target is None:
                units.append(PlantUnit(
                    f"picture {file} blank", (),
                    not_applicable=("no picture of the file has statistics and spans more than "
                                    f"one code ({_file(here[0].spot)})")))
                continue
            spot = target.spot
            flat = put_entries(ctx, spot, remade(spot, _flatten(target.role)))
            units.append(unit(target.item, [("the picture holds one code", flat)]))
        if not units and ctx.materials:
            return [PlantUnit(ctx.folder or "the scene", (), not_applicable=(
                "no keyed material carries a picture"))]
        return units

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        pictures, _notes = _pictures(ctx)
        return [Finding(NAME, item, detail) for item, detail in _blank_pictures(pictures)
                if only is None or item in only]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        _, notes = _pictures(ctx)
        return list(notes)
