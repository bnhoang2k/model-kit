"""Check bake-files: `bake.json` and the pictures on disk agree.

A bake (`core.bake_data`) is a record, `bake.json`, and the files it describes. Each layer in the
record names its picture, and each reflection point in the record names one picture per layer
(`reflect-<point>-<layer>.exr`). Nine rules, each with items of its own:

- **missing** `bake <layer> missing`. The record lists the layer's picture, and the folder does
  not hold it. A reader that opens the picture finds nothing.
- **extra** `bake <picture> extra`. The folder holds a picture that no layer lists: a left-over
  of an earlier bake, or a layer dropped from the record. A reader that trusts the folder reads
  light that no layer made.
- **size** `bake <layer> size`. The picture on disk is not `size` x `size` pixels, as the record
  says. Every lightmap UV is a fraction of the picture, so a picture of another size is read at
  the wrong texels. A layer whose picture is not on disk is `missing`, not `size`.

- **reflection missing** `bake reflection <point> <layer> missing`. The record lists the
  reflection picture and the folder does not hold it.
- **reflection size** `bake reflection <point> <layer> size`. The picture on disk is not `size`
  wide and `size // 2` high, as the point's record says (an all-round picture is twice as wide as
  high). A picture not on disk is `missing`, not `size`. A reflection picture no point lists is
  `extra`, as a layer picture is.

- **not finite** `bake <layer> not finite` and `bake reflection <point> <layer> not finite`. A pixel
  of the picture is infinite or not a number. Every comparison with such a number is false (IEEE
  754), so a check that asks "is this step over its line" passes it unread.

- **noise** `bake <layer> noise <placement> missing`. A placement a camera sees, and the bake does
  not leave live, has no `noise` entry in the layer. The seam and density checks read that entry;
  with none they cannot judge the placement, so the record is incomplete. A placement is seen when
  a part of it (not listed `unseen`) has a texel centre of the doubled grid (2 x `size`, the grid
  the bake measures noise on) inside a lightmap triangle; a smaller one gets no entry. A placement
  whose every such part the record names in `left_out` is measured over no texel, so it gets no
  entry either, and none is expected; a placement missing its entry for any other reason fails.
  An entry that is not a finite number counts as missing.
- **error** `bake <layer> error <placement> missing`. The same for the layer's `error`, which the
  density check compares with the noise: with none, or none finite, it would judge nothing.

- **left out** `bake left_out <part>`. The record's `left_out` names a part whose texels the bake
  left out of its placement's `noise` and `error`, because no pixel of it shows its light map. The
  seam and density checks trust that list: a part named there wrongly loses its density reading
  in silence (a fault on it is no longer measured). So each named part must be one the baked .glb
  holds and whose every material there has a diffuse share of exactly 0 (`bake_data.no_light_map`,
  the same rule the bake reads: glTF 2.0 Appendix B.3.5 and `KHR_materials_transmission`). A part
  the .glb lacks, one no camera sees, or one with a material that shows the light map fails. A
  record with no `left_out` (an older bake) names none.

A scene with no bake has nothing to compare: no finding, no plant and no coverage line. The
plants are one unit per rule, built from the record alone: the first listed picture taken out of
`files`, a picture no layer lists put into `files`, and (when a layer's picture is loaded) the
first loaded picture cut one pixel short on each side, and the first layer's noise entry for the
first seen placement taken out, and the first seen part (sorted) that shows its light map and is
not already left out named in `left_out`. When the record has reflections, three more: the first listed
reflection picture taken out of `files`, a `reflect-*.exr` no point lists put into `files`, and the
first loaded reflection picture cut one pixel short on each side. A picture's first pixel made not
a number, and the first seen placement's error entry taken out, are two more. A rule with nothing in the record
to plant on (no reflections, no loaded picture, no seen placement,
no part that shows its light map) is not applicable, and a line
says why.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection

import numpy as np

from model_kit.core import memo
from model_kit.core.bake_data import BakeData, any_texel, no_light_map
from model_kit.core.checks.entries import unit
from model_kit.core.metagate import Finding, PlantUnit
from model_kit.core.scene import SceneCtx

NAME = "bake-files"
MISSING, EXTRA, SIZE = "missing", "extra", "size"
NOT_FINITE, NOISE, ERROR, LEFT_OUT = "not finite", "noise", "error", "left out"
REFLECTION_MISSING, REFLECTION_SIZE = "reflection missing", "reflection size"
PRINCIPLE = ("A record and the files it describes must agree, or a reader trusts a picture "
             "that is not the one the record names.")
SOURCE = ("The files are what `model-kit bake` writes (a design of this kit). Pictures: "
          "https://openexr.com/en/latest/OpenEXRFileLayout.html. Parts left out: a diffuse share "
          "of 0 by glTF 2.0 Appendix B.3.5 and KHR_materials_transmission "
          "(core/bake_data.py, diffuse_free).")
PLANTED_REASON = "Planted metal 1"  # the reason the left-out plant records for a matt part
STRAY = "unlisted.exr"  # the name the extra-picture plant uses, when no real file has it
STRAY_REFLECTION = "reflect-unlisted-unlisted.exr"  # the same, for a reflection picture


def _missing(bake: BakeData) -> list[tuple[str, str]]:
    return [(layer, one.picture) for layer, one in bake.layers.items()
            if one.picture not in bake.files]


def _extra(bake: BakeData) -> list[str]:
    listed = {one.picture for one in bake.layers.values()}
    listed |= {name for point in bake.reflections.values() for name in point.pictures.values()}
    return sorted(bake.files - listed)


def _reflection_missing(bake: BakeData) -> list[tuple[str, str, str]]:
    """(point, layer, file) for each listed reflection picture the folder does not hold."""
    return [(point, layer, name) for point, one in bake.reflections.items()
            for layer, name in one.pictures.items() if name not in bake.files]


def _reflection_resized(bake: BakeData) -> list[tuple[str, str, tuple[int, int]]]:
    """(point, layer, (H, W)) for each loaded reflection picture that is not `size // 2` high and
    `size` wide."""
    return [(point, layer, (int(px.shape[0]), int(px.shape[1])))
            for point, one in bake.reflections.items()
            for layer, px in one.pixels.items()
            if px is not None and px.shape[:2] != (one.size // 2, one.size)]


def _resized(bake: BakeData) -> list[tuple[str, tuple[int, int]]]:
    """The layers whose loaded picture is not `size` x `size`, with the picture's (H, W)."""
    return [(layer, (int(one.pixels.shape[0]), int(one.pixels.shape[1])))
            for layer, one in bake.layers.items()
            if one.pixels is not None and one.pixels.shape[:2] != (bake.size, bake.size)]


_AN = {"noise": "a noise", "error": "an error"}


def _seen_parts(bake: BakeData) -> list[str]:
    """The parts (sorted) the bake measures noise on: not `unseen`, with a texel centre of the
    doubled grid (2 x `size`, where the bake measures noise) strictly inside a triangle of area. A
    seen triangle smaller than half a shipped texel can hold none. A plant never changes `uv`,
    `unseen` or `size`, so one gate run works this out once (`core.memo`)."""
    return list(memo.cached(
        "bake-files-seen", (id(bake.uv), id(bake.unseen), bake.size),
        lambda: sorted(part for part, uv in bake.uv.items()
                       if part not in bake.unseen and any_texel(uv, 2 * bake.size)),
        hold=(bake.uv, bake.unseen)))


def _seen(bake: BakeData) -> list[str]:
    """The placements (sorted) the bake records a noise for: a placement with a seen part
    (`_seen_parts`) that the record does not name in `left_out`. A placement whose every seen part
    is left out is measured over no texel, so it gets no entry."""
    left = bake.left_out or {}
    return sorted({part.rsplit("/", 1)[0] for part in _seen_parts(bake) if part not in left})


def _unrecorded(bake: BakeData, what: str) -> list[tuple[str, str]]:
    """(layer, placement) for each seen placement with no finite entry in a layer's `what`, its
    `noise` or its `error`."""
    seen = _seen(bake)
    return [(layer, p) for layer, one in bake.layers.items() for p in seen
            if not math.isfinite(getattr(one, what).get(p, math.nan))]


def _not_finite(bake: BakeData) -> list[tuple[str, str, int]]:
    """(item, picture, pixels) for each loaded picture with a pixel that is not a finite number."""
    shown = [(f"bake {layer} not finite", one.picture, one.pixels)
             for layer, one in bake.layers.items()]
    shown += [(f"bake reflection {point} {layer} not finite", one.pictures[layer], pixels)
              for point, one in bake.reflections.items() for layer, pixels in one.pixels.items()]
    counted = [(item, picture, int((~np.isfinite(pixels)).any(axis=2).sum()))
               for item, picture, pixels in shown if pixels is not None]
    return [row for row in counted if row[2]]


def _wrongly_left_out(bake: BakeData) -> list[tuple[str, str]]:
    """(part, what is wrong) for each part `left_out` names that is not one the baked .glb shows as
    dark (`no_light_map`): the .glb lacks it, no camera sees it, or a material on it shows the
    light map."""
    dark = no_light_map(bake)
    out = []
    for part in sorted(bake.left_out or {}):
        if part in dark:
            continue
        if part not in bake.gltf_materials:
            out.append((part, "the baked .glb holds no such part"))
        elif part not in bake.uv:
            out.append((part, "no camera sees it, so it has no light map to leave out"))
        else:
            names = ", ".join((m or {}).get("name", "") or "no material"
                              for m in bake.gltf_materials[part])
            why = (f"not every material on it in the baked .glb ({names}) has a diffuse share "
                   "of exactly 0, so it shows its light map")
            out.append((part, why))
    return out


def _left_out_plant(ctx: SceneCtx) -> PlantUnit:
    """The first seen part (sorted) that shows its light map and is not left out, named in
    `left_out`: a stale or wrong record. Not applicable when every seen part is dark or left out."""
    bake = ctx.bake
    left = bake.left_out or {}
    dark = no_light_map(bake)
    shown = [p for p in _seen_parts(bake) if p not in dark and p not in left]
    if not shown:
        return PlantUnit("bake left_out", (), not_applicable=(
            "every seen part shows no light map or is already left out, so no part that shows "
            "it can be named in left_out"), rules=(LEFT_OUT,))
    wrong = dataclasses.replace(bake, left_out={**left, shown[0]: PLANTED_REASON})
    return unit(f"bake left_out {shown[0]}", [
        ("a part that shows its light map is named in left_out",
         dataclasses.replace(ctx, bake=wrong))], rule=LEFT_OUT)


def _cut(ctx: SceneCtx, layer: str) -> SceneCtx:
    one = ctx.bake.layers[layer]
    layers = {**ctx.bake.layers,
              layer: dataclasses.replace(one, pixels=one.pixels[:-1, :-1])}
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=layers))


def _nan_pixel(ctx: SceneCtx, layer: str) -> SceneCtx:
    one = ctx.bake.layers[layer]
    pixels = one.pixels.copy()
    pixels[0, 0] = np.nan
    layers = {**ctx.bake.layers, layer: dataclasses.replace(one, pixels=pixels)}
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=layers))


def _cut_reflection(ctx: SceneCtx, point: str, layer: str) -> SceneCtx:
    one = ctx.bake.reflections[point]
    pixels = {**one.pixels, layer: one.pixels[layer][:-1, :-1]}
    reflections = {**ctx.bake.reflections, point: dataclasses.replace(one, pixels=pixels)}
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, reflections=reflections))


def _without(ctx: SceneCtx, picture: str) -> SceneCtx:
    bake = dataclasses.replace(ctx.bake, files=ctx.bake.files - {picture})
    return dataclasses.replace(ctx, bake=bake)


def _with(ctx: SceneCtx, picture: str) -> SceneCtx:
    bake = dataclasses.replace(ctx.bake, files=ctx.bake.files | {picture})
    return dataclasses.replace(ctx, bake=bake)


class BakeFiles:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a scene check: it measures no piece's recipe
    reads = "bake"
    rules = (MISSING, EXTRA, SIZE, REFLECTION_MISSING, REFLECTION_SIZE, NOT_FINITE, NOISE, ERROR,
             LEFT_OUT)
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        bake = ctx.bake
        if bake is None:
            return []
        units = []

        def none(item: str, why: str, *rules: str) -> None:
            units.append(PlantUnit(item, (), not_applicable=why, rules=rules))

        listed = [(layer, one.picture) for layer, one in bake.layers.items()
                  if one.picture in bake.files]
        if listed:
            layer, picture = listed[0]
            units.append(unit(f"bake {layer} missing",
                              [("its picture is not on disk", _without(ctx, picture))],
                              rule=MISSING))
        else:
            none("bake missing", "no layer has its picture on disk to take out", MISSING)
        stray = STRAY if STRAY not in bake.files else f"x-{STRAY}"
        units.append(unit(f"bake {stray} extra",
                          [("a picture no layer lists is on disk", _with(ctx, stray))],
                          rule=EXTRA))
        loaded = [layer for layer, one in bake.layers.items()
                  if one.pixels is not None and one.pixels.shape[:2] == (bake.size, bake.size)]
        if loaded:
            units.append(unit(f"bake {loaded[0]} size",
                              [("its picture is a pixel short", _cut(ctx, loaded[0]))],
                              rule=SIZE))
            units.append(unit(f"bake {loaded[0]} not finite",
                              [("a pixel is not a number", _nan_pixel(ctx, loaded[0]))],
                              rule=NOT_FINITE))
        else:
            none("bake size", "no layer's picture is loaded at the size recorded", SIZE,
                 NOT_FINITE)
        if not bake.reflections:
            none("bake reflection", "the record has no reflections", REFLECTION_MISSING,
                 REFLECTION_SIZE)
        else:
            gone = [(p, layer, name) for p, one in bake.reflections.items()
                    for layer, name in one.pictures.items() if name in bake.files]
            if gone:
                point, layer, name = gone[0]
                units.append(unit(f"bake reflection {point} {layer} missing",
                                  [("its reflection picture is not on disk",
                                    _without(ctx, name))], rule=REFLECTION_MISSING))
            else:
                none("bake reflection missing", "no reflection picture is on disk to take out",
                     REFLECTION_MISSING)
            stray = (STRAY_REFLECTION if STRAY_REFLECTION not in bake.files
                     else f"x-{STRAY_REFLECTION}")
            units.append(unit(f"bake {stray} extra",
                              [("a reflection picture no point lists is on disk",
                                _with(ctx, stray))], rule=EXTRA))
            right = [(p, layer) for p, one in bake.reflections.items()
                     for layer, px in one.pixels.items()
                     if px is not None and px.shape[:2] == (one.size // 2, one.size)]
            if right:
                point, layer = right[0]
                units.append(unit(f"bake reflection {point} {layer} size",
                                  [("its reflection picture is a pixel short",
                                    _cut_reflection(ctx, point, layer))], rule=REFLECTION_SIZE))
            else:
                none("bake reflection size",
                     "no reflection picture is loaded at the size recorded", REFLECTION_SIZE)
        seen = _seen(bake)
        for what, rule in (("noise", NOISE), ("error", ERROR)):
            known = [(layer, p) for layer, one in bake.layers.items() for p in seen
                     if p in getattr(one, what)]
            if not known:
                none(f"bake {what}", f"no placement is seen on the doubled grid with {_AN[what]} "
                     "entry to take out", rule)
                continue
            layer, gone = known[0]
            one = bake.layers[layer]
            kept = {k: v for k, v in getattr(one, what).items() if k != gone}
            layers = {**bake.layers, layer: dataclasses.replace(one, **{what: kept})}
            units.append(unit(f"bake {layer} {what} {gone} missing", [
                (f"its {what} entry is not recorded",
                 dataclasses.replace(ctx, bake=dataclasses.replace(bake, layers=layers)))],
                rule=rule))
        units.append(_left_out_plant(ctx))
        return units

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        bake = ctx.bake
        if bake is None:
            return []
        out = [Finding(NAME, f"bake {layer} missing",
                       f"bake.json lists {picture!r} for layer {layer!r}; the folder holds "
                       f"no such file", MISSING)
               for layer, picture in _missing(bake)]
        out += [Finding(NAME, f"bake {picture} extra",
                        f"the folder holds {picture!r}, which no layer in bake.json lists",
                        EXTRA)
                for picture in _extra(bake)]
        out += [Finding(NAME, f"bake {layer} size",
                        f"the picture of layer {layer!r} is {h} x {w} px; bake.json says "
                        f"{bake.size} x {bake.size}", SIZE)
                for layer, (h, w) in _resized(bake)]
        out += [Finding(NAME, f"bake reflection {point} {layer} missing",
                        f"bake.json lists {name!r} for reflection point {point!r}, layer "
                        f"{layer!r}; the folder holds no such file", REFLECTION_MISSING)
                for point, layer, name in _reflection_missing(bake)]
        out += [Finding(NAME, f"bake reflection {point} {layer} size",
                        f"the reflection picture of point {point!r}, layer {layer!r} is {h} high "
                        f"x {w} wide px; bake.json says {bake.reflections[point].size // 2} x "
                        f"{bake.reflections[point].size}", REFLECTION_SIZE)
                for point, layer, (h, w) in _reflection_resized(bake)]
        out += [Finding(NAME, item,
                        f"{picture!r} holds {count} pixels that are not finite numbers: a check "
                        "that compares them passes them unread; bake again", NOT_FINITE)
                for item, picture, count in _not_finite(bake)]
        out += [Finding(NAME, f"bake {layer} {what} {p} missing",
                        f"layer {layer!r} records no finite {what} for placement {p!r}, which a "
                        f"camera sees; bake.json is incomplete", rule)
                for what, rule in (("noise", NOISE), ("error", ERROR)) for layer, p in _unrecorded(bake, what)]
        out += [Finding(NAME, f"bake left_out {part}",
                        f"bake.json's left_out names {part!r} ({bake.left_out[part]}), but "
                        f"{wrong}: the bake measured placement {part.rsplit('/', 1)[0]!r}'s noise "
                        "and error without its texels, so a fault there is not measured", LEFT_OUT)
                for part, wrong in _wrongly_left_out(bake)]
        return [f for f in out if only is None or f.item in only]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        return []
