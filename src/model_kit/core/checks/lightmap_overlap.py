"""Check lightmap-overlap: no two lightmap islands of a bake claim one texel of the picture.

A baked texel holds the light that reaches one surface point. A texel that two lightmap islands
both cover, of two parts or of one, holds one value for two points, so one of them reads the other's light.

Each seen part of the bake (`BakeData.uv`) has a lightmap UV, `(u, v)` in 0..1 with v from the top,
as the picture's rows run. Every triangle is rasterised into the picture at the bake's own size
(`BakeData.size`), and every two parts that claim one texel are a pair, however many claim it. A texel
belongs to a triangle when its **centre** lies strictly inside it, so two islands a margin apart
never collide, and a triangle that covers no texel centre claims none. A triangle with zero area
claims nothing: a face no camera sees has its UV collapsed to one point, and the point owns no
texel.

Two islands of one part conflict in the same way. A part's islands are the ones `seam-jump` reads
(`islands.part_seams`: triangles joined through a shared edge whose UV agree on both sides). They
are worked out only for a part with a texel strictly inside two of its triangles, as two islands
that share a texel must have. An island that folds over itself is not reported.

One item per pair of parts, parts sorted: `lightmap <a> x <b> overlap`, naming the parts as the
.glb does (`<placement>/<part>`), and one item per part: `lightmap <part> islands overlap`. Each
gives the count of shared texels.

A scene with no bake has no UV to judge: no finding, no plant, no coverage line. The plants move
one part's island onto another's, from the UV alone: one unit for the two placements whose parts
have the largest triangles, and one for the first placement with two such parts. Candidate one
shifts the first part so the centroid of its largest triangle lands on the centroid of the other's
largest. Candidate two puts the other's largest triangle in place of the first's largest. One
more unit gives the part with the largest triangle a second island on top of its own: a copy of its largest
triangle, moved clear of the part in the world and left where it was in the picture.

A part too thin to own a texel (a wire, a rod seen from far) cannot overlap anything, so a move of it
is no fault. The parts with the largest triangles are taken for that reason, and each unit carries a
dummy for a bake where even those own no texel: two parts, or one part with two islands, added to
the bake over the same texels. A bake with no two parts to compare says so in a `not applicable` line.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections import Counter
from collections.abc import Collection
from typing import NamedTuple

import numpy as np

from model_kit.core.bake_data import BakeData, area2, placement_of, texel_claims, texels
from model_kit.core.checks.entries import unit
from model_kit.core.checks.pieces import free_name
from model_kit.core.islands import part_seams
from model_kit.core.metagate import Finding, Plant, PlantUnit
from model_kit.core.scene import SceneCtx

_texels = texels  # the rasteriser lives in `core.bake_data`; the name stays for the tests
NAME = "lightmap-overlap"
DUMMY_TEXELS = 4.0  # the dummy triangle's square sides, in texels: it surely holds a centre
PRINCIPLE = ("A texel holds the light of one surface point, so two islands that cover one "
             "texel make one point read the other's light.")
SOURCE = ("Texel centres: "
          "https://registry.khronos.org/vulkan/specs/1.3/html/chap27.html#primsrast-polygons. "
          "Engine rule: Unity manual, 'Generating lightmap UVs' (lightmap UV islands must not "
          "overlap), and Unreal Engine documentation, 'Lightmap UVs' (no overlapping UV charts "
          "in a lightmap UV channel).")
TWO_PARTS, OWN_ISLANDS = "two parts", "islands of one part"  # its rules
_ITEM = re.compile(r"lightmap (.+) x (.+) overlap")


def _wanted(only: Collection[str] | None) -> set[str] | None:
    """The parts the items of `only` name; None for every part."""
    if only is None:
        return None
    names: set[str] = set()
    for item in only:
        found = _ITEM.fullmatch(item)
        if found:
            names.update(found.groups())
    return names


class _Drawn(NamedTuple):
    """One part drawn into the picture's grid."""

    ids: np.ndarray  # the texels it covers, as `texels` gives them
    twice: bool  # whether two of its triangles cover one texel


def _drawn(bake: BakeData, name: str, drawn: dict[str, _Drawn]) -> _Drawn:
    """`name` drawn, kept in `drawn` for the next rule that asks. The grid itself is not kept: it
    is as large as the picture."""
    if name not in drawn:
        claims = texel_claims(bake.uv[name], bake.size)
        drawn[name] = _Drawn(np.flatnonzero(claims), bool(claims.max() > 1))
    return drawn[name]


def _overlaps(bake: BakeData, only: Collection[str] | None = None,
              drawn: dict[str, _Drawn] | None = None) -> dict[tuple[str, str], int]:
    """The texels shared by each pair of parts (parts sorted), over the parts `only` names. `drawn`
    holds the parts drawn already, and takes the ones drawn here."""
    wanted = _wanted(only)
    drawn = {} if drawn is None else drawn
    names = sorted(n for n in bake.uv if wanted is None or n in wanted)
    claims = np.zeros(bake.size * bake.size, dtype=np.int32)
    for name in names:
        claims[_drawn(bake, name, drawn).ids] += 1  # a part holds each texel once
    met = [(name, ids[claims[ids] > 1]) for name in names
           for ids in (_drawn(bake, name, drawn).ids,)]
    by_texel: dict[int, list[str]] = {}
    for name, ids in met:
        for texel in ids.tolist():
            by_texel.setdefault(texel, []).append(name)
    return dict(Counter(pair for holders in by_texel.values()
                        for pair in itertools.combinations(holders, 2)))


def _own_overlaps(bake: BakeData, only: Collection[str] | None = None,
                  drawn: dict[str, _Drawn] | None = None) -> dict[str, int]:
    """The texels two or more islands of one part cover, for each part with any, over the parts
    `only` names. `drawn` as in `_overlaps`."""
    drawn = {} if drawn is None else drawn
    out: dict[str, int] = {}
    for name in sorted(bake.uv):
        if only is not None and _own_item(name) not in only:
            continue
        if not _drawn(bake, name, drawn).twice:
            continue
        uv = bake.uv[name]
        island = part_seams(bake, name)[1]
        claims = np.zeros(bake.size * bake.size, dtype=np.int32)
        for one in np.unique(island[island >= 0]):
            claims[_texels(uv[island == one], bake.size)] += 1
        if (claims > 1).any():
            out[name] = int((claims > 1).sum())
    return out


def overlap_findings(bake: BakeData, only: Collection[str] | None = None) -> list[Finding]:
    """Every overlap in `bake`, as findings. The bake runs this too, before it bakes any light."""
    out: list[Finding] = []
    drawn: dict[str, _Drawn] = {}  # both rules read the same parts: each is drawn once
    for (a, b), count in sorted(_overlaps(bake, only, drawn).items()):
        item = _item(a, b)
        if only is None or item in only:
            out.append(Finding(NAME, item, f"{count} texels of the {bake.size} px picture are "
                                           "covered by both parts", TWO_PARTS))
    for name, count in _own_overlaps(bake, only, drawn).items():
        out.append(Finding(NAME, _own_item(name), f"{count} texels of the {bake.size} px picture "
                                                  "are covered by two of its islands", OWN_ISLANDS))
    return out


def _largest(uv: np.ndarray) -> int | None:
    """The index of the triangle of greatest area, or None when every triangle is collapsed."""
    area = np.abs(area2(uv))
    return int(area.argmax()) if len(area) and area.max() > 0.0 else None


def _reach(uv: np.ndarray) -> float:
    """The area of the part's largest triangle (0 when every triangle is collapsed)."""
    return float(np.abs(area2(uv)).max()) if len(uv) else 0.0


def _item(a: str, b: str) -> str:
    a, b = sorted((a, b))
    return f"lightmap {a} x {b} overlap"


def _own_item(name: str) -> str:
    return f"lightmap {name} islands overlap"


def _moved(ctx: SceneCtx, name: str, uv: np.ndarray) -> SceneCtx:
    bake = dataclasses.replace(ctx.bake, uv={**ctx.bake.uv, name: uv})
    return dataclasses.replace(ctx, bake=bake)


def _unit(ctx: SceneCtx, a: str, b: str) -> PlantUnit:
    """Move part `a`'s island onto part `b`'s."""
    ua, ub = ctx.bake.uv[a], ctx.bake.uv[b]
    ia, ib = _largest(ua), _largest(ub)
    shifted = ua + (ub[ib].mean(axis=0) - ua[ia].mean(axis=0))
    pasted = ua.copy()
    pasted[ia] = ub[ib]
    return unit(_item(a, b), [("its island is moved onto the other's", _moved(ctx, a, shifted)),
                              ("its largest triangle is the other's", _moved(ctx, a, pasted))],
                rule=TWO_PARTS, dummy=_dummy(ctx))


def _dummy(ctx: SceneCtx) -> Plant:
    """Two parts added to the bake whose one triangle is the same, `DUMMY_TEXELS` px on its two
    square sides, so both hold the centre of the picture's first texel on a picture of any size."""
    taken = {placement_of(n) for n in ctx.bake.uv}
    a, b = (f"{free_name(taken, stem)}/body" for stem in ("dummy_a", "dummy_b"))
    corner = np.array([[(0.0, 0.0), (DUMMY_TEXELS, 0.0), (0.0, DUMMY_TEXELS)]]) / ctx.bake.size
    item = _item(a, b)
    return Plant(f"dummy, two parts on the same texels: {item}", item,
                 _moved(_moved(ctx, a, corner), b, corner), rule=TWO_PARTS)


def _own_unit(ctx: SceneCtx, name: str) -> PlantUnit:
    """Give part `name` a copy of its largest triangle, clear of the part in the world, whose
    island lies on the triangle's own."""
    bake = ctx.bake
    index = _largest(bake.uv[name])
    pos = bake.positions[name]
    clear = 2.0 * (float(np.ptp(pos.reshape(-1, 3), axis=0).max()) or 1.0)

    def grown(table: dict[str, np.ndarray], shift: float = 0.0) -> dict[str, np.ndarray]:
        if name not in table:
            return table
        rows = table[name]
        return {**table, name: np.concatenate([rows, rows[index:index + 1] + rows.dtype.type(shift)])}
    planted = dataclasses.replace(bake, uv=grown(bake.uv), positions=grown(bake.positions, clear),
                                  normals=grown(bake.normals), stored=grown(bake.stored))
    return unit(_own_item(name), [("a second island lies on its largest triangle",
                                   dataclasses.replace(ctx, bake=planted))],
                rule=OWN_ISLANDS, dummy=_own_dummy(ctx))


def _own_dummy(ctx: SceneCtx) -> Plant:
    """One part added to the bake whose two triangles, apart in the world, lie on the same texels."""
    bake = ctx.bake
    name = f"{free_name({placement_of(n) for n in bake.uv}, 'dummy')}/body"
    corner = np.array([(0.0, 0.0), (DUMMY_TEXELS, 0.0), (0.0, DUMMY_TEXELS)]) / bake.size
    flat = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)])
    up = np.tile((0.0, 1.0, 0.0), (2, 3, 1))
    planted = dataclasses.replace(
        bake, uv={**bake.uv, name: np.stack([corner, corner])},
        positions={**bake.positions, name: np.stack([flat, flat + 4.0])},
        normals={**bake.normals, name: up})
    item = _own_item(name)
    return Plant(f"dummy, two islands of one part on the same texels: {item}", item,
                 dataclasses.replace(ctx, bake=planted), rule=OWN_ISLANDS)


class LightmapOverlap:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a scene check: it measures no piece's recipe
    reads = "bake"
    rules = (TWO_PARTS, OWN_ISLANDS)
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        if ctx.bake is None:
            return []
        reach = {n: _reach(uv) for n, uv in ctx.bake.uv.items()}
        drawn = sorted((n for n in reach if reach[n] > 0.0), key=lambda n: (-reach[n], n))
        by_placement: dict[str, list[str]] = {}  # the largest triangle first
        for node in drawn:
            by_placement.setdefault(placement_of(node), []).append(node)
        units = []
        firsts = [nodes[0] for nodes in by_placement.values()]
        if len(firsts) >= 2:
            units.append(_unit(ctx, firsts[0], firsts[1]))
        for nodes in by_placement.values():
            if len(nodes) >= 2:
                units.append(_unit(ctx, nodes[0], nodes[1]))
                break
        if not units:
            units.append(PlantUnit("lightmap overlap", (), not_applicable=(
                "fewer than two parts have a lightmap island to compare"), rules=(TWO_PARTS,)))
        if drawn:
            units.append(_own_unit(ctx, drawn[0]))
        else:
            units.append(PlantUnit("lightmap islands", (), rules=(OWN_ISLANDS,), not_applicable=(
                "no part has a lightmap island")))
        return units

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        if ctx.bake is None:
            return []
        return overlap_findings(ctx.bake, only)

    def coverage(self, ctx: SceneCtx) -> list[str]:
        return []
