"""Check lightmap-overlap: no two lightmap islands of a bake claim one texel of the picture.

Items: `lightmap <a> x <b> overlap` (parts sorted, named as the .glb names them) and `lightmap
<part> islands overlap`. The scenes are
`bake_scenes`: islands `MARGIN` px apart on a `SIZE` px picture.
"""

import dataclasses
import itertools

import numpy as np
import pytest

from model_kit.core import bake_data, gate
from model_kit.core.checks import lightmap_overlap
from model_kit.core.checks.lightmap_overlap import LightmapOverlap
from model_kit.core.metagate import run_gate

from ..scenes import make_ctx as reach_ctx
from . import assembly_scenes, manifest_scenes
from .bake_scenes import (
    MOVES,
    SCENES,
    SEAM_SCENES,
    SIZE,
    island,
    moved_onto,
    profile_part,
    slab_and_boxes,
    straight_profile,
)
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base, tried_and_caught

CHECK = LightmapOverlap()
# the two placements with the largest triangles, a tie in name order, then the largest's own islands
PLANTED = {"slab_and_boxes": ["lightmap Box/body x slab/body overlap",
                              "lightmap slab/body islands overlap"],
           "shelf_of_planks": ["lightmap plank_a/body x plank_b/body overlap",
                               "lightmap plank_a/body islands overlap"]}


def with_uv(ctx, uv):
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, uv=uv))


def test_registered_before_coverage_and_cites_its_principle():
    assert gate.CHECKS["lightmap-overlap"] is LightmapOverlap
    assert list(gate.CHECKS)[-1] == "coverage"
    assert CHECK.principle.endswith(".") and ". " not in CHECK.principle
    assert "http" in CHECK.source


@pytest.mark.parametrize("name", SCENES)
def test_touching_islands_quiet(name):
    """Islands one margin apart claim no texel twice."""
    ctx = SCENES[name]()
    assert CHECK.run(ctx) == []
    assert run_gate([LightmapOverlap()], ctx, None).status == "passed"


@pytest.mark.parametrize("name", SCENES)
def test_overlap_found(name):
    part, onto = MOVES[name]
    ctx = moved_onto(SCENES[name](), part, onto)
    found = CHECK.run(ctx)
    assert [f.item for f in found] == [f"lightmap {' x '.join(sorted((part, onto)))} overlap"]
    assert found[0].check == "lightmap-overlap" and "texels" in found[0].detail


# Parts of several islands: each triangle its own (`SEAM_SCENES`), or a strip cut in two.
OWN = {**SEAM_SCENES, "cut_strip": lambda: profile_part("strip", straight_profile(), 1)}


@pytest.mark.parametrize("name", OWN)
def test_islands_of_one_part_found(name):
    """The part's last triangle laid 1 px off its first: two islands of one part on one place.
    Found by name and count, alone and through `only`; quiet before the move."""
    ctx = OWN[name]()
    (part,) = ctx.bake.uv
    assert CHECK.run(ctx) == []
    uv = ctx.bake.uv[part].copy()
    uv[-1] = uv[0] + 1.0 / SIZE
    planted = with_uv(ctx, {part: uv})
    (found,) = CHECK.run(planted)
    assert found.item == f"lightmap {part} islands overlap" and "texels" in found.detail
    assert CHECK.run(planted, only=[found.item]) == [found]
    assert CHECK.run(planted, only=[f"lightmap {part} x other/body overlap"]) == []


@pytest.mark.parametrize("name", OWN)
def test_the_own_islands_plant_is_caught(name):
    ctx = OWN[name]()
    (part,) = ctx.bake.uv
    assert tried_and_caught(LightmapOverlap(), ctx) == [f"lightmap {part} islands overlap"]


def test_only_limits_the_pairs():
    part, onto = MOVES["slab_and_boxes"]
    ctx = moved_onto(slab_and_boxes(), part, onto)
    item = CHECK.run(ctx)[0].item
    assert [f.item for f in CHECK.run(ctx, only=[item])] == [item]
    assert CHECK.run(ctx, only=["lightmap Box/body x box_b/body overlap"]) == []


def test_two_parts_of_one_placement_are_judged_too():
    uv = {"Box/lid": island(2, 2, 10, 10), "Box/body": island(8, 8, 10, 10)}
    ctx = with_uv(slab_and_boxes(), uv)
    assert [f.item for f in CHECK.run(ctx)] == ["lightmap Box/body x Box/lid overlap"]


def test_a_collapsed_triangle_claims_no_texel():
    """The unseen face's point sits inside the slab's island and owns nothing."""
    ctx = slab_and_boxes()
    inside = np.full((1, 3, 2), 10.5 / SIZE)
    uv = {**ctx.bake.uv, "Box/body": np.concatenate([ctx.bake.uv["Box/body"], inside])}
    assert CHECK.run(with_uv(ctx, uv)) == []


def test_a_shared_edge_through_texel_centres_claims_none():
    """Two parts' triangles meet along y = 10.5 px, an edge that runs through a row of texel
    centres: a centre on the edge is strictly inside neither, so the parts do not collide."""
    y = 10.5 / SIZE
    above = np.array([[[0.1, y - 0.2], [0.4, y - 0.2], [0.4, y]], [[0.1, y - 0.2], [0.4, y],
                                                                    [0.1, y]]])
    below = np.array([[[0.1, y], [0.4, y], [0.4, y + 0.2]], [[0.1, y], [0.4, y + 0.2],
                                                              [0.1, y + 0.2]]])
    assert CHECK.run(with_uv(slab_and_boxes(), {"a/body": above, "b/body": below})) == []


def test_texels_are_claimed_by_their_centre():
    """A triangle too small to hold a texel centre claims nothing, so it does not collide; two
    triangles that both hold the centre do."""
    c = 10.5 / SIZE
    small = np.array([[[c - 0.002, c - 0.002], [c - 0.001, c - 0.002], [c - 0.002, c - 0.001]]])
    around = np.array([[[c - 0.01, c - 0.01], [c + 0.03, c - 0.01], [c - 0.01, c + 0.03]]])
    base = slab_and_boxes()
    assert CHECK.run(with_uv(base, {"a/body": small, "b/body": around})) == []
    assert [f.item for f in CHECK.run(with_uv(base, {"a/body": around, "b/body": around}))] == [
        "lightmap a/body x b/body overlap"]


@pytest.mark.parametrize("name", SCENES)
def test_the_plants_are_caught(name):
    assert tried_and_caught(LightmapOverlap(), SCENES[name]()) == PLANTED[name]
    assert run_gate([LightmapOverlap()], SCENES[name](), None).status == "passed"


def test_a_part_pair_in_one_placement_has_its_own_plant():
    ctx = slab_and_boxes()
    ctx = with_uv(ctx, {**ctx.bake.uv, "slab/rim": island(34, 40, 10, 10)})
    assert len(tried_and_caught(LightmapOverlap(), ctx)) == 3


def test_a_part_too_thin_to_own_a_texel_is_planted_on_last():
    """A sliver 0.4 px wide covers no texel centre, so moving it onto another island overlaps
    nothing. Named first, it does not take the plant while two larger parts can show the fault."""
    ctx = slab_and_boxes()
    ctx = with_uv(ctx, {**ctx.bake.uv, "Axis/rod": island(50.05, 50.05, 0.4, 9)})
    assert CHECK.run(ctx) == []
    assert tried_and_caught(LightmapOverlap(), ctx) == PLANTED["slab_and_boxes"]
    verdict = run_gate([LightmapOverlap()], ctx, None)
    assert verdict.status == "passed" and verdict.coverage == []


def test_a_bake_with_no_two_parts_to_compare_says_so():
    ctx = slab_and_boxes()
    ctx = with_uv(ctx, {"slab/body": ctx.bake.uv["slab/body"], "Box/body": np.zeros((2, 3, 2))})
    verdict = run_gate([LightmapOverlap()], ctx, None)
    assert verdict.status == "passed"
    (line,) = verdict.coverage
    assert line == ("lightmap-overlap: not applicable (fewer than two parts have a lightmap "
                    "island to compare): lightmap overlap")


def test_plants_are_built_from_the_uv_alone(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a plant called the check's own core")
    monkeypatch.setattr(lightmap_overlap, "_overlaps", refuse)
    monkeypatch.setattr(lightmap_overlap, "_own_overlaps", refuse)
    monkeypatch.setattr(lightmap_overlap, "_texels", refuse)
    assert len(LightmapOverlap().plants(slab_and_boxes())) == 2


@pytest.mark.parametrize("make", [reach_ctx, assembly_scenes.make_ctx, manifest_scenes.make_ctx,
                                  lambda: piece_ctx(post_on_base())])
def test_no_stage_quiet(make):
    ctx = make()
    assert ctx.bake is None
    assert CHECK.run(ctx) == [] and CHECK.plants(ctx) == [] and CHECK.coverage(ctx) == []
    verdict = run_gate([LightmapOverlap()], ctx, None)
    assert verdict.status == "passed" and verdict.coverage == []


def test_islands_of_one_part_are_proved_on_a_dummy_when_no_part_owns_a_texel():
    """Every island is thinner than a texel, so a copy of one covers no centre."""
    ctx = slab_and_boxes()
    ctx = with_uv(ctx, {name: island(50.05 + 2 * i, 50.05, 0.4, 9)
                        for i, name in enumerate(sorted(ctx.bake.uv))})
    unit = CHECK.plants(ctx)[-1]
    assert not CHECK.run(unit.candidates[0].ctx)
    assert unit.dummy.item in {f.item for f in CHECK.run(unit.dummy.ctx)}
    verdict = run_gate([CHECK], ctx, None)
    assert verdict.status == "passed" and sum("dummy" in line for line in verdict.coverage) == 2


def test_a_run_draws_each_part_once(monkeypatch):
    """Both rules read the texels a part covers: the drawing is shared, the findings unchanged."""
    ctx, drawn, real = slab_and_boxes(), [], bake_data._covered_cells
    monkeypatch.setattr(bake_data, "_covered_cells",
                        lambda uv, *rest: drawn.append(id(uv)) or real(uv, *rest))
    assert CHECK.run(ctx) == []
    assert sorted(drawn) == sorted(id(uv) for uv in ctx.bake.uv.values())
    for unit in CHECK.plants(ctx):  # one plant for each rule
        planted = unit.candidates[0].ctx
        both = lightmap_overlap.overlap_findings(planted.bake)
        assert [f for f in both if f.item == unit.item] == CHECK.run(planted, {unit.item}) != []


def test_three_parts_on_one_texel_are_three_pairs():
    """A full run names every pair a scoped run would."""
    names = ("p/a", "p/b", "p/c")
    ctx = with_uv(slab_and_boxes(), {n: island(8, 8, 8, 8) for n in names})
    pairs = [f"lightmap {a} x {b} overlap" for a, b in itertools.combinations(names, 2)]
    full = [f for f in CHECK.run(ctx) if f.item in pairs]
    assert [f.item for f in full] == pairs
    assert full == [f for pair in pairs for f in CHECK.run(ctx, only=[pair])]
