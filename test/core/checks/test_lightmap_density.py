"""Check lightmap-density: the baked light does not change when the lightmap density doubles.

Item: `lightmap <placement> density`. For pure noise the grown-back error is sqrt(3/4) x noise; the
light lost at half density is sqrt(error^2 - 3/4 noise^2), reported when it exceeds the noise.
"""

import dataclasses
import math

import numpy as np
import pytest

from model_kit.core import gate
from model_kit.core.allow import Allowlist
from model_kit.core.bake_data import BakeLayer, no_light_map
from model_kit.core.checks import lightmap_density
from model_kit.core.checks.lightmap_density import LightmapDensity
from model_kit.core.metagate import Unmeasured, run_gate

from ..scenes import make_ctx as reach_ctx
from . import assembly_scenes, manifest_scenes
from .bake_scenes import (
    BRASS,
    GLASS,
    LIGHT_NOISE,
    MATT,
    NEAR_MISSES,
    SCENES,
    SIZE,
    finished,
    measured,
    one_placement,
)
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base, tried_and_caught

CHECK = LightmapDensity()
NOISE = 0.02
FIRST = {"slab_and_boxes": "Box", "shelf_of_planks": "plank_a"}  # first placement, in name order
PLACEMENTS = {"slab_and_boxes": ["slab", "Box", "box_b"],
              "shelf_of_planks": ["plank_a", "plank_b", "plank_c"]}


def with_errors(ctx, lamp, sun):
    """Two layers, `lamp` and `sun`, each with noise NOISE per placement and the given errors
    (a factor of the noise, per placement)."""
    placements = sorted({n.rsplit("/", 1)[0] for n in ctx.bake.uv})
    pixels = np.zeros((SIZE, SIZE, 3), np.float32)

    def layer(name, factor):
        return BakeLayer(picture=f"{name}.exr", pixels=pixels,
                         noise={p: NOISE for p in placements},
                         error={p: NOISE * factor.get(p, 0.5) for p in placements})
    layers = {"lamp": layer("lamp", lamp), "sun": layer("sun", sun)}
    bake = dataclasses.replace(ctx.bake, layers=layers,
                               files=frozenset({"lamp.exr", "sun.exr"}))
    return dataclasses.replace(ctx, bake=bake)


def test_registered_before_coverage_and_cites_its_principle():
    assert gate.CHECKS["lightmap-density"] is LightmapDensity
    assert list(gate.CHECKS)[-1] == "coverage"
    assert CHECK.principle.endswith(".") and ". " not in CHECK.principle
    assert "https://en.wikipedia.org/wiki/Variance" in CHECK.source  # what the derivation rests on


@pytest.mark.parametrize("name", SCENES)
def test_converged_quiet(name):
    ctx = with_errors(SCENES[name](), {}, {})  # every error is 0.5 x noise
    assert CHECK.run(ctx) == []
    assert run_gate([LightmapDensity()], ctx, None).status == "passed"


@pytest.mark.parametrize("name", SCENES)
def test_unconverged_found(name):
    """Only the second layer, `sun`, has an unconverged placement."""
    placement = PLACEMENTS[name][1]
    ctx = with_errors(SCENES[name](), {}, {placement: 4.0})
    found = CHECK.run(ctx)
    assert [f.item for f in found] == [f"lightmap {placement} density"]
    detail = found[0].detail
    assert "sun" in detail and "0.08" in detail and "0.02" in detail and placement in detail
    assert "loss" in detail
    assert found[0].check == "lightmap-density"


def test_pure_noise_is_quiet():
    """For pure noise the grown-back error is sqrt(3/4) x noise, and no light is lost."""
    ctx = with_errors(SCENES["slab_and_boxes"](), {}, {"slab": math.sqrt(0.75)})
    assert CHECK.run(ctx) == []


def test_the_line_is_loss_equal_noise():
    """loss = sqrt(error^2 - 3/4 noise^2) = noise at error = sqrt(7/4) x noise: just under is
    quiet, just over is reported."""
    edge = math.sqrt(1.75)
    ctx = SCENES["slab_and_boxes"]()
    assert CHECK.run(with_errors(ctx, {}, {"slab": edge * 0.99})) == []
    assert len(CHECK.run(with_errors(ctx, {}, {"slab": edge * 1.01}))) == 1


def test_a_placement_is_reported_once_for_all_layers():
    ctx = with_errors(SCENES["slab_and_boxes"](), {"slab": 4.0}, {"slab": 4.0})
    found = CHECK.run(ctx)
    assert [f.item for f in found] == ["lightmap slab density"]
    assert "lamp" in found[0].detail and "sun" in found[0].detail


def test_only_limits_the_items():
    ctx = with_errors(SCENES["slab_and_boxes"](), {}, {"slab": 4.0})
    assert len(CHECK.run(ctx, only=["lightmap slab density"])) == 1
    assert CHECK.run(ctx, only=["lightmap Box density"]) == []


@pytest.mark.parametrize("name", SCENES)
def test_the_plant_is_caught(name):
    ctx = with_errors(SCENES[name](), {}, {})
    assert tried_and_caught(LightmapDensity(), ctx) == [f"lightmap {FIRST[name]} density"]
    assert run_gate([LightmapDensity()], ctx, None).status == "passed"


def test_all_zero_noise_has_one_not_applicable_unit():
    ctx = with_errors(SCENES["slab_and_boxes"](), {}, {})
    layers = {n: dataclasses.replace(one, noise={p: 0.0 for p in one.noise}, error={})
              for n, one in ctx.bake.layers.items()}
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=layers))
    units = CHECK.plants(ctx)
    assert [u.item for u in units] == ["lightmap density"] and units[0].not_applicable
    verdict = run_gate([LightmapDensity()], ctx, None)
    assert verdict.status == "passed" and any("not applicable" in c for c in verdict.coverage)


def test_the_planted_fault_is_built_from_the_record_alone(monkeypatch):
    """The real verdict only picks where to plant; the planted error is 4 x the recorded noise,
    whatever the check's own loss would say."""
    def refuse(*a, **k):
        raise AssertionError("a plant called the check's own loss")
    ctx = with_errors(SCENES["slab_and_boxes"](), {}, {})
    monkeypatch.setattr(lightmap_density, "_unconverged", lambda bake: [])
    monkeypatch.setattr(lightmap_density, "_loss", refuse)
    (one,) = LightmapDensity().plants(ctx)
    (plant,) = one.candidates
    assert plant.ctx.bake.layers["lamp"].error["Box"] == lightmap_density.PLANT_FACTOR * NOISE


def test_the_plant_skips_a_failing_placement(tmp_path):
    """A plant on an item that already fails is caught trivially and proves nothing, so the gate
    skips it. The plant goes on the first placement whose real data passes: `Box` fails in the
    lamp layer, so `box_b` is planted. With `Box` allowed, the run passes on the strength of a
    plant that ran."""
    ctx = with_errors(SCENES["slab_and_boxes"](), {"Box": 4.0}, {})
    assert [u.item for u in CHECK.plants(ctx)] == ["lightmap box_b density"]
    assert tried_and_caught(LightmapDensity(), ctx) == ["lightmap box_b density"]
    allow = tmp_path / "box.allow"
    allow.write_text("lightmap-density | lightmap Box density | a reason\n")
    verdict = run_gate([LightmapDensity()], ctx, Allowlist.load(allow))
    assert verdict.status == "passed" and len(verdict.allowed) == 1
    assert not any(isinstance(line, Unmeasured) for line in verdict.coverage)


def test_every_placement_failing_leaves_the_plant_unmeasured():
    """No placement whose real data passes is left to plant on: the check's catch is not shown on
    this scene, so the run reads partial, not passed or failed alone."""
    ctx = with_errors(SCENES["slab_and_boxes"](),
                      {p: 4.0 for p in PLACEMENTS["slab_and_boxes"]}, {})
    assert CHECK.plants(ctx) == []
    (line,) = CHECK.coverage(ctx)
    assert isinstance(line, Unmeasured) and "no clean placement" in line
    assert run_gate([LightmapDensity()], ctx, None).status == "partial"


@pytest.mark.parametrize("make", [reach_ctx, assembly_scenes.make_ctx, manifest_scenes.make_ctx,
                                  lambda: piece_ctx(post_on_base())])
def test_no_stage_quiet(make):
    ctx = make()
    assert ctx.bake is None
    assert CHECK.run(ctx) == [] and CHECK.plants(ctx) == [] and CHECK.coverage(ctx) == []
    verdict = run_gate([LightmapDensity()], ctx, None)
    assert verdict.status == "passed" and verdict.coverage == []


# --- placements that show no light map: a pure metal, clear glass --------------------------------

# each scene's second placement in name order, where the plant goes when the first is hidden
SECOND = {"slab_and_boxes": "box_b", "shelf_of_planks": "plank_b"}
# a second part for each scene's first placement: another placement's part, renamed into it
JOIN = {"slab_and_boxes": {"box_b/body": "Box/lid"},
        "shelf_of_planks": {"plank_b/body": "plank_a/side"}}


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_a_placement_that_shows_no_light_map_is_not_judged(name, finish):
    """The first placement fails (error 4 x noise) but its one part is glass or brass: no finding,
    one line naming the part and why, and the plant moves to the next placement and is caught.
    The run passes, not partial. Matt, the same record fails."""
    first = FIRST[name]
    record = with_errors(SCENES[name](), {}, {first: 4.0})
    assert [f.item for f in CHECK.run(record)] == [f"lightmap {first} density"]
    ctx = finished(record, {f"{first}/body": finish})
    assert CHECK.run(ctx) == []
    (line,) = CHECK.coverage(ctx)
    why = "metal 1" if finish is BRASS else "transmission 1"
    assert line == (f"lightmap-density: not applicable (no pixel shows the light map: "
                    f"{finish['name']} {why}; placement {first!r} has no part that does, so its "
                    f"density reading is not judged): {first}/body")
    assert not isinstance(line, Unmeasured)
    assert [u.item for u in CHECK.plants(ctx)] == [f"lightmap {SECOND[name]} density"]
    assert tried_and_caught(LightmapDensity(), ctx) == [f"lightmap {SECOND[name]} density"]
    assert run_gate([LightmapDensity()], ctx, None).status == "passed"


@pytest.mark.parametrize("miss", NEAR_MISSES)
@pytest.mark.parametrize("name", SCENES)
def test_a_placement_whose_diffuse_share_is_not_proven_zero_is_judged(name, miss):
    first = FIRST[name]
    ctx = finished(with_errors(SCENES[name](), {}, {first: 4.0}),
                   {f"{first}/body": NEAR_MISSES[miss]})
    assert [f.item for f in CHECK.run(ctx)] == [f"lightmap {first} density"]
    assert CHECK.coverage(ctx) == []


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_an_older_mixed_record_is_judged_whole_and_says_a_pass_proves_nothing(name, finish):
    """A bake.json with no `left_out` counted the glass or brass part's texels in its placement's
    noise and error. It reads as before: the placement is judged whole, its finding stays, and
    one line says that a pass there does not prove the seen parts have converged."""
    first = FIRST[name]
    (new,) = JOIN[name].values()
    joined = one_placement(SCENES[name](), JOIN[name])
    ctx = finished(with_errors(joined, {}, {first: 4.0}), {f"{first}/body": finish, new: MATT})
    assert ctx.bake.left_out is None
    assert [f.item for f in CHECK.run(ctx)] == [f"lightmap {first} density"]
    (line,) = CHECK.coverage(ctx)
    why = "metal 1" if finish is BRASS else "transmission 1"
    assert line == (f"lightmap-density: placement {first!r}: no pixel of {first}/body "
                    f"({finish['name']} {why}) shows the light map, but this bake.json has no "
                    "left_out (an older bake), so its noise and error still count their texels: a "
                    "pass there does not prove its other parts have converged; bake again to "
                    "measure them apart")
    assert not isinstance(line, Unmeasured)


# --- the bake leaves those parts out of the measure (`bake_grid.judged_masks`) -------------------
#
# `measured` bakes the light on the doubled grid and measures noise and error as the bake does. A
# checker of one doubled texel on a part is light the shipped density averages away: a fault.

FAULT = 4.0 * LIGHT_NOISE  # the checker's amplitude: about 5.7 x the measured noise


def mixed(name: str, finish) -> tuple[object, str, str, str]:
    """(ctx, placement, hidden part, matt part): the first placement holds a glass or brass part
    and a matt one."""
    first = FIRST[name]
    (matt,) = JOIN[name].values()
    ctx = finished(one_placement(SCENES[name](), JOIN[name]),
                   {f"{first}/body": finish, matt: MATT})
    return ctx, first, f"{first}/body", matt


def left_out_of(ctx) -> dict[str, str]:
    """What the bake records: the rule read on the parts' materials (`hidden_reason`)."""
    return dict(no_light_map(ctx.bake))


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_a_fault_on_the_matt_part_of_a_mixed_placement_fires(name, finish):
    ctx, first, hidden, matt = mixed(name, finish)
    ctx = measured(ctx, {matt: FAULT}, left_out_of(ctx))
    assert ctx.bake.left_out == {hidden: f"{finish['name']} "
                                         + ("metal 1" if finish is BRASS else "transmission 1")}
    assert [f.item for f in CHECK.run(ctx)] == [f"lightmap {first} density"]
    (line,) = CHECK.coverage(ctx)
    assert line.startswith("lightmap-density: not applicable (no pixel shows the light map: ")
    assert line.endswith(f"the bake left their texels out of the noise and error of placement "
                         f"{first!r}): {hidden}")


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_the_same_fault_on_the_hidden_part_is_quiet(name, finish):
    """Left out, the glass or brass part's fault never reaches its placement's numbers. Measured
    whole, as an older bake did, the same fault fails the placement: the mask is what quiets it."""
    ctx, first, hidden, _ = mixed(name, finish)
    assert CHECK.run(measured(ctx, {hidden: FAULT}, left_out_of(ctx))) == []
    assert [f.item for f in CHECK.run(measured(ctx, {hidden: FAULT}, None))] == [
        f"lightmap {first} density"]


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_a_placement_of_hidden_parts_only_has_no_reading_and_says_not_applicable(name, finish):
    """Its only part left out, the placement gets no noise and no error at all, so nothing can
    pass in silence: one not-applicable line names it, and the plant goes to the next one."""
    first = FIRST[name]
    ctx = finished(SCENES[name](), {f"{first}/body": finish})
    ctx = measured(ctx, {f"{first}/body": FAULT}, left_out_of(ctx))
    assert all(first not in one.noise and first not in one.error
               for one in ctx.bake.layers.values())
    assert CHECK.run(ctx) == []
    (line,) = CHECK.coverage(ctx)
    assert line.startswith("lightmap-density: not applicable (no pixel shows the light map: ")
    assert line.endswith(f"placement {first!r} has no part that does, so its density has no "
                         f"reading): {first}/body")
    assert [u.item for u in CHECK.plants(ctx)] == [f"lightmap {SECOND[name]} density"]
    assert run_gate([LightmapDensity()], ctx, None).status == "passed"


def test_one_line_per_placement_and_material_names_every_part():
    """Two glass parts and a brass one in one placement: one line for the glass, naming both,
    and one for the brass."""
    ctx = SCENES["shelf_of_planks"]()
    ctx = one_placement(ctx, {"plank_b/body": "plank_a/side", "plank_c/body": "plank_a/back"})
    ctx = finished(ctx, {"plank_a/body": GLASS, "plank_a/side": GLASS, "plank_a/back": BRASS})
    ctx = measured(ctx, {}, left_out_of(ctx))
    lines = CHECK.coverage(ctx)
    assert [line.rsplit(": ", 1)[1] for line in lines] == ["plank_a/back",
                                                           "plank_a/body, plank_a/side"]


def test_with_every_placement_hidden_the_plant_is_not_applicable():
    ctx = with_errors(SCENES["shelf_of_planks"](), {}, {"plank_b": 4.0})
    ctx = finished(ctx, {f"plank_{n}/body": GLASS for n in "abc"})
    assert CHECK.run(ctx) == []
    units = CHECK.plants(ctx)
    assert [u.item for u in units] == ["lightmap density"]
    assert units[0].not_applicable.endswith("for any placement that shows its light map")
    verdict = run_gate([LightmapDensity()], ctx, None)
    assert verdict.status == "passed" and len(verdict.coverage) == 4


def test_an_indirect_bake_leaves_the_placement_out_too():
    ctx = with_errors(SCENES["slab_and_boxes"](), {}, {"Box": 4.0})
    ctx = finished(ctx, {"Box/body": BRASS})
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, mode="indirect"))
    assert CHECK.run(ctx) == []
