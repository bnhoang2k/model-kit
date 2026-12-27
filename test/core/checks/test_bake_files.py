"""Check bake-files: `bake.json` and the pictures on disk agree.

Items: `bake <layer> missing` (a listed picture is not on disk), `bake <picture> extra` (a
picture on disk no layer lists) and `bake <layer> size` (a loaded picture is not size x size) and
`bake <layer> noise <placement> missing` (a seen placement has no noise entry) and
`bake left_out <part>` (the record leaves out a part that shows its light map). Reflection pictures:
`bake reflection <point> <layer> missing`, `... size` (not size wide and size // 2 high) and a
stray `reflect-*.exr` as `extra`. The scenes are `bake_scenes`; a scene with no bake is quiet.
"""

import dataclasses

import numpy as np
import pytest

from model_kit.core import gate
from model_kit.core.bake_data import BakeLayer, no_light_map
from model_kit.core.checks import bake_files
from model_kit.core.checks.bake_files import BakeFiles
from model_kit.core.checks.lightmap_density import LightmapDensity
from model_kit.core.checks.seam_jump import SeamJump
from model_kit.core.metagate import Unmeasured, catches, run_gate

from ..scenes import make_ctx as reach_ctx
from . import assembly_scenes, manifest_scenes
from .bake_scenes import (
    BRASS,
    GLASS,
    LAID_OUT,
    LIGHT_NOISE,
    MATT,
    REFLECTION_FILE,
    REFLECTION_SCENES,
    REFLECTION_SIZE,
    SCENES,
    finished,
    measured,
    one_placement,
    shelf_of_planks,
    slab_and_boxes,
)
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base, tried_and_caught

CHECK = BakeFiles()


def with_files(ctx, files):
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, files=frozenset(files)))


def test_registered_and_cites_its_principle():
    assert gate.CHECKS["bake-files"] is BakeFiles
    assert list(gate.CHECKS)[-1] == "coverage"
    assert CHECK.principle.endswith(".") and ". " not in CHECK.principle
    assert "http" in CHECK.source


@pytest.mark.parametrize("name", SCENES)
def test_a_bake_that_agrees_is_quiet(name):
    ctx = SCENES[name]()
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == []
    assert run_gate([BakeFiles()], ctx, None).status == "passed"


@pytest.mark.parametrize("name", SCENES)
def test_missing_picture_found(name):
    ctx = with_files(SCENES[name](), [])
    found = CHECK.run(ctx)
    assert [f.item for f in found] == ["bake lamp missing"]
    assert "lamp.exr" in found[0].detail


@pytest.mark.parametrize("name", SCENES)
def test_extra_picture_found(name):
    ctx = with_files(SCENES[name](), ["lamp.exr", "old.exr"])
    assert [f.item for f in CHECK.run(ctx)] == ["bake old.exr extra"]


def test_only_limits_the_items():
    ctx = with_files(slab_and_boxes(), ["old.exr"])
    assert [f.item for f in CHECK.run(ctx)] == ["bake lamp missing", "bake old.exr extra"]
    assert [f.item for f in CHECK.run(ctx, only=["bake old.exr extra"])] == ["bake old.exr extra"]


def test_two_layers_each_need_a_picture():
    ctx = slab_and_boxes()
    layers = {**ctx.bake.layers, "sun": BakeLayer(picture="sun.exr", noise=ctx.bake.layers["lamp"].noise,
                                                  error=ctx.bake.layers["lamp"].error)}
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=layers))
    assert [f.item for f in CHECK.run(ctx)] == ["bake sun missing"]


def with_pixels(ctx, pixels):
    one = dataclasses.replace(ctx.bake.layers["lamp"], pixels=pixels)
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": one}))


@pytest.mark.parametrize("name", SCENES)
def test_a_picture_of_another_size_found(name):
    ctx = SCENES[name]()
    size = ctx.bake.size
    found = CHECK.run(with_pixels(ctx, np.zeros((size, size - 1, 3), np.float32)))
    assert [f.item for f in found] == ["bake lamp size"]
    assert f"{size} x {size - 1}" in found[0].detail and f"{size} x {size}" in found[0].detail
    assert CHECK.run(with_pixels(ctx, np.zeros((size + 8, size, 3), np.float32)))[0].item == (
        "bake lamp size")


def test_a_picture_not_loaded_is_missing_not_resized():
    assert CHECK.run(with_pixels(slab_and_boxes(), None)) == []


def without_noise(ctx, placement):
    one = ctx.bake.layers["lamp"]
    one = dataclasses.replace(one, noise={k: v for k, v in one.noise.items() if k != placement})
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": one}))


@pytest.mark.parametrize("name", SCENES)
def test_a_seen_placement_with_no_noise_found(name):
    ctx = SCENES[name]()
    placement = min({n.rsplit("/", 1)[0] for n in ctx.bake.uv})
    found = CHECK.run(without_noise(ctx, placement))
    assert [f.item for f in found] == [f"bake lamp noise {placement} missing"]


def test_an_unseen_part_needs_no_noise():
    ctx = slab_and_boxes()
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(
        ctx.bake, unseen=frozenset({"slab/body"})))
    assert CHECK.run(without_noise(ctx, "slab")) == []


def test_a_placement_of_collapsed_triangles_needs_no_noise():
    ctx = slab_and_boxes()
    uv = {**ctx.bake.uv, "slab/body": ctx.bake.uv["slab/body"][:, :1].repeat(3, axis=1)}
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, uv=uv))
    assert CHECK.run(without_noise(ctx, "slab")) == []


def test_a_seen_triangle_with_no_doubled_texel_centre_needs_no_noise():
    """The bake writes a noise entry only for a placement whose mask holds a texel centre of the
    doubled grid. A triangle 0.2 px across holds none, so no entry is not a fault."""
    ctx = slab_and_boxes()
    size = ctx.bake.size
    c = np.array([10.1, 10.1])  # centres of the doubled grid sit at 0.25 + 0.5 k px: none inside
    tiny = np.array([[c, c + [0.2, 0.0], c + [0.0, 0.2]]]) / size
    uv = {**ctx.bake.uv, "slab/body": tiny}
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, uv=uv))
    assert CHECK.run(without_noise(ctx, "slab")) == []


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", SCENES)
def test_a_picture_with_a_pixel_that_is_no_finite_number_found(name, bad):
    ctx = SCENES[name]()
    pixels = ctx.bake.layers["lamp"].pixels.copy()
    pixels[3, 4, 1] = bad
    (found,) = CHECK.run(with_pixels(ctx, pixels))
    assert found.item == "bake lamp not finite" and "holds 1 pixels" in found.detail


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
@pytest.mark.parametrize("what", ["noise", "error"])
@pytest.mark.parametrize("name", SCENES)
def test_a_seen_placement_with_no_finite_reading_found(name, what, value):
    """With no error, or one that is not a number, the density check judges nothing and passes."""
    ctx = SCENES[name]()
    one = ctx.bake.layers["lamp"]
    first = min({n.rsplit("/", 1)[0] for n in ctx.bake.uv})
    kept = {k: v for k, v in getattr(one, what).items() if k != first}
    one = dataclasses.replace(one, **{what: kept if value is None else {**kept, first: value}})
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": one}))
    assert [f.item for f in CHECK.run(ctx)] == [f"bake lamp {what} {first} missing"]


def test_no_seen_placement_has_a_not_applicable_noise_unit():
    ctx = slab_and_boxes()
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, uv={}))
    units = [u for u in CHECK.plants(ctx) if u.not_applicable]
    assert [u.item for u in units] == ["bake reflection", "bake noise", "bake error",
                                       "bake placement", "bake stale", "bake left_out"]
    verdict = run_gate([BakeFiles()], ctx, None)
    assert any("not applicable" in c for c in verdict.coverage)


@pytest.mark.parametrize("name", SCENES)
def test_all_seven_plants_are_caught(name):
    ctx = SCENES[name]()
    first = min({n.rsplit("/", 1)[0] for n in ctx.bake.uv})
    assert tried_and_caught(BakeFiles(), ctx) == [
        "bake lamp missing", "bake unlisted.exr extra", "bake lamp size", "bake lamp not finite",
        f"bake lamp noise {first} missing", f"bake lamp error {first} missing",
        f"bake left_out {min(ctx.bake.uv)}"]


def test_plants_are_built_from_the_record_alone(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a plant called the check's own core")
    monkeypatch.setattr(bake_files, "_missing", refuse)
    monkeypatch.setattr(bake_files, "_extra", refuse)
    monkeypatch.setattr(bake_files, "_resized", refuse)
    monkeypatch.setattr(bake_files, "_unrecorded", refuse)
    monkeypatch.setattr(bake_files, "_not_finite", refuse)
    monkeypatch.setattr(bake_files, "_reflection_missing", refuse)
    monkeypatch.setattr(bake_files, "_reflection_resized", refuse)
    monkeypatch.setattr(bake_files, "_wrongly_left_out", refuse)
    monkeypatch.setattr(bake_files, "_stale", refuse)
    for make, planted in ((slab_and_boxes, 7), (REFLECTION_SCENES["slab_and_boxes_reflecting"], 10)):
        assert sum(bool(u.candidates) for u in BakeFiles().plants(make())) == planted


@pytest.mark.parametrize("make", [reach_ctx, assembly_scenes.make_ctx, manifest_scenes.make_ctx,
                                  lambda: piece_ctx(post_on_base())])
def test_no_stage_quiet(make):
    ctx = make()
    assert ctx.bake is None
    assert CHECK.run(ctx) == [] and CHECK.plants(ctx) == [] and CHECK.coverage(ctx) == []
    verdict = run_gate([BakeFiles()], ctx, None)
    assert verdict.status == "passed" and verdict.coverage == []


def test_a_pass_needs_both_plants_caught():
    assert run_gate([BakeFiles()], shelf_of_planks(), None).status == "passed"


# --- reflection pictures ---------------------------------------------------------------------

def with_reflection_pixels(ctx, pixels):
    one = dataclasses.replace(ctx.bake.reflections["mid"], pixels={"lamp": pixels})
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, reflections={"mid": one}))


@pytest.mark.parametrize("name", REFLECTION_SCENES)
def test_a_bake_with_a_reflection_that_agrees_is_quiet(name):
    ctx = REFLECTION_SCENES[name]()
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == []
    assert run_gate([BakeFiles()], ctx, None).status == "passed"


@pytest.mark.parametrize("name", REFLECTION_SCENES)
def test_a_listed_reflection_file_that_is_missing_found(name):
    ctx = REFLECTION_SCENES[name]()
    ctx = with_files(ctx, ctx.bake.files - {REFLECTION_FILE})
    found = CHECK.run(ctx)
    assert [f.item for f in found] == ["bake reflection mid lamp missing"]
    assert REFLECTION_FILE in found[0].detail


@pytest.mark.parametrize("name", REFLECTION_SCENES)
def test_an_unlisted_reflection_file_found(name):
    ctx = REFLECTION_SCENES[name]()
    ctx = with_files(ctx, ctx.bake.files | {"reflect-mid-sun.exr"})
    assert [f.item for f in CHECK.run(ctx)] == ["bake reflect-mid-sun.exr extra"]


@pytest.mark.parametrize("name", REFLECTION_SCENES)
def test_a_reflection_picture_of_another_size_found(name):
    ctx = REFLECTION_SCENES[name]()
    wide = REFLECTION_SIZE
    for shape in [(wide // 2, wide - 1), (wide // 2 - 1, wide), (wide, wide)]:
        found = CHECK.run(with_reflection_pixels(ctx, np.zeros((*shape, 3), np.float32)))
        assert [f.item for f in found] == ["bake reflection mid lamp size"]
        assert f"{shape[0]} high x {shape[1]} wide" in found[0].detail
        assert f"{wide // 2} x {wide}" in found[0].detail


@pytest.mark.parametrize("name", REFLECTION_SCENES)
def test_a_reflection_picture_with_a_pixel_that_is_no_number_found(name):
    pixels = np.zeros((REFLECTION_SIZE // 2, REFLECTION_SIZE, 3), np.float32)
    pixels[0, 0, 0] = np.nan
    found = CHECK.run(with_reflection_pixels(REFLECTION_SCENES[name](), pixels))
    assert [f.item for f in found] == ["bake reflection mid lamp not finite"]


def test_a_reflection_picture_not_loaded_is_missing_not_resized():
    ctx = with_reflection_pixels(REFLECTION_SCENES["slab_and_boxes_reflecting"](), None)
    assert CHECK.run(ctx) == []


@pytest.mark.parametrize("name", REFLECTION_SCENES)
def test_all_ten_plants_are_caught_with_a_reflection(name):
    ctx = REFLECTION_SCENES[name]()
    first = min({n.rsplit("/", 1)[0] for n in ctx.bake.uv})
    assert tried_and_caught(BakeFiles(), ctx) == [
        "bake lamp missing", "bake unlisted.exr extra", "bake lamp size", "bake lamp not finite",
        "bake reflection mid lamp missing", "bake reflect-unlisted-unlisted.exr extra",
        "bake reflection mid lamp size", f"bake lamp noise {first} missing",
        f"bake lamp error {first} missing", f"bake left_out {min(ctx.bake.uv)}"]


# --- parts the bake left out of a placement's noise and error (`left_out`) ---------------------

FIRST = {"slab_and_boxes": "Box", "shelf_of_planks": "plank_a"}  # first placement, in name order
# a second part for each scene's first placement: another placement's part, renamed into it
JOIN = {"slab_and_boxes": {"box_b/body": "Box/lid"},
        "shelf_of_planks": {"plank_b/body": "plank_a/side"}}
FAULT = 4.0 * LIGHT_NOISE  # a checker the shipped density averages away: about 5.7 x the noise


def dark(ctx):
    """What a correct bake records as `left_out`: the rule read on the parts' materials."""
    return dict(no_light_map(ctx.bake))


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_a_placement_of_left_out_parts_only_needs_no_noise(name, finish):
    """The first placement holds only a glass or brass part. The bake leaves its texels out, so it
    is measured over none and records no noise for it: that is the record a correct bake writes,
    and it is quiet. The same entry missing for a matt placement still fails."""
    first = FIRST[name]
    ctx = finished(SCENES[name](), {f"{first}/body": finish})
    ctx = measured(ctx, {}, dark(ctx))
    assert ctx.bake.left_out == {f"{first}/body": dark(ctx)[f"{first}/body"]}
    assert all(first not in one.noise for one in ctx.bake.layers.values())
    assert CHECK.run(ctx) == []
    assert run_gate([BakeFiles()], ctx, None).status == "passed"
    other = min({n.rsplit("/", 1)[0] for n in ctx.bake.uv} - {first})
    assert [f.item for f in CHECK.run(without_noise(ctx, other))] == [
        f"bake lamp noise {other} missing"]


@pytest.mark.parametrize("name", SCENES)
def test_a_missing_entry_for_a_placement_only_partly_left_out_still_fails(name):
    """The first placement holds a glass part, left out, and a matt one: it is measured over the
    matt part, so its entry must be there."""
    first = FIRST[name]
    (matt,) = JOIN[name].values()
    ctx = finished(one_placement(SCENES[name](), JOIN[name]), {f"{first}/body": GLASS, matt: MATT})
    ctx = measured(ctx, {}, dark(ctx))
    assert CHECK.run(ctx) == []
    assert [f.item for f in CHECK.run(without_noise(ctx, first))] == [
        f"bake lamp noise {first} missing"]


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("name", SCENES)
def test_a_matt_part_named_in_left_out_fails_here_though_density_passes(name, finish):
    """A stale or wrong record: `left_out` names the matt part of a mixed placement, which carries
    a fault 4 x the noise. The bake measured the placement without it, so lightmap-density passes
    in silence; bake-files names the part and the gate fails."""
    first = FIRST[name]
    (matt,) = JOIN[name].values()
    ctx = finished(one_placement(SCENES[name](), JOIN[name]), {f"{first}/body": finish, matt: MATT})
    right = measured(ctx, {matt: FAULT}, dark(ctx))
    assert [f.item for f in LightmapDensity().run(right)] == [f"lightmap {first} density"]
    assert CHECK.run(right) == []
    wrong = measured(ctx, {matt: FAULT}, {**dark(ctx), matt: "Paint metal 1"})
    assert LightmapDensity().run(wrong) == [] and SeamJump().run(wrong) == []
    (found,) = CHECK.run(wrong)
    assert found.item == f"bake left_out {matt}"
    assert ("not every material on it in the baked .glb (Paint) has a diffuse share of exactly 0"
            in found.detail and f"placement {first!r}" in found.detail)
    assert run_gate([BakeFiles(), LightmapDensity()], wrong, None).status == "failed"


@pytest.mark.parametrize("name", SCENES)
def test_left_out_naming_a_part_the_glb_lacks_or_no_camera_sees_fails(name):
    ctx = finished(SCENES[name](), {f"{FIRST[name]}/body": GLASS})
    gone = dataclasses.replace(ctx.bake, left_out={**dark(ctx), "ghost/body": "Glass metal 1"})
    (found,) = CHECK.run(dataclasses.replace(ctx, bake=gone))
    assert found.item == "bake left_out ghost/body"
    assert "the baked .glb holds no such part" in found.detail
    part = f"{FIRST[name]}/body"
    uv = {k: v for k, v in ctx.bake.uv.items() if k != part}
    unseen = dataclasses.replace(ctx.bake, uv=uv, left_out=dark(ctx))
    (found,) = CHECK.run(dataclasses.replace(ctx, bake=unseen))
    assert found.item == f"bake left_out {part}" and "no camera sees it" in found.detail


def test_an_older_record_has_no_left_out_to_judge():
    ctx = finished(slab_and_boxes(), {"Box/body": GLASS})
    assert ctx.bake.left_out is None and CHECK.run(ctx) == []
    assert [u.item for u in CHECK.plants(ctx)][-1] == "bake left_out box_b/body"


def test_with_every_seen_part_dark_the_left_out_plant_is_not_applicable():
    ctx = finished(shelf_of_planks(), {f"plank_{n}/body": BRASS for n in "abc"})
    ctx = measured(ctx, {}, dark(ctx))
    (unit,) = [u for u in CHECK.plants(ctx) if u.item == "bake left_out"]
    assert unit.not_applicable
    assert CHECK.run(ctx) == []


# --- the layout that was baked ------------------------------------------------------------------


@pytest.mark.parametrize("name", LAID_OUT)
def test_a_placement_the_bake_lost_is_found_and_one_that_moves_is_quiet(name):
    """Each scene has a placement listed as live, which the baked .glb does not hold."""
    ctx = LAID_OUT[name]()
    assert CHECK.run(ctx) == [] and "mover" in ctx.layouts["room"].placements
    lost = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, live=frozenset()))
    (found,) = CHECK.run(lost)
    assert (found.item, found.rule) == ("bake placement mover missing", bake_files.PLACEMENT)
    assert found.item in {f.item for f in CHECK.run(lost, only={found.item})}


def test_a_bake_of_a_layout_the_scene_does_not_hold_is_found():
    ctx = LAID_OUT["slab_and_boxes"]()
    (found,) = CHECK.run(dataclasses.replace(ctx, layouts={}))
    assert found.item == "bake layout room missing" and found.rule == bake_files.PLACEMENT


def test_another_layout_of_the_scene_is_not_the_one_baked():
    ctx = LAID_OUT["shelf_of_planks"]()
    room = ctx.layouts["room"]
    seed = room.placements["mover"]
    hall = dataclasses.replace(room, name="hall", placements={
        "coat": dataclasses.replace(seed, id="coat")})
    assert CHECK.run(dataclasses.replace(ctx, layouts={"room": room, "hall": hall})) == []


# --- a scene that changed after its bake --------------------------------------------------------


def moved(ctx, placement: str, by: float):
    room = ctx.layouts["room"]
    place = room.placements[placement]
    x, y, z = place.position
    return dataclasses.replace(ctx, layouts={"room": dataclasses.replace(room, placements={
        **room.placements, placement: dataclasses.replace(place, position=(x, y, z + by))})})


@pytest.mark.parametrize("name", LAID_OUT)
def test_a_placement_moved_after_the_bake_is_found(name):
    """A millimetre is found, in a scene in metres. A move that float32 cannot hold is not, and a
    placement that moves was never baked."""
    ctx = LAID_OUT[name]()
    first = max(ctx.bake.uv).rsplit("/", 1)[0]
    (found,) = CHECK.run(moved(ctx, first, 0.001))
    assert (found.item, found.rule) == (f"bake part {first}/body stale", bake_files.STALE)
    assert "0.001 off" in found.detail
    assert CHECK.run(moved(ctx, first, 1e-9)) == [] == CHECK.run(moved(ctx, "mover", 1.0))


@pytest.mark.parametrize("name", LAID_OUT)
def test_a_placement_turned_after_the_bake_is_found(name):
    ctx = LAID_OUT[name]()
    room = ctx.layouts["room"]
    first = min(ctx.bake.uv).rsplit("/", 1)[0]
    turned = dataclasses.replace(room.placements[first], quaternion=(0.0, 1.0, 0.0, 0.0))
    (found,) = CHECK.run(dataclasses.replace(ctx, layouts={"room": dataclasses.replace(
        room, placements={**room.placements, first: turned})}))
    assert found.item == f"bake part {first}/body stale"


@pytest.mark.parametrize("name", LAID_OUT)
def test_a_record_that_does_not_say_what_stood_off_judges_no_move(name):
    """An older bake of a compressed .glb and one whose piece moved look the same. The run says that
    it cannot tell, and a part or a placement that is gone is still found."""
    ctx = LAID_OUT[name]()
    old = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, box_off=None))
    assert CHECK.run(old) == [] == CHECK.coverage(old)
    first = max(old.bake.uv).rsplit("/", 1)[0]
    off = moved(old, first, 0.001)
    assert CHECK.run(off) == []
    (line,) = CHECK.coverage(off)
    assert isinstance(line, Unmeasured) and f"placement {first} not compared" in line
    (plant,) = [c for u in CHECK.plants(old) for c in u.candidates if c.rule == bake_files.STALE]
    assert catches(CHECK, plant)


def test_a_piece_whose_parts_changed_after_the_bake_is_found():
    """The piece's one part is renamed: the bake lit a part that is gone, and lacks the new one."""
    ctx = LAID_OUT["shelf_of_planks"]()
    ((key, geom),) = [(k, g) for k, g in ctx.pieces.items() if "body" in g.parts]
    renamed = dataclasses.replace(geom, parts={"board": geom.parts["body"]})
    found = {f.item: f.detail for f in CHECK.run(
        dataclasses.replace(ctx, pieces={**ctx.pieces, key: renamed}))}
    assert len(found) == 6 and "has no such part" in found["bake part plank_a/body stale"]
    assert "the baked .glb lacks it" in found["bake part plank_a/board stale"]


def test_a_placement_taken_out_after_the_bake_is_found():
    ctx = LAID_OUT["slab_and_boxes"]()
    room = ctx.layouts["room"]
    kept = {k: v for k, v in room.placements.items() if k != "slab"}
    (found,) = CHECK.run(dataclasses.replace(
        ctx, layouts={"room": dataclasses.replace(room, placements=kept)}))
    assert found.item == "bake part slab/body stale" and "no longer places" in found.detail
