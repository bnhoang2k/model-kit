"""Check pattern-blank: a baked pattern picture that holds one value draws nothing.

Items: `picture <where> <name> <role> blank`. `<where>` is `<pack>:<piece> <part>` for the pack's
file and `bake <placement>/<part>` for the baked layout's file; `<name>` is the material's key.
The scenes are `material_scenes`. Each fault is built here from the file's table, never from the
check's own functions.
"""

import dataclasses

import pytest

from model_kit.core import gate
from model_kit.core.checks import pattern_blank
from model_kit.core.checks.pattern_blank import PatternBlank
from model_kit.core.metagate import Unmeasured, run_gate

from .bake_scenes import slab_and_boxes
from .material_scenes import glb, panel_row, plank_shelf
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base, refuses_the_core, tried_and_caught

CHECK = PatternBlank()
BOTH = [panel_row, plank_shelf]
# For each scene: the pack file's node, the baked file's node, the material, and `<where>` in the
# pack's file and in the baked file.
SPOT = {"panel_row": ("Window/sill", "win/sill", "Planks", "kit:Window sill", "bake win/sill"),
        "plank_shelf": ("Shelf/board", "shelf/board", "Plank", "shop:Shelf board",
                        "bake shelf/board")}


def items(ctx):
    return {f.item for f in CHECK.run(ctx)}


def table_of(ctx, file):
    return ctx.bake.materials if file == "bake" else next(iter(ctx.materials.values()))


def put(ctx, file, node, entries):
    if file == "bake":
        table = {**ctx.bake.materials, node: tuple(entries)}
        return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, materials=table))
    (pack, old), = ctx.materials.items()
    return dataclasses.replace(ctx, materials={pack: {**old, node: tuple(entries)}})


def with_stats(ctx, make, file, role, change):
    """The scene with `change(stats)` as the statistics of one picture of the pattern's material
    (`None` for a picture with no statistics)."""
    node = SPOT[make.__name__][0 if file == "pack" else 1]
    key = SPOT[make.__name__][2]

    def one(m):
        if m is None or m.key != key:
            return m
        p = m.picture(role)
        stats = None if change is None else change(p.stats)
        return m.with_picture(role, dataclasses.replace(p, stats=stats))
    return put(ctx, file, node, [one(m) for m in table_of(ctx, file)[node]])


def flat(stats):
    """One code in every channel."""
    return dataclasses.replace(stats, lo=(77,) * len(stats.lo), hi=(77,) * len(stats.hi))


def words(make, file, role):
    """The item's words after `picture`, without its last word."""
    _node, _bnode, key, pack_where, bake_where = SPOT[make.__name__]
    return f"{pack_where if file == 'pack' else bake_where} {key} {role}"


def item_of(make, file, role):
    return f"picture {words(make, file, role)} blank"


# --- the check ---------------------------------------------------------------------------------


def test_registered_and_cites_its_principle():
    assert gate.CHECKS["pattern-blank"] is PatternBlank
    assert list(gate.CHECKS)[-1] == "coverage"
    assert CHECK.kinds == frozenset()
    assert CHECK.principle.endswith(".") and ". " not in CHECK.principle
    assert "http" in CHECK.source and "measured in Blender 5.2" in CHECK.source


@pytest.mark.parametrize("make", BOTH)
def test_a_clean_scene_has_no_finding(make):
    ctx = make()
    assert CHECK.run(ctx) == []
    verdict = run_gate([CHECK], ctx, None)  # its plants are caught too
    assert verdict.status == "passed" and verdict.coverage == []


@pytest.mark.parametrize("role", ["base", "roughness", "normal"])
@pytest.mark.parametrize("file", ["pack", "bake"])
@pytest.mark.parametrize("make", BOTH)
def test_a_constant_picture_fires_in_each_file(make, file, role):
    ctx = with_stats(make(), make, file, role, flat)
    assert items(ctx) == {item_of(make, file, role)}
    assert items(ctx) == {f.item for f in CHECK.run(ctx, only={item_of(make, file, role)})}


@pytest.mark.parametrize("file", ["pack", "bake"])
@pytest.mark.parametrize("make", BOTH)
def test_a_normal_map_that_holds_one_flat_vector_fires(make, file):
    """Blender's Bump node at its default distance bakes a flat normal map: one code in red and
    green. Its blue channel is not read."""
    def flat_normal(stats):
        return dataclasses.replace(stats, lo=(128, 128, 20), hi=(128, 128, 255))
    ctx = with_stats(make(), make, file, "normal", flat_normal)
    assert items(ctx) == {item_of(make, file, "normal")}


@pytest.mark.parametrize("file", ["pack", "bake"])
@pytest.mark.parametrize("make", BOTH)
def test_a_roughness_picture_is_read_by_its_green_channel_only(make, file):
    """Blender's exporter rewrites red and blue of a roughness picture: they may vary while the
    green channel, the one the picture is read by, holds one code."""
    def flat_green(stats):
        return dataclasses.replace(stats, lo=(0, 100, 0), hi=(255, 100, 255))

    def flat_red_blue(stats):
        return dataclasses.replace(stats, lo=(100, 0, 100), hi=(100, 255, 100))
    ctx = with_stats(make(), make, file, "roughness", flat_green)
    assert items(ctx) == {item_of(make, file, "roughness")}
    ctx = with_stats(make(), make, file, "roughness", flat_red_blue)
    assert items(ctx) == set()


@pytest.mark.parametrize("file", ["pack", "bake"])
@pytest.mark.parametrize("make", BOTH)
def test_a_picture_with_no_statistics_is_unmeasured_not_blank(make, file):
    ctx = with_stats(make(), make, file, "normal", None)
    assert CHECK.run(ctx) == []
    lines = CHECK.coverage(ctx)
    assert lines and all(isinstance(line, Unmeasured) for line in lines)
    assert any(words(make, file, "normal") in line for line in lines)
    assert run_gate([CHECK], ctx, None).status == "partial"


def test_a_picture_on_a_primitive_with_no_key_is_unmeasured():
    ctx = panel_row()
    sill = ctx.materials["kit"]["Window/sill"]
    nameless = dataclasses.replace(sill[0], key=None)
    faulted = put(ctx, "pack", "Window/sill", [nameless, *sill])
    assert CHECK.run(faulted) == []
    assert any("Window/sill" in line and isinstance(line, Unmeasured)
               for line in CHECK.coverage(faulted))


def test_a_material_is_found_by_key_among_several_primitives():
    ctx = panel_row()
    sill = ctx.materials["kit"]["Window/sill"]
    base = sill[0].picture("base")
    flat_one = sill[0].with_picture("base", dataclasses.replace(base, stats=flat(base.stats)))
    faulted = put(ctx, "pack", "Window/sill", [glb("Other", {}), flat_one])
    assert items(faulted) == {"picture kit:Window sill Planks base blank"}


def _two_primitives(first_stats, second_stats):
    """The panel row's sill with a second primitive of the same key after the first: each holds a
    `normal` picture with the statistics given (`None` for no statistics)."""
    ctx = panel_row()
    sill = ctx.materials["kit"]["Window/sill"][0]
    normal = sill.picture("normal")

    def made(stats):
        return sill.with_picture("normal", dataclasses.replace(normal, stats=stats))
    return put(ctx, "pack", "Window/sill", [made(first_stats), made(second_stats)])


def test_a_blank_second_primitive_of_one_key_is_found():
    drawn = panel_row().materials["kit"]["Window/sill"][0].picture("normal").stats
    ctx = _two_primitives(drawn, flat(drawn))
    assert items(ctx) == {"picture kit:Window sill Planks normal blank"}


def test_a_blank_second_primitive_is_found_when_the_first_has_no_statistics():
    drawn = panel_row().materials["kit"]["Window/sill"][0].picture("normal").stats
    ctx = _two_primitives(None, flat(drawn))
    assert items(ctx) == {"picture kit:Window sill Planks normal blank"}
    lines = CHECK.coverage(ctx)  # the picture with no statistics is still said to be unmeasured
    assert len(lines) == 1 and isinstance(lines[0], Unmeasured)
    assert "kit:Window sill Planks normal" in lines[0]


def test_two_primitives_of_one_key_with_pictures_that_draw_are_quiet_and_planted():
    drawn = panel_row().materials["kit"]["Window/sill"][0].picture("normal").stats
    ctx = _two_primitives(drawn, drawn)
    assert CHECK.run(ctx) == []
    assert run_gate([CHECK], ctx, None).status == "passed"  # its plants are caught too


# --- what it leaves out ------------------------------------------------------------------------


@pytest.mark.parametrize("make", [lambda: piece_ctx(post_on_base()), slab_and_boxes])
def test_a_scene_with_no_materials_says_nothing(make):
    ctx = make()
    assert CHECK.run(ctx) == [] and list(CHECK.plants(ctx)) == [] and CHECK.coverage(ctx) == []
    assert run_gate([CHECK], ctx, None).coverage == []


def test_a_scene_whose_files_carry_no_picture_says_so_once():
    ctx = panel_row()

    def bare(table):
        return {node: tuple(dataclasses.replace(m, pictures=()) for m in entries)
                for node, entries in table.items()}
    plain = dataclasses.replace(ctx, materials={"kit": bare(ctx.materials["kit"])},
                                bake=dataclasses.replace(ctx.bake,
                                                         materials=bare(ctx.bake.materials)))
    assert CHECK.run(plain) == [] and CHECK.coverage(plain) == []
    verdict = run_gate([CHECK], plain, None)
    assert verdict.status == "passed" and verdict.coverage == [
        "pattern-blank: not applicable (no keyed material carries a picture): the scene"]


def test_a_scene_with_no_table_is_unmeasured():
    ctx = panel_row()
    bare = dataclasses.replace(ctx, materials={})
    assert CHECK.run(bare) == []
    assert any(isinstance(line, Unmeasured) and "kit" in line for line in CHECK.coverage(bare))
    assert run_gate([CHECK], bare, None).status == "partial"


def test_a_scene_with_no_bake_measures_the_pack_file_only():
    ctx = dataclasses.replace(plank_shelf(), bake=None)
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == []
    assert all("bake" not in u.item for u in CHECK.plants(ctx))
    assert any(u.candidates for u in CHECK.plants(ctx))


def test_a_placement_id_that_names_two_pieces_is_unmeasured():
    ctx = plank_shelf()
    layout = ctx.layouts["shop"]
    other = dataclasses.replace(layout, name="other", placements={
        "shelf": dataclasses.replace(layout.placements["shelf"], piece="Jar")})
    both = dataclasses.replace(ctx, layouts={**ctx.layouts, "other": other})
    flat_board = with_stats(both, plank_shelf, "bake", "normal", flat)
    assert all("shelf/board" not in f.item for f in CHECK.run(flat_board))
    assert any("shelf" in line and isinstance(line, Unmeasured) for line in CHECK.coverage(both))


# --- the plants --------------------------------------------------------------------------------


@pytest.mark.parametrize("make", BOTH)
def test_each_file_has_a_plant_and_it_is_caught(make):
    assert len(tried_and_caught(CHECK, make())) == 2


@pytest.mark.parametrize("make", BOTH)
def test_a_plant_never_calls_the_checks_own_verdict(make, monkeypatch):
    refuses_the_core(monkeypatch, pattern_blank, "_blank_pictures")
    assert all(u.candidates for u in CHECK.plants(make()))


@pytest.mark.parametrize("make", BOTH)
def test_a_plant_leaves_the_scenes_own_tables_as_they_were(make):
    ctx = make()

    def snapshot():
        return {(f, n): [(m.name, m.key, repr(m.values), m.pictures) for m in e if m]
                for f in ("pack", "bake") for n, e in table_of(ctx, f).items()}

    before = snapshot()
    for u in CHECK.plants(ctx):
        for p in u.candidates:
            assert p.ctx is not ctx
    assert snapshot() == before


@pytest.mark.parametrize("make", BOTH)
def test_a_file_whose_pictures_have_no_statistics_has_nothing_to_plant(make):
    ctx = make()
    for role in ("base", "roughness", "normal"):
        ctx = with_stats(ctx, make, "pack", role, None)
    units = CHECK.plants(ctx)
    assert any(u.not_applicable and "packed file" in u.not_applicable for u in units)
    assert any(u.candidates for u in units)  # the baked file still has one
