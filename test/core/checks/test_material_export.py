"""Check material-export: a pack's materials and the files that carry them agree.

Items: `material <where> <name> missing`, `<field> dropped`, `<field> differs`, `<field>
undeclared` and `<role> moved`. `<where>` is `<pack>:<piece> <part>` for the pack's file and
`bake <placement>/<part>` for the baked layout's file. The scenes are `material_scenes`. Each
fault is built here from the file's table, never from the check's own functions.
"""

import dataclasses

import numpy as np
import pytest

from model_kit.core import gate
from model_kit.core.checks import material_export
from model_kit.core.checks.material_export import NO_PICTURE, SCALE, UV_SET, MaterialExport
from model_kit.core.metagate import Unmeasured, run_gate

from .bake_scenes import slab_and_boxes
from .material_scenes import PACK_OF, TARGETS, _pack, f32, glb, panel_row, plank_shelf
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base, refuses_the_core, tried_and_caught

CHECK = MaterialExport()
BOTH = [panel_row, plank_shelf]
RULES = ["missing", "dropped", "differs", "undeclared", "moved"]
PACK_OF_NAME = {pack: name for name, pack in PACK_OF.items()}
UNDECLARED = {"sheen.roughness": 0.25, "ior": 1.25}  # a value off glTF's default


def items(ctx):
    return {f.item for f in CHECK.run(ctx)}


# --- the faults, built on a copy of one table --------------------------------------------------


def table_of(ctx, file):
    return ctx.bake.materials if file == "bake" else next(iter(ctx.materials.values()))


def put(ctx, file, node, entries):
    """The scene with one node's primitives replaced; every other table stays the scene's."""
    if file == "bake":
        table = {**ctx.bake.materials, node: tuple(entries)}
        return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, materials=table))
    (pack, old), = ctx.materials.items()
    return dataclasses.replace(ctx, materials={pack: {**old, node: tuple(entries)}})


def edit(ctx, file, node, key, change):
    """The scene with `change` applied to each primitive of `node` that carries `key`."""
    entries = table_of(ctx, file)[node]
    return put(ctx, file, node, [change(m) if m is not None and m.key == key else m
                                 for m in entries])


def _copy(values):
    return {k: _copy(v) if isinstance(v, dict) else v for k, v in values.items()}


def without_field(path):
    def change(m):
        values = _copy(m.values)
        head, _, rest = path.partition(".")
        if rest:
            del values[head][rest]
        else:
            del values[head]
        return dataclasses.replace(m, values=values)
    return change


def with_field(path, value):
    def change(m):
        values = _copy(m.values)
        head, _, rest = path.partition(".")
        if rest:
            values.setdefault(head, {})[rest] = value
        else:
            values[head] = value
        return dataclasses.replace(m, values=values)
    return change


def step(value):
    """The next float32 above `value` (each component of a colour)."""
    if isinstance(value, tuple):
        return (step(value[0]),) + value[1:]
    return float(np.nextafter(np.float32(value), np.float32(np.inf)))


def one_step_off(path):
    def change(m):
        head, _, rest = path.partition(".")
        held = m.values[head][rest] if rest else m.values[head]
        return with_field(path, step(held))(m)
    return change


def picture_change(role, how):
    def change(m):
        out = []
        for p in m.pictures:
            if p.role != role:
                out.append(p)
            elif how == "scale":
                out.append(dataclasses.replace(p, scale=(step(p.scale[0]), p.scale[1])))
            elif how == "uv":
                out.append(dataclasses.replace(p, tex_coord=1))
        return dataclasses.replace(m, pictures=tuple(out))
    return change


def scene(make):
    return make()


def where(ctx, file, node):
    if file == "bake":
        return f"bake {node}"
    piece, _, part = node.partition("/")
    return f"{next(iter(ctx.packs))}:{piece} {part}"


def fault(ctx, file, rule, how="scale"):
    """The faulted scene and the one item the check must report on it, for `rule` in `file`."""
    pack_node, bake_node, material, field = TARGETS[PACK_OF_NAME[next(iter(ctx.packs))]][rule]
    node = bake_node if file == "bake" else pack_node
    item = f"material {where(ctx, file, node)} {material} {field} {rule}" if field else \
        f"material {where(ctx, file, node)} {material} {rule}"
    if rule == "missing":
        entries = [m for m in table_of(ctx, file)[node] if m is None or m.key != material]
        return put(ctx, file, node, entries), item
    if rule == "dropped":
        return edit(ctx, file, node, material, without_field(field)), item
    if rule == "differs":
        return edit(ctx, file, node, material, one_step_off(field)), item
    if rule == "undeclared":
        return edit(ctx, file, node, material, with_field(field, UNDECLARED[field])), item
    return edit(ctx, file, node, material, picture_change(field, how)), item


# --- the check ---------------------------------------------------------------------------------


def test_registered_and_cites_its_principle():
    assert gate.CHECKS["material-export"] is MaterialExport
    assert list(gate.CHECKS)[-1] == "coverage"
    assert CHECK.kinds == frozenset()
    assert CHECK.principle.endswith(".") and ". " not in CHECK.principle
    assert "http" in CHECK.source


@pytest.mark.parametrize("make", BOTH)
def test_a_clean_scene_has_no_finding(make):
    ctx = scene(make)
    assert CHECK.run(ctx) == []
    verdict = run_gate([CHECK], ctx, None)  # its plants are caught too
    assert verdict.status == "passed" and verdict.coverage == []


@pytest.mark.parametrize("make", BOTH)
@pytest.mark.parametrize("file", ["pack", "bake"])
@pytest.mark.parametrize("rule", RULES)
def test_each_rule_fires_on_its_own_fault(make, file, rule):
    ctx, item = fault(scene(make), file, rule)
    assert items(ctx) == {item}
    assert items(ctx) == {f.item for f in CHECK.run(ctx, only={item})}


@pytest.mark.parametrize("how", ["scale", "uv", "absent"])
@pytest.mark.parametrize("file", ["pack", "bake"])
def test_a_picture_that_moved_in_each_way_fires(how, file):
    ctx = scene(panel_row)
    node = "Window/sill" if file == "pack" else "win/sill"
    if how == "absent":
        def change(m):
            return dataclasses.replace(m, pictures=tuple(p for p in m.pictures
                                                          if p.role != "normal"))
        faulted = edit(ctx, file, node, "Planks", change)
        role = "normal"
    else:
        faulted = edit(ctx, file, node, "Planks", picture_change("roughness", how))
        role = "roughness"
    (found,) = CHECK.run(faulted)
    assert found.item == f"material {where(ctx, file, node)} Planks {role} moved"
    assert found.rule == {"scale": SCALE, "uv": UV_SET, "absent": NO_PICTURE}[how]


def test_a_picture_with_two_faults_has_a_finding_for_each():
    ctx = scene(panel_row)
    for how in ("scale", "uv"):
        ctx = edit(ctx, "pack", "Window/sill", "Planks", picture_change("roughness", how))
    assert [f.rule for f in CHECK.run(ctx)] == [UV_SET, SCALE]


def test_a_scale_off_by_the_exact_tile_is_quiet_and_off_by_a_step_fires():
    ctx = scene(plank_shelf)  # tile 1.0 x 0.2 m: the scale is 1 and 5
    picture = table_of(ctx, "pack")["Shelf/board"][0].pictures[0]
    assert picture.scale == (1.0, f32(5.0))
    wrong, item = fault(ctx, "pack", "moved")
    assert items(wrong) == {item}


def test_a_value_that_rounds_to_the_same_float32_is_quiet():
    ctx = scene(panel_row)
    held = table_of(ctx, "pack")["Panel/face"][0].values["roughness"]
    assert held != 0.6 and np.float32(held) == np.float32(0.6)  # the file's number is the rounded one
    assert CHECK.run(ctx) == []


def test_a_rotation_in_degrees_is_not_the_files_radians():
    ctx = scene(panel_row)
    faulted = edit(ctx, "pack", "Panel/frame", "Steel", with_field("anisotropy.rotation_rad", 30.0))
    assert items(faulted) == {"material kit:Panel frame Steel anisotropy.rotation_deg differs"}


def test_two_primitives_that_carry_one_key_are_each_compared():
    ctx = scene(panel_row)
    oak, steel = table_of(ctx, "pack")["Panel/face"]
    bad = dataclasses.replace(oak, values={**oak.values, "metal": 0.5})
    faulted = put(ctx, "pack", "Panel/face", [oak, bad, steel])
    assert items(faulted) == {"material kit:Panel face Oak metal differs"}


def test_a_renamed_material_is_quiet():
    ctx = scene(plank_shelf)
    names = [m.name for m in ctx.bake.materials["jar_b/body"]]
    assert names == ["Dye.001"]
    assert [m.name for m in ctx.bake.materials["jar_a/body"]] == ["Dye"]
    assert CHECK.run(ctx) == []


def test_merged_primitives_are_quiet():
    ctx = scene(panel_row)
    oak, steel = table_of(ctx, "pack")["Panel/face"]
    ctx = put(ctx, "pack", "Panel/face", [oak, steel, oak])  # 3 primitives in the pack file
    ctx = put(ctx, "bake", "left/face", [steel, oak])  # 2 in the bake
    assert len(ctx.materials["kit"]["Panel/face"]) == 3 and len(ctx.bake.materials["left/face"]) == 2
    assert CHECK.run(ctx) == []


def test_a_declared_default_is_not_dropped():
    ctx = scene(plank_shelf)
    assert ctx.packs["shop"].materials["Dye"].ior == 1.5  # the pack says ior 1.5 ...
    assert "ior" not in ctx.materials["shop"]["Jar/body"][0].values  # ... the file says nothing
    assert CHECK.run(ctx) == []


def test_a_default_in_the_file_where_the_pack_declares_it_is_quiet():
    ctx = scene(plank_shelf)
    with_ior = edit(ctx, "pack", "Jar/body", "Dye", with_field("ior", 1.5))
    assert CHECK.run(with_ior) == []


def test_a_primitive_with_no_material_is_skipped():
    ctx = scene(panel_row)
    entries = (None,) + table_of(ctx, "pack")["Panel/pad"]
    assert CHECK.run(put(ctx, "pack", "Panel/pad", entries)) == []


def test_a_part_with_no_node_in_the_file_is_missing():
    ctx = scene(panel_row)
    table = {k: v for k, v in ctx.materials["kit"].items() if k != "Panel/pad"}
    faulted = dataclasses.replace(ctx, materials={"kit": table})
    assert items(faulted) == {"material kit:Panel pad Felt missing"}


def test_a_material_the_file_names_by_another_key_is_missing():
    ctx = scene(panel_row)
    other = glb("Other", {})
    faulted = put(ctx, "pack", "Panel/pad", [other])
    assert items(faulted) == {"material kit:Panel pad Felt missing",
                              "material kit:Panel pad Other extra"}


# --- what it leaves out ------------------------------------------------------------------------


def test_a_scene_with_no_table_is_unmeasured():
    ctx = scene(panel_row)
    bare = dataclasses.replace(ctx, materials={})
    assert not [f for f in CHECK.run(bare) if f.item.startswith("material kit:")]
    lines = CHECK.coverage(bare)
    assert lines and all(isinstance(line, Unmeasured) for line in lines)
    assert "kit" in lines[0]
    assert run_gate([CHECK], bare, None).status == "partial"


def test_a_bake_with_no_table_is_unmeasured():
    ctx = scene(panel_row)
    bare = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, materials={}))
    lines = CHECK.coverage(bare)
    assert lines and all(isinstance(line, Unmeasured) for line in lines)
    assert run_gate([CHECK], bare, None).status == "partial"


def test_a_scene_with_no_bake_measures_the_pack_file_only():
    ctx = dataclasses.replace(scene(plank_shelf), bake=None)
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == []
    assert all("bake" not in u.item for u in CHECK.plants(ctx))
    assert any(u.candidates for u in CHECK.plants(ctx))


@pytest.mark.parametrize("make", [lambda: piece_ctx(post_on_base()), slab_and_boxes])
def test_a_pack_with_no_materials_says_nothing(make):
    ctx = make()
    assert CHECK.run(ctx) == [] and list(CHECK.plants(ctx)) == [] and CHECK.coverage(ctx) == []
    assert run_gate([CHECK], ctx, None).coverage == []


def test_a_placement_id_that_names_two_pieces_is_unmeasured():
    ctx = scene(plank_shelf)
    layout = ctx.layouts["shop"]
    other = dataclasses.replace(layout, name="other", placements={
        "jar_a": dataclasses.replace(layout.placements["jar_a"], piece="Shelf")})
    both = dataclasses.replace(ctx, layouts={**ctx.layouts, "other": other})
    lines = CHECK.coverage(both)
    assert any("jar_a" in line and isinstance(line, Unmeasured) for line in lines)
    assert all("jar_a" not in f.item for f in CHECK.run(both))


# --- a placement id shared by several layouts --------------------------------------------------


def _shared_id_scene(baked, other, packs, tables):
    """The plank shelf with its layouts replaced by `baked` and `other` (each `{id: (pack, piece)}`),
    its packs and pack-file tables by `packs` and `tables`, and a baked table holding one bare
    node for each id of `baked`."""
    base = plank_shelf()
    seed = base.layouts["shop"].placements["shelf"]

    def layout(name, placed):
        return dataclasses.replace(base.layouts["shop"], name=name, placements={
            pid: dataclasses.replace(seed, id=pid, pack=p, piece=q)
            for pid, (p, q) in placed.items()})

    table = {f"{pid}/body": (None,) for pid in baked}
    return dataclasses.replace(
        base, packs=packs, layouts={"baked": layout("baked", baked), "other": layout("other", other)},
        materials=tables, bake=dataclasses.replace(base.bake, materials=table))


def _bare_pack():
    return _pack("bare", {}, {"Lamp": {"body": []}, "Stand": {"body": []}})


def test_an_id_a_bare_pack_and_a_material_pack_share_is_unmeasured_not_missing():
    base = plank_shelf()
    ctx = _shared_id_scene({"lamp": ("bare", "Lamp")}, {"lamp": ("shop", "Jar")},
                           {"shop": base.packs["shop"], "bare": _bare_pack()}, base.materials)
    assert CHECK.run(ctx) == []  # the bake's `lamp/` nodes are the bare lamp's, not the jar's
    assert any("lamp" in line and isinstance(line, Unmeasured) for line in CHECK.coverage(ctx))


def test_an_id_two_layouts_give_to_one_piece_is_still_measured():
    ctx = plank_shelf()
    other = dataclasses.replace(ctx.layouts["shop"], name="copy")
    both = dataclasses.replace(ctx, layouts={**ctx.layouts, "copy": other})
    assert CHECK.coverage(both) == [] and CHECK.run(both) == []
    faulted, item = fault(both, "bake", "missing")
    assert items(faulted) == {item}


def test_an_id_two_bare_pieces_share_says_nothing():
    ctx = _shared_id_scene({"lamp": ("bare", "Lamp")}, {"lamp": ("bare", "Stand")},
                           {"bare": _bare_pack()}, {})
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == [] and list(CHECK.plants(ctx)) == []


def test_a_bake_that_records_its_layout_is_read_by_that_layout_alone():
    """Another layout gives one of its ids to another piece. The baked layout says what it is."""
    ctx = plank_shelf()
    shop = ctx.layouts["shop"]
    other = dataclasses.replace(shop, name="other", placements={
        "jar_a": dataclasses.replace(shop.placements["jar_a"], piece="Shelf")})
    both = dataclasses.replace(ctx, layouts={"shop": shop, "other": other},
                               bake=dataclasses.replace(ctx.bake, layout="shop"))
    assert CHECK.run(both) == [] and CHECK.coverage(both) == []
    faulted, item = fault(both, "bake", "missing")
    assert items(faulted) == {item}


# --- a primitive the part does not name --------------------------------------------------------


@pytest.mark.parametrize("make", BOTH)
@pytest.mark.parametrize("file", ["pack", "bake"])
def test_a_primitive_of_a_material_the_part_does_not_name_is_found(make, file):
    ctx = make()
    pack_node, bake_node, _, _ = TARGETS[PACK_OF_NAME[next(iter(ctx.packs))]]["missing"]
    node = bake_node if file == "bake" else pack_node
    entries = table_of(ctx, file)[node]
    extra = dataclasses.replace(next(m for m in entries if m), key="Rust", name="Rust")
    faulted = put(ctx, file, node, [*entries, extra])
    (found,) = CHECK.run(faulted)
    assert found.item == f"material {where(ctx, file, node)} Rust extra"
    assert found.rule == material_export.EXTRA and "Rust" in found.detail
    plain = dataclasses.replace(extra, key="", name="slot")
    assert CHECK.run(put(ctx, file, node, [*entries, plain])) == []  # a plain style slot


def test_a_part_that_names_no_material_is_read_too():
    ctx = plank_shelf()
    pack = ctx.packs["shop"]
    jar = pack.pieces["Jar"]
    bare = dataclasses.replace(jar, parts=tuple(dataclasses.replace(p, materials=())
                                                for p in jar.parts))
    ctx = dataclasses.replace(ctx, packs={"shop": dataclasses.replace(
        pack, pieces={**pack.pieces, "Jar": bare})})
    found = CHECK.run(ctx)
    assert found and {f.rule for f in found} == {material_export.EXTRA}
    assert all("Jar" in f.item or "jar" in f.item for f in found)


# --- the plants --------------------------------------------------------------------------------


@pytest.mark.parametrize("make", BOTH)
def test_each_rule_has_a_plant_in_each_file_and_it_is_caught(make):
    ctx = scene(make)
    assert len(tried_and_caught(CHECK, ctx)) == len(MaterialExport.rules) * 2


@pytest.mark.parametrize("make", BOTH)
def test_a_plant_never_calls_the_checks_own_rules(make, monkeypatch):
    ctx = scene(make)
    refuses_the_core(monkeypatch, material_export, "_missing", "_dropped", "_differs",
                     "_undeclared", "_moved")
    assert all(u.candidates for u in CHECK.plants(ctx))


@pytest.mark.parametrize("make", BOTH)
def test_a_plant_leaves_the_scenes_own_tables_as_they_were(make):
    ctx = scene(make)

    def snapshot():
        return {(f, n): [(m.name, m.key, repr(m.values), m.pictures) for m in e if m]
                for f in ("pack", "bake") for n, e in table_of(ctx, f).items()}

    before = snapshot()
    for u in CHECK.plants(ctx):
        for p in u.candidates:
            assert p.ctx is not ctx
    assert snapshot() == before
