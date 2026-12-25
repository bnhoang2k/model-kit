"""Check standing, layout standing: a placement with no `on` and no `rests_on` has its lowest point
at the layout's floor, within its piece's contact length, or it stands on nothing.

The scenes are the clearance tests' shop (a bench, a lamp on its socket, a second lamp apart) and
yard (boxes of the pack `kit`), plus the humanoid test body's layout for a rigged piece. Items are
`<layout> <placement> stands on nothing`.
"""

import dataclasses

import pytest

from model_kit.core import gate
from model_kit.core.checks import pieces, standing
from model_kit.core.checks.standing import Standing
from model_kit.core.metagate import Unmeasured, run_gate
from model_kit.core.scene import PieceGeom
from model_kit.core.tolerances import CALIBRATION_FAIL

from ..bodies.humanoid import humanoid_scene
from ..shapes import box
from .piece_scenes import refuses_the_core, tried_and_caught
from .sight_scenes import unviewed
from .test_clearance import SIDE, TOUCH, at, kit_geometry, shop_scene, shop_with_lamp_resting, yard


def findings(ctx, only=None):
    return Standing().run(ctx, only=only)


def items(ctx):
    return sorted(f.item for f in findings(ctx))


def placed(ctx, layout, pid, **fields):
    """The scene with one placement's fields replaced."""
    one = dataclasses.replace(ctx.layouts[layout].placements[pid], **fields)
    new = dataclasses.replace(ctx.layouts[layout],
                              placements={**ctx.layouts[layout].placements, pid: one})
    return dataclasses.replace(ctx, layouts={**ctx.layouts, layout: new})


def lamp_up(rests_on=None):
    """The shop with its second lamp 0.56 m up, in the air, and (optionally) resting on the bench."""
    return placed(shop_scene(), "shop", "Lamp_2", position=(3.0, 0.56, 0.0), rests_on=rests_on)


def resting_yard():
    """A slab on the floor and a block set on it, with a second slab apart on the floor."""
    return yard(at("slab", "Slab"), at("block", "Block", 0.0, 0.05, 0.0, rests_on="slab"),
                at("other", "Slab", 2.0))


# --- the rule ---------------------------------------------------------------------------------


def test_the_check_is_registered_for_assembly_pieces_and_cites_its_source():
    assert gate.CHECKS["standing"] is Standing
    assert Standing.name == "standing" and Standing.kinds == frozenset({"assembly"})
    assert "Baraff" in Standing.source and "D50" in Standing.source
    assert Standing.principle


def test_a_lamp_in_the_air_with_no_support_stands_on_nothing():
    (found,) = findings(lamp_up())
    assert (found.check, found.item) == ("standing", "shop Lamp_2 stands on nothing")
    assert "0.5600 above the layout's floor" in found.detail


def test_the_same_lamp_resting_on_the_bench_is_not_judged():
    assert findings(lamp_up(rests_on="Bench_1")) == []


def test_a_piece_on_a_mount_is_not_judged():
    ctx = shop_scene()
    assert ctx.layouts["shop"].placements["Lamp_1"].on is not None  # 0.46 up, plugged in
    assert items(ctx) == []


def test_two_placements_on_one_floor_are_quiet():
    assert items(shop_scene()) == []
    assert items(yard(at("a", "Block"), at("b", "Block", 1.0))) == []


def test_the_floor_is_the_lowest_placement_not_height_zero():
    assert items(yard(at("a", "Block", 0.0, 5.0, 0.0), at("b", "Block", 1.0, 5.0, 0.0))) == []
    assert items(yard(at("a", "Block", 0.0, 5.0, 0.0), at("b", "Block", 1.0, 6.0, 0.0))) == [
        "yard b stands on nothing"]


def test_the_limit_is_the_pieces_own_contact_length():
    assert items(yard(at("a", "Block"), at("b", "Block", 1.0, 0.5 * TOUCH, 0.0))) == []
    assert items(yard(at("a", "Block"), at("b", "Block", 1.0, 2 * TOUCH, 0.0))) == [
        "yard b stands on nothing"]


def test_against_alone_carries_nothing():
    ctx = yard(at("a", "Block"), at("b", "Block", SIDE, 1.0, 0.0, against=("a",)))
    assert items(ctx) == ["yard b stands on nothing"]


def test_a_cable_does_not_set_the_floor():
    geometry = kit_geometry()
    geometry["kit:Block"] = PieceGeom("Block", {"body": box((0, 0, 0), (SIDE, SIDE, SIDE)),
                                                "cord": box((-1.0, -3.0, 0.05), (1.0, -2.9, 0.06))})
    assert items(yard(at("a", "Block"), at("b", "Block", 1.0), geometry=geometry)) == []


def test_a_resting_piece_sunk_below_the_floor_does_not_lower_it():
    ctx = yard(at("a", "Block"), at("b", "Block", 1.0),
               at("c", "Block", 0.0, -1.0, 0.0, rests_on="a"))
    assert items(ctx) == []


def test_a_piece_on_a_mount_sunk_below_the_floor_does_not_lower_it():
    ctx = placed(shop_scene(), "shop", "Lamp_1", position=(0.25, -1.0, -0.1))
    assert items(ctx) == []


def test_a_sunk_free_piece_is_named_in_the_finding_of_the_others():
    ctx = yard(at("a", "Block"), at("b", "Block", 1.0, -1.0, 0.0), at("c", "Block", 2.0))
    found = {f.item: f.detail for f in findings(ctx)}
    assert sorted(found) == ["yard a stands on nothing", "yard c stands on nothing"]
    assert all("the lowest point of `b`" in d for d in found.values())


def test_only_scopes_the_run_to_the_named_items():
    ctx = yard(at("a", "Block"), at("b", "Block", 1.0, 1.0, 0.0), at("c", "Block", 2.0, 2.0, 0.0))
    assert items(ctx) == ["yard b stands on nothing", "yard c stands on nothing"]
    assert [f.item for f in findings(ctx, only={"yard c stands on nothing"})] == [
        "yard c stands on nothing"]


# --- what is left out, and what cannot be measured --------------------------------------------


def test_a_piece_with_no_view_is_unmeasured_and_judged_on_nothing():
    ctx = unviewed(lamp_up())
    assert findings(ctx) == []
    lines = [x for x in Standing().coverage(ctx) if isinstance(x, Unmeasured)]
    assert lines and any("shop Lamp_2" in x and "no view" in x for x in lines)
    assert run_gate([Standing()], ctx, None).status == "partial"


def test_a_piece_with_no_geometry_is_unmeasured():
    geometry = {k: v for k, v in kit_geometry().items() if k != "kit:Slab"}
    ctx = yard(at("a", "Block"), at("b", "Slab", 1.0, 1.0, 0.0), geometry=geometry)
    assert items(ctx) == []
    (line,) = [x for x in Standing().coverage(ctx) if "no geometry" in x]
    assert isinstance(line, Unmeasured) and line.endswith("yard b")
    assert run_gate([Standing()], ctx, None).status == "partial"


def test_a_branching_piece_is_named_and_neither_judged_nor_the_floor():
    ctx = yard(at("a", "Block"), at("tree", "Tree", 1.0, -5.0, 0.0), at("b", "Block", 2.0))
    assert items(ctx) == []  # the tree sits 5 below the blocks and does not lower their floor
    lines = Standing().coverage(ctx)
    assert "standing: not applicable (branching piece): kit:Tree" in lines
    assert not any(isinstance(x, Unmeasured) for x in lines)
    assert items(yard(at("a", "Block"), at("tree", "Tree", 1.0, 9.0, 0.0))) == []


def test_a_rigged_piece_is_named_and_neither_judged_nor_the_floor():
    ctx = humanoid_scene()
    person = next(i for i, p in ctx.layouts["humanoid"].placements.items() if p.piece == "Person")
    assert items(ctx) == []
    lines = Standing().coverage(ctx)
    assert f"standing: not applicable (rigged piece: a clip moves it): humanoid {person}" in lines
    assert not any(isinstance(x, Unmeasured) for x in lines)
    sunk = placed(ctx, "humanoid", person, position=(0.0, -3.0, 0.0))
    assert items(sunk) == []  # the person 3 below the furniture does not lower the floor
    high = placed(ctx, "humanoid", person, position=(0.0, 3.0, 0.0))
    assert items(high) == []  # and one 3 above is not judged


def test_a_piece_with_no_solid_part_is_named_and_not_the_floor():
    ctx = yard(at("a", "Block"), at("wire", "Cord", 1.0, -5.0, 0.0), at("b", "Block", 2.0))
    assert items(ctx) == []
    assert "standing: not applicable (no solid part): yard wire" in Standing().coverage(ctx)


def test_a_scene_with_no_layout_is_not_applicable():
    ctx = dataclasses.replace(shop_scene(), layouts={})
    assert findings(ctx) == []
    assert Standing().coverage(ctx) == [
        "standing: not applicable (no layout): nothing to measure"]


# --- plants -----------------------------------------------------------------------------------


def unit_items(ctx):
    return sorted(u.item for u in Standing().plants(ctx) if u.candidates)


def test_a_layout_with_a_resting_piece_and_a_free_one_beside_another_has_both_plants():
    ctx = resting_yard()
    assert items(ctx) == []
    assert unit_items(ctx) == ["yard block stands on nothing", "yard slab stands on nothing"]
    assert sorted(tried_and_caught(Standing(), ctx)) == unit_items(ctx)


def test_the_plant_drops_rests_on_and_lifts_the_smallest_resting_piece():
    ctx = placed(resting_yard(), "yard", "block", position=(0.0, 0.0, 0.0))  # sunk to the floor
    unit = next(u for u in Standing().plants(ctx) if u.item == "yard block stands on nothing")
    (plant,) = unit.candidates
    was, now = ctx.layouts["yard"].placements, plant.ctx.layouts["yard"].placements
    assert [i for i in now if now[i] != was[i]] == ["block"]
    assert now["block"].rests_on is None
    # its base now stands CALIBRATION_FAIL contact lengths over the lowest other placement
    assert now["block"].position[1] == pytest.approx(CALIBRATION_FAIL * TOUCH, rel=0.05)


def test_a_resting_piece_that_already_stands_higher_is_not_moved():
    ctx = yard(at("slab", "Slab"), at("block", "Block", 0.0, 1.0, 0.0, rests_on="slab"))
    unit = next(u for u in Standing().plants(ctx) if u.item == "yard block stands on nothing")
    (plant,) = unit.candidates
    assert plant.ctx.layouts["yard"].placements["block"].position == (0.0, 1.0, 0.0)
    assert plant.ctx.layouts["yard"].placements["block"].rests_on is None


def test_the_only_piece_at_the_floor_is_not_lifted():
    ctx = yard(at("slab", "Slab"), at("block", "Block", 0.0, 0.05, 0.0, rests_on="slab"))
    assert unit_items(ctx) == ["yard block stands on nothing"]


def test_a_free_piece_beside_another_at_the_floor_is_lifted_the_same_way():
    ctx = yard(at("a", "Block"), at("b", "Block", 1.0))
    (unit,) = Standing().plants(ctx)
    assert unit.item == "yard a stands on nothing"  # a tie in size: the first
    assert tried_and_caught(Standing(), ctx) == ["yard a stands on nothing"]


def test_a_layout_with_one_free_piece_says_it_is_the_floor_itself():
    for ctx in (yard(at("a", "Block")), yard(at("a", "Block"), at("tree", "Tree", 2.0))):
        assert unit_items(ctx) == []
        (line,) = [x for x in Standing().coverage(ctx) if "nothing to plant" in x]
        assert not isinstance(line, Unmeasured) and line.endswith("yard")
        assert "`a` is the layout's only free placement" in line and "floor itself" in line
        assert run_gate([Standing()], ctx, None).status == "passed"


def test_a_layout_with_no_free_piece_to_lift_says_so_in_a_plain_line():
    ctx = yard(at("tree", "Tree"))
    assert unit_items(ctx) == []
    (line,) = [x for x in Standing().coverage(ctx) if "nothing to plant" in x]
    assert not isinstance(line, Unmeasured) and "no placement to lift" in line


def unviewed_block(ctx):
    """The scene with the piece Block declaring no view, the other pieces keeping theirs."""
    piece = ctx.packs["kit"].pieces["Block"]
    return pieces.with_piece(ctx, "kit", "Block", dataclasses.replace(piece, view=None))


def test_a_resting_piece_with_no_view_is_unmeasured_only_when_no_plant_is_left():
    alone = unviewed_block(yard(at("slab", "Slab"),
                                at("block", "Block", 0.0, 0.05, 0.0, rests_on="slab")))
    assert unit_items(alone) == []
    (line,) = [x for x in Standing().coverage(alone) if "no plant can be built" in x]
    assert isinstance(line, Unmeasured) and "block" in line
    assert run_gate([Standing()], alone, None).status == "partial"
    beside = unviewed_block(resting_yard())  # a free slab beside another still has a plant
    assert unit_items(beside) == ["yard slab stands on nothing"]
    assert not [x for x in Standing().coverage(beside) if isinstance(x, Unmeasured)]
    assert run_gate([Standing()], beside, None).status == "passed"


def test_standing_plants_never_call_the_core(monkeypatch):
    refuses_the_core(monkeypatch, standing, "_above")
    assert len(Standing().plants(resting_yard())) == 2
    assert len(Standing().plants(shop_with_lamp_resting())) == 1


@pytest.mark.parametrize("make", [shop_with_lamp_resting, resting_yard])
def test_plants_are_caught_on_two_different_pieces(make):
    ctx = make()
    assert findings(ctx) == []  # known good
    assert tried_and_caught(Standing(), ctx)
    assert run_gate([Standing()], ctx, None).status == "passed"
    assert not [x for x in Standing().coverage(ctx) if isinstance(x, Unmeasured)]

