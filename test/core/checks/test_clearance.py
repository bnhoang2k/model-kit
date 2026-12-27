"""Check clearance, layout clearance: unjoined placed pieces keep a finger's gap, and a piece that rests on
another touches it.

The scene is a pack `kit` of boxes in a layout `yard` (built here, with a `units_per_metre` of
choice), plus the shop fixture layout and the humanoid test body's layout with geometry. Items are
`<layout> <a> x <b>` and `<layout> <a> rests on <b>`.
"""

import dataclasses
import json
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import gate
from model_kit.core.checks import clearance
from model_kit.core.checks._contact import place_corners
from model_kit.core.checks.clearance import (
    AGAINST,
    CARRIED,
    GAP,
    NEVER_CLOSE,
    RESTS,
    Clearance,
    _filled,
    _gap,
    _Pair,
    _Scan,
    _Solid,
    _split,
    _through,
    _unfilled_gap,
)
from model_kit.core.errors import BlindCheck
from model_kit.core.geom import clip_to_box, is_closed, surface_gap, surface_samples
from model_kit.core.manifest import (
    Layout,
    LayoutPlacement,
    Placement,
    Ref,
    load_layouts,
    load_pack,
)
from model_kit.core.metagate import Unmeasured, run_gate
from model_kit.core.scene import PieceGeom, SceneCtx
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    MIN_GAP_M,
)
from model_kit.core.units import Style, load_style

from ..bodies.humanoid import humanoid_scene
from ..bodies.quadruped import quadruped_scene
from ..bodies.worm import worm_scene
from ..shapes import box, cap, cylinder
from .assembly_scenes import Q_Y90, plants_caught
from .bearing_scenes import lathe
from .piece_scenes import refuses_the_core, tried_and_caught
from .sight_scenes import unviewed, view_json, viewed

FIX = Path(__file__).parents[1] / "fixtures"
Q_ID = (0.0, 0.0, 0.0, 1.0)
BASE_M = 0.001  # the listed row's thickness, in metres
TOUCH = 0.0107  # the contact length of a test piece: its seen floor, in metres
SIDE = 0.2


def findings(ctx, only=None):
    return Clearance().run(ctx, only=only)


def items(ctx):
    return sorted(f.item for f in findings(ctx))


# --- the box scene ------------------------------------------------------------------------------


def _piece(parts, kind="assembly"):
    return {
        "frame": {"axes": "gltf", "origin": "centre of the base"},
        "recipe": {"kind": kind, "source": "test"},
        "listed": [{"id": "stock", "text": "Test stock", "source": "test",
                    "min_thickness": BASE_M}],
        "view": view_json(TOUCH),
        "parts": [{"name": n, "listed": "stock", "shape": shape, "group": "g", "role": role,
                   # a decal is printed on the first other part (the loader needs an `on`)
                   "on": parts[0][0] if shape == "decal" else None} for n, shape, role in parts],
        "uses": [], "holds": [], "seats": [], "mounts": [], "done": "A test piece.",
        "size_class": "piece", "measured": {},
    }


def kit_pack(units_per_metre: float):
    style = Style(units_per_metre=units_per_metre, page_camera={}, dials={})
    data = {"pack": "kit", "units_per_metre": units_per_metre, "pieces": {
        "Block": _piece([("body", "box", "solid"), ("cord", "cable", "solid")]),
        "Slab": _piece([("top", "box", "solid"), ("print", "decal", "decal")]),
        "Cord": _piece([("wire", "cable", "solid")]),
        "Tree": _piece([("trunk", "box", "solid")], kind="branching"),
        **{name: _piece([(f"leg_{i}", "box", "solid") for i in range(4)]
                        + [("seat", "box", "solid")]) for name in ("Chair", "Table")},
        **{name: _piece([("pad", "box", "solid")]) for name in ("Rug", "Mat")},
        **{name: _piece([("floor", "box", "solid"), ("wall", "box", "solid")])
           for name in ("Room", "Desk")},
    }}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kit.pack.json"
        path.write_text(json.dumps(data))
        return style, load_pack(path, style)


def kit_geometry() -> dict[str, PieceGeom]:
    return {
        # the cord reaches 1.0 either side: it would touch everything if cables counted
        "kit:Block": PieceGeom("Block", {"body": box((0, 0, 0), (SIDE, SIDE, SIDE)),
                                         "cord": box((-1.0, 0.05, 0.05), (1.0, 0.06, 0.06))}),
        "kit:Slab": PieceGeom("Slab", {"top": box((0, 0, 0), (SIDE, 0.05, SIDE)),
                                       "print": box((0.05, 0.05, 0.05), (0.1, 0.0501, 0.1))}),
        "kit:Cord": PieceGeom("Cord", {"wire": box((0, 0, 0), (0.5, 0.004, 0.004))}),
        "kit:Tree": PieceGeom("Tree", {"trunk": box((0, 0, 0), (SIDE, SIDE, SIDE))}),
    }


def at(id, piece, x=0.0, y=0.0, z=0.0, quaternion=Q_ID, **joins):
    return LayoutPlacement(id, "kit", piece, (x, y, z), quaternion, **joins)


def yard(*placements, units_per_metre=1.0, geometry=None) -> SceneCtx:
    style, pack = kit_pack(units_per_metre)
    layout = Layout("yard", "gltf", {p.id: p for p in placements}, {})
    return SceneCtx(style=style, packs={"kit": pack}, clips={}, samples={}, rigs={},
                    rig_of_clip={}, layouts={"yard": layout},
                    pieces=kit_geometry() if geometry is None else geometry)


def pair(gap, units_per_metre=1.0, **joins):
    """Two blocks, `gap` apart along x."""
    return yard(at("a", "Block"), at("b", "Block", SIDE + gap, **joins),
                units_per_metre=units_per_metre)


LIMIT = MIN_GAP_M  # at a units_per_metre of 1
GAP_ITEM = "yard a x b"


# --- registration and the fixed rules ---------------------------------------------------------


def test_the_check_is_registered_for_assembly_pieces_and_cites_its_source():
    assert gate.CHECKS["clearance"] is Clearance
    assert Clearance.name == "clearance"
    assert Clearance.kinds == frozenset({"assembly"})
    assert "ISO 13854" in Clearance.source and "crushing" in Clearance.source


def test_the_minimum_gap_is_a_finger_in_metres():
    assert MIN_GAP_M == 0.025


def test_single_placement_layout_is_clean():
    ctx = yard(at("a", "Block"))
    assert findings(ctx) == [] and Clearance().plants(ctx) == []
    lines = Clearance().coverage(ctx)
    assert any("not applicable" in line and "yard" in line for line in lines)
    assert not any(isinstance(line, Unmeasured) for line in lines)
    assert run_gate([Clearance()], ctx, None).status == "passed"


def test_measured_lists_the_solid_parts_of_pieces_placed_beside_another():
    ctx = yard(at("a", "Block"), at("b", "Slab", 1.0), at("c", "Cord", 2.0))
    assert Clearance().measured(ctx) == {"kit:Block body", "kit:Slab top"}  # no cable, no decal
    assert Clearance().measured(yard(at("a", "Block"))) == set()


def test_a_scene_with_no_layout_is_not_applicable():
    ctx = dataclasses.replace(yard(), layouts={})
    assert findings(ctx) == [] and Clearance().plants(ctx) == []
    assert "clearance: not applicable (no layout): nothing to measure" in Clearance().coverage(ctx)


def test_a_layout_with_no_placements_is_not_applicable():
    ctx = yard()
    assert findings(ctx) == []
    assert "clearance: not applicable (no placements): yard" in Clearance().coverage(ctx)


def test_a_gap_over_the_minimum_passes_and_under_it_fails():
    assert items(pair(CALIBRATION_FAIL * LIMIT)) == []
    (found,) = findings(pair(LIMIT / CALIBRATION_FAIL))
    assert (found.check, found.item) == ("clearance", GAP_ITEM)
    assert "kit:Block and kit:Block" in found.detail and "0.0125 apart" in found.detail
    assert items(pair(LIMIT * 1.01)) == [] and items(pair(LIMIT * 0.99)) == [GAP_ITEM]


def test_joined_pairs_skipped():
    touching = 0.0
    assert items(pair(touching)) == [GAP_ITEM]
    on = Ref("kit", "a", "socket")
    assert items(pair(touching, on=on)) == []  # b is on a
    reverse = yard(at("a", "Block", on=Ref("kit", "b", "socket")), at("b", "Block", SIDE))
    assert items(reverse) == []  # a is on b
    # resting is a join too: the pair is judged by its contact, not by the gap
    assert items(yard(at("a", "Block"), at("b", "Block", 0.0, SIDE, 0.0, rests_on="a"))) == []


def test_a_join_does_not_excuse_a_third_piece():
    ctx = yard(at("a", "Block"), at("b", "Block", SIDE, on=Ref("kit", "a", "socket")),
               at("c", "Block", 2 * SIDE + LIMIT / 2))
    assert items(ctx) == ["yard b x c"]  # a and c are far apart; b is joined to a only


def test_overlap_fails():
    crossing = yard(at("a", "Block"), at("b", "Block", SIDE / 2))
    (found,) = findings(crossing)
    assert found.item == GAP_ITEM and "touch or overlap" in found.detail


def test_a_piece_wholly_inside_another_is_an_overlap():
    big = box((0, 0, 0), (1.0, 1.0, 1.0))
    small = box((0.4, 0.4, 0.4), (0.5, 0.5, 0.5))  # no surface of it comes near the big one's
    geometry = {**kit_geometry(), "kit:Block": PieceGeom("Block", {"body": small}),
                "kit:Slab": PieceGeom("Slab", {"top": big})}
    ctx = yard(at("a", "Block"), at("b", "Slab"), geometry=geometry)
    assert surface_gap(small, big, 10.0) > 3 * LIMIT  # nothing crosses
    assert items(ctx) == ["yard a x b"]
    out = yard(at("a", "Block", 5.0), at("b", "Slab"), geometry=geometry)
    assert items(out) == []


@pytest.mark.parametrize("degrees", [0.0, 37.0])
def test_a_piece_in_the_lap_of_a_turned_one_is_an_overlap(monkeypatch, degrees):
    """Two boxes of one part overlap, and the other piece lies wholly where both of them are. On some
    machines a turn rounds one corner that several triangles share to several."""
    exact = Placement.to_world

    def rounded_by_row(self, points):
        out = np.array(exact(self, points))
        out.reshape(-1, 3)[::2] = np.nextafter(out.reshape(-1, 3)[::2], np.inf)
        return out

    monkeypatch.setattr(Placement, "to_world", rounded_by_row)
    lapped = np.concatenate([box((-1.0, 0.0, -1.0), (0.5, 2.0, 1.0)),
                             box((-0.5, 0.0, -1.0), (1.0, 2.0, 1.0))])
    geometry = {**kit_geometry(), "kit:Block": PieceGeom("Block", {"body": lapped}),
                "kit:Slab": PieceGeom("Slab", {"top": box((-0.1, 0.9, -0.1), (0.1, 1.1, 0.1))})}
    half = np.radians(degrees) / 2.0
    turned = at("a", "Block", quaternion=(0.0, float(np.sin(half)), 0.0, float(np.cos(half))))
    assert items(yard(turned, at("b", "Slab"), geometry=geometry)) == ["yard a x b"]


def test_the_nearest_part_decides_not_the_piece_box():
    # an L: a block whose far arm reaches round to a neighbour that sits inside its bounding box
    arm = box((0, 0, 0), (0.1, 0.1, 1.0))
    foot = box((0, 0, 0.9), (1.0, 0.1, 1.0))
    geometry = {**kit_geometry(), "kit:Block": PieceGeom("Block", {"body": np.concatenate(
        [arm, foot])})}
    ctx = yard(at("a", "Block"), at("b", "Slab", 0.5, 0.0, 0.0), geometry=geometry)
    assert items(ctx) == []  # the slab's box sits in a's box, but 0.4 clear of the L's solids


def test_cables_and_printed_parts_are_not_measured():
    # block a's cord runs through b; b's decal lies on its top; neither counts
    ctx = yard(at("a", "Block"), at("b", "Slab", SIDE + LIMIT * 2, 0.0, 0.0))
    assert items(ctx) == []
    onto = yard(at("a", "Block"), at("b", "Slab", 0.0, SIDE + LIMIT * 2, 0.0))
    assert items(onto) == []
    decal_only = yard(at("a", "Slab"), at("b", "Slab", 0.0, 0.05 + LIMIT / 2, 0.0))
    assert items(decal_only) == [GAP_ITEM]  # the tops are a half gap apart; the decals do not help


def test_a_piece_with_no_solid_part_is_not_applicable():
    ctx = yard(at("a", "Block"), at("b", "Cord", SIDE))
    assert items(ctx) == []
    lines = Clearance().coverage(ctx)
    assert "clearance: not applicable (no solid part): yard b" in lines
    assert not any(isinstance(line, Unmeasured) for line in lines)


def test_a_branching_piece_is_not_applicable():
    ctx = yard(at("a", "Block"), at("b", "Tree", SIDE))
    assert items(ctx) == []
    assert "clearance: not applicable (branching piece): kit:Tree" in Clearance().coverage(ctx)
    swapped = yard(at("a", "Tree"), at("b", "Tree", SIDE / 2))
    assert items(swapped) == []


def test_a_piece_with_no_geometry_is_unmeasured():
    geometry = {k: v for k, v in kit_geometry().items() if k != "kit:Slab"}
    ctx = yard(at("a", "Block"), at("b", "Slab", SIDE), geometry=geometry)
    assert items(ctx) == []
    lines = Clearance().coverage(ctx)
    (missing,) = [x for x in lines if "no geometry" in x]
    assert isinstance(missing, Unmeasured) and missing.endswith("yard b")
    assert run_gate([Clearance()], ctx, None).status == "partial"


def test_the_turn_of_a_placement_is_applied():
    bar = box((0, 0, 0), (0.6, 0.1, 0.1))  # 0.6 long along x, 0.1 across z
    geometry = {**kit_geometry(), "kit:Slab": PieceGeom("Slab", {"top": bar})}
    near = SIDE + LIMIT / 2  # a half gap from the block's +x face
    along = yard(at("a", "Block"), at("b", "Slab", near, 0.0, -0.05), geometry=geometry)
    assert items(along) == [GAP_ITEM]  # the bar's end faces the block across a half gap
    # a quarter turn about y sends the bar's length from +x to -z: it now ends 0.05 short of
    # the block's z range, and clear of it
    turned = yard(at("a", "Block"), at("b", "Slab", near, 0.0, -0.05, Q_Y90), geometry=geometry)
    assert items(turned) == []
    # moved 0.75 along +z, the turned bar runs along the block's +x face, a half gap off it
    beside = yard(at("a", "Block"), at("b", "Slab", near, 0.0, 0.7, Q_Y90), geometry=geometry)
    assert items(beside) == [GAP_ITEM]


def test_gap_scales_with_units_per_metre():
    """The same pair of boxes, 0.02 apart, is under a finger in model units of a metre, and over
    it where a model unit is half a metre (25 mm is 0.0125 units)."""
    assert items(pair(0.02, units_per_metre=1.0)) == [GAP_ITEM]
    assert items(pair(0.02, units_per_metre=0.5)) == []
    (found,) = findings(pair(0.01, units_per_metre=0.5))
    assert "0.0125" in found.detail
    assert items(pair(0.2, units_per_metre=10.0)) == [GAP_ITEM]  # 0.25 units: 0.2 is under it


def test_only_scopes_the_run_to_the_named_pairs():
    ctx = yard(at("a", "Block"), at("b", "Block", SIDE), at("c", "Block", 3.0),
               at("d", "Block", 3.0 + SIDE))
    assert items(ctx) == ["yard a x b", "yard c x d"]
    assert [f.item for f in findings(ctx, only={"yard c x d"})] == ["yard c x d"]
    assert findings(ctx, only={"yard a x c"}) == []


def test_the_item_names_its_ids_in_order():
    ctx = yard(at("zed", "Block", SIDE), at("alpha", "Block"))
    assert items(ctx) == ["yard alpha x zed"]


# --- rests on ---------------------------------------------------------------------------------


def stacked(lift, **joins):
    """A slab resting on a block: the slab `lift` above the block's top."""
    return yard(at("base", "Block"), at("top", "Slab", 0.0, SIDE + lift, 0.0, rests_on="base",
                                        **joins))


REST_ITEM = "yard top rests on base"


def test_rests_on_must_touch():
    assert items(stacked(0.0)) == []
    assert items(stacked(TOUCH * 0.9)) == []
    (found,) = findings(stacked(CALIBRATION_FAIL * TOUCH))
    assert (found.item, "kit:Slab rests on kit:Block" in found.detail) == (REST_ITEM, True)
    assert f"{CALIBRATION_FAIL * TOUCH:.4f} off it" in found.detail
    assert f"{TOUCH:.4f}" in found.detail


def test_a_resting_piece_listed_before_its_host_is_the_same_pair():
    def listed_first(lift):
        return yard(at("top", "Slab", 0.0, SIDE + lift, 0.0, rests_on="base"), at("base", "Block"))

    assert items(listed_first(0.0)) == []
    assert [f.item for f in findings(listed_first(CALIBRATION_FAIL * TOUCH))] == [REST_ITEM]
    (lift,) = units_of(listed_first(0.0), RESTS)
    assert lift.item == REST_ITEM and plants_caught(Clearance(), listed_first(0.0))


def test_a_resting_pair_is_not_a_gap_pair():
    ctx = stacked(0.0)  # they touch: a gap pair would fail them
    assert items(ctx) == []
    assert [i for i in items(stacked(LIMIT / 2)) if " x " in i] == []


def test_the_touch_limit_follows_the_resting_pieces_view():
    thin = stacked(TOUCH * 1.5)
    assert items(thin) == [REST_ITEM]
    assert items(viewed(thin, 4 * TOUCH)) == []  # the same lift is under four contact lengths
    thick = dataclasses.replace(thin, style=Style(1.0, {}, {"min_thickness": 4 * BASE_M}))
    assert items(thick) == [REST_ITEM]  # the thickness base no longer sets it


def test_a_join_on_a_third_piece_is_still_a_gap_pair():
    ctx = yard(at("base", "Block"), at("top", "Slab", 0.0, SIDE, 0.0, rests_on="base"),
               at("side", "Block", SIDE + LIMIT / 2, 0.0, 0.0))
    # a join excuses its own pair only: the block beside the base is a half gap off the slab too
    assert items(ctx) == ["yard base x side", "yard side x top"]


# --- against: a piece on two hosts, fixed to a wall -------------------------------------------


HOST_GAP = 0.05  # between the two hosts: over the minimum gap, so the hosts pass as a gap pair
WALL_LIFT = 0.03  # the wall stands this far above the hosts' tops, clear of them


def fixed_to_wall(*, against=("b", "wall"), wall_back=0.0):
    """A slab resting across two blocks and against a wall behind it. Blocks `a` and `b` stand
    `HOST_GAP` apart; the slab rests on `a` and spans onto `b`; the wall is a block behind the
    slab, raised clear of the two blocks, whose front face meets the slab's back face. The slab
    names `against`; the wall stands `wall_back` further back."""
    return yard(at("a", "Block"), at("b", "Block", SIDE + HOST_GAP),
                at("top", "Slab", (SIDE + HOST_GAP) / 2, SIDE, 0.0, rests_on="a",
                   against=tuple(against)),
                at("wall", "Block", (SIDE + HOST_GAP) / 2, SIDE + WALL_LIFT, -SIDE - wall_back))


def test_a_piece_on_two_hosts_and_a_wall_passes_when_every_contact_is_named():
    assert items(fixed_to_wall()) == []


def test_a_contact_left_unnamed_is_still_a_gap_pair():
    assert items(fixed_to_wall(against=("wall",))) == ["yard b x top"]
    assert items(fixed_to_wall(against=("b",))) == ["yard top x wall"]


def test_a_named_contact_that_does_not_touch_fails():
    (found,) = findings(fixed_to_wall(wall_back=CALIBRATION_FAIL * TOUCH))
    assert found.item == "yard top against wall"
    assert "kit:Slab against kit:Block" in found.detail
    assert f"{CALIBRATION_FAIL * TOUCH:.4f} off it" in found.detail


def test_against_named_from_either_side_is_the_same_pair():
    def wall_names_top(back):
        ctx = fixed_to_wall(against=("b",), wall_back=back)
        layout = ctx.layouts["yard"]
        wall = dataclasses.replace(layout.placements["wall"], against=("top",))
        return dataclasses.replace(ctx, layouts={"yard": dataclasses.replace(
            layout, placements={**layout.placements, "wall": wall})})

    assert items(wall_names_top(0.0)) == []
    assert items(wall_names_top(CALIBRATION_FAIL * TOUCH)) == ["yard wall against top"]


def test_a_contact_named_back_by_the_other_placement_is_said_not_judged():
    """The slab rests on block `b`, which names the slab in `against` too: one contact is judged, and
    a line says which name is not."""
    ctx = fixed_to_wall(against=("b", "wall"))
    said = [x for x in Clearance().coverage(ctx) if "also names" in x]
    assert said == []
    layout = ctx.layouts["yard"]
    b = dataclasses.replace(layout.placements["b"], against=("top",))
    back = dataclasses.replace(ctx, layouts={"yard": dataclasses.replace(
        layout, placements={**layout.placements, "b": b})})
    assert items(back) == []
    (line,) = [x for x in Clearance().coverage(back) if "also names" in x]
    assert "yard b against top" in line and "top also names b (against)" in line


def test_the_against_plant_moves_the_piece_clear_and_is_caught():
    ctx = fixed_to_wall()
    (unit,) = units_of(ctx, AGAINST)
    assert unit.item in ("yard top against b", "yard top against wall")
    assert plants_caught(Clearance(), ctx)
    assert run_gate([Clearance()], ctx, None).status == "passed"
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]


# --- plants ------------------------------------------------------------------------------------


def units_of(ctx, *rules):
    """The units that plant a fault, of these rules or of all: a rule with no pair to judge has a
    not-applicable one."""
    return [u for u in Clearance().plants(ctx) if not u.not_applicable
            and (not rules or u.rule in rules)]


def shop_scene() -> SceneCtx:
    """The shop fixture layout (a bench, a lamp on it, a second lamp apart) with geometry."""
    style = load_style(FIX / "shop.style.json")
    pack = load_pack(FIX / "shop.pack.json", style)
    lamp = {"base": box((-0.1, 0.0, -0.1), (0.1, 0.02, 0.1)),
            "stem": box((-0.01, 0.02, -0.01), (0.01, 0.8, 0.01)),
            "lead": box((-0.3, 0.0, -0.1), (0.0, 0.01, -0.09))}
    bench = {"leg_L": box((-0.3, 0.0, -0.15), (-0.2, 0.44, -0.05)),
             "leg_R": box((0.2, 0.0, -0.15), (0.3, 0.44, -0.05)),
             "seat_top": box((-0.3, 0.44, -0.15), (0.3, 0.46, 0.15))}
    layouts = load_layouts(FIX / "layouts", {"shop": pack})
    return viewed(SceneCtx(style=style, packs={"shop": pack}, clips={}, samples={}, rigs={},
                           rig_of_clip={}, layouts=layouts,
                           pieces={"shop:Bench": PieceGeom("Bench", bench),
                                   "shop:Lamp": PieceGeom("Lamp", lamp)}), TOUCH)


def planted_gap(plant) -> float:
    """The planted pair's real gap: the nearest distance between their solids."""
    layout_name, a, _, b = plant.item.split()
    layout = plant.ctx.layouts[layout_name]
    scan = _Scan(plant.ctx)
    return _gap(scan.body(layout, layout.placements[a]), scan.body(layout, layout.placements[b]),
                10.0)


@pytest.mark.parametrize("make, upm", [(shop_scene, 0.5), (humanoid_scene, 1.0),
                                       (quadruped_scene, 1.0), (worm_scene, 1.0)])
def test_gap_plant_caught_on_two_layouts(make, upm):
    ctx = make()
    assert findings(ctx) == []  # known good
    units = Clearance().plants(ctx)
    gap_units = [u for u in units if " x " in u.item]
    assert len(gap_units) == 1
    assert plants_caught(Clearance(), ctx)
    (plant, *_) = gap_units[0].candidates
    # the planted pair is half the minimum gap apart (exact: the nearest corner of each of these
    # layouts' boxes faces a flat side; a skewed pair would land a little under)
    assert planted_gap(plant) == pytest.approx(MIN_GAP_M * upm / CALIBRATION_FAIL)
    assert run_gate([Clearance()], ctx, None).status == "passed"
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]


def test_the_shop_plant_moves_the_unjoined_lamp():
    ctx = shop_scene()
    (unit,) = units_of(ctx)
    assert unit.item == "shop Lamp_1 x Lamp_2"  # the nearest unjoined pair
    plant = unit.candidates[0]
    moved = {i: p.position for i, p in plant.ctx.layouts["shop"].placements.items()}
    was = {i: p.position for i, p in ctx.layouts["shop"].placements.items()}
    assert [i for i in moved if moved[i] != was[i]] == ["Lamp_2"]  # the one joined to nothing


def shop_with_lamp_resting():
    """The shop scene with the second lamp set on the bench seat, clear of the first lamp."""
    ctx = shop_scene()
    layout = ctx.layouts["shop"]
    lamp = dataclasses.replace(layout.placements["Lamp_2"], position=(-0.15, 0.46, 0.05),
                               rests_on="Bench_1")
    layout = dataclasses.replace(layout, placements={**layout.placements, "Lamp_2": lamp})
    return dataclasses.replace(ctx, layouts={"shop": layout})


def test_the_lift_plant_is_caught_on_the_shop_layout():
    ctx = shop_with_lamp_resting()
    assert findings(ctx) == []  # as built: the lamp touches the seat, and clears the other lamp
    assert {u.item: [v.rule for v in units_of(ctx) if v.item == u.item] for u in units_of(ctx)} == {
        "shop Lamp_1 x Lamp_2": [GAP], "shop Lamp_2 rests on Bench_1": [RESTS, CARRIED, clearance.SIDE]}
    assert plants_caught(Clearance(), ctx)
    assert run_gate([Clearance()], ctx, None).status == "passed"
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]


def test_the_humanoid_layout_has_an_unjoined_piece_a_body_size_away():
    ctx = humanoid_scene()
    assert findings(ctx) == []
    assert any(" x " in u.item for u in Clearance().plants(ctx))


def test_the_rest_plant_lifts_a_resting_piece_twice_the_touch_off_its_host():
    ctx = stacked(0.0)
    (unit,) = units_of(ctx, RESTS)
    assert unit.item == REST_ITEM
    # then lifted by its own height (0.05) too, then clear over its host's top
    lifts = [p.ctx.layouts["yard"].placements["top"].position[1] - SIDE for p in unit.candidates]
    assert lifts == pytest.approx([CALIBRATION_FAIL * TOUCH + more for more in (0.0, 0.05, 0.0)])
    assert plants_caught(Clearance(), ctx)
    assert run_gate([Clearance()], ctx, None).status == "passed"


def test_a_resting_piece_sunk_into_its_host_is_lifted_clear():
    ctx = stacked(-0.04)  # sunk 4 cm: lifting twice the touch limit still leaves it in
    (unit,) = units_of(ctx, RESTS)
    first, second, _ = unit.candidates
    assert not any(f.item == REST_ITEM for f in findings(first.ctx, only=first.scope))
    assert any(f.item == REST_ITEM for f in findings(second.ctx, only=second.scope))


def test_a_pair_that_already_fails_has_no_move_to_make_and_the_gate_skips_it():
    ctx = pair(0.0)
    (unit,) = units_of(ctx)
    assert unit.item == GAP_ITEM and unit.candidates == ()  # closer than half the gap already
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]
    assert items(ctx) == [GAP_ITEM]
    assert run_gate([Clearance()], ctx, None).status == "failed"  # no BlindCheck


def test_a_pair_closer_than_half_the_gap_that_the_check_misses_stops_the_run():
    class Blind(Clearance):
        def run(self, ctx, only=None, samples=frozenset()):
            return []

    with pytest.raises(BlindCheck, match=r"clearance: yard a x b"):
        run_gate([Blind()], pair(0.0), None)


def test_clearance_plants_never_call_the_core(monkeypatch):
    ctx = shop_with_lamp_resting()
    refuses_the_core(monkeypatch, clearance, "_gap", "_shared", "_open_cut", "_carried", "_beside")
    monkeypatch.setattr(clearance._Scan, "findings", lambda *a, **k: 1 / 0)
    for core in ("_held_fault", "_near_fault", "_sunk", "_depths"):
        monkeypatch.setattr(clearance._Scan, core, lambda *a, **k: 1 / 0)
    monkeypatch.setattr(clearance.Clearance, "run", lambda *a, **k: 1 / 0)
    assert {u.item for u in units_of(ctx)} == {
        "shop Lamp_1 x Lamp_2", "shop Lamp_2 rests on Bench_1"}


def test_clearance_plants_caught_on_two_pieces():
    for name, ctx in (("shop", shop_with_lamp_resting()), ("humanoid", humanoid_scene())):
        assert tried_and_caught(Clearance(), ctx), name  # tried, not skipped, and caught
        run_gate([Clearance()], ctx, None)


# --- a plug seated in its socket ---------------------------------------------------------------

SOCKET = (0.1, 0.03, 0.025)  # the strip's socket, on the housing's top face


def plug_pack(touch=TOUCH):
    """Pack `kit`: a `Strip` (housing and switch, a power mount `socket` that takes `plug`) and a
    `Cord` (a base, a plug on it, a blade on the plug, a wire) whose connector `feed` plugs into
    the strip's socket through the layout `yard`."""
    def piece(parts, **fields):
        return {
            "frame": {"axes": "gltf", "origin": "centre of the base"},
            "recipe": {"kind": "assembly", "source": "test"},
            "listed": [{"id": "stock", "text": "Test stock", "source": "test",
                        "min_thickness": BASE_M}],
            "view": view_json(touch),
            "parts": [{"name": n, "listed": "stock", "shape": shape, "group": "g",
                       "role": "solid", "on": on} for n, shape, on in parts],
            "uses": [], "holds": [], "seats": [], "mounts": [], "done": "A test piece.",
            "size_class": "piece", "measured": {}, **fields}

    strip = piece([("housing", "box", None), ("switch", "box", "housing")],
                  mounts=[{"id": "socket", "kind": "power", "point": list(SOCKET),
                           "axis": [0.0, 1.0, 0.0], "takes": "plug", "part": "housing"}])
    cord = piece(
        [("base", "box", None), ("plug", "box", "base"), ("blade", "box", "plug"),
         ("wire", "cable", "base")],
        mounts=[{"id": "exit", "kind": "power", "point": [0.05, 0.025, 0.5],
                 "axis": [0.0, 0.0, -1.0], "takes": "wire"}],
        connectors=[{"id": "feed", "part": "wire", "cap": 1.0, "why": "a test cord",
                     "ends": [{"point": list(SOCKET), "layout": "yard", "host": "kit:strip.socket",
                               "plug": "plug"},
                              {"point": [0.05, 0.025, 0.5], "host": "self.exit"}]}])
    data = {"pack": "kit", "units_per_metre": 1.0, "pieces": {"Strip": strip, "Cord": cord}}
    style = Style(units_per_metre=1.0, page_camera={}, dials={})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kit.pack.json"
        path.write_text(json.dumps(data))
        return style, load_pack(path, style)


def plugged(*, connector=True, plug_x=0.0, base_z=0.5, plug_y=(0.03, 0.05),
            blade_y=(0.03, 0.04), touch=TOUCH) -> SceneCtx:
    """The cord's plug stands on the strip's housing at the socket (`plug_x` slides the cord along
    the strip), the cord's base `base_z` along z; the switch stands apart on the housing."""
    style, pack = plug_pack(touch)
    if not connector:
        cord = dataclasses.replace(pack.pieces["Cord"], connectors=())
        pack = dataclasses.replace(pack, pieces={**pack.pieces, "Cord": cord})
    geometry = {
        "kit:Strip": PieceGeom("Strip", {"housing": box((0, 0, 0), (0.4, 0.03, 0.05)),
                                         "switch": box((0.30, 0.03, 0.01), (0.34, 0.04, 0.04))}),
        "kit:Cord": PieceGeom("Cord", {
            "base": box((0, 0, base_z), (0.1, 0.05, base_z + 0.1)),
            "plug": box((0.08, plug_y[0], 0.005), (0.12, plug_y[1], 0.045)),
            "blade": box((0.09, blade_y[0], 0.015), (0.11, blade_y[1], 0.035)),  # on the housing's top
            "wire": box((0.05, 0.0, 0.05), (0.1, 0.01, base_z))}),
    }
    layout = Layout("yard", "gltf", {
        "strip": LayoutPlacement("strip", "kit", "Strip", (0.0, 0.0, 0.0), Q_ID),
        "cord": LayoutPlacement("cord", "kit", "Cord", (plug_x, 0.0, 0.0), Q_ID)}, {})
    return SceneCtx(style=style, packs={"kit": pack}, clips={}, samples={}, rigs={}, rig_of_clip={},
                    layouts={"yard": layout}, pieces=geometry)


PLUG_ITEM = "yard cord x strip"


def test_a_plug_seated_in_its_socket_is_not_a_clearance_fault():
    ctx = plugged()
    assert findings(ctx) == []
    line = [x for x in Clearance().coverage(ctx) if "seats a plug" in x]
    assert len(line) == 1 and "housing with blade" in line[0] and "housing with plug" in line[0]
    assert "housing with base" not in line[0] and "switch" not in line[0]


def test_the_same_scene_with_no_connector_is_a_fault():
    assert items(plugged(connector=False)) == [PLUG_ITEM]


def with_records(ctx, *, part="housing", plug="plug", mount="socket"):
    """The scene with the strip's mount naming `part` (or none) and the cord's end naming `plug`
    (or none)."""
    pack = ctx.packs["kit"]
    strip, cord = pack.pieces["Strip"], pack.pieces["Cord"]
    mounts = tuple(dataclasses.replace(m, part=part) if m.id == mount else m
                   for m in strip.mounts)
    (conn,) = cord.connectors
    layout_end, own_end = conn.ends  # the first end plugs into the strip through the layout
    cord = dataclasses.replace(cord, connectors=(dataclasses.replace(
        conn, ends=(dataclasses.replace(layout_end, plug=plug), own_end)),))
    pieces = {**pack.pieces, "Strip": dataclasses.replace(strip, mounts=mounts), "Cord": cord}
    return dataclasses.replace(ctx, packs={"kit": dataclasses.replace(pack, pieces=pieces)})


def test_a_mount_that_names_no_part_excuses_nothing_and_says_so():
    ctx = with_records(plugged(), part=None)
    assert items(ctx) == [PLUG_ITEM]  # the part is not guessed from where the point lies
    (line,) = [x for x in Clearance().coverage(ctx) if "no contact is excused" in x]
    assert not isinstance(line, Unmeasured)
    assert PLUG_ITEM in line and "the mount names no host part" in line
    assert not [x for x in Clearance().coverage(ctx) if "seats a plug" in x]


def test_an_end_that_names_no_plug_excuses_nothing_and_says_so():
    ctx = with_records(plugged(), plug=None)
    assert items(ctx) == [PLUG_ITEM]
    (line,) = [x for x in Clearance().coverage(ctx) if "no contact is excused" in x]
    assert "the end names no plug" in line


def test_the_host_part_is_the_one_the_mount_names_not_the_one_nearest_its_point():
    # the socket's point lies on the housing; the mount names the switch instead, so the plug's
    # contact with the housing is not excused
    ctx = with_records(plugged(), part="switch")
    assert items(ctx) == [PLUG_ITEM]
    (line,) = [x for x in Clearance().coverage(ctx) if "seats a plug" in x]
    assert "switch with plug" in line and "housing" not in line


def test_a_plug_touching_the_strip_outside_its_socket_is_still_found():
    # slid 0.2 along the strip, the plug stands on the switch, a part the socket does not sit on
    ctx = plugged(plug_x=0.2)
    assert items(ctx) == [PLUG_ITEM]
    (found,) = findings(ctx)
    assert "touch or overlap" in found.detail


def test_another_part_of_the_cord_near_the_strip_is_still_found():
    assert items(plugged(base_z=0.06)) == [PLUG_ITEM]  # the base is 1 cm off the housing
    assert items(plugged(base_z=0.5)) == []


def test_a_second_placement_of_the_cord_seats_nothing():
    ctx = plugged()
    layout = ctx.layouts["yard"]
    twin = LayoutPlacement("twin", "kit", "Cord", (0.0, 0.0, 0.0), Q_ID)
    ctx = dataclasses.replace(ctx, layouts={"yard": dataclasses.replace(
        layout, placements={**layout.placements, "twin": twin})})
    assert PLUG_ITEM in items(ctx)  # which placement is plugged is not said


def test_the_plant_is_caught_on_the_plug_scene_and_on_the_shop_scene():
    for name, ctx in (("plug", plugged()), ("shop", shop_with_lamp_resting())):
        assert tried_and_caught(Clearance(), ctx), name
        assert plants_caught(Clearance(), ctx), name
    assert run_gate([Clearance()], plugged(), None).status == "passed"


# A seated plug excuses contact, not penetration. These scenes are seen from a distance at which
# the contact length is 3.2 mm.
THIN = 0.0032


def test_a_plug_sunk_into_the_housing_is_still_found():
    ctx = plugged(plug_y=(0.02, 0.04), touch=THIN)  # sunk 10 mm
    assert findings(plugged(touch=THIN)) == []
    assert items(ctx) == [PLUG_ITEM]
    (found,) = findings(ctx)
    assert "plug" in found.detail and "housing" in found.detail and "sink" in found.detail


def named(ctx, *, rests=False, against=0):
    """The plug scene with the cord naming the strip in `rests_on`, `against`, or both."""
    yard = ctx.layouts["yard"]
    cord = dataclasses.replace(yard.placements["cord"], rests_on="strip" if rests else None,
                               against=("strip",) * against)
    return dataclasses.replace(ctx, layouts={"yard": dataclasses.replace(
        yard, placements={**yard.placements, "cord": cord})})


NAMES = pytest.mark.parametrize("names, item", [
    ({"against": 1}, "yard cord against strip"), ({"rests": True}, "yard cord rests on strip"),
    ({"rests": True, "against": 1}, "yard cord rests on strip")],
    ids=["against", "rests on", "both"])


@NAMES
def test_a_sunk_plug_is_found_when_the_layout_names_the_contact_too(names, item):
    """A meant contact says that the two touch. It does not let the plug be driven in."""
    sunk = named(plugged(plug_y=(0.02, 0.04), touch=THIN), **names)
    assert [f.item for f in findings(sunk) if f.rule == "plug depth"] == [item]
    flush = named(plugged(touch=THIN), **names)
    assert [f for f in findings(flush) if f.rule == "plug depth"] == []


@NAMES
def test_the_plug_depth_plant_is_caught_on_a_named_pair(names, item):
    ctx = named(plugged(touch=THIN), **names)
    units = [u for u in Clearance().plants(ctx) if u.rule == "plug depth" and u.candidates]
    assert [u.item for u in units] == [item]
    if names.get("against") and names.get("rests"):
        return  # the flat strip carries the cord and is not beside it: a finding of `against`
    assert run_gate([Clearance()], ctx, None).status == "passed"


@NAMES
@pytest.mark.parametrize("bare", ["Strip", "Cord"])
def test_a_named_pair_with_a_plug_and_no_view_is_unmeasured(names, item, bare):
    """The host's missing view leaves the depth unread, and the contact is judged as before."""
    ctx = without_view(named(plugged(plug_y=(0.02, 0.04), touch=THIN), **names), bare)
    assert [f for f in findings(ctx) if f.rule == "plug depth"] == []
    lines = [x for x in Clearance().coverage(ctx)
             if "no contact length" in x and x.endswith(f": {item}")]
    assert len(lines) == 1 and isinstance(lines[0], Unmeasured)
    # a cord lifted off the strip is still found when only the strip lacks a view
    lifted = without_view(named(plugged(plug_y=(0.05, 0.07), blade_y=(0.05, 0.06), touch=THIN),
                                **names), bare)
    assert bool(findings(lifted)) == (bare == "Strip")


def test_a_plug_sunk_into_a_rotated_host_is_found():
    """The lamp's strip is turned a quarter turn in the layout `desk`: a closed part read in the
    layout's frame loses its exact corners, so closedness is read on the piece's own triangles.
    The lamp is seen from 0.5 m, so its contact length is 0.145 mm: a plug sunk 0.05 mm is in
    contact, and one sunk 0.3 mm or more is found."""
    from model_kit.core.scene import load_scene

    ctx = load_scene(Path(__file__).resolve().parents[3] / "bars" / "05-lamp" / "scene")
    assert findings(ctx) == []

    def sunk(mm):
        geom = ctx.pieces["lamp:Lamp"]
        down = np.array([0.0, -mm / 1000.0, 0.0])  # the lamp is not turned: its y is the world's
        parts = {**geom.parts, **{n: geom.parts[n] + down
                                  for n in ("plug", "blade_hot", "blade_neutral")}}
        return dataclasses.replace(ctx, pieces={**ctx.pieces, "lamp:Lamp": PieceGeom(
            geom.name, parts)})

    assert findings(sunk(0.05)) == []
    for mm in (0.3, 1.0, 8.0, 13.0):
        (found,) = findings(sunk(mm))
        assert found.item == "desk lamp x strip" and "sink" in found.detail, (mm, found)


def test_a_plug_driven_through_the_housing_is_still_found():
    assert items(plugged(plug_y=(-0.01, 0.05), touch=THIN)) == [PLUG_ITEM]


def test_a_plug_sunk_less_than_the_touch_distance_is_contact():
    sunk = 0.03 - THIN / 2
    assert items(plugged(plug_y=(sunk, sunk + 0.02), touch=THIN)) == []


def test_the_plant_does_not_call_the_depth_test(monkeypatch):
    ctx = plugged(touch=THIN)
    monkeypatch.setattr(clearance, "_shared_depth", lambda *a, **k: 1 / 0)
    assert [(u.item, u.rule) for u in units_of(ctx)] == [
        (PLUG_ITEM, clearance.GAP), (PLUG_ITEM, clearance.SUNK)]


@pytest.mark.parametrize("make", [
    lambda: plugged(touch=THIN), lambda: fitted("cap"), lambda: fitted("sleeve"),
    lambda: fitted("cap", sunk=0.01)], ids=["plug", "cap", "sleeve", "sunk cap"])
def test_a_blind_depth_reading_stops_the_run_and_is_named(make, monkeypatch):
    """A depth read as none left the gap rule to answer for the pair, and a cap sunk 10 mm passed."""
    monkeypatch.setattr(clearance, "_shared_depth", lambda *a, **k: 0.0)
    with pytest.raises(BlindCheck) as e:
        run_gate([Clearance()], make(), None)
    assert e.value.blind == (f"clearance: {PLUG_ITEM} ({clearance.SUNK} rule)",)


def test_a_hollow_host_part_proves_the_depth_on_the_dummy():
    """A socket whose bore is wider than the plug holds it anywhere and shares nothing with it, so no
    move of the plug shows a depth: the cubes in place of the two do."""
    ctx = fitted("cap")
    far = box((0.0, 1.0, 0.0), (0.1, 1.1, 0.1))
    strip = {**ctx.pieces["kit:Strip"].parts, "housing": cylinder(
        (0.0, 0.0), 0.3, 0.0, 0.2, sides=24, hole=0.25)}
    cord = {n: far + np.array([0.0, 1.0, 0.0]) for n in ctx.pieces["kit:Cord"].parts}
    cord["plug"] = cylinder((0.0, 0.0), 0.04, 0.0, 0.05, sides=24)
    ctx = dataclasses.replace(ctx, pieces={"kit:Strip": PieceGeom("Strip", strip),
                                           "kit:Cord": PieceGeom("Cord", cord)})
    assert findings(ctx) == []
    verdict = run_gate([Clearance()], ctx, None)
    (line,) = [x for x in verdict.coverage if "proved on a dummy" in x]
    assert verdict.status == "passed" and line.endswith(f"{PLUG_ITEM} (plug depth rule)")


def test_a_pair_too_near_does_not_hide_a_plug_sunk_too_deep():
    """The two are independent faults: the cord's base touches the strip and its plug is sunk."""
    ctx = fitted("cap", sunk=0.01)
    cord = ctx.pieces["kit:Cord"]
    base = box((0.045, 0.05, -0.01), (0.06, 0.06, 0.01))
    ctx = dataclasses.replace(ctx, pieces={**ctx.pieces, "kit:Cord": PieceGeom(
        "Cord", {**cord.parts, "base": base})})
    assert [(f.item, f.rule) for f in findings(ctx)] == [
        (PLUG_ITEM, clearance.GAP), (PLUG_ITEM, clearance.SUNK)]


def test_a_blade_sunk_into_the_housing_is_still_found():
    assert items(plugged(blade_y=(0.02, 0.04), touch=THIN)) == [PLUG_ITEM]


# --- the contact length is the piece's own -----------------------------------------------------


def without_view(ctx, piece):
    """The scene with one piece of the pack `kit` declaring no view."""
    pack = ctx.packs["kit"]
    bare = dataclasses.replace(pack.pieces[piece], view=None)
    return dataclasses.replace(ctx, packs={"kit": dataclasses.replace(
        pack, pieces={**pack.pieces, piece: bare})})


def test_a_resting_piece_with_no_view_has_no_contact_length_and_is_not_judged():
    ctx = unviewed(stacked(10 * TOUCH))  # lifted far off its host, were a length to judge it
    assert items(stacked(10 * TOUCH)) == [REST_ITEM]
    assert findings(ctx) == []
    assert not [u for u in Clearance().plants(ctx) if "rests on" in u.item]
    (line,) = [x for x in Clearance().coverage(ctx) if "no contact length" in x]
    assert isinstance(line, Unmeasured) and line.endswith(f": {REST_ITEM}")
    assert run_gate([Clearance()], ctx, None).status == "partial"


def test_a_seated_plug_with_no_view_reads_unmeasured_on_its_sink_but_not_its_gap():
    ctx = plugged(plug_y=(0.02, 0.04), touch=THIN)  # sunk 10 mm
    assert items(ctx) == [PLUG_ITEM]
    bare = without_view(ctx, "Cord")
    assert items(bare) == []  # the sink needs both pieces' lengths: it is not read
    (line,) = [x for x in Clearance().coverage(bare) if "no contact length" in x]
    assert isinstance(line, Unmeasured) and line.endswith(f": {PLUG_ITEM}")
    assert run_gate([Clearance()], bare, None).status == "partial"


def test_the_sink_bound_is_the_shorter_of_the_two_pieces_lengths():
    sunk = 0.004  # 4 mm: under the cord's contact length (10.7 mm), over the strip's (3.2 mm)
    ctx = plugged(plug_y=(0.03 - sunk, 0.05), touch=TOUCH)
    assert items(ctx) == []
    pack = ctx.packs["kit"]
    strip = dataclasses.replace(pack.pieces["Strip"], view=viewed(ctx, THIN).packs["kit"]
                                .pieces["Strip"].view)
    near = dataclasses.replace(ctx, packs={"kit": dataclasses.replace(
        pack, pieces={**pack.pieces, "Strip": strip})})
    assert items(near) == [PLUG_ITEM]


# --- a mount that names a part the check cannot measure ----------------------------------------


def with_mount_part_printed(ctx, part="switch"):
    """The scene with the strip's part `part` a printed one (role `eyes`)."""
    pack = ctx.packs["kit"]
    strip = pack.pieces["Strip"]
    parts = tuple(dataclasses.replace(p, role="eyes") if p.name == part else p
                  for p in strip.parts)
    pieces = {**pack.pieces, "Strip": dataclasses.replace(strip, parts=parts)}
    return dataclasses.replace(ctx, packs={"kit": dataclasses.replace(pack, pieces=pieces)})


# The cord's plug and blade stand off a corner of the strip's one measured solid, within the gap
# in each axis (so the boxes meet) but over it by distance: the contact rule is the only one left.
OFF_HOUSING_END = {"plug_x": 0.339, "plug_y": (0.049, 0.059), "blade_y": (0.05, 0.055)}
OFF_SWITCH = {"plug_x": 0.279, "plug_y": (0.059, 0.069), "blade_y": (0.06, 0.065)}


def test_a_mount_that_names_a_printed_part_seats_nothing_and_says_so():
    # Looking the printed part up among the host's solids would raise KeyError.
    ctx = with_records(with_mount_part_printed(plugged(**OFF_HOUSING_END)), part="switch")
    assert findings(ctx) == []
    (line,) = [x for x in Clearance().coverage(ctx) if "no contact is excused" in x]
    assert not isinstance(line, Unmeasured)
    assert PLUG_ITEM in line and "the mount's part switch is no solid with geometry" in line
    assert not [x for x in Clearance().coverage(ctx) if "seats a plug" in x]


def test_a_mount_that_names_a_part_with_no_geometry_seats_nothing_and_says_so():
    ctx = plugged(**OFF_SWITCH)
    strip = ctx.pieces["kit:Strip"]
    bare = PieceGeom("Strip", {k: v for k, v in strip.parts.items() if k != "housing"})
    ctx = dataclasses.replace(ctx, pieces={**ctx.pieces, "kit:Strip": bare})
    assert findings(ctx) == []
    (line,) = [x for x in Clearance().coverage(ctx) if "no contact is excused" in x]
    assert PLUG_ITEM in line and "the mount's part housing is no solid with geometry" in line


def test_a_mount_that_names_a_printed_part_still_judges_the_contact():
    ctx = with_records(with_mount_part_printed(plugged()), part="switch")
    assert items(ctx) == [PLUG_ITEM]  # the plug touches the housing, which nothing excuses


# --- a thin piece between two pieces ----------------------------------------------------------
#
# A rug lies between a chair and the floor: the chair rests on the rug, the rug on the floor. The
# chair's feet are 18 mm off the floor, which a gap pair reads as jammed, though the rug fills it.

LEG = 0.02  # half the width of a leg
RUG = 0.018  # a rug's thickness: under the minimum gap
ROOM_WALL = 1.8  # where the room's wall stands: far from everything unless a test moves it


def legged(reach, height, feet=(0.0,) * 4):
    """A seat on four square legs, at (+-reach, +-reach) and 0.04 thick. Leg i stands on the
    height `feet[i]` and the seat lies on the legs' tops."""
    spots = [(-reach, -reach), (-reach, reach), (reach, -reach), (reach, reach)]
    parts = {f"leg_{i}": box((x - LEG, feet[i], z - LEG), (x + LEG, height, z + LEG))
             for i, (x, z) in enumerate(spots)}
    parts["seat"] = box((-reach - LEG, height, -reach - LEG), (reach + LEG, height + 0.04,
                                                               reach + LEG))
    return parts


def pad(thick, left=-0.6, right=0.6, half=0.6):
    """A rug or mat, `thick` thick, from `left` to `right` along x and `half` either side of z=0."""
    return {"pad": box((left, 0.0, -half), (right, thick, half))}


def ground(wall=ROOM_WALL):
    """A floor 4 m square whose top is at 0, and a wall 0.1 thick whose face stands at x = `wall`
    (none for None)."""
    floor = {"floor": box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0))}
    return floor if wall is None else {**floor, "wall": box((wall, 0.0, -2.0), (wall + 0.1, 2.4,
                                                                                   2.0))}


def layered(names, parts, lift, **joins):
    """The piece `names[0]` set `lift` above the top of `names[2]`, on `names[1]` (which lies on
    `names[2]`), as placements `chair`, `rug` and `room` or the like. `joins` go on the top one,
    after its `rests_on`."""
    top, middle, bottom = (name.lower() for name in names)
    geometry = {f"kit:{n}": PieceGeom(n, p) for n, p in zip(names, parts, strict=True)}
    return yard(at(bottom, names[2]), at(middle, names[1], rests_on=bottom),
                at(top, names[0], 0.0, lift, 0.0, **{"rests_on": middle, **joins}),
                geometry=geometry)


def chair_on_rug(*, left=-0.6, right=0.6, half=0.6, wall=ROOM_WALL, feet=(0.0,) * 4, lift=RUG,
                 rug=None, **joins):
    return layered(("Chair", "Rug", "Room"),
                   (legged(0.15, 0.4, feet), rug or pad(RUG, left, right, half), ground(wall)),
                   lift, **joins)


def carpeted(**kw):
    """The chair on a carpet that covers the whole floor, which has no wall."""
    return chair_on_rug(left=-2.0, right=2.0, half=2.0, wall=None, **kw)


def table_on_mat(**joins):
    return layered(("Table", "Mat", "Desk"),
                   (legged(0.4, 0.7), pad(0.005, -1.0, 1.0), ground()), 0.005, **joins)


CHAIR_ITEM = "yard chair x room"


def chair_findings(ctx):
    """What the chair and the room read as an unjoined pair. In a scene with a wall or a post
    moved up to the chair, the rug that touches or crosses it is a finding of its own."""
    return findings(ctx, only={CHAIR_ITEM})


def test_a_chair_on_a_rug_is_not_jammed_above_the_floor():
    ctx = chair_on_rug()
    scan = _Scan(ctx)
    layout = ctx.layouts["yard"]
    chair, room = (scan.body(layout, layout.placements[i]) for i in ("chair", "room"))
    assert _gap(chair, room, 1.0) == pytest.approx(RUG)  # the feet are 18 mm off the floor
    assert RUG < LIMIT
    assert items(ctx) == []  # the rug fills that gap


def test_a_chair_with_a_leg_a_finger_from_the_wall_is_still_found():
    # the rug ends 5 mm past the right legs' outer face and the wall stands 10 mm past that face
    (found,) = chair_findings(chair_on_rug(right=0.15 + LEG + 0.005, wall=0.15 + LEG + 0.01))
    assert found.item == CHAIR_ITEM and "0.0100 apart" in found.detail
    assert items(chair_on_rug(right=0.15 + LEG + 0.005, wall=0.15 + LEG + 0.05)) == []


FINE = 0.001  # the contact length of a piece seen from about 3.4 m
FOOT = 0.15 + LEG  # where the right legs' outer face stands


def fine(ctx):
    return viewed(ctx, FINE)


def test_a_chair_overhanging_the_rug_has_an_unfilled_gap_under_its_foot():
    ctx = fine(chair_on_rug(right=0.15))  # the rug ends under the middle of the right legs
    (found,) = findings(ctx)
    assert found.item == CHAIR_ITEM and "0.0180 apart" in found.detail
    assert items(fine(chair_on_rug(right=FOOT - 0.002))) == [CHAIR_ITEM]  # 2 mm over
    assert items(fine(chair_on_rug(right=FOOT + 0.002))) == []  # 2 mm past
    assert items(fine(chair_on_rug(right=FOOT - 0.010))) == [CHAIR_ITEM]  # 10 mm over


def test_a_foot_flush_with_the_rugs_edge_is_quiet_within_a_contact_length():
    # the foot stands on the rug there: its end is within a contact length of the rug
    for right in (FOOT, FOOT - 0.0001, FOOT + 0.0001):  # flush, 0.1 mm over, 0.1 mm inside
        assert items(fine(chair_on_rug(right=right))) == [], right
    assert items(fine(chair_on_rug(right=FOOT - 0.0015))) == [CHAIR_ITEM]  # past a contact length


def test_a_rug_on_an_underlay_of_the_same_footprint_is_quiet_with_a_flush_foot():
    mat = 0.005
    geometry = {"kit:Chair": PieceGeom("Chair", legged(0.15, 0.4)),
                "kit:Mat": PieceGeom("Mat", {"pad": box((-0.6, 0.0, -0.6), (FOOT, mat, 0.6))}),
                "kit:Rug": PieceGeom("Rug", {"pad": box((-0.6, mat, -0.6), (FOOT, RUG, 0.6))}),
                "kit:Room": PieceGeom("Room", ground())}
    ctx = fine(yard(at("room", "Room"), at("mat", "Mat", rests_on="room"),
                    at("rug", "Rug", rests_on="mat"),
                    at("chair", "Chair", 0.0, RUG, 0.0, rests_on="rug"), geometry=geometry))
    assert items(ctx) == []
    over = dict(geometry, **{"kit:Rug": PieceGeom("Rug", {"pad": box(
        (-0.6, mat, -0.6), (FOOT - 0.010, RUG, 0.6))})})  # the rug stops 10 mm short of the foot
    # the mat still fills under the foot for the floor, but the rug is what the chair rests on
    assert items(dataclasses.replace(ctx, pieces=over)) == ["yard chair x mat"]


def test_a_leg_beside_a_wall_is_found_through_the_places_higher_up_not_the_rugs_end():
    # the foot is flush with the rug, the wall stands 10 mm off the legs: the place on the leg
    # facing the wall is filled by nothing
    (found,) = findings(fine(chair_on_rug(right=FOOT, wall=FOOT + 0.01)))
    assert found.item == CHAIR_ITEM and "0.0100 apart" in found.detail


BASE_VIEW = 0.000291  # the contact length of a piece seen from a metre


def base_on_rug(*, right=1.5, hole=None, view=BASE_VIEW, rug=None):
    """A seat 2 m by 1.6 m and 0.3 high on four legs inside it, lying on a rug from x = -1.5 to
    `right` and 1.2 either side of z = 0, which has a square hole `hole` wide at its middle."""
    spots = [(-0.9, -0.7), (-0.9, 0.7), (0.9, -0.7), (0.9, 0.7)]
    parts = {f"leg_{i}": box((x - LEG, 0.0, z - LEG), (x + LEG, 0.3, z + LEG))
             for i, (x, z) in enumerate(spots)}
    parts["seat"] = box((-1.0, 0.0, -0.8), (1.0, 0.3, 0.8))
    if rug is not None:
        pass
    elif hole is None:
        rug = pad(RUG, -1.5, right, 1.2)
    else:  # four slabs round the hole
        h = hole / 2
        rug = {"north": box((-1.5, 0.0, h), (right, RUG, 1.2)),
               "south": box((-1.5, 0.0, -1.2), (right, RUG, -h)),
               "west": box((-1.5, 0.0, -h), (-h, RUG, h)),
               "east": box((h, 0.0, -h), (right, RUG, h))}
    return viewed(layered(("Chair", "Rug", "Room"), (parts, rug, ground()), RUG), view)


def cut(tris, times):
    """The triangles, each cut in four `times` times: the same surface, finer."""
    for _ in range(times):
        tris = _split(tris)
    return tris


def woven(n, amp, left=-1.5, right=1.5, half=1.2):
    """A closed rug of an n by n grid, its top rippled by `amp` about the rug's thickness: each of
    its slopes is a plane of its own."""
    xs, zs = np.linspace(left, right, n + 1), np.linspace(-half, half, n + 1)

    def at_top(i, j):
        return (xs[i], RUG + amp * np.sin(40 * xs[i]) * np.cos(40 * zs[j]), zs[j])

    def at_foot(i, j):
        return (xs[i], 0.0, zs[j])

    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = at_top(i, j), at_top(i + 1, j), at_top(i + 1, j + 1), at_top(i, j + 1)
            tris += [(a, d, c), (a, c, b)]
            a, b, c, d = at_foot(i, j), at_foot(i + 1, j), at_foot(i + 1, j + 1), at_foot(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    for i in range(n):
        for j, flip in ((0, False), (n, True)):
            a, b, c, d = at_top(i, j), at_top(i + 1, j), at_foot(i + 1, j), at_foot(i, j)
            tris += [(b, a, d), (b, d, c)] if flip else [(a, b, c), (a, c, d)]
    for j in range(n):
        for i, flip in ((0, True), (n, False)):
            a, b, c, d = at_top(i, j), at_top(i, j + 1), at_foot(i, j + 1), at_foot(i, j)
            tris += [(b, a, d), (b, d, c)] if flip else [(a, b, c), (a, c, d)]
    return np.array(tris, dtype=float)


def refined(ctx, monkeypatch):
    """What the chair x room item of the scene reads, and how many triangles the search was handed
    to look at."""
    from model_kit.core.checks import clearance

    seen = []
    refine = clearance._refine
    monkeypatch.setattr(clearance, "_refine", lambda tris, *a, **k: (
        seen.append(len(tris)), refine(tris, *a, **k))[1])
    return [f for f in findings(ctx) if f.item == CHAIR_ITEM], sum(seen)


def test_a_flat_floor_costs_the_same_however_it_is_cut(monkeypatch):
    # a sofa seat 22 mm over a floor, with a rug between: the floor's top is one flat region
    def sofa(times):
        floor = cut(box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0)), times)
        return viewed(layered(("Chair", "Rug", "Room"), (legged(0.45, 0.004), pad(
            RUG, -1.0, 1.0, 1.0), {"floor": floor}), RUG), BASE_VIEW)

    (coarse, few), (fine_cut, many) = (refined(sofa(k), monkeypatch) for k in (0, 4))
    assert coarse == fine_cut == [] and many == few


def test_a_flat_rug_costs_the_same_however_it_is_cut(monkeypatch):
    def base(times):
        rug = {"pad": cut(box((-1.5, 0.0, -1.2), (1.5, RUG, 1.2)), times)}
        return base_on_rug(rug=rug)

    (coarse, few), (fine_cut, many) = (refined(base(k), monkeypatch) for k in (0, 4))
    assert coarse == fine_cut == [] and many == few


def test_a_woven_rug_is_read_as_a_flat_one_is(monkeypatch):
    for right, fires in ((1.5, False), (0.97, True)):  # the second ends under the seat's edge
        rug = {"pad": woven(8, 0.0015, right=right)}
        found, _ = refined(base_on_rug(rug=rug), monkeypatch)
        assert bool(found) == fires, right


def test_a_wide_base_on_a_rug_seen_from_a_metre_is_quiet():
    # a base this wide would ask for tens of millions of places on a lattice at this view
    assert items(base_on_rug()) == []


def test_the_same_base_overhanging_the_rug_by_30_mm_is_found():
    (found,) = findings(base_on_rug(right=0.97))
    assert found.item == CHAIR_ITEM and "0.0180 apart" in found.detail


def test_a_base_over_a_rug_with_a_hole_is_found_through_the_hole():
    (found,) = findings(base_on_rug(hole=0.4))
    assert found.item == CHAIR_ITEM and "0.0180 apart" in found.detail


def holed_rug(xs, zs, holes):
    """A rug `RUG` thick as one closed mesh over the grid of cells between the cuts `xs` and `zs`,
    the cells `holes` (i, j) left out. Cells share their corners, so the hole's rim is the border
    of the top's one flat region, not an island's edge."""
    tris = []
    cells = {(i, j) for i in range(len(xs) - 1) for j in range(len(zs) - 1)} - set(holes)
    for i, j in sorted(cells):
        x0, x1, z0, z1 = xs[i], xs[i + 1], zs[j], zs[j + 1]
        quads = [((x0, RUG, z0), (x0, RUG, z1), (x1, RUG, z1), (x1, RUG, z0)),  # top
                 ((x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1))]  # bottom
        sides = {(i - 1, j): ((x0, 0.0, z0), (x0, 0.0, z1), (x0, RUG, z1), (x0, RUG, z0)),
                 (i + 1, j): ((x1, 0.0, z0), (x1, RUG, z0), (x1, RUG, z1), (x1, 0.0, z1)),
                 (i, j - 1): ((x0, 0.0, z0), (x0, RUG, z0), (x1, RUG, z0), (x1, 0.0, z0)),
                 (i, j + 1): ((x0, 0.0, z1), (x1, 0.0, z1), (x1, RUG, z1), (x0, RUG, z1))}
        quads += [q for k, q in sides.items() if k not in cells]
        for a, b, c, d in quads:
            tris += [(a, b, c), (a, c, d)]
    return {"pad": np.array(tris, dtype=float)}


# a 0.4 m square hole under the seat's middle; a hole 20 mm by 0.4 m whose edges pass between the
# corners of the seat's bottom, so that no corner of it lies over the hole; and a slot 20 mm wide
# from the rug's near edge to past the seat's far side (a U-shaped rug), whose long edges run
# right across the seat's triangles with neither end inside one
ONE_MESH_HOLES = {"square": ((-1.5, -0.2, 0.2, 1.5), (-1.2, -0.2, 0.2, 1.2), [(1, 1)]),
                  "slot": ((-1.5, 0.3, 0.32, 1.5), (-1.2, -0.2, 0.2, 1.2), [(1, 1)]),
                  "U": ((-1.5, 0.3, 0.32, 1.5), (-1.2, 1.0, 1.2), [(1, 0)])}


def ottoman_on_rug(rug):
    """A footstool 1.2 m by 0.9 m and 0.4 high, one block with no legs, lying on `rug`."""
    parts = {"block": box((-0.6, 0.0, -0.45), (0.6, 0.4, 0.45))}
    return viewed(layered(("Chair", "Rug", "Room"), (parts, rug, ground()), RUG), BASE_VIEW)


@pytest.mark.parametrize("hole", sorted(ONE_MESH_HOLES))
@pytest.mark.parametrize("make", [lambda rug: base_on_rug(rug=rug), ottoman_on_rug],
                         ids=["base", "ottoman"])
def test_a_hole_in_a_one_mesh_rug_is_found_under_the_seat(make, hole):
    # the rim of a hole in one closed mesh is the border of the top's flat region: a triangle of
    # the seat whose corners lie over the rug but which spans the hole may not be proved filled
    rug = holed_rug(*ONE_MESH_HOLES[hole])
    assert is_closed(rug["pad"])
    found = findings(make(rug))
    assert [(f.item, "0.0180 apart" in f.detail) for f in found] == [(CHAIR_ITEM, True)]
    assert items(make(holed_rug(*ONE_MESH_HOLES[hole][:2], []))) == []  # no hole: filled


def welded_slab(beam=(0.02, 0.06), top=0.03):
    """A floor slab with a beam `top` high through it along z, over the x range `beam`, as one
    closed mesh (one island)."""
    xs = (-2.0, *beam, 2.0)
    ring = [*((x, -0.1) for x in xs), (2.0, 0.0), (beam[1], 0.0), (beam[1], top),
            (beam[0], top), (beam[0], 0.0), (-2.0, 0.0)]
    tris = []
    for (x0, y0), (x1, y1) in pairwise([*ring, ring[0]]):  # the sides, along z from -2 to 2
        a, b, c, d = (x0, y0, -2.0), (x1, y1, -2.0), (x1, y1, 2.0), (x0, y0, 2.0)
        tris += [(a, b, c), (a, c, d)]
    caps = [((xs[0], -0.1), (xs[3], 0.0)), ((xs[1], 0.0), (xs[2], top))]  # slab, then beam
    for z in (-2.0, 2.0):
        for (x0, y0), (x1, y1) in caps:
            cuts = [x0, x1] if (x0, x1) == (xs[1], xs[2]) else list(xs)
            for u0, u1 in pairwise(cuts):
                a, b, c, d = (u0, y0, z), (u1, y0, z), (u1, y1, z), (u0, y1, z)
                tris += [(a, b, c), (a, c, d)]
    return np.array(tris)


def beam_room(*, beam=True, lift=RUG, z=0.0, welded=False):
    """A chair of a 22 mm leg on a rug 1 m either side, in a room whose `floor` part is a slab and
    a beam 30 mm high through the rug along the whole room: a second island of the same part, or
    (`welded`) one closed mesh with the slab."""
    slab = box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0))
    floor = welded_slab() if welded else np.concatenate([slab, box(
        (0.02, 0.0, -2.0), (0.06, 0.03, 2.0))]) if beam else slab
    geometry = {"kit:Chair": PieceGeom("Chair", legged(0.15, 0.022)),
                "kit:Rug": PieceGeom("Rug", pad(RUG, -1.0, 1.0, 1.0)),
                "kit:Room": PieceGeom("Room", {"floor": floor})}
    return viewed(yard(at("room", "Room"), at("rug", "Rug", rests_on="room"),
                       at("chair", "Chair", 0.0, lift, z, rests_on="rug"), geometry=geometry),
                  FINE)


@pytest.mark.parametrize("welded", [False, True])
def test_a_seat_over_a_beam_of_the_floor_is_found_wherever_it_stands_along_it(welded):
    # the seat's bottom is 10 mm over the beam and 22 mm over the slab: the rug fills the slab's
    # gap, and no triangle of the seat may be judged by its corners' nearest face alone
    for z in (0.5, 0.0):
        (found,) = chair_findings(beam_room(z=z, welded=welded))
        assert found.item == CHAIR_ITEM and "0.0100 apart" in found.detail, z
    assert CHAIR_ITEM not in items(beam_room(beam=False))  # the rug fills the slab's gap
    assert CHAIR_ITEM not in items(beam_room(lift=RUG + 0.03, welded=welded))  # 40 mm over: a gap


@pytest.mark.parametrize("chunk", [None, 16])
def test_a_flat_proof_needs_the_rest_of_the_solid_farther_than_the_plane(monkeypatch, chunk):
    from model_kit.core.checks import clearance

    # the rest of the solid is searched in chunks of CHUNK triangles; the answer must not depend
    # on how many there are (a floor of 49,152 triangles must not turn the proof off)
    monkeypatch.setattr(clearance, "CHUNK", chunk or clearance.CHUNK)
    floor = _Solid(cut(welded_slab(), 3), "floor", closed=True)
    assert len(floor.tris) > 16 * 4
    top = np.nonzero((floor.tris[:, :, 1] == 0.0).all(axis=1)
                     & (floor.tris[:, :, 0] <= 0.02).all(axis=1))[0][:1]  # a face of the left strip
    assert len(top) == 1
    here = np.array([[0.0, 0.05, 0.0], [1.0, 0.05, 0.0]])  # over the beam's side; a metre off
    radius = np.full(2, 0.001)
    found = floor.farther(np.repeat(floor.planes[top], 2), here, radius, np.full(2, 0.04))
    # the beam is 0.022 m from the first point: nearer than the plane (0.05 m), so the strip's own
    # face may not stand for every point of a triangle there; a metre off it may
    assert found.tolist() == [False, True]


def on_underlay(parts, floor, *, tilt=0.0, half=0.3, thick=0.003, crate=None, view=BASE_VIEW):
    """A low piece on a thin pad of its own footprint, on a room whose one `floor` mesh is given,
    everything turned `tilt` degrees about z. `crate` is the pad's own (mesh, quaternion) when it
    is not a level pad."""
    a = np.radians(tilt)
    turn = (0.0, 0.0, float(np.sin(a / 2)), float(np.cos(a / 2)))
    up = (-float(np.sin(a)) * thick, float(np.cos(a)) * thick, 0.0)
    rug, rug_turn = crate or (pad(thick, -half, half, half), turn)
    geometry = {"kit:Chair": PieceGeom("Chair", parts), "kit:Rug": PieceGeom("Rug", rug),
                "kit:Room": PieceGeom("Room", {"floor": floor})}
    return viewed(yard(at("room", "Room", quaternion=turn),
                       at("rug", "Rug", quaternion=rug_turn, rests_on="room"),
                       at("chair", "Chair", *up, quaternion=turn, rests_on="rug"),
                       geometry=geometry), view)


def low_mat(back=False):
    """A mat 10 mm thick, its long edges 0.3 m from its middle; `back` adds a back 0.3 m high at
    its far end, half a metre from the jamb."""
    mat = {"mat": box((-0.3, 0.0, -0.3), (0.3, 0.010, 0.3))}
    return mat | ({"back": box((-0.3, 0.010, -0.3), (-0.2, 0.3, 0.3))} if back else {})


def round_mat():
    """A round mat 12 mm thick, its rim a half round, as one closed mesh."""
    rim = [(0.294 + 0.006 * np.sin(a), 0.006 - 0.006 * np.cos(a)) for a in np.linspace(0, np.pi, 8)]
    return {"mat": lathe([(0.0, 0.0), *rim, (0.0, 0.012)], sides=48)}


def low_shelf():
    """A shelf board 5 mm over its underlay on four short legs."""
    legs = {f"leg_{i}": box((x, 0.0, z), (x + 0.02, 0.005, z + 0.02))
            for i, (x, z) in enumerate([(-0.28, -0.28), (0.26, -0.28), (-0.28, 0.26), (0.26, 0.26)])}
    return legs | {"seat": box((-0.3, 0.005, -0.3), (0.3, 0.012, 0.3))}


def welded_post(gap, sides=32, r=0.05):
    """A floor 4 m square and a post 2 m tall through its top, `gap` past x = 0.3, as one closed
    mesh: a fan of triangles runs from the post's foot to the floor's edge."""
    x = 0.3 + gap + r
    turn = 2 * np.pi * np.arange(sides) / sides
    foot = np.column_stack([x + r * np.cos(turn), np.zeros(sides), r * np.sin(turn)])
    head = foot + [0.0, 2.0, 0.0]
    far = np.array([(2.0, 0, 0), (2, 0, 2), (0, 0, 2), (-2, 0, 2), (-2, 0, 0), (-2, 0, -2),
                    (0, 0, -2), (2, 0, -2)])
    down = far - [0.0, 0.1, 0.0]
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris += [(foot[i], head[j], foot[j]), (foot[i], head[i], head[j]),
                 ((x, 2.0, 0.0), head[j], head[i])]
    around = sorted((np.arctan2(p[2], p[0] - x) % (2 * np.pi), outer, tuple(p))
                    for outer, ring in ((False, foot), (True, far)) for p in ring)
    last = {outer: p for _, outer, p in around}
    for _, outer, p in around:  # the floor's top, between the two rings
        tris.append((last[False], p, last[True]))
        last[outer] = p
    for i in range(len(far)):
        j = (i + 1) % len(far)
        tris += [(far[i], far[j], down[j]), (far[i], down[j], down[i]),
                 ((0.0, -0.1, 0.0), down[i], down[j])]
    mesh = np.array([[tuple(v) for v in t] for t in tris], dtype=float)
    assert is_closed(mesh)
    return mesh


def jamb(gap, how="welded"):
    """A floor and a jamb 2 m tall, `gap` past x = 0.3: one mesh, or two shells of one part."""
    lo, hi = 0.3 + gap, 0.4 + gap
    if how == "welded":
        return welded_slab(beam=(lo, hi), top=2.0)
    return np.concatenate([box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0)),
                           box((lo, 0.0, -0.1), (hi, 2.0, 0.1))])


@pytest.mark.parametrize("back", [False, True], ids=["mat", "mat with a back"])
@pytest.mark.parametrize("how", ["island", "welded"])
def test_a_jamb_is_found_beside_a_low_mat_welded_into_the_floor_or_not(how, back):
    # a 10 mm mat on a 3 mm underlay, 15 mm from a jamb: every point of the mat within 25 mm of
    # the jamb is nearer the floor than the jamb, the floor is the nearest point of a welded mesh,
    # and the underlay fills it. So the jamb must be a place of its own
    (found,) = findings(on_underlay(low_mat(back), jamb(0.015, how)))
    assert found.item == CHAIR_ITEM and "0.0150 apart" in found.detail
    for gap in (0.026, 0.030):
        assert findings(on_underlay(low_mat(back), jamb(gap, how))) == [], gap


@pytest.mark.parametrize(("make", "floor", "gap"), [
    (round_mat, welded_post, 0.016), (low_shelf, jamb, 0.020),
    (low_mat, lambda gap: welded_post(gap, sides=4), 0.016),
], ids=["round mat, round post", "low shelf, jamb", "mat, square post on its corner"])
def test_other_low_pieces_find_other_posts_welded_into_the_floor(make, floor, gap):
    (found,) = findings(on_underlay(make(), floor(gap)))
    assert found.item == CHAIR_ITEM
    read = float(found.detail.split(" apart")[0].split()[-1])
    assert gap - 5e-5 <= read <= gap + BASE_VIEW + 5e-5  # within a contact length, as printed
    assert findings(on_underlay(make(), floor(0.030))) == []


@pytest.mark.parametrize("gap", [0.006, 0.013, 0.015])
def test_a_welded_jamb_costs_no_more_than_the_plain_mat_and_a_jamb_of_its_own(gap, monkeypatch):
    # counted in triangles examined, which no other work on the machine changes
    plain, own, welded = (refined(on_underlay(low_mat(), floor), monkeypatch) for floor in (
        jamb(1.0, "island"), jamb(gap, "island"), jamb(gap)))
    assert (len(plain[0]), len(own[0]), len(welded[0])) == (0, 1, 1)
    assert 0 < welded[1] <= plain[1] + own[1]


def rising_ground(foot, slope, near=()):
    """A floor level to x = `foot`, then rising by `slope` for a metre, as one closed mesh; the
    rise is one face long, or cut across at each distance of `near` past its foot."""
    xs = [-2.0, foot, *(foot + d for d in near), foot + 1.0]
    top = [(x, max(0.0, slope * (x - foot))) for x in xs]
    down = [(x, -0.1) for x in xs]
    ring = [*down, *top[::-1]]
    tris = []
    for (x0, y0), (x1, y1) in pairwise([*ring, ring[0]]):  # the sides, along z from -2 to 2
        a, b, c, d = (x0, y0, -2.0), (x1, y1, -2.0), (x1, y1, 2.0), (x0, y0, 2.0)
        tris += [(a, b, c), (a, c, d)]
    for (a, d), (b, c) in pairwise(zip(down, top, strict=True)):
        tris += [[(*p, 2.0) for p in t] for t in ((a, b, c), (a, c, d))]
        tris += [[(*p, -2.0) for p in t] for t in ((a, c, b), (a, d, c))]
    return np.array(tris)


@pytest.mark.parametrize("how", ["closed", "open", "open, facing down"])
@pytest.mark.parametrize("slope", [0.02, 0.25])
def test_ground_that_rises_gently_past_a_rug_is_no_jamb(slope, how):
    # the ground's one long face reaches above the rug far away; its foot, 10 mm past the rug and
    # the chair's legs, is level with the floor the rug fills
    ground = rising_ground(FOOT + 0.010, slope)
    if how != "closed":  # the top faces alone: a sheet has no outer side
        e1, e2 = ground[:, 1] - ground[:, 0], ground[:, 2] - ground[:, 0]
        up = np.cross(e1, e2)[:, 1] > 1e-9
        ground = ground[up] if how == "open" else ground[up][:, ::-1]
    assert is_closed(ground) == (how == "closed")
    assert findings(on_underlay(legged(0.15, 0.4), ground, half=FOOT, thick=RUG)) == []


def test_ground_that_rises_past_a_mat_reads_the_same_however_it_is_cut():
    # 1 in 4 from 5 mm past the mat: cut across, a face 6 mm long lies wholly above the mat's
    # base within a finger of it, and is still the floor. 60 degrees is a side: it is found
    across = (0.014, 0.020)
    for slope, found in ((0.25, []), (np.tan(np.radians(60.0)), [CHAIR_ITEM])):
        ground = rising_ground(0.305, slope, across)
        assert is_closed(ground)
        assert [f.item for f in findings(on_underlay(low_mat(), ground, view=0.003))] == found


def kerb(top):
    """A floor with a step `top` high, 15 mm past x = 0.3, welded into it."""
    return welded_slab(beam=(0.315, 0.415), top=top)


def test_a_kerb_higher_than_the_mats_base_is_found():
    (found,) = findings(on_underlay(low_mat(), kerb(0.006)))
    assert found.item == CHAIR_ITEM and "0.0151 apart" in found.detail


@pytest.mark.parametrize("tilt", [0.0, 2.0])
def test_a_room_and_its_rug_tilted_together_read_as_level_ones(tilt):
    # a kerb 2 mm high, 15 mm uphill of the mat, is lower than the mat's base 3 mm over the floor:
    # nothing stands beside the mat. Read along the level, the mat's downhill end is 20 mm lower
    # than its uphill one, and the kerb would rise beside it
    assert findings(on_underlay(low_mat(), kerb(0.002), tilt=tilt)) == []
    fine_cut = cut(box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0)), 4)  # 3,072 triangles
    assert findings(on_underlay(low_mat(), fine_cut, tilt=tilt)) == []


def test_what_carries_the_piece_may_lie_on_its_side():
    # the pad is modelled standing and laid flat by its placement: its own y axis runs level, so
    # up is the axis of its frame nearest straight up
    standing = {"pad": box((-0.003, -0.3, -0.3), (0.0, 0.3, 0.3))}
    laid = (0.0, 0.0, -float(np.sin(np.pi / 4)), float(np.cos(np.pi / 4)))
    assert Placement("p", "Rug", "kit", (0, 0, 0), laid).to_world(
        standing["pad"]).max(axis=(0, 1)) == pytest.approx((0.3, 0.003, 0.3))
    assert findings(on_underlay(low_mat(), kerb(0.002), crate=(standing, laid))) == []
    (found,) = findings(on_underlay(low_mat(), jamb(0.015), crate=(standing, laid)))
    assert "0.0150 apart" in found.detail


def turned(angle, wall, *, view=FINE):
    """The wide base on its rug in a room with a wall at x = `wall`, the three pieces turned
    `angle` degrees about y."""
    half = np.radians(angle) / 2
    quaternion = (0.0, float(np.sin(half)), 0.0, float(np.cos(half)))
    seat = {f"leg_{i}": box((x - LEG, 0.0, z - LEG), (x + LEG, 0.3, z + LEG))
            for i, (x, z) in enumerate([(-0.9, -0.7), (-0.9, 0.7), (0.9, -0.7), (0.9, 0.7)])}
    seat["seat"] = box((-1.0, 0.0, -0.8), (1.0, 0.3, 0.8))
    geometry = {"kit:Chair": PieceGeom("Chair", seat), "kit:Rug": PieceGeom("Rug", pad(
        RUG, -1.5, 1.5, 1.2)), "kit:Room": PieceGeom("Room", ground(wall))}
    return viewed(yard(at("room", "Room", quaternion=quaternion),
                       at("rug", "Rug", rests_on="room", quaternion=quaternion),
                       at("chair", "Chair", 0.0, RUG, 0.0, rests_on="rug", quaternion=quaternion),
                       geometry=geometry), view)


@pytest.mark.parametrize("angle", [0, 30, 45])
def test_a_base_turned_on_its_rug_reads_as_it_does_straight(angle):
    # a face that is parallel to the other piece but not to an axis lies at one distance all over
    # (the wall 10 mm off the base), so only the true gap tells the search it is done
    jam = turned(angle, 1.01)
    (found,) = chair_findings(jam)
    assert found.item == CHAIR_ITEM and "0.0100 apart" in found.detail
    sound = turned(angle, 1.8)
    assert findings(sound) == []
    verdict = run_gate([Clearance()], sound, None)  # its plants are measured too: no BlindCheck
    assert verdict.status == "passed" and not [x for x in verdict.coverage
                                                if isinstance(x, Unmeasured)]


def test_the_search_stops_once_it_holds_the_true_gap(monkeypatch):
    from model_kit.core.checks import clearance

    monkeypatch.setattr(clearance, "MAX_SURFACE_SAMPLES", 20_000)  # a search that goes on stops
    examined = []
    refine = clearance._refine
    monkeypatch.setattr(clearance, "_refine", lambda tris, *a, **k: (
        examined.append(len(tris)), refine(tris, *a, **k))[1])
    (found,) = chair_findings(turned(30, 1.01))
    assert "0.0100 apart" in found.detail
    assert sum(examined) < 5_000  # cut to the end, it asks for millions


def post_room(how, view=0.003):
    """A 5 mm cushion on the rug, and a post 2 m tall 24 mm past its side: a second shell of the
    room's `floor` part (`island`), or a part of its own."""
    legs = {f"leg_{i}": box((x - 0.01, 0.0, z - 0.01), (x + 0.01, 0.005, z + 0.01))
            for i, (x, z) in enumerate([(-0.2, -0.2), (-0.2, 0.2), (0.2, -0.2), (0.2, 0.2)])}
    cushion = {**legs, "seat": box((-0.3, 0.0, -0.3), (0.3, 0.005, 0.3))}
    post = box((0.324, 0.0, -0.01), (0.334, 2.0, 0.01))
    floor = box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0))
    room = {"floor": np.concatenate([floor, post])} if how == "island" else {"floor": floor,
                                                                              "post": post}
    geometry = {"kit:Chair": PieceGeom("Chair", cushion), "kit:Rug": PieceGeom(
        "Rug", pad(RUG, -1, 1, 1)), "kit:Room": PieceGeom("Room", room)}
    return viewed(yard(at("room", "Room"), at("rug", "Rug", rests_on="room"),
                       at("chair", "Chair", 0.0, RUG, 0.0, rests_on="rug"), geometry=geometry),
                  view)


@pytest.mark.parametrize("how", ["island", "own part"])
def test_a_post_past_the_cushion_is_found_whether_or_not_it_is_a_part_of_its_own(how):
    (found,) = chair_findings(post_room(how))
    assert found.item == CHAIR_ITEM and "0.0240 apart" in found.detail


def test_a_search_over_the_cap_reads_the_best_place_it_holds(monkeypatch):
    from model_kit.core.checks import clearance

    ctx = fine(chair_on_rug(rug=pad(RUG, -0.6, 0.15, 0.6)))
    scan = _Scan(ctx)
    layout = ctx.layouts["yard"]
    a, b = (scan.body(layout, layout.placements[i]) for i in ("chair", "room"))
    monkeypatch.setattr(clearance, "MAX_SURFACE_SAMPLES", 20)  # the cap is met at the first cut
    # with nothing between, the chair's feet are 18 mm over the floor at every place: that place
    # is real, whatever is left unsearched
    gap, whole = _unfilled_gap(a, b, scan.limit, FINE, (), frozenset())
    assert gap == pytest.approx(RUG, abs=FINE) and not whole
    # and the finding says so: the number is a place found, not known to be the least
    monkeypatch.setattr(clearance, "_unfilled_gap", lambda *a, **k: (0.0123, False))
    (found,) = findings(ctx)
    assert "0.0123 apart at a place found" in found.detail
    assert "a nearer one may lie past the search's cap: unjoined" in found.detail


def test_a_plant_that_cannot_be_measured_gives_way_to_the_next_pair_or_reads_unmeasured(
        monkeypatch):
    from model_kit.core.checks import clearance

    ctx = carpeted()
    check = Clearance()
    real = clearance._Scan.findings

    def over_the_cap(self, only):  # every planted scene is over the cap; the real one is not
        found = real(self, only)
        if self.ctx is not ctx and only is not None:
            self.lost.update({item: "over the cap" for item in only})
        return found

    monkeypatch.setattr(clearance._Scan, "findings", over_the_cap)
    (unit,) = [u for u in check.plants(ctx) if " x " in u.item]
    assert unit.candidates == () and unit.not_applicable == clearance.CANNOT_PLANT
    (line,) = [x for x in check.coverage(ctx) if isinstance(x, Unmeasured)]
    assert line.endswith(f": {CHAIR_ITEM}") and clearance.CANNOT_PLANT in line
    assert run_gate([check], ctx, None).status == "partial"  # and the gate does not stop


def lattice_gap(scan, ctx, spacing):
    """The gap the search stands in for: every corner and surface sample of the top piece at the
    spacing, and every corner of the other, with the nearest point of the other piece, the places
    that nothing fills left out."""
    layout = ctx.layouts["yard"]
    a, b = (scan.body(layout, layout.placements[i]) for i in ("chair", "room"))
    fillers = scan._fillers(_Pair(layout, layout.placements["chair"], layout.placements["room"],
                                  between=(layout.placements["rug"],)))
    limit, best = scan.limit, np.inf
    for x in a.solids:
        for y in b.solids:
            for held, other in ((x, y), (y, x)):
                near_tris = clip_to_box(held.tris, (other.lo - limit, other.hi + limit))
                start = np.concatenate([np.unique(held.tris.reshape(-1, 3), axis=0),
                                        surface_samples(near_tris, spacing)])
                near = other.index.closest(start)
                at = near.dist < limit
                ends = (start, near.point) if held is x else (near.point, start)
                free = ~_filled(ends[0][at], ends[1][at], fillers, spacing)
                if free.any():
                    best = min(best, float(near.dist[at][free].min()))
    return best


def test_the_search_reads_the_gap_a_lattice_reads_on_small_layouts():
    rng = np.random.default_rng(7)
    spacing = 0.004
    for n in range(14):
        thick = float(rng.uniform(0.006, 0.024))
        right = float(rng.uniform(0.0, 0.6))
        wall = float(rng.choice([ROOM_WALL, 0.15 + LEG + rng.uniform(0.004, 0.03)]))
        ctx = viewed(chair_on_rug(left=-0.6, right=right, half=float(rng.uniform(0.1, 0.6)),
                                  wall=wall, lift=thick, rug=None if n % 2 else pad(
                                      thick, -0.6, right, 0.6)), spacing)
        scan = _Scan(ctx)
        layout = ctx.layouts["yard"]
        a, b = (scan.body(layout, layout.placements[i]) for i in ("chair", "room"))
        pair = _Pair(layout, layout.placements["chair"], layout.placements["room"],
                     between=(layout.placements["rug"],))
        found, _ = _unfilled_gap(a, b, scan.limit, spacing, scan._fillers(pair),
                                 scan.seated(layout, pair.a, pair.b))
        lattice = lattice_gap(scan, ctx, spacing)
        assert (found < scan.limit) == (lattice < scan.limit), n
        if found < scan.limit:
            assert found == pytest.approx(lattice, abs=spacing / 2), n


def test_a_search_over_the_cap_leaves_the_pair_unmeasured_and_the_gate_goes_on(monkeypatch):
    from model_kit.core.checks import clearance

    monkeypatch.setattr(clearance, "MAX_SURFACE_SAMPLES", 100)
    ctx = fine(chair_on_rug(right=0.15))  # the rug ends under the right legs: a search is needed
    check = Clearance()
    assert check.run(ctx) == []  # nothing is read for the pair
    (line,) = [x for x in check.coverage(ctx) if isinstance(x, Unmeasured)]
    assert line.endswith(f": {CHAIR_ITEM}") and "pass the kit's cap" in line
    assert run_gate([Clearance()], ctx, None).status == "partial"


def test_a_table_on_a_thin_mat_on_a_desk_is_quiet():
    ctx = table_on_mat()
    assert items(ctx) == []
    scan = _Scan(ctx)
    layout = ctx.layouts["yard"]
    table, desk = (scan.body(layout, layout.placements[i]) for i in ("table", "desk"))
    assert _gap(table, desk, 1.0) == pytest.approx(0.005)  # the mat is all that lies between


def test_a_chair_that_names_no_rests_on_still_fires_against_the_rug():
    # the chair touches the rug, which is not named as its support: a gap pair that fails; the
    # floor is 18 mm off the feet, with no rug named between
    assert items(chair_on_rug(rests_on=None)) == [CHAIR_ITEM, "yard chair x rug"]


def test_a_rug_that_is_not_a_closed_mesh_fills_nothing():
    open_rug = {"pad": box((-0.6, 0.0, -0.6), (0.6, RUG, 0.6))[:2]}  # its top face alone
    assert CHAIR_ITEM in items(chair_on_rug(rug=open_rug))


def test_two_thin_pieces_between_fill_what_they_fill_together():
    mat, rug = 0.005, RUG - 0.005
    geometry = {"kit:Chair": PieceGeom("Chair", legged(0.15, 0.4)),
                "kit:Rug": PieceGeom("Rug", pad(rug)), "kit:Mat": PieceGeom("Mat", pad(mat)),
                "kit:Room": PieceGeom("Room", ground())}
    # the rug lies on the mat and a little inside its edge (flush edges leave the floor in the open)
    geometry["kit:Rug"] = PieceGeom("Rug", {"pad": box((-0.5, mat, -0.5), (0.5, RUG, 0.5))})

    def stacked_rug(**joins):
        return yard(at("room", "Room"), at("mat", "Mat", rests_on="room"),
                    at("rug", "Rug", rests_on="mat"),
                    at("chair", "Chair", 0.0, RUG, 0.0, **{"rests_on": "rug", **joins}),
                    geometry=geometry)

    assert items(stacked_rug()) == []
    # the chair's chain is also read when it is listed before what it rests on
    ctx = stacked_rug()
    layout = ctx.layouts["yard"]
    order = {i: layout.placements[i] for i in ("chair", "rug", "mat", "room")}
    assert items(dataclasses.replace(ctx, layouts={"yard": dataclasses.replace(
        layout, placements=order)})) == []
    thin = dict(geometry, **{"kit:Rug": PieceGeom("Rug", {"pad": box(
        (0.2, mat, -0.5), (0.5, RUG, 0.5))})})  # the rug no longer reaches under the left legs
    # each pair is judged by what lies between its own two: the chair has only the rug between it
    # and the mat, and the rug is not under its left legs
    assert "yard chair x mat" in items(dataclasses.replace(ctx, pieces=thin))


def test_a_line_runs_through_a_closed_part_only_where_it_has_a_stretch_inside():
    filler = _Solid(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), closed=True)

    def through(start, end):
        return bool(_through(filler, np.array([start], dtype=float),
                             np.array([end], dtype=float))[0])

    assert through((0.5, 1.0, 0.5), (0.5, 0.0, 0.5))  # from its top face to its bottom face
    assert through((0.5, 1.01, 0.5), (0.5, -0.01, 0.5))  # from above to below
    assert through((0.5, 1.01, 0.5), (0.5, 0.5, 0.5))  # ending inside
    assert through((1.0, 1.5, 0.5), (1.0, -0.5, 0.5))  # along the side face, part of the way
    assert through((1.0, 1.0, -0.5), (1.0, 1.0, 1.5))  # along an edge
    assert not through((0.5, 1.01, 0.5), (0.5, 1.0, 0.5))  # ending on the top face
    assert not through((0.5, 1.0, 0.5), (0.5, 1.01, 0.5))  # starting on it, running away
    assert not through((1.1, 0.9, 0.5), (0.9, 1.1, 0.5))  # touching an edge, in and out of it
    assert not through((1.0, 1.01, 0.5), (1.0, 1.5, 0.5))  # in line with the side face, above it
    assert not through((2.0, 0.5, 0.5), (3.0, 0.5, 0.5))  # nowhere near
    assert not through((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # no length


# --- two legs on the rug, two on the floor ----------------------------------------------------

HALF_RUG = {"left": -0.6, "right": 0.0}  # the rug ends under the middle of the chair
HALF_FEET = (RUG, RUG, 0.0, 0.0)  # the left legs stand on the rug, the right legs on the floor


def test_a_chair_on_the_rug_and_the_floor_is_quiet_when_it_names_both():
    ctx = chair_on_rug(**HALF_RUG, feet=HALF_FEET, lift=0.0, against=("room",))
    assert items(ctx) == []
    assert run_gate([Clearance()], ctx, None).status == "passed"


def test_the_against_plant_is_caught_on_the_chair_and_its_depth_is_said_not_judged():
    """A second piece for the plant, and the line that says what an `against` pair leaves out."""
    ctx = chair_on_rug(**HALF_RUG, feet=HALF_FEET, lift=0.0, against=("room",))
    assert [(u.item, u.rule) for u in units_of(ctx) if " against " in u.item] == [
        ("yard chair against room", AGAINST), ("yard chair against room", clearance.SIDE)]
    assert plants_caught(Clearance(), ctx)
    for scene, pair in ((ctx, "yard chair against room"), (fixed_to_wall(), "yard top against wall")):
        (line,) = [x for x in Clearance().coverage(scene) if f" {pair}: " in x]
        assert "not how deep" in line and not isinstance(line, Unmeasured)


def test_the_same_chair_without_against_is_a_gap_pair_that_touches():
    (found,) = findings(chair_on_rug(**HALF_RUG, feet=HALF_FEET, lift=0.0))
    assert found.item == CHAIR_ITEM and "touch or overlap" in found.detail  # nothing fills a touch


def test_a_chair_that_names_the_floor_but_does_not_touch_it_fails():
    (found,) = findings(chair_on_rug(**HALF_RUG, feet=(RUG, RUG, 0.1, 0.1), lift=0.0,
                                     against=("room",)))
    assert found.item == "yard chair against room" and "0.0180 off it" in found.detail


# --- the plants of a pair held apart by a chain ---------------------------------------------------


@pytest.mark.parametrize("make", [chair_on_rug, table_on_mat])
def test_the_gap_plant_of_a_chain_is_caught_on_two_pieces(make):
    ctx = make()
    assert findings(ctx) == []
    (unit,) = [u for u in Clearance().plants(ctx) if " x " in u.item]
    assert unit.item in (CHAIR_ITEM, "yard desk x table")
    assert tried_and_caught(Clearance(), ctx) and plants_caught(Clearance(), ctx)
    for plant in unit.candidates:  # each is a real crossing: ask the rule itself
        assert [f.item for f in findings(plant.ctx, only=plant.scope)] == [unit.item]
    assert run_gate([Clearance()], ctx, None).status == "passed"
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]


def thick_carpet():
    """The chair 30 mm up on a carpet over the whole floor: a gap over the minimum under it."""
    return chair_on_rug(left=-2.0, right=2.0, half=2.0, wall=None, lift=0.03,
                        rug=pad(0.03, -2.0, 2.0, 2.0))


def test_a_pair_whose_every_place_is_filled_is_planted_by_moving_what_lies_between_away():
    ctx = carpeted()  # a floor, a carpet and a chair: three pieces
    (unit,) = [u for u in Clearance().plants(ctx) if " x " in u.item]
    assert unit.item == CHAIR_ITEM and not unit.not_applicable
    (plant,) = unit.candidates
    after = {i: p.position for i, p in plant.ctx.layouts["yard"].placements.items()}
    before = {i: p.position for i, p in ctx.layouts["yard"].placements.items()}
    assert [i for i in after if after[i] != before[i]] == ["rug"]  # only the filler moved
    (found,) = findings(plant.ctx, only=plant.scope)
    assert found.item == CHAIR_ITEM and "0.0180 apart" in found.detail  # the bare gap
    verdict = run_gate([Clearance()], ctx, None)
    assert verdict.status == "passed"  # a sound layout of three pieces is proven, not partial
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]
    assert plants_caught(Clearance(), ctx)


def test_a_pair_that_was_never_close_has_no_plant_and_a_plain_line():
    ctx = thick_carpet()
    assert findings(ctx) == []  # 30 mm is over the minimum gap, carpet or not
    (unit,) = [u for u in Clearance().plants(ctx) if " x " in u.item]
    assert unit.candidates == () and unit.not_applicable == NEVER_CLOSE
    verdict = run_gate([Clearance()], ctx, None)  # a unit with no move would stop the gate
    assert f"clearance: not applicable ({NEVER_CLOSE}): {CHAIR_ITEM}" in verdict.coverage


def test_the_next_nearest_pair_is_planted_when_the_nearest_was_never_close():
    ctx = thick_carpet()
    layout = ctx.layouts["yard"]
    crate = LayoutPlacement("crate", "kit", "Block", (1.0, 0.5, 0.0), Q_ID)
    ctx = dataclasses.replace(ctx, pieces={**ctx.pieces, **kit_geometry()}, layouts={
        "yard": dataclasses.replace(layout, placements={**layout.placements, "crate": crate})})
    assert findings(ctx) == []
    units = [u for u in Clearance().plants(ctx) if " x " in u.item]
    assert [(u.item, u.not_applicable) for u in units[:-1]] == [(CHAIR_ITEM, NEVER_CLOSE)]
    assert "crate" in units[-1].item and units[-1].candidates  # then the next pair is planted
    assert not [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]
    verdict = run_gate([Clearance()], ctx, None)
    assert verdict.status == "passed"
    assert f"clearance: not applicable ({NEVER_CLOSE}): {CHAIR_ITEM}" in verdict.coverage


def test_the_plant_of_a_chain_moves_toward_a_place_that_is_not_filled():
    ctx = chair_on_rug()  # the nearest places to the chair or the floor are filled by the rug
    (unit,) = [u for u in Clearance().plants(ctx) if " x " in u.item]
    (plant, *_) = unit.candidates
    after = {i: p.position for i, p in plant.ctx.layouts["yard"].placements.items()}
    before = {i: p.position for i, p in ctx.layouts["yard"].placements.items()}
    (moved,) = [i for i in after if after[i] != before[i]]
    assert moved in ("chair", "room")
    (found,) = findings(plant.ctx, only=plant.scope)
    assert "0.0125 apart" in found.detail  # half the minimum gap, at a place nothing fills


# --- a piece that declares no view has no contact length ---------------------------------------


def test_a_chair_with_no_view_sunk_into_the_floor_is_still_found():
    ctx = without_view(chair_on_rug(lift=-0.01), "Chair")  # the feet are 10 mm into the floor
    assert CHAIR_ITEM in items(ctx)  # a touch needs no contact length to be a finding


def test_a_chair_with_no_view_is_not_judged_against_what_lies_beyond_its_rug():
    ctx = without_view(chair_on_rug(right=0.15), "Chair")  # overhangs the rug's edge
    assert items(ctx) == []
    lines = Clearance().coverage(ctx)
    (line,) = [x for x in lines if x.endswith(f": {CHAIR_ITEM}")]
    assert isinstance(line, Unmeasured) and "no contact length" in line
    assert not [u for u in Clearance().plants(ctx) if u.item == CHAIR_ITEM]
    assert run_gate([Clearance()], ctx, None).status == "partial"


def test_a_solid_makes_its_surface_samples_once_per_spacing(monkeypatch):
    """`_shared_depth` reads each part's samples from the part: one lattice per (part, spacing),
    the same answer as making it each time, and the shared array cannot be written."""
    def solid(lo, hi):
        tris = box(lo, hi)
        return clearance._Solid(tris, closed=True)

    host, plug, other = solid((0, 0, 0), (1, 1, 1)), solid((0.8, 0.2, 0.2), (1.5, 0.6, 0.6)), \
        solid((-0.3, 0.4, 0.4), (0.1, 0.5, 0.5))
    want = [clearance._shared_depth(x, y, 0.05, 1e-7) for x, y in ((host, plug), (host, other))]
    made = []
    real = clearance.surface_samples
    monkeypatch.setattr(clearance, "surface_samples",
                        lambda tris, spacing: made.append(len(tris)) or real(tris, spacing))
    host, plug, other = (solid(s.tris.min(axis=(0, 1)), s.tris.max(axis=(0, 1)))
                         for s in (host, plug, other))
    got = [clearance._shared_depth(x, y, 0.05, 1e-7) for x, y in ((host, plug), (host, other))]
    assert got == want and want[0] > 0 and want[1] > 0
    assert len(made) == 3  # host once, plug once, other once
    assert host.samples(0.05, 1e-7) is host.samples(0.05, 1e-7)
    with pytest.raises(ValueError):
        host.samples(0.05, 1e-7)[0, 0] = 1.0
    host.samples(0.1, 1e-7)
    assert len(made) == 4  # another spacing is another lattice


# --- a plug that fits round its socket's part ----------------------------------------------
#
# A cap or a sleeve over a round post, faceted differently: their surfaces cross by the facets'
# sagitta all along the wall, and the shared space reads long along every direction.

TURN = (0.18257418583505536, 0.3651483716701107, 0.5477225575051661, 0.7302967433402214)
POST_TOP = 0.3


def fitted(shape: str, *, sunk=0.0, tight=0.0, quaternion=TURN, declared="box") -> SceneCtx:
    """`plugged`, its housing a 14-sided post of 80 mm and its plug a 36-sided `cap` or `sleeve`
    that fits it exactly, both of the `declared` shape and both pieces turned together. The cap is
    set `sunk` past the post's top, and the bore is `tight` too small."""
    bore, top = 0.04 - tight, POST_TOP - sunk
    plug = {"cap": lambda: cap(0.07, bore, top - 0.04, top, top + 0.03, sides=36),
            "sleeve": lambda: cylinder((0.0, 0.0), 0.07, 0.1, 0.14, sides=36, hole=bore)}[shape]()
    ctx = plugged(touch=THIN)
    far = box((0.0, 1.0, 0.0), (0.1, 1.1, 0.1))  # the parts that take no part, clear of the post
    geometry = {
        "kit:Strip": PieceGeom("Strip", {
            "housing": cylinder((0.0, 0.0), 0.04, 0.0, POST_TOP, sides=14),
            "switch": far + np.array([1.0, 0.0, 0.0])}),
        "kit:Cord": PieceGeom("Cord", {"base": far, "plug": plug, "blade": far, "wire": far})}
    layout = ctx.layouts["yard"]
    layout = dataclasses.replace(layout, placements={
        k: dataclasses.replace(p, quaternion=quaternion, position=(0.3, -0.2, 0.1))
        for k, p in layout.placements.items()})
    style = dataclasses.replace(ctx.style, dials={"edges": {"crease_deg": 35.0, "crease_why": "a test"}})
    pack = ctx.packs["kit"]
    pack = dataclasses.replace(pack, pieces={name: dataclasses.replace(piece, parts=tuple(
        dataclasses.replace(p, shape=declared) if p.name in ("housing", "plug") else p
        for p in piece.parts)) for name, piece in pack.pieces.items()})
    return dataclasses.replace(ctx, style=style, packs={"kit": pack}, layouts={"yard": layout},
                               pieces=geometry)


@pytest.mark.parametrize("quaternion", [Q_ID, TURN], ids=["upright", "turned"])
@pytest.mark.parametrize("shape", ["cap", "sleeve"])
def test_a_turned_plug_that_fits_its_turned_post_exactly_is_no_finding(shape, quaternion):
    """The records say that both stand for rounds, and the two rounds share no space."""
    ctx = fitted(shape, quaternion=quaternion, declared="lathe")
    assert findings(ctx) == []
    assert run_gate([Clearance()], ctx, None).status == "passed"
    for fault in ({"sunk": 0.0001}, {"tight": 0.0001})[shape == "sleeve":]:
        drawn, kept = (findings(fitted(shape, quaternion=quaternion, declared=word, **fault))
                       for word in ("extrude", "lathe"))
        assert kept == drawn != []


@pytest.mark.parametrize("quaternion", [Q_ID, TURN], ids=["upright", "turned"])
@pytest.mark.parametrize("shape", ["cap", "sleeve"])
def test_a_plug_that_fits_its_faceted_post_exactly_is_a_finding_to_look_at(shape, quaternion):
    """Clearance reads the facets as drawn. A 14-sided post may be a prism, so where its corners
    enter the round bore is reported unless both are declared turned, and a fit that is meant takes
    an allow line."""
    ctx = fitted(shape, quaternion=quaternion)
    (found,) = findings(ctx)
    assert (found.item, found.rule) == (PLUG_ITEM, clearance.SUNK)
    assert run_gate([Clearance()], ctx, None).status == "failed"


@pytest.mark.parametrize("fault", [{"shape": "cap", "sunk": 0.01}, {"shape": "cap", "tight": 0.005},
                                   {"shape": "sleeve", "tight": 0.005}], ids=str)
def test_a_cap_sunk_or_a_sleeve_too_tight_on_its_post_is_found(fault):
    for declared in ("box", "lathe"):
        (found,) = findings(fitted(**fault, declared=declared))
        assert found.item == PLUG_ITEM and "sink" in found.detail


def test_a_part_is_placed_corner_by_corner_so_it_stays_closed():
    def turned(points):
        """A turn whose rounding differs from one row to the next, as a matrix product's may."""
        world = at("a", "Block", quaternion=TURN).placement().to_world(points)
        flat = world.reshape(-1, 3)
        return (flat + 1e-15 * np.arange(len(flat))[:, None]).reshape(world.shape)

    tris = cylinder((0.0, 0.0), 0.04, 0.0, POST_TOP, sides=28)
    assert is_closed(tris) and not is_closed(turned(tris))
    placed = place_corners(tris, turned)
    assert is_closed(placed) and np.allclose(placed, turned(tris))


def test_an_open_plug_is_unmeasured():
    """An open plug holds no sample of its host, so what a sound plug shows can be missed."""
    ctx = plugged(touch=THIN)
    cord = ctx.pieces["kit:Cord"]
    ctx = dataclasses.replace(ctx, pieces={**ctx.pieces, "kit:Cord": PieceGeom(
        "Cord", {**cord.parts, "plug": cord.parts["plug"][1:]})})  # one triangle gone
    assert findings(ctx) == []
    (line,) = [x for x in Clearance().coverage(ctx) if "cannot be read" in x]
    assert isinstance(line, Unmeasured) and "plug open part" in line
    assert run_gate([Clearance()], ctx, None).status == "partial"


def test_a_piece_wholly_inside_another_is_an_overlap_however_near_its_walls():
    """A block of 0.1 in one of 0.13: 15 mm from every wall, under the finger's gap."""
    outer, inner = box((0, 0, 0), (0.13, 0.13, 0.13)), box((0.015,) * 3, (0.115,) * 3)
    a, b = (clearance._Body([_Solid(t, closed=True)]) for t in (outer, inner))
    for within in (0.001, 0.02, 0.05):
        assert _gap(a, b, within) == 0.0 == _gap(b, a, within)
    cup = _Solid(np.concatenate([outer, box((0.01,) * 3, (0.12,) * 3)[:, ::-1]]), closed=True)
    assert _gap(clearance._Body([cup]), b, 0.05) == pytest.approx(0.005)  # it stands in the hollow
