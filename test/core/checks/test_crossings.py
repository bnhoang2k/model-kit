import dataclasses
import itertools
import re
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from model_kit.core import gate, geom
from model_kit.core.allow import Allowlist
from model_kit.core.checks import _contact, pieces
from model_kit.core.checks.crossings import Crossings
from model_kit.core.errors import BlindCheck, TooManySamples, Unmeasurable
from model_kit.core.metagate import Unmeasured, run_gate
from model_kit.core.scene import piece_key
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    CALIBRATION_PASS,
    CROSS_OF_PART_THICKNESS,
    CROSS_SAMPLE_OF_THICKNESS,
    MAX_SURFACE_SAMPLES,
)
from model_kit.core.units import Style

from ..bodies.furniture import chair, table, tenon
from ..shapes import box, cap, cylinder
from .bearing_scenes import SUNK_PIECES, sunk_post
from .piece_scenes import (
    CROSS,
    chunk_and_block,
    make_ctx,
    plants_caught,
    post_on_base,
    refuses_the_core,
    sheet_and_knob,
    strip_and_post,
    tried_and_caught,
)

ITEM = "kit:Thing base x post"


def joined():
    """The post sunk two limits into the base (a designed join), with a cap flush on the post's
    top, so a clean pair is left for a plant."""
    return make_ctx({**post_on_base(sink=CALIBRATION_FAIL * CROSS),
                     "cap": box((-0.06, 0.10, -0.06), (0.06, 0.12, 0.06))})


def findings(ctx, only=None):
    return Crossings().run(ctx, only=only)


def test_the_check_is_registered_and_measures_assembly_pieces():
    assert gate.CHECKS["crossings"] is Crossings
    assert Crossings.kinds == frozenset({"assembly"})


def test_a_clean_piece_passes_and_its_plants_are_caught():
    ctx = make_ctx(post_on_base())
    assert findings(ctx) == []
    assert plants_caught(Crossings(), ctx)
    assert run_gate([Crossings()], ctx, None).status == "passed"


def test_a_sunk_part_fails_naming_the_pair_with_its_names_sorted():
    found = findings(make_ctx(post_on_base(sink=CALIBRATION_FAIL * CROSS)))
    assert [(f.check, f.item) for f in found] == [("crossings", ITEM)]
    assert "share" in found[0].detail


def test_calibration_half_the_limit_passes_and_double_fails():
    assert findings(make_ctx(post_on_base(sink=CALIBRATION_PASS * CROSS))) == []
    assert len(findings(make_ctx(post_on_base(sink=CALIBRATION_FAIL * CROSS)))) == 1


def test_a_gap_is_not_a_crossing():
    assert findings(make_ctx(post_on_base(lift=0.05))) == []


def test_a_plant_is_the_clean_parts_copy_sunk_two_limits_into_its_neighbour():
    units = list(Crossings().plants(make_ctx(post_on_base())))
    assert len(units) == 1
    (unit,) = units
    assert unit.item == "kit:Thing base x post_plant"  # the post is the smaller part
    plant = unit.candidates[0]
    parts = plant.ctx.pieces[piece_key("kit", "Thing")].parts
    assert len(parts) == 3  # a copy is added: the original parts stay
    assert [f.item for f in findings(plant.ctx, only=plant.scope)] == [unit.item]


@pytest.mark.parametrize("scene,copied", [(sheet_and_knob, "knob_plant"),
                                          (strip_and_post, "post_plant")])
def test_the_plant_copies_the_cheapest_part_not_the_fewest_triangles(scene, copied):
    ctx = make_ctx(scene())
    (unit,) = Crossings().plants(ctx)
    assert copied in unit.item
    assert "sheet_plant" not in unit.item and "strip_plant" not in unit.item
    assert plants_caught(Crossings(), ctx)


@pytest.mark.parametrize("scene,item", [
    (sheet_and_knob, "kit:Thing base x knob_plant"),
    (chunk_and_block, "kit:Thing block_plant x slab"),  # the thin film makes the chunk dear
])
def test_the_cost_counts_the_hosts_samples_inside_the_copy(scene, item):
    (unit,) = Crossings().plants(make_ctx(scene()))
    assert unit.item == item


def test_equal_parts_tie_to_the_first_in_part_order():
    ctx = make_ctx({"left": box((-0.5, 0.0, -0.1), (-0.2, 0.004, 0.1)),
                    "right": box((0.2, 0.0, -0.1), (0.5, 0.004, 0.1)),
                    "base": box((-0.6, -0.05, -0.2), (0.6, 0.0, 0.2))})
    (first,) = Crossings().plants(ctx)
    (second,) = Crossings().plants(ctx)
    assert "left_plant" in first.item
    assert first.item == second.item


def test_a_plant_cuts_by_the_planted_depth_so_the_limit_decides():
    (unit,) = Crossings().plants(make_ctx(post_on_base()))
    plant = unit.candidates[0]
    (found,) = findings(plant.ctx, only=plant.scope)
    depth = float(found.detail.split("share ")[1].split(" ")[0])
    assert depth > CROSS


def test_a_pair_that_fails_already_still_gets_a_plant_on_its_own_copy():
    ctx = make_ctx(post_on_base(sink=CALIBRATION_FAIL * CROSS))
    assert [f.item for f in findings(ctx)] == [ITEM]
    (unit,) = Crossings().plants(ctx)
    assert unit.item == "kit:Thing base x post_plant" != ITEM  # a new part, so a new item
    assert plants_caught(Crossings(), ctx)


def test_a_scoped_run_measures_only_the_items_it_is_given():
    parts = {**post_on_base(sink=CALIBRATION_FAIL * CROSS),
             "pin": box((0.03, 0.0, 0.03), (0.07, 0.04, 0.07))}  # a pin through the base
    ctx = make_ctx(parts)
    assert {f.item for f in findings(ctx)} == {ITEM, "kit:Thing base x pin"}
    assert [f.item for f in findings(ctx, only={ITEM})] == [ITEM]
    assert findings(ctx, only={"kit:Thing base x nothing"}) == []


def test_printed_parts_are_not_measured():
    parts = post_on_base(sink=CALIBRATION_FAIL * CROSS)
    for role in ("eyes", "decal"):
        ctx = make_ctx(parts, {"post": {"role": role}})
        assert findings(ctx) == []
        assert any("not applicable" in line and "post" in line
                   for line in Crossings().coverage(ctx))


def test_a_designed_join_is_an_allowlist_line_with_a_reason(tmp_path):
    ctx = joined()
    path = tmp_path / "a.allow"
    path.write_text(f"crossings | {ITEM} | the post is pinned into its socket\n")
    verdict = run_gate([Crossings()], ctx, Allowlist.load(path))
    assert verdict.status == "passed"
    assert "the post is pinned into its socket" in verdict.allowed[0]


def test_a_join_that_matches_nothing_is_stale_and_fails(tmp_path):
    path = tmp_path / "a.allow"
    path.write_text(f"crossings | {ITEM} | the post is pinned into its socket\n")
    verdict = run_gate([Crossings()], make_ctx(post_on_base()), Allowlist.load(path))
    assert verdict.status == "failed" and verdict.failed == 1
    assert "stale" in verdict.lines[0]


def test_a_join_with_no_reason_allows_nothing(tmp_path):
    ctx = joined()
    path = tmp_path / "a.allow"
    path.write_text(f"crossings | {ITEM} |\n")
    verdict = run_gate([Crossings()], ctx, Allowlist.load(path))
    assert verdict.status == "failed" and verdict.failed == 2  # the crossing, and the bad line


def test_a_branching_piece_is_left_to_the_branching_checks():
    ctx = make_ctx(post_on_base(), also={"Tree": post_on_base(sink=0.05)})
    check = Crossings()
    assert findings(ctx) == []  # its crossings are not this check's to find
    (line,) = check.coverage(ctx)
    assert line == "crossings: not applicable (branching piece): kit:Tree"
    assert not isinstance(line, Unmeasured)  # the branching checks measure it
    assert run_gate([check], ctx, None).status == "passed"


def test_a_piece_with_no_geometry_in_the_scene_is_unmeasured():
    ctx = dataclasses.replace(make_ctx(post_on_base()), pieces={})
    (line,) = Crossings().coverage(ctx)
    assert line == "crossings: skipped (no geometry): kit:Thing"
    assert isinstance(line, Unmeasured)
    assert run_gate([Crossings()], ctx, None).status == "partial"


def test_a_pair_far_apart_is_planted_by_the_move_onto_its_centre_and_caught():
    # two parts far apart: the short sinks miss, the move onto the centre puts the copy onto the
    # other part (the two moves onto the host's matter after it sink a corner as deep as the
    # boxes are thick, so the copy lands flush or on the box's twin, which share no space)
    ctx = make_ctx({"base": box((0, 0, 0), (0.1, 0.1, 0.1)), "far": box((5, 0, 0), (5.1, 0.1, 0.1))})
    (unit,) = Crossings().plants(ctx)
    assert unit.item == "kit:Thing base x far_plant" and unit.not_applicable == ""
    caught = [i for i, p in enumerate(unit.candidates)
              if [f.item for f in findings(p.ctx, only=p.scope)] == [unit.item]]
    assert caught == [len(unit.candidates) - 3]
    assert tried_and_caught(Crossings(), ctx) == [unit.item]
    assert run_gate([Crossings()], ctx, None).status == "passed"


def test_a_piece_of_one_solid_part_needs_no_plant():
    ctx = make_ctx({"base": box((0, 0, 0), (0.1, 0.1, 0.1))})
    (line,) = Crossings().coverage(ctx)
    assert line == "crossings: not applicable (fewer than two solid parts): kit:Thing"
    assert not isinstance(line, Unmeasured)
    assert run_gate([Crossings()], ctx, None).status == "passed"


def test_a_pin_driven_into_a_plate_shares_how_far_it_is_driven():
    # a 0.05 pin driven 0.0633 into a plate: the shortest move that frees it is straight back out,
    # by 0.0633, and that is over half the pin's width
    plate = box((-0.5, -0.1, -0.5), (0.5, 0.1, 0.5))
    pin = box((-0.025, 0.1 - 0.0133 - 0.05, -0.025), (0.025, 0.6 - 0.0133 - 0.05, 0.025))
    (found,) = findings(make_ctx({"plate": plate, "pin": pin}))
    assert float(found.detail.split("share ")[1].split(" ")[0]) == pytest.approx(0.0633, rel=0.01)


def test_a_blind_check_stops_the_run():
    class Blind(Crossings):
        def run(self, ctx, only=None, samples=frozenset()):
            return []

    with pytest.raises(BlindCheck, match="crossings"):
        run_gate([Blind()], make_ctx(post_on_base()), None)


def test_parts_with_no_manifest_row_are_still_measured():
    ctx = make_ctx(post_on_base(sink=CALIBRATION_FAIL * CROSS))
    piece = ctx.packs["kit"].pieces["Thing"]
    bare = dataclasses.replace(piece, parts=piece.parts[:1])  # the post has no row
    pack = dataclasses.replace(ctx.packs["kit"], pieces={"Thing": bare})
    ctx = dataclasses.replace(ctx, packs={"kit": pack})
    assert [f.item for f in findings(ctx)] == [ITEM]


def test_the_thinner_part_sets_the_limit():
    # The same 0.015 sink fails into a 20 mm base (limit 10 mm) and passes into an 80 mm one
    # (the post is 40 mm wide, so its half is 20 mm): the limit follows the parts, not the pack.
    thin = post_on_base(sink=0.015)
    thick = {"base": box((-0.1, 0.0, -0.1), (0.1, 0.08, 0.1)),
             "post": box((-0.02, 0.065, -0.02), (0.02, 0.165, 0.02))}
    assert len(findings(make_ctx(thin))) == 1
    assert findings(make_ctx(thick)) == []


def test_a_bolt_straight_through_a_plate_fails_until_it_is_declared(tmp_path):
    # a 12 mm bolt through an 11 mm plate with no hole shares the plate's whole thickness
    plate = box((-0.15, 0.0, 0.0), (0.15, 0.3, 0.011))
    bolt = box((-0.006, 0.1, -0.005), (0.006, 0.112, 0.016))
    ctx = make_ctx({"plate": plate, "bolt": bolt})
    (found,) = findings(ctx)
    assert found.item == "kit:Thing bolt x plate"
    path = tmp_path / "a.allow"
    path.write_text(f"crossings | {found.item} | the bolt is driven through the plate it holds\n")
    assert run_gate([Crossings()], ctx, Allowlist.load(path)).failed == 0


def test_a_rod_pushed_end_first_is_as_thick_as_it_is_wide():
    # a 10 mm rod, 300 mm long, driven 12 mm into a block: the shared space is the rod's width,
    # 10 mm, and that is twice the half of the thickness a rod's rim reads
    block = box((-0.5, -0.5, -0.5), (0.5, 0.0, 0.5))
    rod = cylinder((0.0, 0.0), 0.005, -0.012, 0.288)
    (found,) = findings(make_ctx({"block": block, "rod": rod}))
    assert found.item == "kit:Thing block x rod"
    assert float(found.detail.split("thickness ")[1].split(")")[0]) < 0.02  # not the 0.3 length


# --- shared space: the cases a distance to the nearest surface cannot tell apart -----------------


def cubes(offset):
    return {"a": box((0, 0, 0), (1, 1, 1)), "b": box((offset, 0, 0), (1 + offset, 1, 1))}


def test_cubes_that_overlap_by_90_percent_fail():
    (found,) = findings(make_ctx(cubes(0.1)))
    # the sample lattice reads the shared width up to one spacing (0.26 here) short
    assert 0.8 < float(found.detail.split("share ")[1].split(" ")[0]) <= 0.9


def test_a_graze_of_a_millimetre_passes_and_a_cube_apart_is_clear():
    assert findings(make_ctx(cubes(0.999))) == []  # 1 mm shared of 1 m: far under half
    assert findings(make_ctx(cubes(1.0))) == []  # face to face
    assert findings(make_ctx(cubes(1.5))) == []  # apart


def test_a_40_mm_leg_pushed_through_a_40_mm_seat_fails():
    seat = box((-0.2, 0.40, -0.2), (0.2, 0.44, 0.2))
    leg = box((-0.02, 0.0, -0.02), (0.02, 0.46, 0.02))  # 20 mm proud of the seat's top
    (found,) = findings(make_ctx({"seat": seat, "leg": leg}))
    assert found.item == "kit:Thing leg x seat"


def test_a_leg_10_mm_into_a_20_mm_seat_is_at_the_limit():
    seat = box((-0.2, 0.41, -0.2), (0.2, 0.43, 0.2))
    leg = box((-0.02, 0.0, -0.02), (0.02, 0.42, 0.02))  # flush under the seat, 10 mm into it
    assert findings(make_ctx({"seat": seat, "leg": leg})) == []


@pytest.mark.parametrize("radius", [0.008, 0.01])
def test_a_rod_through_a_plate_with_no_hole_fails_whatever_its_width(radius):
    # a 16 mm rod and a 20 mm rod, through a 20 mm plate
    plate = cylinder((0.0, 0.0), 0.15, -0.01, 0.01)
    rod = cylinder((0.0, 0.0), radius, -0.2, 0.2)
    (found,) = findings(make_ctx({"plate": plate, "rod": rod}))
    assert found.item == "kit:Thing plate x rod"


def test_two_near_equal_parts_are_plantable():
    # a stick of a shaft and a tip of about the same width, as a held stick is built
    parts = {"shaft": cylinder((0.0, 0.0), 0.010, 0.0, 0.19),
             "tip": cylinder((0.0, 0.0), 0.012, 0.19, 0.215)}
    ctx = make_ctx(parts)
    assert findings(ctx) == []
    assert plants_caught(Crossings(), ctx)
    assert not any("not applicable (no two" in line for line in Crossings().coverage(ctx))


# --- true depth: the pierced cap, the drumstick, the tenon -------------------------------------


def cap_and_rod(hole=0.0):
    """A full disc 4 mm thick with a rod straight through its middle. With `hole`, the disc is a
    ring of that inner radius around the rod, as a coupler is once it is fixed."""
    return {"cap": cylinder((0.0, 0.0), 0.1, -0.002, 0.002, hole=hole),
            "rod": cylinder((0.0, 0.0), 0.01, -0.3, 0.3)}


def test_pierced_cap_fails():
    # the rod stands inside the cap to its own radius, 10 mm, far over half the cap's 4 mm
    (found,) = findings(make_ctx(cap_and_rod()))
    assert found.item == "kit:Thing cap x rod"
    assert float(found.detail.split("thickness ")[1].split(")")[0]) == pytest.approx(0.004, rel=0.2)
    # the rod shares at least the cap's whole thickness (no move shorter than that frees it)
    assert float(found.detail.split("share ")[1].split(" ")[0]) >= 0.004


def test_the_same_rod_through_an_annulus_passes():
    ctx = make_ctx(cap_and_rod(hole=0.02))
    assert findings(ctx) == []


def drum_head_and_stick():
    """A drum head, a disc 3 mm thick, with a held stick standing on it by its tip."""
    return {"head": cylinder((0.0, 0.0), 0.15, 0.0, 0.003),
            "stick": cylinder((0.0, 0.0), 0.007, 0.003, 0.303)}


def test_drumstick_plant_caught():
    # a 14 mm stick on a 3 mm head: the fixed pack-wide limit could never fail it (its faces are
    # too narrow for a cut to run deep), and the true depth does
    ctx = make_ctx(drum_head_and_stick())
    assert findings(ctx) == []
    (unit,) = Crossings().plants(ctx)
    assert unit.item.startswith("kit:Thing ") and "head" in unit.item
    assert plants_caught(Crossings(), ctx)


def test_declared_tenon_is_quiet(tmp_path):
    ctx = make_ctx(tenon().geometry(0.0))
    path = tmp_path / "a.allow"
    path.write_text("crossings | kit:Thing post x rail | the post's tenon is driven into the "
                    "rail's mortise, which the rail's mesh does not cut\n")
    verdict = run_gate([Crossings()], ctx, Allowlist.load(path))
    assert verdict.status == "passed" and verdict.failed == 0  # the cap is left to plant on
    assert "mortise" in verdict.allowed[0]


def test_undeclared_tenon_fails():
    (found,) = findings(make_ctx(tenon().geometry(0.0)))
    assert found.item == "kit:Thing post x rail"
    verdict = run_gate([Crossings()], make_ctx(tenon().geometry(0.0)), None)
    assert verdict.status == "failed" and verdict.failed == 1 and verdict.allowed == []
    assert verdict.coverage == []  # the cap gives the plant, so nothing is left unmeasured


def test_crossings_plants_never_call_the_core(monkeypatch):
    from model_kit.core.checks import crossings

    ctx = make_ctx(post_on_base())
    refuses_the_core(monkeypatch, crossings, "measure", "_cuts")
    refuses_the_core(monkeypatch, _contact, "measure", "_touch")
    monkeypatch.setattr(crossings.Crossings, "run", lambda *a, **k: 1 / 0)
    assert [u.item for u in Crossings().plants(ctx)] == ["kit:Thing base x post_plant"]


def test_crossings_plants_caught_on_two_pieces():
    for name, ctx in (("post on a base", make_ctx(post_on_base())),
                      ("drum head and stick", make_ctx(drum_head_and_stick()))):
        assert tried_and_caught(Crossings(), ctx), name  # tried, not skipped, and caught
        run_gate([Crossings()], ctx, None)


def test_plant_caught_on_two_pieces():
    # different pieces: a post on a base, a drum head with its stick, a chair and a table
    scenes = [make_ctx(post_on_base()), make_ctx(drum_head_and_stick()),
              make_ctx(chair().geometry(0.0)), make_ctx(table().geometry(0.0))]
    assert sum(plants_caught(Crossings(), ctx) for ctx in scenes) == len(scenes)


def test_an_open_part_is_unmeasured_and_its_pairs_are_left_out():
    open_post = post_on_base(sink=CALIBRATION_FAIL * CROSS)["post"][:-2]  # a box with a hole
    ctx = make_ctx({"base": post_on_base()["base"], "post": open_post})
    assert findings(ctx) == []
    assert Crossings().measured(ctx) == set()
    lines = Crossings().coverage(ctx)
    assert "crossings: skipped (open part): kit:Thing post" in lines
    assert all(isinstance(line, Unmeasured) for line in lines if "open part" in line)
    assert run_gate([Crossings()], ctx, None).status == "partial"


def _unsound_off_centre(monkeypatch, victim):
    """Make `geom.local_thickness` raise for one part anywhere but at its own centre: a closed
    mesh that is sound where its centre thickness is read and not where it meets the other part
    (a closed mesh cannot be made so by shape alone, so the read is patched)."""
    real = geom.local_thickness
    centre = pieces.centroid(victim)

    def patched(tris, point):
        if np.array_equal(tris, victim) and not np.allclose(point, centre):
            raise ValueError("local_thickness: no ray hit an opposite surface")
        return real(tris, point)

    monkeypatch.setattr(geom, "local_thickness", patched)


def test_open_part_reads_unmeasured_and_run_continues(monkeypatch):
    parts = post_on_base(sink=CALIBRATION_FAIL * CROSS)
    ctx = make_ctx(parts)
    _unsound_off_centre(monkeypatch, parts["post"])
    assert findings(ctx) == []  # no depth, no number, and no exit 2
    (line,) = [x for x in Crossings().coverage(ctx) if ITEM in x]
    assert isinstance(line, Unmeasured) and line.startswith("crossings: skipped (the ")
    assert "no thickness there" in line
    verdict = run_gate([Crossings()], ctx, None)
    assert verdict.status == "partial"
    assert verdict.failed == 0


def test_a_skip_line_reads_as_one_phrase_for_a_part_with_no_thickness_at_its_centre(monkeypatch):
    parts = post_on_base()
    real = _contact.local_thickness

    def patched(tris, point):
        if np.array_equal(tris, parts["post"]):
            raise ValueError("local_thickness: no ray hit an opposite surface")
        return real(tris, point)

    monkeypatch.setattr(_contact, "local_thickness", patched)
    lines = Crossings().coverage(make_ctx(parts))
    assert "crossings: skipped (no thickness at its centre): kit:Thing post" in lines


def test_crossings_has_no_centre_thickness_fallback(monkeypatch):
    parts = post_on_base(sink=CALIBRATION_FAIL * CROSS)
    base, post = _contact.solid_of(parts["base"]), _contact.solid_of(parts["post"])
    assert _contact.measure(base, post).over  # sound: a number
    _unsound_off_centre(monkeypatch, parts["post"])
    with pytest.raises(Unmeasurable):  # the part's centre thickness does not stand in
        _contact.measure(base, post)


@pytest.mark.parametrize("piece", SUNK_PIECES)
def test_sunk_just_past_half_thinner_fails_crossings_on_two_pieces(piece):
    (found,) = findings(sunk_post(piece, 1.04))
    assert found.item == ITEM
    assert findings(sunk_post(piece, 0.96)) == []  # and just under half it stands


def test_the_limit_in_a_finding_is_the_factor_times_the_thinner_thickness():
    (found,) = findings(make_ctx(post_on_base(sink=CALIBRATION_FAIL * CROSS)))
    limit = float(found.detail.split("limit ")[1].split(",")[0])
    thickness = float(found.detail.split("thickness ")[1].split(")")[0])
    assert limit == pytest.approx(CROSS_OF_PART_THICKNESS * thickness, abs=1e-4)
    assert thickness == pytest.approx(0.02, rel=0.15)


# --- depth is the shortest move that separates the parts ----------------------------------------
# A strip lying on a board that is tilted off every axis and diagonal: the region the two share is
# a long thin wedge, so its extent along a fixed direction is far more than how far the strip sank.
# The move that clears the strip is straight out of the board, by exactly how far it sank.


def _turned(tris, degrees, axis):
    """The triangles turned `degrees` about `axis` through the origin (Rodrigues)."""
    k = np.asarray(axis, dtype=float)
    k /= np.linalg.norm(k)
    a = np.radians(degrees)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rot = np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * cross @ cross
    return (tris.reshape(-1, 3) @ rot.T).reshape(tris.shape)


def _board_with_strip(strip, board, sunk, tilt):
    """A board whose top lies at y = 0 and a strip lying on it, its lowest point `sunk` below the
    top; both turned by `tilt` = (degrees, axis). The strip is any mesh with its length along x."""
    low = strip.reshape(-1, 3)[:, 1].min()
    strip = strip + np.array([0.0, -sunk - low, 0.0])
    return {"board": _turned(board, *tilt), "strip": _turned(strip, *tilt)}


# Two different pieces: a flat fret-like strip on a plank, and a round rod on a thick slab, each
# tilted a different way. The limit is `CROSS_OF_PART_THICKNESS` x the thinner part's width.
STRIP_WIDTH, ROD_WIDTH = 0.008, 0.012
SUNK_SCENES = {
    "strip": (box((-0.25, 0.0, -0.004), (0.25, 0.01, 0.004)), STRIP_WIDTH,
              box((-0.3, -0.04, -0.05), (0.3, 0.0, 0.05)), (22.0, (0.1, 0.0, 1.0))),
    "rod": (_turned(cylinder((0.0, 0.0), ROD_WIDTH / 2, -0.25, 0.25, sides=48), 90.0, (0, 0, 1)),
            ROD_WIDTH, box((-0.3, -0.1, -0.1), (0.3, 0.0, 0.1)), (31.0, (1.0, 0.0, 0.4))),
}


def _sunk_ctx(name, share):
    strip, width, board, tilt = SUNK_SCENES[name]
    return make_ctx(_board_with_strip(strip, board, share * CROSS_OF_PART_THICKNESS * width, tilt))


@pytest.mark.parametrize("name", SUNK_SCENES)
def test_a_strip_sunk_under_the_limit_into_a_tilted_board_passes(name):
    ctx = _sunk_ctx(name, 0.6)
    assert findings(ctx) == []
    assert plants_caught(Crossings(), ctx)


@pytest.mark.parametrize("name", SUNK_SCENES)
def test_a_strip_sunk_past_the_limit_into_a_tilted_board_fails(name):
    (found,) = findings(_sunk_ctx(name, 1.4))
    assert found.item == "kit:Thing board x strip"


def test_the_shared_depth_of_a_tilted_strip_is_how_far_it_sank():
    # No move shorter than straight out of the board frees the strip. The 26 directions hold none
    # that is straight out of a tilted board, so the one nearest it reads a little more (the cosine
    # of its angle off the normal), not the 0.0117 that the extent of the shared region read.
    sank = 2.0 * CROSS_OF_PART_THICKNESS * SUNK_SCENES["strip"][1]
    (found,) = findings(_sunk_ctx("strip", 2.0))
    shared = float(found.detail.split("share ")[1].split(" ")[0])
    assert sank * 0.99 <= shared <= sank * 1.15


# --- a pair whose points all leave along one way is flush ----------------------------------------


def flush_pair():
    """A thin sheet on a slab, its bottom face inside the slab's top face by float noise only."""
    slab = _contact.solid_of(box((-1.0, -0.2, -1.0), (1.0, 0.0, 1.0)))
    sheet = _contact.solid_of(box((-0.8, -geom.TIE_DISTANCE / 2, -0.8),
                                   (0.8, 0.01, 0.8)))
    return sheet, slab


def every_fixture_pair():
    """Each pair of solid parts in the scenes of this file."""
    scenes = [joined(), make_ctx(post_on_base(lift=0.05)),
              *(sunk_post(piece, share) for piece in SUNK_PIECES for share in (0.6, 1.4)),
              make_ctx(cubes(0.1)), make_ctx(cubes(0.999)), make_ctx(cubes(1.0)),
              *(_sunk_ctx(name, share) for name in SUNK_SCENES for share in (0.6, 1.4))]
    for ctx in scenes:
        for view in pieces.measured_pieces(ctx, Crossings.kinds):
            made = _contact.made_of(view, ctx.style.crease_deg)
            for i, j in pieces.box_overlaps(made.parts):
                yield made.solids[made.parts[i].name], made.solids[made.parts[j].name]


def test_all_leave_needs_one_way_shared_by_every_side():
    a = SimpleNamespace(leaves=np.array([[True, False], [True, True]]))
    b = SimpleNamespace(leaves=np.array([[True, True]]))
    c = SimpleNamespace(leaves=np.array([[False, True]]))
    assert _contact._all_leave([a, b])  # way 0 on both sides
    assert not _contact._all_leave([a, c])  # a leaves by way 0 only, c by way 1 only
    assert _contact._all_leave([b])  # one side holds every point


def test_a_flush_pair_is_read_without_casting_a_ray(monkeypatch):
    a, b = flush_pair()
    monkeypatch.setattr(_contact, "shortest_exit", lambda *_: pytest.fail("a ray was cast"))
    assert _contact.measure(a, b) == _contact.Cross(0.0, 0.0, 0.0)


def test_the_flush_pair_would_cast_a_ray_without_the_shortcut(monkeypatch):
    # Proof the fixture reaches the shortcut and not an early return of `measure`. With the
    # shortcut off the facet band is tried next, before any ray, so it is off here too.
    a, b = flush_pair()
    monkeypatch.setattr(_contact, "_facet_band", lambda sides, nears: None)
    monkeypatch.setattr(_contact, "_all_leave", lambda sides: False)
    called = []
    real = _contact.shortest_exit
    monkeypatch.setattr(_contact, "shortest_exit",
                        lambda *args: called.append(1) or real(*args))
    assert _contact.measure(a, b) == _contact.Cross(0.0, 0.0, 0.0)
    assert called


def test_the_shortcut_never_changes_a_reading(monkeypatch):
    pairs = [flush_pair(), *every_fixture_pair()]
    fast = [_contact.measure(a, b) for a, b in pairs]
    monkeypatch.setattr(_contact, "_all_leave", lambda sides: False)
    assert fast == [_contact.measure(a, b) for a, b in pairs]


# --- a sleeve that meets its pole on one curve: the facet band ---------------------------------
#
# Two pieces: a ring on a round rod (curved faces, so the band holds the facets' sagittas) and a
# square collar on a square post (flat faces, so the band is float noise alone). Each fits
# exactly, then 1 mm tight: the exact fit is contact, the tight one is a crossing.


def ring_on_rod(ring_sides, rod_sides, tight=0.0):
    """A ring 4 mm thick round a 20 mm rod, its hole the rod's size less `tight`."""
    return {"ring": cylinder((0.0, 0.0), 0.1, -0.002, 0.002, sides=ring_sides, hole=0.01 - tight),
            "rod": cylinder((0.0, 0.0), 0.01, -0.3, 0.3, sides=rod_sides)}


def collar_on_post(tight=0.0):
    """A square collar 4 mm thick round a square post 20 mm across its corners."""
    return {"collar": cylinder((0.0, 0.0), 0.05, -0.002, 0.002, sides=4, hole=0.01 - tight),
            "post": cylinder((0.0, 0.0), 0.01, -0.3, 0.3, sides=4)}


SLEEVES = {"ring 96/24": lambda tight: ring_on_rod(96, 24, tight),
           "ring 114/28": lambda tight: ring_on_rod(114, 28, tight),
           "ring 24/24": lambda tight: ring_on_rod(24, 24, tight),
           "square collar": collar_on_post}


@pytest.mark.parametrize("name", SLEEVES)
def test_a_sleeve_that_fits_its_pole_exactly_is_contact(name):
    # Before the facet band, each read as the pull-off distance (0.0245 for the 96/24 ring).
    assert findings(make_ctx(SLEEVES[name](0.0))) == []


@pytest.mark.parametrize(("cap_sides", "post_sides"), [(36, 14), (96, 24)])
def test_a_cap_that_fits_its_post_exactly_is_contact(cap_sides, post_sides):
    def capped(sunk):
        top = 0.2 - sunk
        return make_ctx({"cap": cap(0.06, 0.04, top - 0.04, top, top + 0.02, sides=cap_sides),
                         "post": cylinder((0.0, 0.0), 0.04, 0.0, 0.2, sides=post_sides)})

    assert findings(capped(0.0)) == []
    assert [f.item for f in findings(capped(0.03))] == ["kit:Thing cap x post"]


@pytest.mark.parametrize("name", SLEEVES)
def test_a_sleeve_1_mm_tight_on_its_pole_still_crosses(name):
    (found,) = findings(make_ctx(SLEEVES[name](0.001)))
    assert found.check == "crossings"


def test_the_ring_crosses_its_rod_by_its_facets_and_no_more():
    # the 114-sided hole and the 28-sided rod cross by the ring's sagitta, all the way round
    ring, rod = ring_on_rod(114, 28).values()
    a, b = (_contact.solid_of(part, _contact.facets_of(part, 1e-9, 35.0)) for part in (ring, rod))
    held = a.samples[b.contains(a.samples)]
    assert len(held)
    assert b.nearest(held).dist.max() <= a.facets.sagitta.max() + geom.TIE_DISTANCE
    assert _contact.measure(a, b) == _contact.Cross(0.0, 0.0, 0.0)


def pin_through_coarse_shell():
    """A 10 mm pin through the wall of a 12-sided shell 2 mm thick and 0.38 m across: the shell's
    sagitta, 6.5 mm, is deeper than the pin is wide."""
    shell = cylinder((0.0, 0.0), 0.19, -0.05, 0.05, sides=12, hole=0.188)
    pin = _turned(cylinder((0.0, 0.0), 0.005, -0.02, 0.02, sides=24), 90.0, (0, 0, 1))
    return {"shell": shell, "pin": pin + np.array([0.19, 0.0, 0.0])}


def test_a_facet_band_over_the_limit_excuses_nothing():
    ctx = make_ctx(pin_through_coarse_shell())
    (found,) = findings(ctx)
    assert found.item == "kit:Thing pin x shell"


def test_the_coarse_shell_reaches_the_guard_and_not_an_earlier_return(monkeypatch):
    # Proof the pin's every shared sample lies inside the band, so only the guard fails it.
    parts = pin_through_coarse_shell()
    pin, shell = (_contact.solid_of(parts[n], _contact.facets_of(parts[n], 1e-9, 35.0))
                  for n in ("pin", "shell"))
    seen = []
    real = _contact._facet_band
    monkeypatch.setattr(_contact, "_facet_band", lambda *a: seen.append(real(*a)) or seen[-1])
    assert _contact.measure(pin, shell).over
    assert seen and seen[0] is not None


def test_a_box_dropped_onto_its_twin_shares_its_whole_space():
    # every surface sample lies on the other surface to float noise, but the faces look the same
    # way. (A box twin on the exact same corners is skipped: the inside test reads none of its
    # corners as inside and the faces cut nothing, so `_touch` is False. A round twin gets past
    # `_touch` and reads Unmeasured, "no direction takes the parts out of each other".)
    cube = box((0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    twin = cube + np.array([geom.TIE_DISTANCE / 2, 0.0, 0.0])
    (found,) = findings(make_ctx({"a": cube, "b": twin}))
    assert found.item == "kit:Thing a x b"
    # Proof the same-way test is what fails it: read at a crease of 0, no two faces look the same
    # way, and the twin would pass as contact.
    blind = [_contact.solid_of(t, _contact.Facets(np.zeros(len(t)), 0.0)) for t in (cube, twin)]
    assert _contact.measure(*blind) == _contact.Cross(0.0, 0.0, 0.0)


def test_the_facet_band_never_changes_a_sunk_fixture_reading(monkeypatch):
    pairs = list(every_fixture_pair())
    banded = [_contact.measure(a, b) for a, b in pairs]
    monkeypatch.setattr(_contact, "_facet_band", lambda sides, nears: None)
    assert banded == [_contact.measure(a, b) for a, b in pairs]


def uneven_ring_on_rod():
    """A ring on a 24-sided rod of its hole's size, the ring's sides wide and narrow in turn: every
    corner lies on one circle. The rod reaches past the hole's flats."""
    ring, rod = ring_on_rod(24, 24).values()
    turn, out = np.arctan2(ring[..., 2], ring[..., 0]), np.hypot(ring[..., 0], ring[..., 2])
    turn = turn + 0.05 * np.cos(12.0 * turn)
    ring[..., 0], ring[..., 2] = out * np.cos(turn), out * np.sin(turn)
    corners, ids = np.unique(ring.reshape(-1, 3).round(12), axis=0, return_inverse=True)
    return {"ring": corners[ids.reshape(-1)].reshape(-1, 3, 3), "rod": rod}


def ball_in_socket():
    """A ball of 48 x 24 facets in a socket of 40 x 12 of one radius."""
    def lathe(profile, sides, start):
        angle = start + 2.0 * np.pi * np.arange(sides + 1) / sides
        tris = []
        for a, b in itertools.pairwise(angle):
            for (r, y), (s, z) in zip(profile, profile[1:] + profile[:1], strict=True):
                p, q, u, v = ((k * np.cos(t), h, k * np.sin(t))
                              for k, h, t in ((r, y, a), (s, z, a), (s, z, b), (r, y, b)))
                tris += [t for t in ((p, q, u), (p, u, v)) if len(set(t)) == 3]
        return _contact.place_corners(np.array(tris).round(12), lambda p: p)

    def arc(stop, steps):
        t = np.linspace(0.0, stop, steps + 1)
        out = [(0.3 * np.sin(x), -0.3 * np.cos(x)) for x in t]
        return [(0.0, -0.3), *out[1:-1], (0.0, 0.3) if stop > 3.0 else (0.3, 0.0)]

    ball = lathe(arc(np.pi, 24), 48, 0.3)
    socket = lathe([*arc(np.pi / 2, 12), (0.5, 0.0), (0.5, -0.5), (0.0, -0.5)], 40, 0.0)[:, ::-1]
    return {"ball": ball, "socket": socket}


@pytest.mark.parametrize("make", [uneven_ring_on_rod, ball_in_socket])
def test_a_ring_of_uneven_sides_and_a_ball_meet_their_hosts_on_one_curve(make):
    assert findings(make_ctx(make())) == []


# --- the facet band decides early for a sample deeper than any face of its own part could excuse --


def _facet_band_before(sides, nears):
    """`_facet_band` as it read before the early answer: it searched for each sample's own face
    first, side by side."""
    bands = []
    for (x, y, held), near in zip(sides, nears, strict=True):
        if near is None:
            continue
        if x.facets is None or y.facets is None:
            return None
        own = x.nearest(held)
        band = geom.TIE_DISTANCE + y.facets.sagitta[near.face] + x.facets.sagitta[own.face]
        same_way = (np.einsum("ij,ij->i", own.normal, near.normal)
                    > np.cos(np.radians(x.facets.crease_deg)))
        if not ((near.dist <= band) & ~same_way).all():
            return None
        bands.append(band)
    return np.concatenate(bands)


def _band_side(dist, other, under, elsewhere, facets=True):
    """One side of a facet band: a sample on the -y face of a unit box `x`, held inside the box
    `y`, `dist` under the face of `y` that is nearest it (face 0, which turns away from the sample's
    face). That face's sagitta is `other`; `x`'s face under the sample has `under`, and each other
    face of `x` has `elsewhere`."""
    sagitta = np.full(12, elsewhere)
    sagitta[2:4] = under  # the -y face, which the sample lies on
    x = _contact.Solid(box((0, 0, 0), (1, 1, 1)), 1.0,
                        facets=_contact.Facets(sagitta, 35.0) if facets else None)
    y = _contact.Solid(box((2, 0, 0), (3, 1, 1)), 1.0,
                        facets=_contact.Facets(np.full(12, other), 35.0))
    held = np.array([[0.7, 0.0, 0.2]])
    near = geom.Nearest(np.array([dist]), held, np.array([0]), np.array([[1.0, 0.0, 0.0]]))
    return (x, y, held), near


def _searches(monkeypatch):
    """The parts a face is searched on from now on, one entry per search."""
    searched = []
    real = _contact.Solid.nearest
    monkeypatch.setattr(_contact.Solid, "nearest",
                        lambda self, points: searched.append(self.facets) or real(self, points))
    return searched


OTHER, OWN, COARSEST = 0.002, 0.001, 0.005
BAND = geom.TIE_DISTANCE + OTHER + OWN  # what the sample's own face allows
BOUND = geom.TIE_DISTANCE + OTHER + COARSEST  # what its part's coarsest face allows
BIG_OTHER = 0.01  # a face of the other part so coarse that the part's own faces are small beside it
BIG_BAND = geom.TIE_DISTANCE + BIG_OTHER + OWN


def _band_sides(*cases):
    sides, nears = zip(*cases, strict=True)
    return list(sides), list(nears)


def _past(dist):
    return float(np.nextafter(dist, 1.0))


@pytest.mark.parametrize("deep", [0, 1])
def test_a_sample_past_the_coarsest_face_band_decides_before_any_own_face_is_searched(
        monkeypatch, deep):
    searched = _searches(monkeypatch)
    ok = _band_side(BAND, OTHER, OWN, COARSEST)
    too_deep = _band_side(_past(BOUND), OTHER, OWN, COARSEST)
    cases = [ok, too_deep] if deep else [too_deep, ok]
    assert _contact._facet_band(*_band_sides(*cases)) is None
    assert searched == []  # not on the deep side, and not on the side before it either


@pytest.mark.parametrize("dist", [BOUND, _past(BAND)])
def test_a_sample_past_its_own_faces_band_but_not_the_coarsest_is_searched_and_fails(
        monkeypatch, dist):
    searched = _searches(monkeypatch)  # the early answer stays out of it: the bound is `>`
    assert _contact._facet_band(*_band_sides(_band_side(dist, OTHER, OWN, COARSEST))) is None
    assert len(searched) == 1


def test_a_sample_on_its_own_faces_band_is_excused_on_each_side(monkeypatch):
    searched = _searches(monkeypatch)
    one = _band_side(BAND, OTHER, OWN, COARSEST)
    two = _band_side(float(np.nextafter(BAND, 0.0)), OTHER, OWN, COARSEST)
    band = _contact._facet_band(*_band_sides(one, two))
    assert band is not None and list(band) == [BAND, BAND]
    assert len(searched) == 2  # one own face searched for each side


def test_a_sample_on_the_coarsest_face_of_its_part_at_its_band_is_excused_on_each_side():
    # the bound is the part's largest sagitta, not a mean or a least, and it is not met early
    # at the band itself: the other faces of the part here have no sagitta at all
    one = _band_side(BOUND, OTHER, COARSEST, 0.0)
    two = _band_side(BOUND, OTHER, COARSEST, 0.0)
    band = _contact._facet_band(*_band_sides(one, two))
    assert band is not None and list(band) == [BOUND, BOUND]
    assert _contact._facet_band(*_band_sides(_band_side(_past(BOUND), OTHER, COARSEST, 0.0))) \
        is None


def test_a_sample_at_the_band_of_a_coarse_other_part_is_excused_on_each_side():
    # the bound holds the other part's sagitta: with it left out the bound lies under the band
    assert geom.TIE_DISTANCE + 0.002 < BIG_BAND
    one = _band_side(BIG_BAND, BIG_OTHER, OWN, 0.002)
    two = _band_side(BIG_BAND, BIG_OTHER, OWN, 0.002)
    band = _contact._facet_band(*_band_sides(one, two))
    assert band is not None and list(band) == [BIG_BAND, BIG_BAND]


def test_a_part_with_no_facets_decides_without_a_search(monkeypatch):
    searched = _searches(monkeypatch)
    assert _contact._facet_band(*_band_sides(_band_side(0.0, OTHER, OWN, COARSEST, False))) is None
    assert searched == []


def test_a_deep_overlap_reads_no_face_of_its_own_part(monkeypatch):
    # two cubes half into each other: `measure` searches the other part for each side's samples
    # (twice in all) and `_facet_band` searches no part at all
    a, b = (_contact.solid_of(t, _contact.facets_of(t, 1e-9, 35.0))
            for t in (box((0, 0, 0), (1, 1, 1)), box((0.5, 0, 0), (1.5, 1, 1))))
    searched = _searches(monkeypatch)
    assert _contact.measure(a, b).depth > 0.0
    assert len(searched) == 2


def _random_pairs(count, seed=7):
    """Rings on rods (turned and fitted by a hair, or not), boxes through boxes and rods through
    boxes, each pair turned at random, with the facets of its parts read."""
    rng = np.random.default_rng(seed)
    for k in range(count):
        axis = rng.normal(size=3)
        if k % 4 in (0, 2):
            radius, tight = rng.uniform(0.01, 0.03), rng.uniform(-0.0002, 0.0006)
            ring = cylinder((0, 0), 0.1, -0.002, 0.002, sides=int(rng.integers(8, 96)),
                            hole=radius - tight)
            a = _turned(ring, rng.uniform(0, 90), (0, 1, 0))
            b = cylinder((0, 0), radius, -0.3, 0.3, sides=int(rng.integers(6, 40)))
            if rng.random() < 0.5:
                a, b = _turned(a, 40, axis), _turned(b, 40, axis)
        elif k % 4 == 1:
            lo = rng.uniform(-0.1, 0.0, 3)
            hi = lo + rng.uniform(0.05, 0.3, 3)
            a = box(lo, hi)
            b = box(lo + rng.uniform(0.0, 0.1, 3), hi + rng.uniform(-0.02, 0.1, 3))
        else:
            a = cylinder((0, 0), rng.uniform(0.01, 0.05), -0.1, 0.1,
                         sides=int(rng.integers(5, 40)))
            b = box(rng.uniform(-0.1, 0.0, 3) + [0.02, 0, 0], rng.uniform(0.05, 0.2, 3))
        if rng.random() < 0.7:
            a = _turned(a, rng.uniform(0, 90), axis)
        if rng.random() < 0.3:
            b = _turned(b, rng.uniform(0, 90), axis)
        yield tuple(_contact.solid_of(t, _contact.facets_of(t, 1e-9, 35.0)) for t in (a, b))


def _reading(a, b):
    try:
        return _contact.measure(a, b)
    except Unmeasurable as err:
        return str(err)


def test_the_early_answer_never_changes_a_band_or_a_reading_on_random_pairs(monkeypatch):
    pairs = list(_random_pairs(32))
    seen = []
    real = _contact._facet_band

    def both(sides, nears):
        new, before = real(sides, nears), _facet_band_before(sides, nears)
        assert (new is None) == (before is None)
        assert new is None or np.array_equal(new, before)
        seen.append(new is None)
        return new

    monkeypatch.setattr(_contact, "_facet_band", both)
    now = [_reading(a, b) for a, b in pairs]
    assert seen.count(True) >= 5 and seen.count(False) >= 2  # both kinds of answer are drawn
    monkeypatch.setattr(_contact, "_facet_band", _facet_band_before)
    assert now == [_reading(a, b) for a, b in pairs]


def _creaseless(ctx):
    return dataclasses.replace(ctx, style=Style(units_per_metre=1.0, page_camera={}, dials={}))


def test_with_no_crease_angle_a_faceted_sleeve_crosses_and_says_its_band_was_not_read():
    ctx = _creaseless(make_ctx(ring_on_rod(114, 28)))
    (found,) = findings(ctx)
    assert found.item == "kit:Thing ring x rod"
    lines = [line for line in Crossings().coverage(ctx) if "facet band was not read" in line]
    assert lines == [("crossings: skipped (the style has no crease_deg in dials.edges, so its "
                      "facet band was not read): kit:Thing ring x rod")]
    assert all(isinstance(line, Unmeasured) for line in lines)
    assert run_gate([Crossings()], ctx, None).status != "passed"


def test_with_no_crease_angle_nothing_is_excused():
    # the square collar's faces are flat, but which faces look the same way is the crease angle's
    ctx = _creaseless(make_ctx(collar_on_post()))
    assert [f.item for f in findings(ctx)] == ["kit:Thing collar x post"]
    assert [line for line in Crossings().coverage(ctx) if "facet band" in line]


def faceted_flush_pair():
    """`flush_pair`, each part with its facets read, so the facet band is tried on it."""
    return tuple(_contact.solid_of(part.tris, _contact.facets_of(part.tris, 1e-9, 35.0))
                 for part in flush_pair())


@pytest.mark.parametrize("shortcut", [True, False])
def test_a_flush_pair_whose_thickness_cannot_be_read_is_still_flush(monkeypatch, shortcut):
    # The facet band needs the thinner thickness for its guard. A flush pair is read before that
    # (the shortcut), and when the thickness cannot be read the band excuses nothing and the
    # exit still reads a depth within float noise as flush.
    def unreadable(a_tris, b_tris, point):
        raise Unmeasurable("no thickness there")

    monkeypatch.setattr(_contact, "thinner_thickness", unreadable)
    if not shortcut:
        monkeypatch.setattr(_contact, "_all_leave", lambda sides: False)
    assert _contact.measure(*faceted_flush_pair()) == _contact.Cross(0.0, 0.0, 0.0)


def test_the_faceted_flush_pair_reaches_the_facet_band(monkeypatch):
    # Proof the fixture's shared samples lie inside the band, so the band's guard is what would
    # ask for the thickness.
    monkeypatch.setattr(_contact, "_all_leave", lambda sides: False)
    seen = []
    real = _contact._facet_band
    monkeypatch.setattr(_contact, "_facet_band", lambda *a: seen.append(real(*a)) or seen[-1])
    assert _contact.measure(*faceted_flush_pair()) == _contact.Cross(0.0, 0.0, 0.0)
    assert seen and seen[0] is not None


def test_the_thinner_thickness_is_read_once_for_a_pair_the_band_does_not_excuse(monkeypatch):
    parts = pin_through_coarse_shell()
    pin, shell = (_contact.solid_of(parts[n], _contact.facets_of(parts[n], 1e-9, 35.0))
                  for n in ("pin", "shell"))
    calls = []
    real = _contact.thinner_thickness
    monkeypatch.setattr(_contact, "thinner_thickness",
                        lambda *a: calls.append(1) or real(*a))
    assert _contact.measure(pin, shell).over
    assert len(calls) == 1


# --- a part over the sample cap is sampled for each pair, where the pair can meet ---------------


def _fixture_and_round_pairs():
    """Each fixture pair, both ways, and the same pairs with the first part moved (a moved part
    shares its unmoved part's samples): boxes, tilted strips and rods, rings and shells."""
    round_ = [tuple(_contact.solid_of(p) for p in parts.values())
              for parts in (ring_on_rod(114, 28), pin_through_coarse_shell())]
    for a, b in [*every_fixture_pair(), *round_]:
        for x, y in ((a, b), (b, a)):
            yield x, y
            yield x.moved(np.array([0.003, -0.002, 0.001])), y


def test_a_pair_sampled_where_it_can_meet_reads_the_same_samples_as_the_whole_surface():
    pairs = list(_fixture_and_round_pairs())
    assert len(pairs) > 40  # 14 pairs, both ways, moved and not
    for x, y in pairs:
        assert np.array_equal(_contact._near(x, y), _contact._in_box(x.samples, y))


def _slab(xs, zs, t):
    """A closed sheet `t` thick in y over the grid `xs` by `zs`, outward triangles: each cell a
    quad on the top and on the bottom, each edge of the rim a quad of the side."""
    out = []

    def quad(a, b, c, d, away):
        for tri in ((a, b, c), (a, c, d)):
            tri = np.array(tri, dtype=float)
            flip = np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ np.asarray(away, float) < 0
            out.append(tri[::-1] if flip else tri)

    for x0, x1 in pairwise(xs):
        for z0, z1 in pairwise(zs):
            quad((x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1), (0, -1, 0))
            quad((x0, t, z0), (x1, t, z0), (x1, t, z1), (x0, t, z1), (0, 1, 0))
    for x0, x1 in pairwise(xs):
        for z, away in ((zs[0], -1), (zs[-1], 1)):
            quad((x0, 0.0, z), (x1, 0.0, z), (x1, t, z), (x0, t, z), (0, 0, away))
    for z0, z1 in pairwise(zs):
        for x, away in ((xs[0], -1), (xs[-1], 1)):
            quad((x, 0.0, z0), (x, 0.0, z1), (x, t, z1), (x, t, z0), (away, 0, 0))
    return np.array(out)


CLOTH = 0.0015  # m: a curtain's cloth, 1.37 m by 2.41 m


def cloth(fine=(0.3, 1.4)):
    """The cloth, cut in cells about 2 cm across over x 0..fine[0] and z 0..fine[1]. Past those
    lines it is not cut again, so its far corner is one coarse cell (two triangles on each face)
    whose samples at the cloth's spacing pass the cap alone; the rest are strips 2 cm wide. The
    whole cloth's samples pass the cap too. By default the coarse cell (x 0.3..1.37, z 1.4..2.41)
    lies away from the cloth's centre, (0.685, 1.205) in x and z."""
    xs = list(np.linspace(0.0, fine[0], round(fine[0] / 0.02) + 1))
    xs += [1.37] if fine[0] < 1.37 else []
    zs = [*np.linspace(0.0, fine[1], round(fine[1] / 0.02) + 1), 2.41]
    return _slab(xs, zs, CLOTH)


def ring(x, z, share=0.0):
    """A ring 40 mm across and 4 mm tall lying on the cloth, sunk into it `share` of the limit
    (`CROSS_OF_PART_THICKNESS` x the cloth's thickness)."""
    low = CLOTH - share * CROSS_OF_PART_THICKNESS * CLOTH
    return cylinder((x, z), 0.02, low, low + 0.004, sides=24, hole=0.012)


def _tilted(tris, degrees=5.0):
    """The triangles turned `degrees` about the x axis, as a hung cloth leans."""
    return _turned(tris, degrees, (1.0, 0.0, 0.0))


def _crossing_lines(ctx):
    return [line for line in Crossings().coverage(ctx) if "skipped" in line]


UNPLANTED = "no plant can be measured"


def test_the_whole_cloth_passes_the_cap():
    tris = cloth()
    thickness = geom.local_thickness(tris, pieces.centroid(tris))
    assert geom.lattice_bound(tris, CROSS_SAMPLE_OF_THICKNESS * thickness) > MAX_SURFACE_SAMPLES


def test_a_ring_on_a_large_thin_cloth_is_measured():
    ctx = make_ctx({"cloth": cloth(), "ring": ring(0.2, 0.4, CALIBRATION_PASS)})
    assert findings(ctx) == []
    assert _crossing_lines(ctx) == []
    assert run_gate([Crossings()], ctx, None).status == "passed"  # and its plant is caught


def test_a_ring_sunk_past_half_the_cloth_fails():
    (found,) = findings(make_ctx({"cloth": cloth(), "ring": ring(0.2, 0.4, 1.5)}))
    assert found.item == "kit:Thing cloth x ring"


def test_measurable_says_before_any_point_is_made_whether_a_pair_passes_the_cap():
    big = _contact.solid_of(cloth())
    small = _contact.solid_of(ring(0.2, 0.4, CALIBRATION_PASS))
    over = _contact.solid_of(cloth() + np.array([0.0, CLOTH / 4, 0.0]))
    assert not big.whole and small.whole
    assert _contact.measurable(big, small) and _contact.measurable(small, big)
    _contact.measure(big, small)  # reads
    assert not _contact.measurable(big, over)  # each holds every triangle of the other's box
    with pytest.raises(TooManySamples):
        _contact.measure(big, over)


def test_the_cloth_alone_has_no_skipped_line():
    assert _crossing_lines(make_ctx({"cloth": cloth()})) == []


def test_a_pair_over_the_cap_is_unmeasured_and_the_parts_other_pairs_are_still_measured():
    ctx = make_ctx({"cloth": cloth(), "ring": ring(0.2, 0.4, 1.5),
                    "far": ring(0.8, 1.9, CALIBRATION_PASS)})  # on the coarse cell
    assert [f.item for f in findings(ctx)] == ["kit:Thing cloth x ring"]
    (line,) = _crossing_lines(ctx)
    assert isinstance(line, Unmeasured)
    assert line.startswith("crossings: skipped (cloth: its thickness at its centre (")
    assert "in far's box sampling its surface" in line and "over the kit's cap" in line
    assert line.endswith("kit:Thing cloth x far")
    assert run_gate([Crossings()], ctx, None).status == "partial"


# Two layouts where only the plant meets the cloth: the cloth with its coarse cell round its centre, leaning 5 degrees, and
# a block 10 cm across 2 cm below it or 8 cm above it. Neither touches the cloth, so the run
# measures no pair; the plant alone could prove the check on the piece, and it cannot be measured.
PROBE_BLOCKS = {"2 cm below": (-0.16, -0.15), "8 cm above": (-0.049, -0.039)}


@pytest.mark.parametrize("where", PROBE_BLOCKS)
def test_a_piece_whose_plant_cannot_be_measured_reads_partial(where):
    lo, hi = PROBE_BLOCKS[where]
    ctx = make_ctx({"cloth": _tilted(cloth((0.4, 0.8))),
                    "block": box((0.95, lo, 1.45), (1.05, hi, 1.55))})
    assert findings(ctx) == []
    assert Crossings().plants(ctx) == []
    (line,) = _crossing_lines(ctx)
    assert isinstance(line, Unmeasured) and UNPLANTED in line and line.endswith("kit:Thing")
    assert run_gate([Crossings()], ctx, None).status == "partial"


def test_a_lining_behind_a_leaning_cloth_reads_partial():
    lining = cloth() + np.array([0.0, -0.01 - CLOTH, 0.0])  # 1 cm behind
    ctx = make_ctx({"cloth": _tilted(cloth()), "lining": _tilted(lining)})
    assert findings(ctx) == []
    assert any(UNPLANTED in line for line in _crossing_lines(ctx))
    assert run_gate([Crossings()], ctx, None).status == "partial"


def test_the_plant_takes_the_next_pair_when_the_cheapest_cannot_be_measured():
    # the block 2 cm below the cloth cannot be planted; a ring on the fine cells can
    ctx = make_ctx({"cloth": _tilted(cloth((0.4, 0.8))),
                    "block": box((0.95, -0.16, 1.45), (1.05, -0.15, 1.55)),
                    "ring": _tilted(ring(0.2, 0.4))})
    (unit,) = Crossings().plants(ctx)
    assert unit.item == "kit:Thing block x ring_plant"
    assert run_gate([Crossings()], ctx, None).status == "passed"


# --- the plant reaches the host's matter, not only its centre -----------------------------------


def _upright(tris):
    """The triangles with y and z swapped, still wound outwards."""
    return tris[..., [0, 2, 1]][:, ::-1].copy()


def hung(fold=0.05, period=0.2, width=1.37, height=1.2):
    """A cloth hung in the x-y plane, `CLOTH` thick in z, cut in cells about 2 cm across and
    folded as z = fold sin(2 pi x / period). Its whole surface passes the sample cap."""
    xs = np.linspace(0.0, width, round(width / 0.02) + 1)
    ys = np.linspace(0.0, height, round(height / 0.02) + 1)
    tris = _upright(_slab(xs, ys, CLOTH))
    tris[..., 2] += fold * np.sin(2 * np.pi * tris[..., 0] / period)
    return tris


def rod_and_rings(lift, height=1.2):
    """`hung` with a 16 mm rod along its top edge at z = 0 and four rings 40 mm across round
    it. The first and third lie over a fold's crest, 5 cm off z = 0, so they never touch the
    cloth though their boxes may overlap its box; the second and fourth lie where the cloth
    crosses z = 0. Each ring's lowest point lies `lift` above the cloth's top (below it when
    negative)."""
    y = height + lift + 0.02
    parts = {"cloth": hung(height=height),
             "rod": box((-0.05, y - 0.008, -0.008), (1.42, y + 0.008, 0.008))}
    for k, x in enumerate((0.05, 0.4, 0.85, 1.0)):
        ring = cylinder((0.0, 0.0), 0.02, -0.002, 0.002, sides=24, hole=0.012)  # axis along y
        parts[f"ring{k}"] = _turned(ring, 90.0, (0, 0, 1)) + np.array([x, y, 0.0])  # along x
    return parts


@pytest.mark.parametrize("lift,status", [(0.02, "passed"), (-0.001, "failed"),
                                         (-0.003, "failed")])
def test_rings_on_a_rod_over_a_hung_cloth_are_planted_and_caught(lift, status):
    # clear by 2 cm; boxes just overlapping, so the rings by z = 0 sink 1 mm into the cloth's
    # top edge (over its limit of about 0.8 mm); sunk 3 mm. The plant copies the first ring,
    # which never touches the cloth, so none of the moves but the one onto the cloth reaches it.
    verdict = run_gate([Crossings()], make_ctx(rod_and_rings(lift)), None)  # BlindCheck raises
    assert verdict.status == status


def test_a_ring_near_a_tubes_wall_is_planted_into_the_wall():
    # the tube's centre lies in its bore, so the move onto the centre reaches nothing
    ctx = make_ctx({"tube": cylinder((0.0, 0.0), 0.05, 0.0, 0.3, sides=48, hole=0.045),
                    "ring": cylinder((0.07, 0.0), 0.01, 0.148, 0.152, sides=24, hole=0.006)})
    (unit,) = Crossings().plants(ctx)
    assert unit.item == "kit:Thing ring_plant x tube"
    assert plants_caught(Crossings(), ctx)
    assert run_gate([Crossings()], ctx, None).status == "passed"


def test_a_ring_is_planted_into_a_folded_cloth():
    # the cloth folded once into an arch 10 cm high: its centre lies in the air under the arch,
    # 3.6 cm from it. A ring lies 1 cm over the arch.
    arch = hung(fold=0.1, period=2 * 1.37)
    over = 0.1 * np.sin(np.pi * 0.3 / 1.37) + CLOTH + 0.01
    ring = _upright(cylinder((0.3, 0.6), 0.02, over, over + 0.004, sides=24, hole=0.012))
    ctx = make_ctx({"cloth": arch, "ring": ring})
    (unit,) = Crossings().plants(ctx)
    assert unit.item == "kit:Thing cloth x ring_plant"
    assert plants_caught(Crossings(), ctx)
    assert run_gate([Crossings()], ctx, None).status == "passed"


# --- a part exported as two closed shells that overlap ----------------------------------------

BAR = box((-0.5, 0.0, -0.1), (0.5, 0.2, 0.1))


def lapped(grow=0.0):
    """The bar as two boxes that share the span x = -0.1 to 0.1, the second `grow` larger all round."""
    return np.concatenate([box((-0.5, 0.0, -0.1), (0.1, 0.2, 0.1)),
                           box((-0.1, -grow, -0.1 - grow), (0.5, 0.2 + grow, 0.1 + grow))])


def shares(host, guest):
    """The depth the finding gives, None when there is none."""
    found = findings(make_ctx({"host": host, "pin": guest}))
    return float(re.search(r"share ([\d.]+)", found[0].detail)[1]) if found else None


@pytest.mark.parametrize("host", [lapped(), lapped(0.001), np.concatenate(
    [BAR, box((-0.05, 0.05, -0.05), (0.05, 0.15, 0.05))])], ids=["flush", "larger", "nested"])
def test_a_pin_sunk_where_two_shells_overlap_is_as_deep_as_in_one_box(host):
    pin = box((-0.02, 0.1, -0.02), (0.02, 0.4, 0.02))  # half through the bar
    whole = shares(BAR, pin)
    assert whole == pytest.approx(0.1, abs=1e-3)
    assert shares(host, pin) == pytest.approx(whole, abs=2e-3)


def test_a_block_wholly_in_the_overlap_is_found():
    assert shares(lapped(), box((-0.04, 0.05, -0.04), (0.04, 0.15, 0.04))) is not None


def test_a_pin_in_a_hollow_shares_nothing():
    """A shell that faces in, within one that faces out, is air."""
    hollow = np.concatenate([BAR, box((-0.4, 0.05, -0.05), (0.4, 0.15, 0.05))[:, ::-1]])
    assert shares(hollow, box((-0.04, 0.06, -0.04), (0.04, 0.14, 0.04))) is None
