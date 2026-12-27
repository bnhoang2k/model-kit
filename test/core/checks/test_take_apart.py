import dataclasses

import numpy as np
import pytest

from model_kit.core import gate, geom, memo
from model_kit.core.bvh import Bvh
from model_kit.core.checks import _contact, crossings, pieces, take_apart
from model_kit.core.checks.crossings import Crossings
from model_kit.core.checks.take_apart import TakeApart
from model_kit.core.errors import BlindCheck, TooManySamples, Unmeasurable
from model_kit.core.metagate import Unmeasured, run_gate
from model_kit.core.scene import piece_key
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    CALIBRATION_PASS,
    CROSS_OF_PART_THICKNESS,
    TAKE_APART_STEPS,
)
from model_kit.core.units import Style

from ..shapes import blob, block, box, cylinder, open_plate, plate, soup
from .piece_scenes import (
    gated_and_tried,
    make_ctx,
    plants_caught,
    post_on_base,
    refuses_the_core,
    sheet_and_knob,
    strip_and_post,
)

GROUPS = {"base": {"group": "base"}, "post": {"group": "post"}}
ITEM = "kit:Thing base x post"
LANE = "kit:Thing a x b"
# The lane's runner `a` and the cubes of `b` are all 0.4 wide: the limit is half of that.
CROSS = CROSS_OF_PART_THICKNESS * 0.4


@pytest.fixture
def centre_line_only(monkeypatch):
    """A group is tried along its pull only: the sweep's own mechanics (the order, the rest depth,
    the limit) read on one line, free of the 26 other ways."""
    monkeypatch.setattr(take_apart, "DEPTH_WAYS", np.empty((0, 3)))


def centred(centre, size):
    centre, half = np.array(centre, dtype=float), np.array(size, dtype=float) / 2
    return box(centre - half, centre + half)


def _lane_groups(overlap):
    return {
        "anchor": {"anchor": centred((0, 0, 0), (1, 1, 1))},
        "a": {"a": centred((2, 0, 0), (0.4, 0.4, 0.4))},
        "b": {"b_up": centred((4, 0.4 - overlap, 0), (0.4, 0.4, 0.4)),
              "b_dn": centred((4, overlap - 0.4, 0), (0.4, 0.4, 0.4))},
    }


def lane(order=("anchor", "a", "b"), overlap=2 * CROSS):
    """The lane scene with its groups taken apart in `order` (built in the reverse).

    Group `a` (a cube) and group `b` (a pair of cubes, one above the lane and one below) sit
    in a line along +x, far from the anchor cube at the middle. Every group moves out along +x,
    so `a` runs into `b` when `a` goes first, and not when `b` has gone already. `overlap` is how
    far `b`'s cubes reach into the lane: the default, twice the limit, blocks it, and half the
    limit only grazes `a`'s top and bottom. At rest nothing touches."""
    return lane_built(tuple(reversed(order)), overlap)


def lane_built(build, overlap=0.2):
    """The lane scene whose groups are built (first appear among the parts) in `build` order."""
    made = _lane_groups(overlap)
    parts = {name: tris for group in build for name, tris in made[group].items()}
    specs = {name: {"group": group} for group in build for name in made[group]}
    return make_ctx(parts, specs)


def findings(ctx, only=None):
    return TakeApart().run(ctx, only=only)


def test_the_check_is_registered_and_measures_assembly_pieces():
    assert gate.CHECKS["take-apart"] is TakeApart
    assert TakeApart.kinds == frozenset({"assembly"})


def test_the_sweep_is_21_shares_from_0_to_1():
    assert TAKE_APART_STEPS == 21
    assert take_apart.shares() == pytest.approx(np.linspace(0.0, 1.0, 21))


def test_groups_are_built_in_the_order_they_are_first_seen_and_come_off_in_reverse():
    ctx = make_ctx(post_on_base(), {"base": {"group": "z"}, "post": {"group": "a"}})
    piece = ctx.packs["kit"].pieces["Thing"]
    assert take_apart.group_order(piece) == ["z", "a"]
    (view,) = pieces.measured_pieces(ctx, TakeApart.kinds)
    assert take_apart._layout(view, ctx.style.crease_deg).order == ["a", "z"]


@pytest.mark.usefixtures("centre_line_only")
def test_the_last_group_made_comes_off_first():
    # b is built after a, so b comes off first and a's run is clear: no finding
    assert findings(lane_built(("anchor", "a", "b"))) == []
    # built the other way round, a is made last and comes off first into b's way
    (found,) = findings(lane_built(("anchor", "b", "a")))
    assert found.item == LANE


def test_a_piece_whose_groups_move_clear_of_each_other_passes():
    ctx = make_ctx(post_on_base(), GROUPS)
    assert findings(ctx) == []
    assert plants_caught(TakeApart(), ctx)
    assert run_gate([TakeApart()], ctx, None).status == "passed"


@pytest.mark.usefixtures("centre_line_only")
def test_the_order_of_the_groups_decides_whether_a_group_runs_into_another():
    assert Crossings().run(lane()) == []  # clean at rest: only the sweep shows it
    (found,) = findings(lane())
    assert (found.check, found.item) == ("take-apart", LANE)
    assert "while a moves out along (+1.000, +0.000, +0.000)" in found.detail
    assert "from share 0.40 of the piece size" in found.detail
    assert findings(lane(("anchor", "b", "a"))) == []  # b has gone before a sets out


@pytest.mark.usefixtures("centre_line_only")
def test_the_groups_taken_off_before_a_stage_are_gone_and_the_ones_after_sit_as_built():
    # With b first, a's whole run is clear; with a first, b is still at rest in a's way. The
    # verdict follows the order, so the later group must have stayed as built for a's stage.
    first = findings(lane(("a", "b", "anchor")))
    assert [f.item for f in first] == [LANE]
    assert findings(lane(("b", "a", "anchor"))) == []


def test_a_cut_at_rest_is_crossings_and_not_take_apart():
    ctx = make_ctx(post_on_base(sink=0.05), GROUPS)
    assert len(Crossings().run(ctx)) == 1
    assert findings(ctx) == []


def seat_over_limit(width):
    """A sink a fifth over the limit for a pin of this width in the 0.2 plate: the limit is half
    the pin's width, and a pin sunk further than its own width shares only that width."""
    return 1.2 * CROSS_OF_PART_THICKNESS * width


def pin_in_plate(sink, width=0.1, anchor_y=6.0):
    """A pin stands in a plate, seated `sink` deep, with a heavy anchor far above (the pin's
    group is driven down through the plate when the groups are taken apart) or far below (the
    pin comes straight out)."""
    parts = {"anchor": centred((0, anchor_y, 0), (3, 3, 3)),
             "pin": centred((0, 0.1 + 0.25 - sink, 0), (width, 0.5, width)),
             "plate": centred((0, 0, 0), (1, 0.2, 1))}
    built = dict(reversed(parts.items()))  # taken apart anchor, pin, plate: built the reverse
    return make_ctx(built, {name: {"group": name} for name in built})


@pytest.mark.parametrize("width", [0.05, 0.1])
@pytest.mark.usefixtures("centre_line_only")
def test_a_seated_pair_is_judged_against_its_rest_depth_not_skipped(width):
    seated = pin_in_plate(seat_over_limit(width), width)
    assert len(Crossings().run(seated)) == 1  # crossings owns the seat at rest
    (found,) = findings(seated)  # the sweep still drives the pin deeper through the plate
    assert found.item == "kit:Thing pin x plate"
    assert [f.item for f in findings(pin_in_plate(0.0, width))] == ["kit:Thing pin x plate"]


@pytest.mark.parametrize("width", [0.05, 0.1])
def test_a_seated_pin_that_comes_straight_out_is_not_flagged(width):
    out = pin_in_plate(seat_over_limit(width), width, anchor_y=-6.0)
    assert len(Crossings().run(out)) == 1
    assert findings(out) == []


def test_a_seated_pair_that_comes_straight_out_is_not_flagged():
    ctx = make_ctx(post_on_base(sink=0.05), GROUPS)
    assert len(Crossings().run(ctx)) == 1
    assert findings(ctx) == []


def test_parts_of_one_group_move_together_and_are_not_measured_against_each_other():
    ctx = make_ctx(post_on_base(sink=0.05), {"post": {"group": "p"}, "base": {"group": "p"}})
    assert findings(ctx) == []


@pytest.mark.usefixtures("centre_line_only")
def test_calibration_half_the_limit_passes_and_double_fails():
    assert findings(lane(overlap=CALIBRATION_PASS * CROSS)) == []
    assert [f.item for f in findings(lane(overlap=CALIBRATION_FAIL * CROSS))] == [LANE]


def test_a_plant_boxes_one_group_in_with_six_slabs_in_a_group_of_their_own():
    ctx = lane(("anchor", "b", "a"))
    assert findings(ctx) == []
    assert plants_caught(TakeApart(), ctx)
    (unit,) = TakeApart().plants(ctx)
    assert len(unit.candidates) == 1
    plant = unit.candidates[0]
    piece = plant.ctx.packs["kit"].pieces["Thing"]
    assert len(piece.parts) == 4 + 6
    slabs = [p for p in piece.parts if "_cage" in p.name]
    assert len(slabs) == 6
    (cage_group,) = {p.group for p in slabs}
    assert cage_group not in {p.group for p in ctx.packs["kit"].pieces["Thing"].parts}
    assert take_apart.group_order(piece)[0] == cage_group  # built first, so it comes off last
    (mover,) = set(unit.item.removeprefix("kit:Thing ").split(" x ")) - {cage_group}
    assert unit.item == "kit:Thing " + " x ".join(sorted((mover, cage_group)))  # a new item
    geometry = plant.ctx.pieces[piece_key("kit", "Thing")].parts
    assert all(len(geometry[p.name]) == 12 for p in slabs)  # six closed boxes
    # clean at rest: the cage is a gap clear of the group it boxes in
    names = {p.name for p in piece.parts if p.group == mover}
    assert not [f for f in Crossings().run(plant.ctx) if any(n in f.item.split(" ") for n in names)]


def test_the_plant_is_made_whichever_group_goes_first():
    for order in (("anchor", "a", "b"), ("b", "a", "anchor")):
        ctx = lane(order, overlap=0.0)  # b only just clear of the lane, so nothing is found
        assert findings(ctx) == []
        assert plants_caught(TakeApart(), ctx)


def test_a_group_at_the_centre_has_no_pull_and_is_tried_in_all_26_ways():
    """A group whose pull is zero is still tested. It is tried along the 26 ways, so a core
    walled in on every side fails, and it fails whichever of its ways is looked at."""
    ctx = caged()
    (view,) = pieces.measured_pieces(ctx, TakeApart.kinds)
    assert not take_apart._layout(view, ctx.style.crease_deg).toward["core"].any()
    assert [f.item for f in findings(ctx)] == [CASE]
    assert len(TakeApart().plants(ctx)) == 1  # a piece of two groups always has a plant


def test_take_apart_plants_never_call_the_core(monkeypatch):
    from model_kit.core.checks import take_apart

    ctx = lane(("anchor", "b", "a"))
    refuses_the_core(monkeypatch, take_apart, "_sweep", "measure")
    monkeypatch.setattr(take_apart.TakeApart, "run", lambda *a, **k: 1 / 0)
    (unit,) = TakeApart().plants(ctx)
    assert unit.candidates


def test_take_apart_plants_caught_on_two_pieces():
    from ..bodies.bar03 import bar03_scene

    for name, ctx in (("lane", lane(("anchor", "b", "a"))), ("bar 03", bar03_scene())):
        # one gate pass: raises BlindCheck when a tried plant is not caught, and a unit is tried
        assert gated_and_tried(TakeApart(), ctx), name


def test_a_piece_in_one_group_has_nothing_to_take_apart_and_needs_no_plant():
    ctx = make_ctx(post_on_base())
    assert list(TakeApart().plants(ctx)) == []
    (line,) = TakeApart().coverage(ctx)
    assert line == "take-apart: not applicable (fewer than two swept groups): kit:Thing"
    assert not isinstance(line, Unmeasured)


def test_a_part_with_no_group_is_unmeasured_and_the_run_is_partial():
    ctx = make_ctx(post_on_base(sink=0.05), GROUPS)
    piece = ctx.packs["kit"].pieces["Thing"]
    bare = dataclasses.replace(piece, parts=piece.parts[:1])  # the post has no row
    pack = dataclasses.replace(ctx.packs["kit"], pieces={"Thing": bare})
    ctx = dataclasses.replace(ctx, packs={"kit": pack})
    line = "take-apart: skipped (no group): kit:Thing post"
    assert line in TakeApart().coverage(ctx)
    assert isinstance(TakeApart().coverage(ctx)[0], Unmeasured)
    assert findings(ctx) == []  # a lone group is nothing to take apart
    assert run_gate([TakeApart()], ctx, None).status == "partial"


@pytest.mark.usefixtures("centre_line_only")
def test_a_scoped_run_measures_only_the_items_it_is_given():
    ctx = lane()
    assert findings(ctx, only={"kit:Thing anchor x b"}) == []
    assert len(findings(ctx, only={LANE})) == 1


def test_a_branching_piece_is_left_to_the_branching_checks():
    ctx = make_ctx(post_on_base(), GROUPS, also={"Tree": post_on_base()})
    (line,) = TakeApart().coverage(ctx)
    assert line == "take-apart: not applicable (branching piece): kit:Tree"
    assert not isinstance(line, Unmeasured)  # the branching checks measure it
    assert run_gate([TakeApart()], ctx, None).status == "passed"


def test_a_piece_with_no_geometry_in_the_scene_is_unmeasured():
    ctx = dataclasses.replace(make_ctx(post_on_base(), GROUPS), pieces={})
    (line,) = TakeApart().coverage(ctx)
    assert line == "take-apart: skipped (no geometry): kit:Thing"
    assert isinstance(line, Unmeasured)
    assert run_gate([TakeApart()], ctx, None).status == "partial"


def test_a_blind_check_stops_the_run():
    class Blind(TakeApart):
        def run(self, ctx, only=None, samples=frozenset()):
            return []

    with pytest.raises(BlindCheck, match="take-apart"):
        run_gate([Blind()], make_ctx(post_on_base(), GROUPS), None)


def taken_apart(groups):
    """A piece from `(group, {part: mesh})` in take-apart order (built in the reverse)."""
    built = list(reversed(groups))
    parts = {name: tris for _, made in built for name, tris in made.items()}
    specs = {name: {"group": group} for group, made in built for name in made}
    return make_ctx(parts, specs)


def two_arm_group():
    # Group A is a cube on +x and one on +y, so it leaves on the diagonal. B, off to the side,
    # leaves on a line through where A ends up, not through where A was built.
    return taken_apart([
        ("A", {"a1": centred((2, 0, 0), (0.4, 0.4, 0.4)),
               "a2": centred((0, 2, 0), (0.4, 0.4, 0.4))}),
        ("B", {"b": centred((3.25, 2.5, 0), (0.4, 0.4, 0.4))}),
        ("anchor", {"core": centred((0, 0, 0), (1, 1, 1))})])


def guard_past_saddles():
    # Two saddles come off first, straight out along +x from either side of a body. A thin guard
    # then slides out past the place the upper saddle went to: a guard's honest exit.
    return taken_apart([
        ("saddles", {"s1": centred((1.5, 1.5, 0), (0.3, 0.2, 0.3)),
                     "s2": centred((1.5, -1.5, 0), (0.3, 0.2, 0.3))}),
        ("guard", {"g": centred((3.25, 0.5, 0), (1.0, 0.1, 0.6))}),
        ("body", {"body": centred((0, 0, 0), (2, 0.5, 1))})])


@pytest.mark.parametrize("piece", [two_arm_group, guard_past_saddles])
def test_a_group_taken_off_earlier_is_gone_for_the_groups_after_it(piece):
    # A part removed earlier no longer exists for the parts removed after it, as in a real
    # teardown. Measured against the earlier group parked at the end of its exit, both pieces
    # cut it; the earlier group is gone, so neither is a finding.
    ctx = piece()
    assert Crossings().run(ctx) == []
    assert findings(ctx) == []
    assert plants_caught(TakeApart(), ctx)


def limit_in(detail: str) -> float:
    return float(detail.split("limit ")[1].split(")")[0].split(",")[0])


@pytest.mark.usefixtures("centre_line_only")
def test_take_apart_reads_the_same_limit():
    # A 0.05 pin seated past its limit in a 0.2 plate: crossings judges the seat at rest, the
    # sweep drives the pin deeper, and both name the limit of half the pin's width, found from
    # the parts and not from the pack.
    seated = pin_in_plate(seat_over_limit(0.05), 0.05)
    (at_rest,) = Crossings().run(seated)
    (swept,) = findings(seated)
    assert limit_in(at_rest.detail) == pytest.approx(CROSS_OF_PART_THICKNESS * 0.05, rel=0.1)
    # the two read the thickness at different points of the pair, so they agree to a few percent
    assert limit_in(swept.detail) == pytest.approx(limit_in(at_rest.detail), rel=0.05)


@pytest.mark.usefixtures("centre_line_only")
def test_a_group_that_grazes_by_less_than_half_the_thinner_part_is_clear():
    # the runner is a 0.4 cube, which a cone of rays reads a little thinner than 0.4, so its limit
    # is a little under 0.2: a reach of 0.12 into the way is under it, 0.26 is over
    assert findings(lane(overlap=0.12)) == []
    assert [f.item for f in findings(lane(overlap=0.26))] == [LANE]


@pytest.mark.usefixtures("centre_line_only")
def test_a_runner_driven_through_blockers_as_wide_as_itself_is_stopped():
    # equal widths: a 0.4 runner through 0.4 blockers that fill its whole lane
    assert [f.item for f in findings(lane(overlap=0.4))] == [LANE]


def test_a_pair_with_no_thickness_where_it_overlaps_is_unmeasured_and_the_run_goes_on(monkeypatch):
    parts = post_on_base(sink=CALIBRATION_FAIL * CROSS_OF_PART_THICKNESS * 0.02)  # seated deep
    real = geom.local_thickness
    seat = np.array([0.0, 0.01, 0.0])  # the middle of the space the seated post shares

    def patched(tris, point):  # an open patch of the post, where the seated parts overlap
        if np.array_equal(tris, parts["post"]) and np.linalg.norm(point - seat) < 0.015:
            raise ValueError("local_thickness: no ray hit an opposite surface")
        return real(tris, point)

    ctx = make_ctx(parts, GROUPS)
    assert not [x for x in TakeApart().coverage(ctx) if isinstance(x, Unmeasured)]  # sound
    monkeypatch.setattr(geom, "local_thickness", patched)
    assert findings(ctx) == []  # no number, and no exit 2
    (line,) = [x for x in TakeApart().coverage(ctx) if ITEM in x]
    assert isinstance(line, Unmeasured) and "no thickness there" in line  # so a run is partial
    # the deep-seated scene's plant is caught, so the gate does not stop on BlindCheck
    assert run_gate([TakeApart()], ctx, None).status == "partial"


@pytest.mark.usefixtures("centre_line_only")
def test_a_group_pair_with_a_part_pair_that_cannot_be_read_gets_no_finding(monkeypatch):
    """The whole group pair is left out: a finding from the pairs that read, beside an
    `Unmeasured` line for the one that does not, would say the item was judged."""
    ctx = lane()
    assert [f.item for f in findings(ctx)] == [LANE]
    real, calls = take_apart.measure, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) % 7 == 0:
            raise Unmeasurable("the first part has no thickness there: x")
        return real(a, b)

    monkeypatch.setattr(take_apart, "measure", flaky)
    assert findings(ctx) == []
    assert any(isinstance(x, Unmeasured) and x.endswith(LANE) for x in TakeApart().coverage(ctx))


def test_an_open_part_is_unmeasured_and_not_swept():
    parts = post_on_base()
    ctx = make_ctx({"base": parts["base"], "post": parts["post"][:-2]}, GROUPS)  # a box with a hole
    assert findings(ctx) == []
    line = "take-apart: skipped (open part): kit:Thing post"
    assert line in TakeApart().coverage(ctx)
    assert isinstance(next(c for c in TakeApart().coverage(ctx) if c == line), Unmeasured)
    assert run_gate([TakeApart()], ctx, None).status == "partial"


# --- the 26 ways ------------------------------------------------------------------------------

CASE = "kit:Thing case x core"


def slabs_around(inner, walls):
    """Six slabs around the cavity of half-extents `inner`: `walls` is the thickness on each of
    +x, -x, +y, -y, +z, -z. The slabs reach out past the thickest wall on the other axes, so no
    way out of the cavity misses them."""
    inner, reach = np.array(inner, dtype=float), max(walls)
    out = {}
    for k, (axis, sign) in enumerate([(a, s) for a in range(3) for s in (1.0, -1.0)]):
        lo, hi = -(inner + reach), inner + reach
        lo[axis], hi[axis] = sorted((sign * inner[axis], sign * (inner[axis] + walls[k])))
        out[f"wall{k}"] = box(lo, hi)
    return out


def caged(core=((0, 0, 0), (0.4, 0.4, 0.4)), inner=(0.4, 0.4, 0.4), walls=(1.0,) * 6, extra=None):
    """A core cube walled in on every side, taken apart before its case. A core at the centre has
    no pull. `extra` adds groups (name -> {part: mesh}) built before the core, taken apart after
    the case."""
    case = slabs_around(inner, walls)
    groups = [("core", {"core": centred(*core)}), ("case", case)]
    return taken_apart(groups + list((extra or {}).items()))


def long_cage():
    """A long pin walled in along its length; an anchor far off makes its pull oblique to every
    wall."""
    return caged(core=((0, 0, 0), (0.1, 0.6, 0.1)), inner=(0.2, 0.5, 0.2),
                 extra={"anchor": {"anchor": centred((6, -4, 3), (3, 3, 3))}})


def direction_in(detail: str) -> np.ndarray:
    return np.array([float(x) for x in detail.split(" along (")[1].split(")")[0].split(",")])


@pytest.mark.parametrize("make", [caged, long_cage])
def test_group_boxed_in_on_all_sides_fails_on_two_pieces(make):
    (found,) = [f for f in findings(make()) if f.item.endswith("core")]
    assert found.item == CASE
    assert np.linalg.norm(direction_in(found.detail)) == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("make, item", [(lambda: lane(), LANE),
                                        (lambda: pin_in_plate(0.0), "kit:Thing pin x plate")])
def test_group_freed_by_a_side_direction_passes_on_two_pieces(make, item, monkeypatch):
    """The centre line is blocked, and a way to the side is clear."""
    ctx = make()
    with monkeypatch.context() as only_the_pull:
        only_the_pull.setattr(take_apart, "DEPTH_WAYS", np.empty((0, 3)))
        assert [f.item for f in findings(ctx)] == [item]
    assert findings(ctx) == []
    assert plants_caught(TakeApart(), ctx)


def test_the_finding_names_the_least_deep_way():
    """Every wall is thick, the +x wall least: the core cuts least going out that way."""
    ctx = caged(walls=(0.5, 3.0, 3.0, 3.0, 3.0, 3.0))
    (found,) = findings(ctx)
    assert direction_in(found.detail) == pytest.approx([1.0, 0.0, 0.0], abs=2e-3)


@pytest.mark.parametrize("make", [lane, lambda: pin_in_plate(0.0), two_arm_group,
                                  lambda: lane(("a", "b", "anchor")), long_cage,
                                  lambda: make_ctx(post_on_base(sink=0.05), GROUPS)])
def test_never_stricter_than_the_centre_pull(make, monkeypatch):
    """Every group that comes away along its pull still comes away, so every pair the 26 ways
    report is one the pull alone reports. (A group with no pull is tried only by the 26 ways.)"""
    ctx = make()
    full = {f.item for f in findings(ctx)}
    with monkeypatch.context() as only_the_pull:
        only_the_pull.setattr(take_apart, "DEPTH_WAYS", np.empty((0, 3)))
        assert full <= {f.item for f in findings(ctx)}


def test_cable_does_not_block_its_plugs():
    """A core walled in by six rigid slabs fails. With one slab a cable, the cable can be pushed
    aside: the core comes away, and the cable is left out of the sweep with a plain line."""
    assert [f.item for f in findings(caged())] == [CASE]
    ctx = caged()
    piece = ctx.packs["kit"].pieces["Thing"]
    parts = tuple(dataclasses.replace(p, shape="cable") if p.name == "wall0" else p
                  for p in piece.parts)
    pack = dataclasses.replace(ctx.packs["kit"], pieces={
        "Thing": dataclasses.replace(piece, parts=parts)})
    ctx = dataclasses.replace(ctx, packs={"kit": pack})
    assert findings(ctx) == []
    line = ("take-apart: not applicable (cable part, it bends: it neither moves nor blocks): "
            "kit:Thing wall0")
    assert line in TakeApart().coverage(ctx)
    assert "kit:Thing wall0" not in TakeApart().measured(ctx)
    assert run_gate([TakeApart()], ctx, None).status == "passed"


def test_an_open_cable_is_not_an_unmeasured_part():
    parts = {**post_on_base(), "lead": box((0.3, 0, 0), (0.5, 0.01, 0.01))[:-2]}
    ctx = make_ctx(parts, {**GROUPS, "lead": {"group": "post", "shape": "cable"}})
    assert not [x for x in TakeApart().coverage(ctx) if isinstance(x, Unmeasured)]


def test_single_group_piece_has_no_unmeasured_line():
    """A piece in one group has nothing to take apart, so an open part in it is not
    something take-apart failed to measure."""
    parts = {**post_on_base(), "lid": box((0.3, 0, 0), (0.5, 0.01, 0.01))[:-2]}
    ctx = make_ctx(parts)
    lines = TakeApart().coverage(ctx)
    assert lines == ["take-apart: not applicable (fewer than two swept groups): kit:Thing"]
    assert not any(isinstance(x, Unmeasured) for x in lines)
    assert run_gate([TakeApart()], ctx, None).status == "passed"


def test_the_check_cites_its_principle_and_its_source():
    check = TakeApart()
    assert check.principle.endswith(".") and ". " not in check.principle
    assert "Wilson and Latombe 1994" in check.source and "section 5.3 (p. 384)" in check.source
    assert "UNVERIFIED" not in check.source


def test_the_shortcut_never_changes_a_reading(monkeypatch):
    scenes = [lane(), lane(overlap=CROSS / 2), lane(("anchor", "b", "a")), two_arm_group(),
              guard_past_saddles(), pin_in_plate(seat_over_limit(0.1)),
              pin_in_plate(seat_over_limit(0.1), anchor_y=-6.0), pin_in_plate(0.0),
              make_ctx(post_on_base(sink=0.05), GROUPS), caged(), long_cage()]
    fast = [TakeApart().run(ctx) for ctx in scenes]
    monkeypatch.setattr(_contact, "_all_leave", lambda sides: False)
    assert fast == [TakeApart().run(ctx) for ctx in scenes]


@pytest.mark.parametrize("scene,mover", [(sheet_and_knob, "knob"), (strip_and_post, "post")])
def test_the_plant_boxes_in_the_cheapest_group_not_the_fewest_triangles(scene, mover):
    parts = scene()
    ctx = make_ctx(parts, {name: {"group": name} for name in parts})
    (unit,) = TakeApart().plants(ctx)
    assert unit.item.split(" ")[1] == mover
    assert plants_caught(TakeApart(), ctx)


# --- a sleeve on a faceted pole: the facet band, read through `made_of` -----------------


def ring_on_rod():
    """A 114-sided ring 4 mm thick that fits a 28-sided rod of 20 mm exactly, each its own group:
    the two faceted curves cross by the ring's sagitta all the way round."""
    parts = {"rod": cylinder((0.0, 0.0), 0.01, -0.3, 0.3, sides=28),
             "ring": cylinder((0.0, 0.0), 0.1, -0.002, 0.002, sides=114, hole=0.01)}
    return make_ctx(parts, {"rod": {"group": "rod"}, "ring": {"group": "ring"}})


def unmoved_readings(ctx, monkeypatch):
    """The check's findings, and what `measure` read for each pair with no part moved: a `Cross`,
    or the `Unmeasurable` it raised."""
    seen = []
    real = take_apart.measure

    def spy(a, b):
        unmoved = not a.shift.any() and not b.shift.any()
        try:
            cross = real(a, b)
        except Unmeasurable as e:
            if unmoved:
                seen.append(e)
            raise
        if unmoved:
            seen.append(cross)
        return cross

    monkeypatch.setattr(take_apart, "measure", spy)
    return findings(ctx), seen


def test_a_sleeve_that_fits_its_faceted_pole_is_contact_at_rest_and_comes_off(monkeypatch):
    found, seen = unmoved_readings(ring_on_rod(), monkeypatch)
    assert found == []
    assert seen and all(cross == _contact.Cross(0.0, 0.0, 0.0) for cross in seen)


def test_with_no_crease_angle_the_same_sleeve_is_not_contact_at_rest(monkeypatch):
    # Proof the fixture needs the facet band: with no crease angle `made_of` reads no facets, and
    # the ring's hole is read as sunk into the rod (or as unreadable), never as contact.
    ctx = dataclasses.replace(ring_on_rod(),
                              style=Style(units_per_metre=1.0, page_camera={}, dials={}))
    _, seen = unmoved_readings(ctx, monkeypatch)
    assert seen and not any(cross == _contact.Cross(0.0, 0.0, 0.0) for cross in seen)


# --- a part over the sample cap is sampled for each pair, where the pair can meet ---------------
#
# A sheet 2 mm thin and 1.25 m across, cut in cells 25 mm wide, has whole-surface samples past the
# kit's cap (`Solid.whole` is False), but a part meeting it needs only the samples of the cells
# under that part's box. Group `sheet` is built first, so the other group comes off first.

SHEET = 0.002
RISE = 0.03  # how far the folded sheet's far half stands above its near half
HOLE, HOLE_AT = (17, 17), (0.4375, 0.4375)  # the sheet's cell left out, and that cell's middle
SHEETS = {"flat sheet": 0.0, "folded sheet": RISE}


def sheet(hole=None, rise=0.0, side=50, cell=0.025):
    """A closed sheet `SHEET` thick in y over x and z, outward triangles, in `side` by `side`
    cells `cell` wide (a sheet 1.25 m across at 25 mm) of which `hole` (an (i, j)) is left out and
    walled round. With `rise` its half past z 0.65 stands that much higher, joined by a slope
    between z 0.55 and z 0.65 (a fold: the sheet's middle lies in the material)."""
    edges = np.arange(side + 1) * cell
    cells = {(i, j) for i in range(side) for j in range(side)} - {hole}
    out = []

    def quad(a, b, c, d, away):
        for tri in ((a, b, c), (a, c, d)):
            tri = np.array(tri, dtype=float)
            flip = np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ np.asarray(away, float) < 0
            out.append(tri[::-1] if flip else tri)

    for i, j in cells:
        x0, x1, z0, z1 = edges[i], edges[i + 1], edges[j], edges[j + 1]
        quad((x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1), (0, -1, 0))
        quad((x0, SHEET, z0), (x1, SHEET, z0), (x1, SHEET, z1), (x0, SHEET, z1), (0, 1, 0))
        for di, dj, away, (p, q) in ((0, -1, (0, 0, -1), ((x0, z0), (x1, z0))),
                                     (0, 1, (0, 0, 1), ((x0, z1), (x1, z1))),
                                     (-1, 0, (-1, 0, 0), ((x0, z0), (x0, z1))),
                                     (1, 0, (1, 0, 0), ((x1, z0), (x1, z1)))):
            if (i + di, j + dj) not in cells:
                quad((p[0], 0, p[1]), (q[0], 0, q[1]), (q[0], SHEET, q[1]), (p[0], SHEET, p[1]),
                     away)
    tris = np.array(out)
    tris[..., 1] += rise * np.clip((tris[..., 2] - 0.55) / 0.1, 0.0, 1.0)
    return tris


def sheet_scene(rise, hooked, hole=(HOLE, HOLE_AT)):
    """The sheet and one small group. Unhooked: a block 20 mm across lying on the sheet's far
    half, which lifts off. Hooked: a rivet through the sheet's hole, its heads 0.1 m thick on both
    sides and wider than the hole, which no way takes out (a head is thicker than a share's step,
    so no step passes it through the sheet unseen). `hole` is the cell the rivet stands in and
    that cell's middle."""
    cell, at = hole
    parts, groups = {"sheet": sheet(cell if hooked else None, rise)}, {"sheet": {"group": "sheet"}}
    if hooked:
        parts |= {"shaft": cylinder(at, 0.008, -0.1, 0.1, sides=16),
                  "head_top": cylinder(at, 0.02, SHEET + 0.002, 0.1, sides=16),
                  "head_bottom": cylinder(at, 0.02, -0.1, -0.002, sides=16)}
        groups |= {name: {"group": "rivet"} for name in ("shaft", "head_top", "head_bottom")}
    else:
        y, z = (SHEET + rise, 0.9) if rise else (SHEET, 0.15)
        parts["block"] = box((0.89, y, z - 0.01), (0.91, y + 0.02, z + 0.01))
        groups["block"] = {"group": "block"}
    return parts, groups


@pytest.fixture
def near_calls(monkeypatch):
    """The parts sampled for one pair alone (`_contact._near`), one entry per call."""
    calls, real = [], _contact._near
    monkeypatch.setattr(_contact, "_near", lambda x, y: calls.append((x.name, y.name))
                        or real(x, y))
    return calls


def unmeasured(check, ctx):
    return [line for line in check.coverage(ctx) if isinstance(line, Unmeasured)]


@pytest.mark.usefixtures("centre_line_only")
@pytest.mark.parametrize("rise", SHEETS.values(), ids=SHEETS)
def test_a_part_comes_off_a_sheet_over_the_cap_clear(rise, near_calls):
    parts, groups = sheet_scene(rise, hooked=False)
    assert not _contact.solid_of(parts["sheet"]).whole
    ctx, check = make_ctx(parts, groups), TakeApart()
    assert check.run(ctx) == []
    assert unmeasured(check, ctx) == []
    assert ("sheet", "block") in near_calls  # the sheet was sampled for this pair alone


@pytest.mark.usefixtures("centre_line_only")
@pytest.mark.parametrize("rise", SHEETS.values(), ids=SHEETS)
def test_a_part_hooked_through_a_sheet_over_the_cap_cannot_come_off(rise, near_calls):
    parts, groups = sheet_scene(rise, hooked=True)
    ctx, check = make_ctx(parts, groups), TakeApart()
    (found,) = check.run(ctx)
    assert found.item == "kit:Thing rivet x sheet"
    assert unmeasured(check, ctx) == []
    assert any(name == "sheet" for name, _ in near_calls)


@pytest.mark.usefixtures("centre_line_only")
def test_the_plant_boxes_in_the_small_group_beside_a_sheet_over_the_cap():
    ctx = make_ctx(*sheet_scene(0.0, hooked=False))
    (unit,) = TakeApart().plants(ctx)
    assert unit.item.split(" ")[1] == "block"
    assert plants_caught(TakeApart(), ctx)


@pytest.mark.usefixtures("centre_line_only")
def test_a_whole_sheet_over_the_cap_against_a_second_is_unmeasured_and_named():
    # two sheets 1 m across in cells 0.1 m wide: each is over the cap whole, and so are the
    # triangles of one where it meets the other, because `b` is `a` raised by a quarter of its
    # thickness, so each sheet's box holds all of the other's faces
    one = sheet(side=10, cell=0.1)
    assert not _contact.solid_of(one).whole
    ctx = make_ctx({"a": one, "b": one + np.array([0.0, SHEET / 4, 0.0])},
                   {"a": {"group": "a"}, "b": {"group": "b"}})
    check = TakeApart()
    assert check.run(ctx) == []  # no verdict on a pair that was not tried: not a clear group
    (pair, plant) = unmeasured(check, ctx)
    assert pair.endswith("kit:Thing a x b") and "over the kit's cap" in pair and "at rest" in pair
    # no group's parts can be measured against its cage: no plant, and no stop
    assert "no plant can be measured" in plant and plant.endswith("kit:Thing")
    assert check.plants(ctx) == []
    assert run_gate([check], ctx, None).status == "partial"


def sheet_last(rise, hooked, hole=(HOLE, HOLE_AT)):
    """`sheet_scene` with the sheet built last, so it is the group that moves first."""
    parts, groups = sheet_scene(rise, hooked, hole)
    return ({k: v for k, v in parts.items() if k != "sheet"} | {"sheet": parts["sheet"]},
            {k: v for k, v in groups.items() if k != "sheet"} | {"sheet": groups["sheet"]})


NOTCH = ((0, 0), (0.0125, 0.0125))  # the sheet's corner cell, left out: the rivet is open there


@pytest.mark.usefixtures("centre_line_only")
@pytest.mark.parametrize("hole, free", [(NOTCH, True), ((HOLE, HOLE_AT), False)],
                         ids=["rivet in the sheet's corner notch", "rivet through the sheet"])
def test_a_sheet_over_the_cap_that_moves_is_blocked_only_by_hardware_that_holds_it(
        hole, free, monkeypatch):
    # the sheet is built last and comes off first: it is the part that moves, a shift each share,
    # and its samples are made for each pair at each place it is moved to
    moved, real = [], _contact._near
    monkeypatch.setattr(_contact, "_near", lambda x, y: moved.append(x.name == "sheet"
                                                                       and bool(x.shift.any()))
                        or real(x, y))
    ctx, check = make_ctx(*sheet_last(0.0, True, hole)), TakeApart()
    found = check.run(ctx)
    assert unmeasured(check, ctx) == []
    if free:
        assert found == []
    else:
        assert [f.item for f in found] == ["kit:Thing rivet x sheet"]
        assert any(moved)


def over_the_cap(monkeypatch, *pairs):
    """`take_apart.measure` raises `TooManySamples` for each named part pair once a part has
    moved (the pair at rest reads as before)."""
    real = take_apart.measure
    pairs = [frozenset(pair) for pair in pairs]

    def measure(a, b):
        if a.shift.any() and frozenset((a.name, b.name)) in pairs:
            raise TooManySamples(2e7, 1e-4, 1e7, lead=f"{a.name} in {b.name}'s box ")
        return real(a, b)

    monkeypatch.setattr(take_apart, "measure", measure)


@pytest.mark.usefixtures("centre_line_only")
def test_one_part_pair_over_the_cap_at_a_share_leaves_only_that_pair_unmeasured(monkeypatch):
    ctx, check = lane(), TakeApart()
    assert [f.item for f in check.run(ctx)] == [LANE]
    over_the_cap(monkeypatch, ("a", "b_up"))
    check = TakeApart()
    assert [f.item for f in check.run(ctx)] == [LANE]  # the group's other pair still cuts
    (line,) = unmeasured(check, ctx)
    assert line.endswith("kit:Thing a x b_up") and "at share" in line


@pytest.mark.usefixtures("centre_line_only")
def test_a_way_whose_cutting_pairs_were_not_tried_is_not_clear(monkeypatch):
    ctx = lane()
    over_the_cap(monkeypatch, ("a", "b_up"), ("a", "b_dn"))
    check = TakeApart()
    assert check.run(ctx) == []  # nothing was measured to cut, and nothing says the way is clear
    assert [line.rsplit(": ", 1)[1] for line in unmeasured(check, ctx)] == [
        "kit:Thing a x b_dn", "kit:Thing a x b_up"]


@pytest.mark.usefixtures("centre_line_only")
def test_the_cage_is_tried_as_far_as_the_caged_piece_is_swept(monkeypatch):
    """The cage makes the piece larger, and the plant's sweep moves a group by up to the piece's
    size: the caged one's, so that is how far the cap must be tried."""
    ctx = make_ctx(*sheet_scene(0.0, hooked=False))
    (view,) = pieces.measured_pieces(ctx, TakeApart.kinds)
    lay = take_apart._layout(view, ctx.style.crease_deg)
    moved = []
    monkeypatch.setattr(take_apart, "measurable",
                        lambda part, slab: moved.append(part.corners.mean(axis=0)) or True)
    assert take_apart._caged(lay, "sheet")
    (planted,) = take_apart._unit(ctx, view, lay, "sheet").candidates
    (caged,) = pieces.measured_pieces(planted.ctx, TakeApart.kinds)
    size = take_apart._layout(caged, ctx.style.crease_deg).size
    home = next(s for s, p in zip(lay.solids, lay.parts, strict=True)
                if p.group == "sheet").corners.mean(axis=0)
    assert size > lay.size
    assert np.linalg.norm(np.array(moved) - home, axis=1).max() == pytest.approx(size)


def test_a_group_whose_cage_would_pass_the_cap_is_not_planted_and_the_next_is(monkeypatch):
    ctx = lane()
    (view,) = pieces.measured_pieces(ctx, TakeApart.kinds)
    lay = take_apart._layout(view, ctx.style.crease_deg)
    first = take_apart._plant_group(lay)
    monkeypatch.setattr(take_apart, "_caged", lambda lay, group: group != first)
    assert take_apart._plant_group(lay) not in (None, first)
    monkeypatch.setattr(take_apart, "_caged", lambda lay, group: False)
    assert take_apart._plant_group(lay) is None
    check = TakeApart()
    assert check.plants(ctx) == []
    assert any("no plant can be measured" in line for line in unmeasured(check, ctx))
    assert run_gate([check], ctx, None).status == "partial"  # and no `BlindCheck`


def test_parts_under_the_cap_read_the_same_sampled_whole_or_for_each_pair(monkeypatch):
    scenes = [lane(), lane(overlap=CROSS / 2), pin_in_plate(seat_over_limit(0.1)),
              make_ctx(post_on_base(sink=0.05), GROUPS), caged()]

    def read(ctx):
        check = TakeApart()
        return check.run(ctx), check.coverage(ctx)

    whole = [read(ctx) for ctx in scenes]
    monkeypatch.setattr(_contact.Solid, "samples_in", lambda x, y: _contact._near(x, y))
    assert whole == [read(ctx) for ctx in scenes]


# --- what a sweep costs, and that the cheap reading is the full one -------------------------------


def fine_core():
    """A finely drawn round core walled in on every side: each reading shares thousands of samples
    with a wall of twelve triangles, as a lamp's glass does with the plant's cage."""
    return taken_apart([("core", {"core": 0.35 * blob(48, 96)}),
                        ("case", slabs_around((0.4, 0.4, 0.4), (1.0,) * 6))])


def test_a_sweep_searches_few_of_the_samples_it_shares_and_casts_few_of_their_ways_out(monkeypatch):
    read, searched, cast = [], [], []
    samples_in, closest, exits = _contact.Solid.samples_in, Bvh._closest, geom.exits

    def sampled(x, y):
        points = samples_in(x, y)
        read.append((y, points))
        return points

    monkeypatch.setattr(take_apart, "DEPTH_WAYS", geom.DEPTH_WAYS[::5])  # six ways show the cost
    monkeypatch.setattr(_contact.Solid, "samples_in", sampled)
    monkeypatch.setattr(Bvh, "_closest", lambda tree, p: searched.append(len(p)) or closest(tree, p))
    monkeypatch.setattr(geom, "exits", lambda t, o, d: cast.append(len(o) * len(d)) or exits(t, o, d))
    assert [f.item for f in findings(fine_core())] == [CASE]
    shared = sum(int(y.contains(points).sum()) for y, points in read if len(points))
    assert shared > 20_000  # the scene is one where the work adds up
    # One search for each cell of about 8 samples, and those near the surface or the deepest.
    assert sum(searched) < shared / 2
    # Every sample along every way is 26 rays for each. Most ways lose to a few samples.
    assert sum(cast) < 26 * shared / 3


def in_two_shells():
    """A core walled in by a plain case, with a thin skin close round the case. The skin's walls
    are read at far more points than the case's."""
    skin = {f"skin{k}": t for k, t in enumerate(
        slabs_around((0.8, 0.8, 0.8), (0.1,) * 6).values())}
    return taken_apart([("core", {"core": centred((0, 0, 0), (0.7, 0.7, 0.7))}),
                        ("skin", skin), ("case", slabs_around((0.4, 0.4, 0.4), (0.3,) * 6))])


ORDERS = {"as they are met": lambda lay, met: list(met),
          "last met first": lambda lay, met: list(met)[::-1],
          "dearest first": lambda lay, met: CHEAPEST(lay, met)[::-1]}
CHEAPEST = take_apart._cheapest_first


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
def test_the_order_the_group_pairs_are_tried_in_never_changes_a_reading(monkeypatch, order):
    monkeypatch.setattr(take_apart, "DEPTH_WAYS", geom.DEPTH_WAYS[::6])
    over_the_cap(monkeypatch, ("core", "wall2"), ("core", "wall3"))  # Unmeasured out that way
    scenes = [two_arm_group(), guard_past_saddles(), in_two_shells(), long_cage()]

    def read(ctx):
        check = TakeApart()
        return check.run(ctx), check.coverage(ctx)

    cheapest = [read(ctx) for ctx in scenes]
    assert any(found for found, _ in cheapest)
    assert any(isinstance(line, Unmeasured) for _, lines in cheapest for line in lines)
    monkeypatch.setattr(take_apart, "_cheapest_first", order)
    assert cheapest == [read(ctx) for ctx in scenes]


def every_way_in_full(view, lay, stage, at_rest):
    """What `_leaves` answers, by its definition: every way read to its end, then compared."""
    done = []
    for way in take_apart._ways(lay.toward[lay.order[stage]]):
        reading = take_apart._along(view, lay, stage, way, at_rest)
        while True:
            try:
                next(reading)
            except StopIteration as end:
                done.append(end.value)
                break
    if any(not (w.cuts or w.lost or w.unsampled) for w in done):
        return [], {}
    for w in done:
        if not w.cuts:
            return [], w.lost | w.unsampled
    if not done:
        return [], {}
    best = min(done, key=lambda w: max(depth for depth, _, _ in w.cuts.values()))
    return ([(item, depth, limit, lay.order[stage], first, best.direction)
             for item, (depth, limit, first) in best.cuts.items()], best.lost | best.unsampled)


def uneven_case(seed):
    """A core of any size, off centre in a case whose walls differ, so any way may be the least
    deep, and an anchor that gives it a pull."""
    rng = np.random.default_rng(seed)
    return caged(core=(rng.uniform(-0.1, 0.1, 3), rng.uniform(0.3, 0.7, 3)),
                 walls=tuple(rng.uniform(0.2, 1.0, 6)),
                 extra={"anchor": {"anchor": centred(rng.uniform(4, 7, 3), (3, 3, 3))}})


def test_the_ways_read_side_by_side_answer_as_every_way_read_in_full(monkeypatch):
    monkeypatch.setattr(take_apart, "DEPTH_WAYS", geom.DEPTH_WAYS[::4])
    over_the_cap(monkeypatch, ("core", "wall2"), ("core", "wall3"))
    scenes = [two_arm_group(), guard_past_saddles(), in_two_shells(), long_cage(), lane(),
              *map(uneven_case, range(6))]

    def read(ctx):
        check = TakeApart()
        return check.run(ctx), check.coverage(ctx)

    fast = [read(ctx) for ctx in scenes]
    assert len({direction_in(f.detail).tobytes() for found, _ in fast for f in found}) > 3
    assert any(isinstance(line, Unmeasured) for _, lines in fast for line in lines)
    monkeypatch.setattr(take_apart, "_leaves", every_way_in_full)
    assert fast == [read(ctx) for ctx in scenes]


def test_a_way_the_cheap_pair_settles_never_reads_the_dear_one(monkeypatch):
    real, read = take_apart.measure, []

    def measure(a, b):
        read.append(a.name == "core" and b.name.startswith("skin"))
        return real(a, b)

    def skin_readings():
        read.clear()
        assert CASE in {f.item for f in findings(in_two_shells())}
        return sum(read)

    monkeypatch.setattr(take_apart, "DEPTH_WAYS", geom.DEPTH_WAYS[::3])
    monkeypatch.setattr(take_apart, "measure", measure)
    fewest = skin_readings()
    monkeypatch.setattr(take_apart, "_cheapest_first", ORDERS["dearest first"])
    dearest = skin_readings()
    assert dearest > 0
    assert fewest < dearest / 3, (fewest, dearest)


MESHES = {"plate": plate, "block": block, "blob": lambda: blob(30, 60),
          "box": lambda: box((0, 0, 0), (1, 2, 0.3)),
          "ring": lambda: cylinder((0, 0), 0.3, -0.05, 0.05, sides=60, hole=0.25)}


def turn(rng) -> np.ndarray:
    return np.linalg.qr(rng.normal(size=(3, 3)))[0]


def read_as_each_alone(index, points, within) -> int:
    """`sunk` answers as `inside` and `closest` do on every point. The count on the surface."""
    got, inside = index.sunk(points, within), index.inside(points)
    near = index.closest(points[inside])
    on = near.dist <= within
    assert np.array_equal(got.inside, inside)
    assert float(got.deepest) == near.dist.max(initial=0.0)  # to the last bit
    assert np.array_equal(got.touching, np.flatnonzero(inside)[on])
    assert np.array_equal(got.normal, near.normal[on])
    return int(on.sum())


@pytest.mark.parametrize("name", MESHES)
def test_many_samples_read_together_are_the_same_as_each_read_alone(name):
    rng, tris = np.random.default_rng(3), MESHES[name]()
    lo, size = tris.min(axis=(0, 1)), np.ptp(tris, axis=(0, 1))
    index, met = geom.SurfaceIndex(tris), 0
    for k, other in enumerate((tris, *(make() for make in MESHES.values()))):
        points = geom.surface_samples(other * size.max() / np.ptp(other, axis=(0, 1)).max(),
                                      size.max() / 50)
        points = points @ turn(rng) if k % 2 else points
        points = points - points.min(axis=0) + lo + size * (0.0, 0.1, 0.37)[k % 3]
        for within in (geom.TIE_DISTANCE, size.max() / 50):
            met += read_as_each_alone(index, points, within)
    assert met  # some samples lay on the surface


@pytest.mark.parametrize("row", [0, -1])
def test_a_sample_whose_rays_meet_shared_edges_is_read_alone(row):
    """Two rays of one point leave a cube through the diagonals of its faces, where both triangles
    count, so it alone reads as outside. Neither may it speak for its neighbours nor they for it."""
    h, (first, second) = 0.5, geom.RAYS[:2]
    # The +x face's diagonal is y = z and the +y face's is z = -x. In the plane x = 0, the point
    # whose rays leave through both, from the two equations in its y and z:
    a, b, c, d = first[1] / first[0], first[2] / first[0], second[0] / second[1], second[2] / second[1]
    y = (b - a - c - d) * h / (1 - c - d)
    lone = np.array([0.0, y, y + (a - b) * h])
    index = geom.SurfaceIndex(box((-h, -h, -h), (h, h, h)))
    points = lone + np.random.default_rng(5).uniform(-0.01, 0.01, size=(400, 3))
    points[row] = lone
    assert np.flatnonzero(~index.inside(points)).tolist() == [row % len(points)]
    read_as_each_alone(index, points, geom.TIE_DISTANCE)


def test_the_way_out_is_the_least_of_all_ways_read_in_full():
    rng = np.random.default_rng(4)
    for name, make in MESHES.items():
        tris = make() @ turn(rng)
        index = geom.SurfaceIndex(tris)
        points = rng.uniform(tris.min(axis=(0, 1)), tris.max(axis=(0, 1)), size=(4000, 3))
        points = points[index.inside(points)]
        leaves = rng.random((len(points), 26)) < 0.3
        full = geom.exits(tris, points, geom.DEPTH_WAYS)
        for held, want in ((None, full), (leaves, np.where(leaves, 0.0, full))):
            side = geom.Exit(tris, points, geom.DEPTH_WAYS, held)
            for reach in (1e-3, 10.0):
                assert geom.shortest_exit([side], reach) == pytest.approx(
                    want.max(axis=0).min(), rel=1e-12), name


def _every_ray(tris, origins, dirs):
    """Moller-Trumbore on every pair of a ray and a triangle: what `ray_hits` must answer."""
    a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    p = np.cross(dirs[:, None], e2[None])
    det = np.einsum("nk,rnk->rn", e1, p)
    live = np.abs(det) > 1e-12 * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    inv = 1.0 / np.where(live, det, 1.0)
    s = origins[:, None] - a[None]
    q = np.cross(s, e1[None])
    u, v = np.einsum("rnk,rnk->rn", s, p) * inv, np.einsum("rk,rnk->rn", dirs, q) * inv
    t = np.einsum("nk,rnk->rn", e2, q) * inv
    slack = geom._RAY_EDGE_SLACK
    hit = live & (u >= -slack) & (v >= -slack) & (u + v <= 1 + slack) & (t > geom._RAY_T_MIN)
    return np.where(hit, t, np.inf).min(axis=1)


@pytest.mark.parametrize("name", MESHES)
def test_rays_into_a_part_meet_the_same_triangle_as_when_every_one_is_tested(name):
    """From corners, edges and faces, across, along the axes and along the faces, near the origin
    and far from it: the rays the thickness of a part is read with."""
    rng, tris = np.random.default_rng(6), MESHES[name]()
    for k in range(12):
        mesh = tris @ (turn(rng) if k % 2 else np.eye(3)) + rng.normal(size=3) * (k % 3) * 20
        face = rng.integers(len(mesh), size=40)
        origins = np.einsum("nk,nkj->nj", rng.dirichlet(np.ones(3), 40), mesh[face])
        origins[:10], origins[10:20] = mesh[face[:10], 0], mesh[face[10:20], :2].mean(axis=1)
        dirs = mesh.mean(axis=(0, 1)) - origins + 1e-3 * rng.normal(size=(40, 3))
        dirs[::4] = np.eye(3)[rng.integers(3, size=10)]
        dirs[1::4] = mesh[face[1::4], 1] - mesh[face[1::4], 0]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        assert np.array_equal(geom.ray_hits(mesh, origins, dirs), _every_ray(mesh, origins, dirs))


def test_a_mesh_is_closed_by_the_same_count_of_its_edges_as_before():
    def by_count(tris):
        ids = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
        edges = np.sort(np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1)
        return bool((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())

    answers = []
    for make in (*MESHES.values(), open_plate, lambda: soup(50, 0.2)):
        tris = make()
        for mesh in (tris, tris[:-1], tris[1:], np.concatenate([tris, tris[:1]]),
                     np.concatenate([tris, tris]), np.concatenate([tris, tris[:2]]),
                     np.concatenate([tris, tris + 9.0]), np.concatenate([tris, -tris])):
            answers.append(geom.is_closed(mesh))
            assert answers[-1] == by_count(mesh)
    assert True in answers and False in answers


def test_a_pair_where_it_stands_is_measured_once_in_a_run(monkeypatch):
    """The first share of each way moves nothing, so it repeats the reading at rest, and crossings
    has read the same pairs before. All of them must be one reading."""
    ctx, unmoved = ring_on_rod(), []
    for module in (crossings, take_apart):
        real = module.measure

        def spy(a, b, real=real):
            if not a.shift.any() and not b.shift.any():
                unmoved.append(frozenset((a.name, b.name)))
            return real(a, b)

        monkeypatch.setattr(module, "measure", spy)
    with memo.session():
        crossings.Crossings().run(ctx)
        first = list(unmoved)
        TakeApart().run(ctx)
    assert first and unmoved == first


def test_a_kept_answer_that_could_not_be_read_is_raised_again():
    asked = []

    def read(a, b):
        asked.append((a, b))
        raise Unmeasurable("no thickness there")

    a, b = object(), object()
    with memo.session():
        for pair in ((a, b), (a, b), (b, a)):
            with pytest.raises(Unmeasurable, match="no thickness"):
                _contact.at_rest(read, *pair)
    assert asked == [(a, b), (b, a)]  # the two orders are two answers
