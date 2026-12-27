import dataclasses
import functools
import itertools
import math
import re
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import cloth, gate, geom
from model_kit.core.allow import Allowlist
from model_kit.core.checks import _faces, bearing, pieces
from model_kit.core.checks.bearing import Bearing, depth_in, hull_2d
from model_kit.core.checks.crossings import Crossings
from model_kit.core.checks.detail import Detail
from model_kit.core.checks.floaters import Floaters
from model_kit.core.errors import BlindCheck, ManifestError
from model_kit.core.metagate import Unmeasured, run_gate
from model_kit.core.scene import PieceGeom, load_scene, piece_key
from model_kit.core.sight import Sight
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    ENGAGE_OF_DIAMETER,
)

from ..bodies.humanoid import humanoid_scene
from ..shapes import blob, box, cap, cylinder, prism, wavy_grid
from .bearing_scenes import (
    CLAMP_CONTACT,
    MM,
    PUSHED_PIECES,
    STRADDLE_PIECES,
    SUNK_PIECES,
    TALL_PIECES,
    against_a_faceted_round,
    bevelled_block,
    bolt,
    bolted_plate,
    bolted_post,
    bond,
    creased,
    declare,
    hanging_clamp,
    held_bar,
    lamp_fitter,
    lathe,
    ledge_and_wall,
    noise_of,
    pushed_post,
    rigged,
    shifted,
    sideways,
    stack,
    straddling,
    sunk_post,
    tabletop_on_legs,
    tall_post,
    wedge_on_block,
)
from .piece_scenes import (
    TOUCH,
    make_ctx,
    plants_caught,
    refuses_the_core,
    tried_and_caught,
    with_parts,
)
from .sight_scenes import unviewed, viewed
from .support_scenes import (
    BRIDGES,
    SUPPORT_TOUCH,
    bench_ctx,
    bench_parts,
    frame_ctx,
    pallet_ctx,
    pallet_parts,
    raised,
    shortened,
)

REGRESSIONS = Path(__file__).resolve().parents[1] / "fixtures" / "regressions"
BARS = Path(__file__).resolve().parents[3] / "bars"
THING = "kit:Thing"


def findings(ctx, only=None):
    return Bearing().run(ctx, only=only)


def items(ctx):
    return {f.item: f.detail for f in findings(ctx)}


def lines(ctx):
    return [str(x) for x in Bearing().coverage(ctx)]


def entry(ctx, part: str, rule: str):
    """The check's entry for one rule on one part of `kit:Thing`."""
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    return next(e for e in bearing.measure(ctx, view, {part}) if e.rule == rule)


def mm_in(detail: str, after: str) -> float:
    return float(re.search(rf"{after}\D*?(\d+\.\d+) mm", detail).group(1))


# --- the check, its source and its tolerances ---------------------------------------------------


def test_the_check_is_registered_with_coverage_last_and_measures_assembly_pieces():
    assert gate.CHECKS["bearing"] is Bearing
    assert Bearing.kinds == frozenset({"assembly"})
    assert list(gate.CHECKS)[-1] == "coverage"


def test_it_states_a_principle_and_cites_the_thread_engagement_sources():
    check = Bearing()
    assert "nord-lock.com" in check.source and "ntrs.nasa.gov" in check.source
    assert check.principle.endswith(".")


def test_engagement_is_one_diameter_in_steel():
    assert ENGAGE_OF_DIAMETER == 1.0


def test_the_touch_distance_is_the_pieces_contact_length_the_floaters_distance_too():
    ctx = make_ctx({"slab": box((-0.3, 0.0, -0.3), (0.3, 0.1, 0.3))})
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    assert bearing._Piece(ctx, view).touch == view.contact == pytest.approx(TOUCH)


# --- rule 1: rest or hang -----------------------------------------------------------------------


def test_block_on_block_is_stable():
    ctx = stack()
    assert findings(ctx) == []
    assert run_gate([Bearing()], ctx, None).status == "passed"


def test_tabletop_on_legs_is_stable():
    """Each leg is `on` the top and hangs from its underside; its top face sits wholly under it."""
    ctx = tabletop_on_legs()
    assert findings(ctx) == []
    assert plants_caught(Bearing(), ctx)
    assert not [x for x in lines(ctx) if "rest rule" in x and "not applicable" in x]


def test_overhanging_plate_tips():
    ctx = stack(x=0.35)  # its centre of mass is 0.05 past the slab's edge
    got = items(ctx)
    assert f"{THING} block tips off slab" in got
    assert "centre of mass is outside" in got[f"{THING} block tips off slab"]
    # the same part shifted back is stable
    assert findings(stack(x=0.1)) == []


def test_a_part_inside_its_patch_by_less_than_the_touch_is_stable():
    """The margin is float noise, not a touch (the touch is a contact band, not a statics fact).
    The centre of mass is 15 mm inside the slab's edge, under the 21 mm touch distance: the part
    stands, though it overhangs, which rule 3 reports."""
    got = items(stack(x=0.285))
    assert not [i for i in got if "tips off" in i]
    assert f"{THING} block overhangs slab" in got
    # on the edge itself the centre of mass is not inside
    assert "on the edge of" in items(stack(x=0.3))[f"{THING} block tips off slab"]


def test_a_cap_centred_on_its_own_post_is_stable():
    """A 300 mm cap on a 40 mm post: the post is narrower than two touch distances, and the cap
    still stands, since its centre of mass lies over the post. Moved 30 mm, it is past the edge."""
    parts = {"post": box((-0.02, 0.0, -0.02), (0.02, 0.5, 0.02)),
             "cap": box((-0.15, 0.5, -0.15), (0.15, 0.55, 0.15))}
    ctx = make_ctx(parts, {"cap": {"on": "post"}})
    assert not [i for i in items(ctx) if "tips off" in i]
    assert f"{THING} cap tips off post" in items(shifted(ctx, "cap", (0.03, 0.0, 0.0)))


def test_hanging_clamp_is_stable():
    ctx = hanging_clamp()
    assert findings(ctx) == []
    assert plants_caught(Bearing(), ctx)


def test_a_clamp_hung_off_the_end_of_its_rail_swings():
    got = items(hanging_clamp(x=0.45))
    assert f"{THING} clamp swings off rail" in got


def _flush_board(offset: float):
    """A board on two trestles, flush along one edge with their sides: its far side at z 0.1 plus
    `offset`, where theirs is, so it meets each along one line and its centre of mass lies 150 mm
    past them."""
    parts = {"trestle_l": box((-0.5, 0.0, -0.1), (-0.4, 0.45, 0.1)),
             "trestle_r": box((0.4, 0.0, -0.1), (0.5, 0.45, 0.1)),
             "board": box((-0.6, 0.45, 0.1 + offset), (0.6, 0.5, 0.4))}
    return make_ctx(parts, {"board": {"rests_on": ["trestle_l", "trestle_r"]}})


@pytest.mark.parametrize("offset", [0.0, 1e-12, -1e-12])
def test_a_board_flush_with_its_trestles_edge_tips_whatever_the_rounding(offset):
    """A contact along a line is a support polygon with no width, judged like any other, and a
    rounding step either way does not change it: its normals are not averaged (the trestles' tops
    and sides both touch the line), and a top that looks up bears it."""
    got = items(_flush_board(offset))
    item = f"{THING} board tips off trestle_l, trestle_r"
    assert item in got
    assert mm_in(got[item], "outline") == pytest.approx(150.0, abs=0.01)


def _lying(mesh: np.ndarray) -> np.ndarray:
    """An upright round turned a quarter about x, to lie along z."""
    return np.stack([mesh[..., 0], -mesh[..., 2], mesh[..., 1]], axis=-1)


ROUND_RADIUS = 0.1


def _round_parts() -> dict[str, np.ndarray]:
    """A 0.2 m ball and a 0.2 m cylinder 0.4 m long lying on its side, each faceted at the eye's
    limit at the crowned scenes' view (`cloth.facets`), so `detail` passes them."""
    rings = cloth.facets(ROUND_RADIUS, 180.0, CROWNED_SIGHT)
    around = cloth.ring_sides(ROUND_RADIUS, CROWNED_SIGHT)
    return {"ball": blob(rings, around, 0.0) * ROUND_RADIUS,
            "cylinder": _lying(cylinder((0.0, 0.0), ROUND_RADIUS, -0.2, 0.2, sides=around))}


def round_at_rest(name: str):
    """The round part lying on a slab, its lowest point on the slab's top."""
    mesh = _round_parts()[name]
    slab = box((-0.3, 0.0, -0.3), (0.3, 0.1, 0.3))
    return viewed(make_ctx({"slab": slab, "round": mesh + [0.0, 0.1 - mesh[..., 1].min(), 0.0]},
                           {"round": {"on": "slab", "shape": "lathe"}}), CROWNED_FLOOR)


@pytest.mark.parametrize("name", ["ball", "cylinder", "cushion"])
def test_a_round_part_at_rest_touches_over_an_area_and_stands(name):
    """A ball, a cylinder on its side and a crowned cushion on a flat face touch it within the
    contact length over a patch wider than float noise, so they are judged as a patch, not as a
    line, and stand. Each is cut finely enough that `detail` passes it."""
    ctx, part = (padded_seat(), "cushion") if name == "cushion" else (round_at_rest(name), "round")
    assert Detail().run(ctx) == []
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    piece = bearing._Piece(ctx, view)
    mesh = piece.by_name[part]
    host = piece.host_of(mesh)
    mine, theirs = bearing._contact(piece, mesh, host)
    area, _, corners = bearing.contact_overlap(mesh.tris[mine], host.tris[theirs], piece.touch,
                                               bearing._sink(piece, mesh, host), piece.noise)
    every = corners.reshape(-1, 3)
    extent = float(np.linalg.norm(np.ptp(every[~np.isnan(every).any(axis=1)], axis=0)))
    assert area.sum() > piece.noise * extent
    assert entry(ctx, part, "rest").status == "pass"


def test_a_hanging_part_must_lie_under_its_patch():
    # the clamp's body hangs under the rail, but a heavier weight on it sits far above the rail
    weight = box((-0.05, 1.5, -0.04), (0.05, 2.5, 0.04))
    parts = {"rail": box((-0.4, 0.8, -0.05), (0.4, 0.9, 0.05)),
             "clamp": np.concatenate([box((-0.05, 0.5, -0.04), (0.05, 0.8, 0.04)), weight])}
    got = items(make_ctx(parts, {"clamp": {"on": "rail"}}, hosts=["rail"]))
    assert "above the patch's lowest point" in got[f"{THING} clamp swings off rail"]


@pytest.mark.parametrize("make", [hanging_clamp, tabletop_on_legs])
def test_a_hanging_part_given_a_weight_over_its_host_is_caught_by_its_own_rule(make):
    """The two faults of a hanging part share one item and are two rules. The weight leaves the
    part's contact as it was, so the real part shows the fault, on a clamp and on a table's leg."""
    ctx = make()
    assert findings(ctx) == []
    (unit,) = units_of(ctx, "hangs above")
    (plant,) = unit.candidates
    (found,) = findings(plant.ctx, only=plant.scope)
    assert found.rule == "hangs above" and "above the patch's lowest point" in found.detail
    (slid,) = units_of(ctx, "swings")
    assert slid.item == unit.item
    (found,) = findings(first_caught(slid).ctx, only={slid.item})
    assert found.rule == "swings" and "outline" in found.detail


def test_a_rule_that_judges_no_part_says_why():
    def why(ctx, rule):
        return [u.not_applicable for u in Bearing().plants(ctx) if rule in u.rules]

    assert why(stack(), "swings") == ["no part it judges hangs from its host"]
    assert why(hanging_clamp(), "tips") == ["no part it judges rests on its host"]
    alone = make_ctx({"slab": box((0, 0, 0), (1, 1, 1))})
    assert why(alone, "tips") == why(alone, "sink") == ["no part but a fastener has a host"]
    assert why(alone, "seat") == ["no part has a host"]
    no_crease = dataclasses.replace(stack(), style=dataclasses.replace(stack().style, dials={}))
    assert why(no_crease, "seat") == ["the seat rule can be read on no part"]
    # a reason the coverage gives already is printed once
    verdict = run_gate([Bearing()], sideways(), None)
    said = [x for x in verdict.coverage if "faces neither up nor down as a whole" in x]
    assert len(said) == 1


def test_sideways_patch_not_applicable():
    ctx = sideways()
    assert findings(ctx) == []
    got = lines(ctx)
    assert any("not applicable" in x and "faces neither up nor down as a whole" in x
               and "rest rule" in x and "shelf" in x for x in got)
    assert not any(isinstance(x, Unmeasured) for x in Bearing().coverage(ctx))


def test_a_small_up_facing_ledge_does_not_make_a_sideways_patch_a_rest():
    """The patch is read as a whole. A shelf on a thin ledge and against a wall is held
    mostly by the wall: its patch's area-weighted normal is sideways."""
    ctx = ledge_and_wall()
    assert not [f for f in findings(ctx) if "tips off" in f.item or "swings off" in f.item]
    assert entry(ctx, "shelf", "rest").status == "na"
    assert any("faces neither up nor down as a whole" in x and "shelf" in x for x in lines(ctx))


def test_a_part_held_between_facing_surfaces_is_not_judged_by_gravity():
    # one frame part with a floor and a ceiling (two shells); the block sits between them
    frame = np.concatenate([box((-0.3, 0.0, -0.3), (0.3, 0.1, 0.3)),
                            box((-0.3, 0.4, -0.3), (0.3, 0.5, 0.3))])
    parts = {"frame": frame, "block": box((0.25, 0.1, -0.1), (0.45, 0.4, 0.1))}
    ctx = make_ctx(parts, {"block": {"on": "frame"}})
    assert not [f for f in findings(ctx) if "tips off" in f.item or "swings off" in f.item]
    assert any("faces neither up nor down as a whole" in x and "block" in x for x in lines(ctx))
    assert any("held between surfaces" in x and "block" in x and "seat rule" in x
               for x in lines(ctx))


def test_a_narrow_patch_holds_a_part_centred_on_it_and_loses_one_off_it():
    """There is no minimum patch size: a 10 mm strip under a centred cap holds it (no rule in
    the rule or its source sets one); a cap whose centre is past the strip's edge tips."""
    parts = {"strip": box((-0.005, 0.0, -0.005), (0.005, 0.1, 0.005)),
             "cap": box((-0.1, 0.1, -0.1), (0.1, 0.2, 0.1))}
    ctx = make_ctx(parts, {"cap": {"on": "strip"}})
    assert not [f for f in findings(ctx) if "tips off" in f.item]
    assert f"{THING} cap tips off strip" in items(shifted(ctx, "cap", (0.02, 0.0, 0.0)))


def test_a_part_with_no_contact_with_its_host_is_for_floaters():
    parts = {"slab": box((-0.3, 0.0, -0.3), (0.3, 0.1, 0.3)),
             "block": box((-0.1, 0.5, -0.1), (0.1, 0.7, 0.1))}
    ctx = make_ctx(parts, {"block": {"on": "slab"}})
    assert findings(ctx) == []
    assert any("no face of it bears on its host" in x for x in lines(ctx))


def test_a_part_that_is_not_a_closed_solid_has_no_seat_thickness_and_is_unmeasured():
    parts = {"slab": box((-0.3, 0.0, -0.3), (0.3, 0.1, 0.3)),
             "block": box((-0.1, 0.1, -0.1), (0.1, 0.3, 0.1))[:-2]}  # one end face missing
    ctx = make_ctx(parts, {"block": {"on": "slab"}})
    assert findings(ctx) == []
    assert any(isinstance(x, Unmeasured) and "no seat thickness" in x
               for x in Bearing().coverage(ctx))


# --- rule 1 on crowned parts: a box cushion on a seat base, a knife-edge pillow on the cushion ---

# A padded seat cut by the cloth makers, at the sizes the cloth fixture reads loosely from a
# lounge armchair (`test/fixtures/cloth/cloth_build.py`): a 0.56 m box cushion domed 15 mm on
# top and 12 mm under, on a 0.68 m wide seat base 0.30 m high, and a 0.40 m knife-edge pillow
# 0.12 m thick. Seen from that fixture's nearest view, 1.08 m: one arcminute there is the
# contact length, about 0.3 mm, so the crowns touch over small patches, as they do in the scene.
CROWNED_FLOOR = 1.08 * math.tan(math.radians(1.0 / 60.0))
CROWNED_SIGHT = Sight(CROWNED_FLOOR, 35.0)
SEAT_BASE = box((-0.34, 0.0, -0.36), (0.34, 0.30, 0.36))
SEAT_TOP = 0.30


@functools.cache
def _cushion_mesh() -> np.ndarray:
    """The cushion in its maker's frame: its footprint centred on the origin, y 0 at its lowest."""
    return cloth.box_cushion(0.56, 0.56, 0.10, corner=0.04, crown=0.015, crown_bottom=0.012,
                             pinch=0.008, sight=CROWNED_SIGHT).body.tris()


@functools.cache
def _pillow_mesh() -> np.ndarray:
    """The pillow in its maker's frame: centred on the origin, its seam in y 0."""
    return cloth.knife_pillow(0.40, 0.40, 0.12, waist=0.02, corner=0.025,
                              sight=CROWNED_SIGHT).body.tris()


def _lowered_onto(part: np.ndarray, host: np.ndarray) -> np.ndarray:
    """The part moved straight down until it touches the host: the least vertical gap, read along
    the vertical lines through the vertices of each (the test's own reading, not the check's)."""
    pv, hv = np.unique(part.reshape(-1, 3), axis=0), np.unique(host.reshape(-1, 3), axis=0)
    high = float(max(pv[:, 1].max(), hv[:, 1].max())) + 1.0
    low = float(min(pv[:, 1].min(), hv[:, 1].min())) - 1.0
    down = np.array([[0.0, -1.0, 0.0]])
    under = high - geom.exits(host, pv * [1.0, 0.0, 1.0] + [0.0, high, 0.0], down)[:, 0]
    over = low + geom.exits(part, hv * [1.0, 0.0, 1.0] + [0.0, low, 0.0], -down)[:, 0]
    gap = np.concatenate([pv[:, 1] - under, over - hv[:, 1]])
    return part - [0.0, float(gap[np.isfinite(gap)].min()), 0.0]


def padded_seat(*, cushion_x: float = 0.0, pillow_x: float | None = None):
    """The seat base with the cushion lying on it, its centre `cushion_x` along x, and with
    `pillow_x` the pillow lying on the cushion, its centre that far along x from the cushion's,
    lowered until it touches."""
    cushion = _cushion_mesh() + [cushion_x, SEAT_TOP, 0.0]
    parts = {"base": SEAT_BASE, "cushion": cushion}
    specs = {"cushion": {"on": "base"}}
    if pillow_x is not None:
        parts["pillow"] = _lowered_onto(_pillow_mesh() + [cushion_x + pillow_x, 1.0, 0.0],
                                        cushion)
        specs["pillow"] = {"on": "cushion"}
    return viewed(make_ctx(parts, specs), CROWNED_FLOOR)


def test_a_crowned_cushion_half_off_its_base_tips():
    """Its centre of mass 1 mm past the base's edge: the patch is the cushion's bottom where it
    lies on the base's top, cut at that edge, and the base's side, which only the cushion's
    rounded seam reaches past the edge, weighs nothing."""
    got = items(padded_seat(cushion_x=0.34 + 0.001))
    assert f"{THING} cushion tips off base" in got
    assert mm_in(got[f"{THING} cushion tips off base"], "outline") == pytest.approx(1.0, abs=0.01)
    assert not [i for i in items(padded_seat(cushion_x=0.34 - 0.001)) if "tips off" in i]


def test_a_crowned_pillow_centred_on_a_crowned_cushion_stands():
    ctx = padded_seat(pillow_x=0.0)
    assert entry(ctx, "pillow", "rest").status == "pass"
    assert entry(ctx, "cushion", "rest").status == "pass"


def test_a_crowned_pillow_off_centre_on_a_crowned_cushion_tips():
    """Lowered onto the cushion with its centre over the cushion's seam, the pillow touches the
    cushion's crown inside the seam, where the crown is higher, and its centre of mass lies past
    that patch."""
    ctx = padded_seat(pillow_x=0.28)
    assert entry(ctx, "pillow", "rest").status == "fail"
    assert f"{THING} pillow tips off cushion" in items(ctx)


@pytest.mark.parametrize(("x", "tips"), [(0.3 - 0.001, False), (0.3 + 0.001, True)])
def test_a_flat_block_tips_at_the_slabs_edge_to_the_millimetre(x, tips):
    """The patch is the exact overlap of the block's foot and the slab's top: it ends at the
    slab's edge, so a centre of mass 1 mm inside it stands and 1 mm outside it tips."""
    assert (f"{THING} block tips off slab" in items(stack(x=x))) is tips


@pytest.mark.parametrize("scene", ["cushion on its base", "pillow on the cushion"])
def test_a_crowned_parts_rest_plant_slides_settles_and_is_caught(scene):
    """The plant slides the part past its host's own extent and lowers it until it touches
    again: a crowned part on a flat or a crowned host then has its centre of mass off its patch."""
    ctx = padded_seat() if scene == "cushion on its base" else padded_seat(pillow_x=0.0)
    part, host = ("cushion", "base") if scene == "cushion on its base" else ("pillow", "cushion")
    (unit,) = units_of(ctx, "tips")
    assert unit.item == f"{THING} {part} tips off {host}"
    assert first_caught(unit) is not None
    assert run_gate([Bearing()], ctx, None).status == "passed"  # no BlindCheck


def _bears(ctx) -> bool:
    """Some face of the post bears on the base (the rest rule judges it, or finds it stable)."""
    return not any("no face of it bears on its host" in x for x in lines(ctx))


@pytest.mark.parametrize("piece", SUNK_PIECES)
def test_sunk_just_under_half_thinner_keeps_bearing_contact_on_two_pieces(piece):
    """The slack is the depth crossings fails at, so a part crossings accepts keeps its contact."""
    assert _bears(sunk_post(piece, 0.96))
    assert findings(sunk_post(piece, 0.96)) == []
    assert not _bears(sunk_post(piece, 1.04))  # past it the faces no longer bear: floaters' part


def test_the_sink_is_read_once_per_part_host_pair(monkeypatch):
    seen = []
    real = geom.thinner_thickness
    monkeypatch.setattr(geom, "thinner_thickness",
                        lambda a, b, point: seen.append(point) or real(a, b, point))
    ctx = tabletop_on_legs()  # four legs, each on the top
    lines(ctx)
    assert len(seen) == 4


def test_a_seat_with_no_readable_thickness_is_unmeasured_and_the_run_goes_on(monkeypatch):
    ctx = sunk_post("square post on a thin base", 0.5)

    def unreadable(tris, point):
        raise ValueError("local_thickness: no ray hit an opposite surface")

    assert findings(ctx) == [] and not any(isinstance(x, Unmeasured) for x in lines(ctx))
    monkeypatch.setattr(geom, "local_thickness", unreadable)
    assert findings(ctx) == []  # no number, and no exit 2
    got = [x for x in Bearing().coverage(ctx) if isinstance(x, Unmeasured)]
    assert {("; rest rule)" in x, "; seat rule)" in x, "; sink rule)" in x) for x in got} == {
        (True, False, False), (False, True, False), (False, False, True)}
    assert all("no seat thickness" in x and "kit:Thing post" in x for x in got)
    assert run_gate([Bearing()], ctx, None).status == "partial"


def _ramp(x0: float, top: float) -> np.ndarray:
    """A ramp face at the host's edge x0, leaning 60 degrees from the host's top face and facing
    up: two triangles of the slope, wound to face up."""
    run, drop = 0.03, 0.03 * np.tan(np.radians(60))
    far = x0 + run, top - drop
    tris = np.array([[(x0, top, -0.05), (*far, -0.05), (x0, top, 0.05)],
                     [(x0, top, 0.05), (*far, -0.05), (*far, 0.05)]])
    return tris if np.cross(tris[0, 1] - tris[0, 0], tris[0, 2] - tris[0, 0])[1] > 0 \
        else tris[:, ::-1]


@pytest.mark.parametrize("guest", ["square block", "round pin"])
def test_a_part_sitting_flat_takes_its_plane_from_its_seat_not_from_a_slanted_host_face(guest):
    """A guest seated flush on a host's top face, with a slanted host face (a ramp at the host's
    edge) forced into the patch, as the slack can let one in. The seat corners lie in one plane, so
    that plane is the contact plane and the ramp does not tilt it."""
    host = box((-0.1, 0.0, -0.1), (0.1, 0.02, 0.1))
    mesh = {"square block": box((-0.03, 0.02, -0.03), (0.03, 0.03, 0.03)),
            "round pin": cylinder((0.0, 0.0), 0.03, 0.02, 0.03, sides=16)}[guest]

    def piece_of(plate):
        ctx = make_ctx({"host": plate, "guest": mesh}, {"guest": {"on": "host"}})
        piece = bearing._Piece(ctx, next(pieces.measured_pieces(ctx, {"assembly"})))
        return piece, piece.by_name["guest"], piece.by_name["host"]

    closed, part, plate = piece_of(host)  # the contact is read on the closed host alone
    seat_faces, _ = bearing._contact(closed, part, plate)
    ramped = np.concatenate([host, _ramp(0.09, 0.02)])  # then the ramp joins the host
    piece, part, plate = piece_of(ramped)
    piece.sinks.update(closed.sinks)  # its thickness, read on the closed host
    got = bearing._seat_plan(piece, part, plate, seat_faces)
    assert got.status == "ready"
    assert np.allclose(got.plan["normal"], [0.0, -1.0, 0.0], atol=1e-6)  # into the host, untilted
    assert bearing._seat(piece, part, got).status == "pass"


def _inside(p, a, b, c) -> bool:
    cross = [(q[0] - r[0]) * (p[1] - r[1]) - (q[1] - r[1]) * (p[0] - r[0])
             for q, r in ((b, a), (c, b), (a, c))]
    return all(x > 0 for x in cross)


def stepped_slab(xs, heights, z0=-0.1, z1=0.1) -> np.ndarray:
    """A closed slab on y = 0, 200 mm across (z0 to z1), whose top is a step at each x in
    `xs[1:-1]`: column i runs from xs[i] to xs[i + 1] at height heights[i]. It is the prism of its
    side profile (counter-clockwise, ear-clipped for the two caps), so every edge is shared."""
    prof = [(xs[0], 0.0), (xs[-1], 0.0)]
    for i in reversed(range(len(heights))):
        prof += [(xs[i + 1], heights[i]), (xs[i], heights[i])]
    pts = np.array(prof, dtype=float)
    out, n = [], len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        out += [[(*a, z0), (*b, z0), (*b, z1)], [(*a, z0), (*b, z1), (*a, z1)]]
    idx = list(range(n))
    while len(idx) > 3:
        for k in range(len(idx)):
            i, j, m = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts[i], pts[j], pts[m]
            turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if turn <= 0 or any(_inside(pts[t], a, b, c) for t in idx if t not in (i, j, m)):
                continue
            out += [[(*a, z1), (*b, z1), (*c, z1)], [(*a, z0), (*c, z0), (*b, z0)]]
            idx.pop(k)
            break
    a, b, c = (pts[i] for i in idx)
    out += [[(*a, z1), (*b, z1), (*c, z1)], [(*a, z0), (*c, z0), (*b, z0)]]
    return np.array(out, dtype=float)


def _pocket(side: float) -> np.ndarray:
    """A slab 60 mm high with a floor at 20 mm, 220 mm long between two end walls: the wall at
    x = 0.1 (`side` 1) or x = -0.1 (`side` -1) and the other 20 mm further out."""
    if side > 0:
        return stepped_slab([-0.2, -0.12, 0.1, 0.2], [0.06, 0.02, 0.06])
    return stepped_slab([-0.2, -0.1, 0.12, 0.2], [0.06, 0.02, 0.06])


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_block_in_a_pocket_is_seated_on_the_floor_and_not_the_end_wall(side):
    """A block lies 0.5 mm over a pocket's floor (its large bearing face) with its end against one
    end wall. Its corners nearest the host are those of the end face: a plane at 90 degrees to the
    patch's mean normal, a side contact, which does not stand in for the seat. The seat is the
    floor, and the block does not overhang it."""
    lo, hi = sorted((0.1 * side, 0.1 * side - 0.2 * side))
    ctx = make_ctx({"pocket": _pocket(side), "block": box((lo, 0.0205, -0.03), (hi, 0.0405, 0.03))},
                   {"block": {"on": "pocket"}})
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    piece = bearing._Piece(ctx, view)
    part, host = piece.by_name["block"], piece.by_name["pocket"]
    seat_faces, _ = bearing._contact(piece, part, host)
    corners = bearing._seat_corners_plane(piece, part.tris[seat_faces], host, np.array([-side, 0, 0]))
    assert corners is not None  # the end face alone is flat: the rule would take it,
    assert np.allclose(np.abs(corners), [1.0, 0.0, 0.0])
    got = entry(ctx, "block", "seat")
    assert got.status == "pass"  # but it disagrees with the patch, which is the floor
    assert np.allclose(np.abs(got.plan["normal"]), [0.0, 1.0, 0.0], atol=0.05)


def test_a_seat_that_is_not_flat_leaves_the_plane_to_the_host_patch():
    """A tube lying on a plane touches along a line: its nearest corners do not span a plane."""
    tube = cylinder((0.0, 0.0), 0.01, 0.0, 0.2, sides=16)[..., [0, 2, 1]][:, ::-1]
    plate = box((-0.1, -0.01, -0.1), (0.1, 0.0, 0.3))
    ctx = make_ctx({"plate": plate, "tube": tube + np.array([0.0, 0.01, 0.0])},
                   {"tube": {"on": "plate"}})
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    piece = bearing._Piece(ctx, view)
    part, host = piece.by_name["tube"], piece.by_name["plate"]
    seat_faces, _ = bearing._contact(piece, part, host)
    down = np.array([0.0, -1.0, 0.0])
    assert bearing._seat_corners_plane(piece, part.tris[seat_faces], host, down) is None


def test_the_corner_plane_is_a_sound_test_of_flatness_and_of_a_line():
    """Three corners always span a plane, so three are not enough; four on a line span none; four
    in a plane do, and a fifth off it spoils it."""
    plate = box((-1.0, -0.01, -1.0), (1.0, 0.0, 1.0))
    ctx = make_ctx({"plate": plate, "p": box((0.0, 0.0, 0.0), (0.01, 0.01, 0.01))},
                   {"p": {"on": "plate"}})
    piece = bearing._Piece(ctx, next(pieces.measured_pieces(ctx, {"assembly"})))
    host, up = piece.by_name["plate"], np.array([0.0, 1.0, 0.0])

    def plane(*corners):
        tri = np.array([[corners[i], corners[(i + 1) % len(corners)], corners[0]]
                        for i in range(len(corners))], dtype=float)
        return bearing._seat_corners_plane(piece, tri, host, -up)

    flat = [(0, 0, 0), (0.01, 0, 0), (0, 0, 0.01), (0.01, 0, 0.01)]
    assert np.allclose(np.abs(plane(*flat)), up)
    assert plane(*flat[:3]) is None  # three always span a plane
    assert plane((0, 0, 0), (0.01, 0, 0), (0.02, 0, 0), (0.03, 0, 0)) is None  # on a line
    assert plane(*flat, (1.0, -0.005, 0.005)) is None  # a fifth, as near the host, off the plane


def test_a_rest_with_no_centre_of_mass_is_unmeasured(monkeypatch):
    """The rest rule's own `no centre of mass` path (a part whose weight cannot be found), which a
    part with no thickness no longer reaches."""
    def refuse(tris):
        raise ValueError("the centre of mass needs a closed mesh")

    monkeypatch.setattr(geom, "centre_of_mass", refuse)
    got = [x for x in lines(stack()) if "rest rule" in x and "skipped" in x]
    assert got and all("no centre of mass" in x for x in got)
    assert any(isinstance(x, Unmeasured) for x in Bearing().coverage(stack()))
    assert run_gate([Bearing()], stack(), None).status == "partial"


def test_a_shank_reads_at_its_circumradius_not_its_apothem():
    """A faceted round shank of N sides stands for a round bolt through its corners: the wall
    radius is the corner distance, `radius`, and not the face distance, `radius cos(pi/N)`."""
    radius, sides = 0.005, 8
    shank = cylinder((0.0, 0.0), radius, 0.0, 0.1, sides=sides)
    got = bearing._wall_radius(shank, np.array([0.0, 0.05, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert got == pytest.approx(radius, rel=1e-9)
    assert got > radius * np.cos(np.pi / sides) * 1.05


def test_hull_and_depth():
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.5, 0.0]], dtype=float)
    hull = hull_2d(corners)
    assert len(hull) == 4
    assert depth_in(hull, np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert depth_in(hull, np.array([1.2, 0.5])) == pytest.approx(-0.2)
    line = hull_2d(np.array([[0, 0], [1, 1], [2, 2]], dtype=float))
    assert depth_in(line, np.array([1.0, 1.0])) == 0.0  # a line holds nothing: on it, not inside
    assert depth_in(line, np.array([3.0, 2.0])) == pytest.approx(-1.0)  # past its end
    assert depth_in(line, np.array([0.0, 2.0])) == pytest.approx(-math.sqrt(2.0))  # beside it
    assert depth_in(hull_2d(np.array([[1, 1]], dtype=float)),
                    np.array([4.0, 5.0])) == pytest.approx(-5.0)


# --- rule 2: fastener engagement ----------------------------------------------------------------


def test_fastener_shank_not_head():
    """The head is 30 mm wide but the shank 10: engaged 12 mm, the bolt holds. Had the head set
    the diameter, 12 mm would be short of 30."""
    ctx = bolted_post(sunk=0.012)
    assert findings(ctx) == []
    plan = entry(ctx, "bolt", "fastener").plan
    assert plan["need"] == pytest.approx(ENGAGE_OF_DIAMETER * 0.01, rel=1e-6)
    assert plan["engaged"] == pytest.approx(0.012, abs=0.037 / bearing.ENGAGE_SAMPLES)
    assert np.allclose(np.abs(plan["axis"]), [0, 1, 0])


def test_fastener_in_air_fails():
    ctx = bolted_post(sunk=0.006)  # 6 mm in, and 10 mm wide
    got = items(ctx)
    (item,) = got
    assert re.fullmatch(rf"{THING} bolt engages post [56]\.\d mm", item)  # read to 0.5 mm
    assert "shank diameter is 10.00 mm, so it needs 10.00 mm" in got[item]
    # lifted clear of the post: no engagement at all
    away = items(shifted(ctx, "bolt", (0.0, 0.2, 0.0)))
    assert any(i.startswith(f"{THING} bolt engages post 0.0 mm") for i in away)


def test_a_bolt_sunk_one_diameter_holds_and_half_a_diameter_does_not():
    assert findings(bolted_post(sunk=0.0105)) == []
    assert findings(bolted_post(sunk=0.0095)) != []


def test_a_head_only_disc_is_read_along_its_short_axis():
    disc = box((-0.02, 0.4, -0.02), (0.02, 0.405, 0.02))  # 40 mm across, 5 mm high, on the post
    parts = {"post": box((-0.1, 0.0, -0.1), (0.1, 0.4, 0.1)), "screw": disc}
    ctx = make_ctx(parts, {"screw": {"on": "post", "fastener": True}}, hosts=["post"])
    (item,) = items(ctx)
    assert item.startswith(f"{THING} screw engages post 0.0 mm")


def holed_plank(xs, zs):
    """A plank 50 mm thick with a through hole in the middle cell of the grid `xs` x `zs`: a
    closed mesh, as the top and bottom faces of the eight cells round the hole and the walls
    between a cell and the outside or the hole. The bearing check reads a host's thickness, which
    an open mesh does not have."""
    cells = {(i, j) for i in range(3) for j in range(3)} - {(1, 1)}
    out = []

    def quad(a, b, c, d, away):
        for tri in ((a, b, c), (a, c, d)):
            t = np.array(tri, dtype=float)
            out.append(t[::-1] if np.cross(t[1] - t[0], t[2] - t[0]) @ away < 0 else t)

    for i, j in cells:
        x0, x1, z0, z1 = xs[i], xs[i + 1], zs[j], zs[j + 1]
        quad((x0, 0.05, z0), (x1, 0.05, z0), (x1, 0.05, z1), (x0, 0.05, z1), np.array([0, 1.0, 0]))
        quad((x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1), np.array([0, -1.0, 0]))
        for di, dj, a, b in ((-1, 0, (x0, z0), (x0, z1)), (1, 0, (x1, z0), (x1, z1)),
                             (0, -1, (x0, z0), (x1, z0)), (0, 1, (x0, z1), (x1, z1))):
            if (i + di, j + dj) not in cells:
                quad((a[0], 0.0, a[1]), (b[0], 0.0, b[1]), (b[0], 0.05, b[1]),
                     (a[0], 0.05, a[1]), np.array([di, 0.0, dj]))
    return np.array(out)


def bored_plank():
    """A plank with a 20 mm square bore through it."""
    return holed_plank([-0.2, -0.01, 0.01, 0.2], [-0.2, -0.01, 0.01, 0.2])


def slotted_plank():
    """A plank with a 200 mm by 40 mm slot through it."""
    return holed_plank([-0.2, -0.1, 0.1, 0.2], [-0.2, -0.02, 0.02, 0.2])


def test_a_shank_in_a_bore_the_host_closes_round_it_is_engaged():
    """`geom.inside` reads the bore as empty; the rays that leave the axis meet the bore wall."""
    shaft = box((-0.009, 0.0, -0.009), (0.009, 0.1, 0.009))  # 18 mm square, 50 mm in the bore
    ctx = make_ctx({"plank": bored_plank(), "bolt": shaft},
                   {"bolt": {"on": "plank", "fastener": True}}, hosts=["plank"])
    assert not geom.inside(bored_plank(), np.array([[0.0, 0.025, 0.0]]))[0]
    got = entry(ctx, "bolt", "fastener")
    assert got.status == "pass" and got.plan["engaged"] == pytest.approx(0.05, abs=0.002)
    # pulled up until 10 mm are left in the bore, short of its own 18 mm
    out = shifted(ctx, "bolt", (0.0, 0.04, 0.0))
    assert [f.item for f in findings(out) if "engages" in f.item] == [
        f"{THING} bolt engages plank 9.4 mm"]  # 10 mm, read to 0.6 mm


def test_a_fastener_with_no_host_is_unmeasured():
    parts = {"post": box((-0.1, 0.0, -0.1), (0.1, 0.4, 0.1)), "bolt": bolt(sunk=0.02)}
    ctx = make_ctx(parts, {"bolt": {"fastener": True}}, hosts=["post", "bolt"])
    assert findings(ctx) == []
    assert any(isinstance(x, Unmeasured) and "fastener with no host" in x and "bolt" in x
               for x in Bearing().coverage(ctx))
    assert run_gate([Bearing()], ctx, None).status == "partial"


def test_a_bolt_loose_in_a_cavity_is_not_engaged_by_far_walls():
    """A 10 mm bolt floating 50 mm over the floor of a cup, 145 mm from its walls. Rays that
    ran out to the walls read it as engaged 100 mm; a ray counts only within the wall radius plus
    the touch distance of the axis."""
    cup = np.concatenate([
        box((-0.15, 0.0, -0.15), (0.15, 0.01, 0.15)),  # floor
        box((-0.15, 0.01, -0.15), (-0.14, 0.2, 0.15)), box((0.14, 0.01, -0.15), (0.15, 0.2, 0.15)),
        box((-0.14, 0.01, -0.15), (0.14, 0.2, -0.14)), box((-0.14, 0.01, 0.14), (0.14, 0.2, 0.15))])
    shaft = box((-0.005, 0.06, -0.005), (0.005, 0.16, 0.005))
    ctx = make_ctx({"cup": cup, "bolt": shaft}, {"bolt": {"on": "cup", "fastener": True}},
                   hosts=["cup"])
    (item,) = [i for i in items(ctx) if "engages" in i]
    assert item.startswith(f"{THING} bolt engages cup 0.0 mm")


# --- rule 3: full-face seating ------------------------------------------------------------------


def seated(overhang: float):
    """A bracket and a plate on it, the plate sticking out past the bracket's end by `overhang`."""
    parts = {"bracket": box((-0.2, 0.0, -0.2), (0.2, 0.1, 0.2)),
             "plate": box((0.2 - 0.3 + overhang, 0.1, -0.1), (0.2 + overhang, 0.12, 0.1))}
    return make_ctx(parts, {"plate": {"on": "bracket"}})


def test_a_plate_wholly_over_its_host_is_seated():
    assert findings(seated(0.0)) == []


def test_saddle_overhang_fails_rule_3():
    """2.8 mm is the overhang of a guitar's saddle, and it is under the touch distance: the rule measures
    area past the edge, so only float noise is let go."""
    got = items(seated(0.0028))
    assert list(got) == [f"{THING} plate overhangs bracket"]
    assert mm_in(got[f"{THING} plate overhangs bracket"], "reaches") == pytest.approx(2.8, abs=0.01)


def test_the_overhang_tolerance_is_float_noise_and_no_more():
    ctx = seated(0.0)
    assert findings(shifted(ctx, "plate", (noise_of(ctx) / 2, 0, 0))) == []
    assert findings(shifted(ctx, "plate", (noise_of(ctx) * 4, 0, 0))) != []


def test_only_the_seat_in_contact_is_counted():
    """A metre-long bar sheared up off its block touches it at the low end only. Counting
    the whole triangles of its under face would read the climb past the block's edge as an
    overhang; reading the seat only where it lies at the level of the block's top (to the contact
    length) finds none."""
    assert not [i for i in items(wedge_on_block()) if "overhangs" in i]


def test_a_cable_spanning_its_host_is_a_finding_of_the_size_in_contact():
    """A long thin part laid across a short host overhangs it at both ends. The size reported is
    what lies within touch, never the length of the triangles that happen to span it."""
    parts = {"nut": box((-0.01, 0.0, -0.05), (0.01, 0.03, 0.05)),
             "string": box((-0.5, 0.03, -0.001), (0.5, 0.032, 0.001))}
    got = items(make_ctx(parts, {"string": {"on": "nut", "shape": "cable"}}))
    assert mm_in(got[f"{THING} string overhangs nut"], "reaches") < 2 * TOUCH * 1000


def test_a_head_over_its_own_hole_is_seated():
    """The host's outline holds its holes. A washer over a bore, and a plate across a slot,
    are wholly over the host."""
    plank = bored_plank()
    washer = box((-0.03, 0.05, -0.03), (0.03, 0.06, 0.03))
    assert not [i for i in items(make_ctx({"plank": plank, "washer": washer},
                                          {"washer": {"on": "plank"}})) if "overhangs" in i]
    slotted = slotted_plank()  # a 200 mm slot
    bridge = box((-0.15, 0.05, -0.1), (0.15, 0.06, 0.1))
    slot_ctx = make_ctx({"plank": slotted, "plate": bridge}, {"plate": {"on": "plank"}})
    assert not [i for i in items(slot_ctx) if "overhangs" in i]
    assert entry(slot_ctx, "plate", "seat").status == "pass"  # judged, not skipped as unmeasured
    # a washer that does hang past the plank's edge still overhangs
    edge = box((0.15, 0.05, -0.03), (0.25, 0.06, 0.03))
    assert f"{THING} washer overhangs plank" in items(
        make_ctx({"plank": plank, "washer": edge}, {"washer": {"on": "plank"}}))


def test_a_tabletop_is_not_an_overhang_when_the_legs_are_on_it():
    """Reversed, with the top `on` one leg, it overhangs that leg's face and tips."""
    parts = {"top": box((-0.5, 0.7, -0.3), (0.5, 0.75, 0.3)),
             "leg": box((0.425, 0.0, 0.225), (0.475, 0.7, 0.275))}
    got = items(make_ctx(parts, {"top": {"on": "leg"}}))
    assert f"{THING} top overhangs leg" in got and f"{THING} top tips off leg" in got
    assert findings(make_ctx(parts, {"leg": {"on": "top"}})) == []


# --- rule 4: a retainer touches -----------------------------------------------------------------


def test_a_retainer_that_touches_what_it_retains_passes():
    assert findings(held_bar()) == []


def test_floating_retainer_fails_rule_4():
    ctx = held_bar(lift=CALIBRATION_FAIL * TOUCH)
    got = items(ctx)
    assert f"{THING} clip off post" in got
    assert "from post, which it retains" in got[f"{THING} clip off post"]


def test_retainer_contact_is_float_noise_and_no_more():
    """Real contact. A gap under float noise touches; half a touch
    distance, which a looser rule would let go, does not."""
    noise = noise_of(held_bar())
    assert findings(held_bar(lift=noise / 2)) == []
    assert findings(held_bar(lift=noise * 4)) != []
    assert f"{THING} clip off post" in items(held_bar(lift=0.5 * TOUCH))


def test_a_rigged_piece_is_judged_per_part():
    """Rule 1 does not apply on a rigged piece: a joint carries each part, not gravity. Rule 3
    does not apply to a part whose bones differ from its host's; with the same bones it runs."""
    ctx = rigged(stack(x=0.35), {"slab": ("a",), "block": ("b",)})
    got = findings(ctx)
    assert not [f for f in got if "tips off" in f.item or "overhangs" in f.item]
    text = lines(ctx)
    assert any("its piece is rigged" in x and "rest rule" in x and "block" in x for x in text)
    assert any("its bones differ from its host's" in x and "seat rule" in x and "block" in x
               for x in text)
    same = rigged(stack(x=0.35), {"slab": ("a",), "block": ("a",)})
    assert f"{THING} block overhangs slab" in items(same)
    assert not [i for i in items(same) if "tips off" in i]


def test_a_part_of_a_bonded_row_is_not_judged_by_gravity():
    """A glued joint holds by the bond. Rule 1 prints a line naming
    it; the other rules still run."""
    ctx = stack(x=0.35)
    assert f"{THING} block tips off slab" in items(ctx)
    glued = bond(ctx)
    got = items(glued)
    assert not [i for i in got if "tips off" in i]
    assert f"{THING} block overhangs slab" in got
    assert any("held bonded" in x and "rest rule" in x and "block" in x for x in lines(glued))


def test_a_retained_part_with_no_geometry_raises():
    ctx = held_bar()
    key = piece_key("kit", "Thing")
    gone = {k: v for k, v in ctx.pieces[key].parts.items() if k != "post"}
    ctx = dataclasses.replace(ctx, pieces={**ctx.pieces, key: PieceGeom("Thing", gone)})
    with pytest.raises(ManifestError, match="no geometry"):
        findings(ctx)


# --- a clamped part: held between its host and a part that retains it -------------------------

# Each scene: its builder, the clamped part, its host, the retainer, the retainer's keywords for
# its lift and its `on` part, and the lift that screws it down past the part to touch it from
# below (the part's thickness and the retainer's height).
CLAMPED = {"lamp fitter": (lamp_fitter, "hub", "socket", "ring", "ring_lift", "ring_on",
                           -(3.0 + 3.5) * MM),
           "bolted plate": (bolted_plate, "plate", "post", "nut", "nut_lift", "nut_on",
                            -(3.0 + 8.4) * MM)}


@pytest.mark.parametrize("scene", CLAMPED)
def test_a_clamped_part_is_quiet_and_its_line_names_what_clamps_it(scene):
    """Neither rule 1 nor rule 3 judges a part its host and a retainer clamp. Each prints the line
    that names the two and how far their patches overlap, so a reader sees what was measured."""
    make, part, host, retainer, *_ = CLAMPED[scene]
    ctx = make()
    assert findings(ctx) == [] and Floaters().run(ctx) == []
    for rule in ("rest", "seat"):
        assert any(re.search(rf"clamped between {host} and {retainer}, whose contact patches "
                             rf"overlap \d+\.\d+ mm2 along the clamp's axis: the clamp is judged "
                             rf"in place of rules 1 and 3; {rule} rule\): {THING} {part}$", x)
                   for x in lines(ctx)), rule
    run_gate([Bearing(), Floaters()], ctx, None)  # no BlindCheck


@pytest.mark.parametrize("scene", CLAMPED)
def test_a_retainer_lifted_off_clamps_nothing(scene):
    make, part, host, retainer, lift, *_ = CLAMPED[scene]
    got = items(make(**{lift: CALIBRATION_FAIL * CLAMP_CONTACT}))
    assert f"{THING} {retainer} off {part}" in got  # rule 4
    assert f"{THING} {part} overhangs {host}" in got  # rule 3, as for any part


@pytest.mark.parametrize("scene", CLAMPED)
def test_a_retainer_on_the_hosts_own_side_clamps_nothing(scene):
    """Screwed down past the part, the retainer touches it from below, as its host does: both
    push the same way, and the part is judged as any part."""
    make, part, host, _, lift, _, below = CLAMPED[scene]
    assert f"{THING} {part} overhangs {host}" in items(make(**{lift: below}))


@pytest.mark.parametrize("scene", CLAMPED)
def test_a_retainer_held_only_by_the_part_it_clamps_clamps_nothing(scene):
    """A retainer `on` the part, and on nothing else, presses with the part's own weight: no
    chain of hosts takes the load back to the host."""
    make, part, host, _, _, on, _ = CLAMPED[scene]
    assert f"{THING} {part} overhangs {host}" in items(make(**{on: part}))


@pytest.mark.parametrize("scene", CLAMPED)
def test_patches_apart_clamp_nothing_and_the_part_tips(scene):
    """The host bears under one side of the part and the retainer presses on the other: no line
    of force runs from one to the other, so nothing clamps it, and with its centre of mass past
    the ledge it tips off, as it would."""
    make, part, host, *_ = CLAMPED[scene]
    ctx = make(apart=True)
    assert f"{THING} {part} tips off {host}" in items(ctx)
    assert not any("clamped between" in x for x in lines(ctx))


@pytest.mark.parametrize("scene", CLAMPED)
def test_a_clamped_part_with_its_centre_of_mass_far_out_is_quiet(scene):
    """The arm takes the part's centre of mass far past its host. The clamp holds it, so the
    unclamped cases below fail by the plain rules, not by the arm."""
    make, *_ = CLAMPED[scene]
    assert findings(make(arm=True)) == []


UNCLAMPED = {
    "a loose retainer 0.1 mm clear of its host": {"screw": False, "clear": 0.1 * MM},
    "a screwed retainer that does not touch its host": {"clear": CALIBRATION_FAIL * CLAMP_CONTACT},
    "a screwed retainer on a loose lock ring": {"chain": True}}


@pytest.mark.parametrize("scene", CLAMPED)
@pytest.mark.parametrize("case", UNCLAMPED)
def test_a_retainer_whose_chain_is_not_held_and_touching_clamps_nothing(scene, case):
    """Every link of the retainer's chain of `on` hosts must be held to the part it is on (a row
    held `bonded`) and touch it. A loose link, or one apart from its host, presses with nothing
    but its weight, so the part is judged as any part and tips off on its arm."""
    make, part, host, *_ = CLAMPED[scene]
    ctx = make(arm=True, **UNCLAMPED[case])
    assert f"{THING} {part} tips off {host}" in items(ctx)
    assert not any("clamped between" in x for x in lines(ctx))


def test_a_patch_overlap_is_the_area_both_cover():
    """Two halves of a square, cut along its diagonal and parted by 1e-3, cover no area together,
    in either winding; two unit squares half over each other cover 0.5."""
    axis = np.array([0.0, 0.0, 1.0])

    def pieces_of(*polys):
        out = np.full((len(polys), max(map(len, polys)), 3), np.nan)
        for k, poly in enumerate(polys):
            out[k, : len(poly), :2] = poly
            out[k, : len(poly), 2] = 0.0
        return out

    shift = 1e-3 * np.array([-1.0, 1.0]) / math.sqrt(2.0)
    lower = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
    upper = np.array([(0.0, 0.0), (1.0, 1.0), (0.0, 1.0)]) + shift
    for a in (lower, lower[::-1]):
        for b in (upper, upper[::-1]):
            assert bearing._patch_overlap(pieces_of(a), pieces_of(b), axis)[0] == 0.0
    square = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    area, _ = bearing._patch_overlap(pieces_of(square), pieces_of(square + (0.5, 0.0)), axis)
    assert area == pytest.approx(0.5)


@pytest.mark.parametrize("scene", CLAMPED)
def test_the_retainer_plant_unclamps_the_part(scene):
    """The gate's proof of the clamp: the retainer's plant is only a move after which the part is
    no longer clamped, so the plain rules judge it on the planted copy. If the clamp stayed in
    place in every moved copy, the unit would be blind."""
    make, part, *_ = CLAMPED[scene]
    ctx = make()
    (unit,) = units_of(ctx, "retainer")
    plant = first_caught(unit)
    assert plant is not None
    assert not any("clamped between" in x and x.endswith(f" {part}") for x in lines(plant.ctx))


def test_a_snug_hub_under_its_ring_is_quiet_and_never_blind():
    """A hub 39 mm across with 0.5 mm of play: a clamped part has no seat plant, so the slide
    that would push it into the sleeve is never tried."""
    ctx = lamp_fitter(snug=True)
    assert findings(ctx) == []
    assert run_gate([Bearing(), Floaters()], ctx, None).status == "passed"


# --- scope, coverage and plants -----------------------------------------------------------------


def test_a_scoped_run_measures_only_the_named_part():
    ctx = declare(stack(x=0.35), "kit", "Thing", fasteners=())
    got = findings(ctx, only={f"{THING} block tips off slab"})
    assert [f.item for f in got] == [f"{THING} block tips off slab"]
    assert findings(ctx, only={f"{THING} slab tips off nothing"}) == []
    assert findings(ctx, only={"kit:Other block tips off slab"}) == []


def test_every_rule_that_does_not_apply_prints_a_line():
    got = lines(stack())
    assert any("no part is a fastener" in x for x in got)
    assert any("no part retains another" in x for x in got)
    assert not any(isinstance(x, Unmeasured) for x in Bearing().coverage(stack()))


def test_printed_parts_are_left_out():
    ctx = viewed(humanoid_scene(), TOUCH)
    assert any(x == "bearing: not applicable (decal part, printed on a surface): humanoid:Panel mark" for x in lines(ctx))


def first_caught(unit):
    """The candidate the gate would accept: the first the check catches."""
    return next((p for p in unit.candidates
                 if any((f.item, f.rule) == (p.item, p.rule)
                        for f in Bearing().run(p.ctx, only=p.scope))), None)


def units_of(ctx, rule):
    return [u for u in Bearing().plants(ctx) if u.rule == rule]


def test_plants_caught_on_two_pieces():
    """Each rule's plant is made and caught on at least two different pieces, and the gate does
    not stop on any of them."""
    scenes = {
        "tips": [stack(), viewed(humanoid_scene(), TOUCH)],
        "swings": [hanging_clamp(), tabletop_on_legs()],
        "fastener": [bolted_post(0.03), viewed(humanoid_scene(), TOUCH / 4)],
        "seat": [seated(0.0), stack()],
        "retainer": [held_bar(), viewed(humanoid_scene(), TOUCH / 4)],
        "sink": [pushed_post(piece, 0.0) for piece in PUSHED_PIECES],
    }
    for rule, contexts in scenes.items():
        caught = 0
        for ctx in contexts:
            mine = units_of(ctx, rule)
            for unit in mine:
                assert first_caught(unit) is not None, unit.item
            caught += bool(mine)
            run_gate([Bearing()], ctx, None)  # no BlindCheck
        assert caught >= 2, rule


def test_a_plant_is_a_move_of_one_part_and_the_real_run_is_clean():
    ctx = stack()
    check = Bearing()
    units = {u.rule: u for u in check.plants(ctx) if u.candidates}
    assert set(units) == {"tips", "seat", "sink"}
    assert units["sink"].item == f"{THING} block sinks into slab 42.6 mm"
    assert len(units["sink"].candidates) == 1
    assert units["tips"].item == f"{THING} block tips off slab"
    assert units["seat"].item == f"{THING} block overhangs slab"
    assert len(units["tips"].candidates) == 4
    assert len(units["seat"].candidates) == 12  # four ways, at three slide lengths
    moved = units["tips"].candidates[0].ctx.pieces[piece_key("kit", "Thing")].parts
    assert np.array_equal(moved["slab"], ctx.pieces[piece_key("kit", "Thing")].parts["slab"])
    assert not np.array_equal(moved["block"], ctx.pieces[piece_key("kit", "Thing")].parts["block"])
    assert check.run(ctx) == []


def test_a_fastener_plant_pulls_the_bolt_clear_so_it_holds_nothing():
    ctx = bolted_post(0.03)
    (unit,) = units_of(ctx, "fastener")
    assert unit.item == f"{THING} bolt engages post 0.0 mm"  # the item names the engagement
    assert len(unit.candidates) == 2  # clear of the host along the axis, one way and the other
    assert first_caught(unit) is not None
    assert items(ctx) == {}  # as built, the bolt holds


def test_a_plant_slides_a_narrow_part_only_half_its_own_extent_past_the_edge():
    # two touches past the edge would take a part narrower than four touches clear of its host,
    # and the rule would see no contact; the slide stops at half the part's extent instead
    assert bearing._margin(1.0, 10.0) == CALIBRATION_FAIL * 1.0
    assert bearing._margin(1.0, 1.0) == 0.5


def test_a_fasteners_seat_is_planted_with_a_short_slide_and_caught():
    # the bolt's shank crosses the post: the slides take its head over the edge and the overhang
    # is read
    ctx = bolted_post(0.03)
    (unit,) = units_of(ctx, "seat")
    assert unit.item == f"{THING} bolt overhangs post" and unit.not_applicable == ""
    caught = [i for i, p in enumerate(unit.candidates)
              if any(f.item == p.item for f in Bearing().run(p.ctx, only=p.scope))]
    assert caught  # with the seat's direction read from the bolt's own faces the longest slides too
    assert run_gate([Bearing()], ctx, None).status == "passed"
    assert not [x for x in Bearing().coverage(ctx) if "not applicable (only a fastener" in x]


def test_the_chairs_seat_rule_is_planted_and_caught_though_no_old_filter_chose_it():
    """The test bodies' Chair has a seat rule that applies. A plant that chooses a part by
    running the check finds no move that fails (`partial`). Planted by geometry alone, the
    back's slide off the seat is caught. The back is set 10 mm into the seat's back edge: it
    touches the seat's top and, inside the seat, its back face, over equal areas, so its patch
    faces neither up nor down and the rest rule is planted on the seat."""
    ctx = viewed(humanoid_scene(), TOUCH)
    chair = [u for u in Bearing().plants(ctx) if u.item.startswith("humanoid:Chair ")]
    assert sorted(u.item for u in chair) == ["humanoid:Chair back overhangs seat",
                                             "humanoid:Chair seat tips off leg_FL"]
    assert all(first_caught(u) is not None for u in chair)
    assert not any("no plant can fail" in x for x in lines(ctx))


def test_bearing_plants_never_call_the_core(monkeypatch):
    ctx = stack()
    refuses_the_core(monkeypatch, bearing, "_rest", "_engage", "_seat", "_retain", "_sinks",
                     "measure")
    monkeypatch.setattr(bearing, "_JUDGE", {})  # the verdicts are never looked up
    monkeypatch.setattr(bearing.Bearing, "run", lambda *a, **k: 1 / 0)
    assert sorted(u.item for u in Bearing().plants(ctx) if not u.not_applicable) == [
        f"{THING} block overhangs slab", f"{THING} block sinks into slab 42.6 mm",
        f"{THING} block tips off slab"]


def test_the_parts_it_measured_are_those_a_rule_judged():
    """A part whose every rule is not applicable is not measured; a failing one is."""
    got = Bearing().measured(stack(x=0.35))
    assert got == {f"{THING} block"}  # the slab is the host and has no rule of its own
    assert Bearing().measured(sideways()) == {f"{THING} shelf"}  # rule 3 judges it
    joined = rigged(stack(), {"slab": ("a",), "block": ("b",)})  # rules 1 and 3 do not apply
    assert Bearing().measured(joined) == set()


def test_bearing_is_not_a_body_check():
    from .test_body_plans import NOT_BODY
    assert "bearing" in NOT_BODY


# --- the Strat before its neck-plate fix --------------------------------------------------------

STRAT_FASTENERS = (r"NeckBolt", r"GuardScrew", r"SaddleScrew", r"ClawScrew", r"TremCoverScrew",
                   r"StrapButton(Lower|Upper)Shaft$")
STRAT_RETAINS = {"TreeWing": ("String_5", "String_6")}


STRAT_TOUCH = 0.0016  # the contact length of the scene's pieces


@functools.cache
def strat_before():
    """The scene of a guitar neck-plate regression case. It has no `fastener` or `retains`
    fields, so they are declared here in memory. It has no style crease angle either, so the
    build's (35 degrees) is set in memory (`creased`)."""
    ctx = creased(load_scene(REGRESSIONS / "strat_before_neck_plate"))
    ctx = declare(ctx, "strat", "Strat", fasteners=STRAT_FASTENERS, retains=STRAT_RETAINS)
    return viewed(ctx, STRAT_TOUCH)


@functools.cache
def strat_found():
    return {f.item: f.detail for f in Bearing().run(strat_before())}


@pytest.mark.held("test/core/fixtures/regressions/strat_before_neck_plate")
def test_strat_before_fix_fails_rules_2_and_3():
    """Rule 1 does not fire on the plate: in the Strat's frame (y up, the body's face toward +z)
    the plate sits on the body's back, a sideways patch. Rule 3 finds the plate hanging past the
    body's outline and rule 2 finds the bolts: heads that stand on the plate and sink nowhere."""
    got = strat_found()
    plate = got["strat:Strat NeckPlate overhangs Body"]
    # the seat is read at the level of the body's back it bears on, over that surface's extent
    # padded by the contact length (3.2 mm), so it reads up to the 29.12 mm the fix commit
    # measured to the plate's farthest vertex (28.87 mm), and never more.
    assert 2.0 < mm_in(plate, "reaches") < 29.2
    for name in ("NeckBolt", "NeckBolt_001", "NeckBolt_002", "NeckBolt_003"):
        (item,) = [i for i in got if i.startswith(f"strat:Strat {name} engages NeckPlate")]
        assert "inside NeckPlate" in got[item]
    assert not any(i.startswith("strat:Strat NeckPlate tips") or "NeckPlate swings" in i
                   for i in got)


@pytest.mark.held("test/core/fixtures/regressions/strat_before_neck_plate")
def test_strat_string_tree_is_off_its_strings():
    """Retainer contact is float noise. The tree wing stands 0.3 to
    0.5 mm off strings 5 and 6, which a half-touch rule would let go."""
    got = strat_found()
    for n, mm in ((5, 0.51), (6, 0.32)):
        detail = got[f"strat:Strat TreeWing off String_{n}"]
        assert float(detail.split()[0]) == pytest.approx(mm, abs=0.02)
        assert "which it retains" in detail


def strat_with_bolt(*, out: float = 0.0):
    """The Strat with NeckBolt given a shank and a host that does not move with it: the body.
    The head is the part's own; the shank is 3.3 mm across and goes 8 mm into the body. `out`
    pulls the whole bolt that many mm out of the body, along its axis (-z)."""
    ctx = strat_before()
    key = piece_key("strat", "Strat")
    mm = 1e-3 * ctx.packs["strat"].units_per_metre  # a mm in the pack's units
    head = ctx.pieces[key].parts["NeckBolt"]
    lo, hi = head.reshape(-1, 3).min(axis=0), head.reshape(-1, 3).max(axis=0)
    body_back = float(ctx.pieces[key].parts["Body"].reshape(-1, 3)[:, 2].min())
    half = 1.65 * mm
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    # from the head's underside (its high z) to 8 mm into the body
    shank = box((cx - half, cy - half, hi[2]), (cx + half, cy + half, body_back + 8 * mm))
    bolt_tris = np.concatenate([head, shank]) - np.array([0.0, 0.0, out * mm])
    parts = {**ctx.pieces[key].parts, "NeckBolt": bolt_tris}
    ctx = dataclasses.replace(ctx, pieces={**ctx.pieces, key: PieceGeom("Strat", parts)})
    return declare(ctx, "strat", "Strat", fasteners=STRAT_FASTENERS, retains=STRAT_RETAINS,
                   hosts={"NeckBolt": "Body"})


def neck_bolt_entry(ctx):
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    return next(e for e in bearing.measure(ctx, view, {"NeckBolt"}) if e.rule == "fastener")


@pytest.mark.held("test/core/fixtures/regressions/strat_before_neck_plate")
def test_strat_bolt_into_the_body_holds_and_pulled_out_does_not():
    """The bolt's host is the body, which does not move with it. With a 3.3 mm shank 8 mm into
    the body it holds; pulled 17.89 mm out (the original defect) it is in the air."""
    held = neck_bolt_entry(strat_with_bolt())
    assert held.status == "pass" and held.plan["engaged"] * 2000 == pytest.approx(8.0, abs=0.7)
    air = neck_bolt_entry(strat_with_bolt(out=17.89))
    assert air.status == "fail" and air.finding.item == "strat:Strat NeckBolt engages Body 0.0 mm"


@pytest.mark.held("test/core/fixtures/regressions/strat_before_neck_plate")
def test_strat_head_only_bolts_have_no_shank_to_engage():
    """As the model stands the bolts are heads: on the body they read 0.0 mm. That is the model's
    data, not the check's."""
    ctx = declare(strat_before(), "strat", "Strat", fasteners=STRAT_FASTENERS,
                  hosts={"NeckBolt": "Body"})
    got = neck_bolt_entry(ctx)
    assert got.status == "fail" and got.finding.item == "strat:Strat NeckBolt engages Body 0.0 mm"


@pytest.mark.held("test/core/fixtures/regressions/strat_before_neck_plate")
def test_strat_saddles_overhang_the_bridge_plate_at_both_ends():
    got = strat_found()
    ends = {n: mm_in(got[f"strat:Strat Saddle_{n} overhangs BridgePlate"], "reaches")
            for n in (1, 6)}
    assert all(2.0 < mm < 3.0 for mm in ends.values()), ends  # the fix commit: 2.8 mm each
    assert not [i for i in got if re.match(r"strat:Strat Saddle_[2-5] overhangs", i)]


@pytest.mark.held("test/core/fixtures/regressions/strat_before_neck_plate")
def test_strat_plants_are_caught():
    ctx = strat_before()
    check = Bearing()
    units = check.plants(ctx)
    # the tuner buttons rest on their shafts' ends: read at the area they touch, their patch
    # looks up, so the rest rule judges them too
    assert {u.rule for u in units if u.candidates} == {
        "tips", "seat", "fastener", "retainer", "sink"}
    assert plants_caught(check, ctx)
    run_gate([check], ctx, None)  # no BlindCheck
    got = [str(x) for x in check.coverage(ctx)]
    assert not [x for x in got if "no plant can fail" in x]


# --- the contact length is the piece's own ----------------------------------------------------


def test_a_piece_with_no_view_has_no_contact_length_so_every_rule_is_unmeasured():
    ctx = unviewed(stack(x=0.35))  # its centre is past the slab edge: a length would find it
    assert findings(stack(x=0.35)) != []
    assert findings(ctx) == []
    assert Bearing().plants(ctx) == [] and Bearing().measured(ctx) == set()
    (line,) = [x for x in Bearing().coverage(ctx) if "no view" in x]
    assert isinstance(line, Unmeasured) and line.endswith(f": {THING}")
    assert run_gate([Bearing()], ctx, None).status == "partial"


def test_the_touch_follows_the_pieces_view():
    ctx = shifted(stack(), "block", (0.0, 2 * TOUCH, 0.0))  # floating 2 touches over its slab
    near = entry(viewed(ctx, TOUCH), "block", "rest")
    far = entry(viewed(ctx, 5 * TOUCH), "block", "rest")
    assert (near.status, far.status) != ("pass", "pass") and far.status == "pass", (near, far)


# --- rule 5: a resting part sits on its host's surface ------------------------------------------


@pytest.mark.parametrize("piece", PUSHED_PIECES)
def test_part_pushed_in_by_twice_contact_length_sinks_on_two_pieces(piece):
    """A guard: the post is pushed twice the contact length into its base, which is under half the
    thinner part (so crossings stays quiet). The push is plain geometry, not a verdict."""
    by = CALIBRATION_FAIL * TOUCH
    assert findings(pushed_post(piece, 0.0)) == []  # flush: it sits on the surface
    ctx = pushed_post(piece, by)
    got = items(ctx)
    item = f"{THING} post sinks into base {by * 1000:.1f} mm"
    assert item in got and "inside base" in got[item]
    assert Crossings().run(ctx) == []
    assert mm_in(got[item], "sits") == pytest.approx(by * 1000, abs=0.05)


@pytest.mark.parametrize("piece", PUSHED_PIECES)
def test_a_part_sunk_less_than_the_contact_length_rests_on_the_surface(piece):
    assert findings(pushed_post(piece, 0.5 * TOUCH)) == []
    assert entry(pushed_post(piece, 0.5 * TOUCH), "post", "sink").status == "pass"


@pytest.mark.parametrize("piece", PUSHED_PIECES)
def test_a_part_lifted_off_its_host_does_not_sink(piece):
    ctx = pushed_post(piece, -0.5 * TOUCH)  # lifted by half the contact length
    assert not [i for i in items(ctx) if "sinks into" in i]


@pytest.mark.parametrize("piece", PUSHED_PIECES)
def test_bonded_row_is_not_judged(piece):
    ctx = bond(pushed_post(piece, CALIBRATION_FAIL * TOUCH))
    assert not [i for i in items(ctx) if "sinks into" in i]
    got = entry(ctx, "post", "sink")
    assert got.status == "na" and "held bonded" in got.note


def test_a_fastener_is_not_judged_by_the_sink_rule():
    """A fastener sits in its host along its axis: rule 2 reads that, rule 5 does not."""
    ctx = bolted_post(0.03)
    assert not [e for e in bearing.measure(
        ctx, next(pieces.measured_pieces(ctx, {"assembly"}))) if e.rule == "sink"]


def test_allowlisted_embed_is_allowed(tmp_path):
    ctx = pushed_post("square post on a thick base", CALIBRATION_FAIL * TOUCH)
    item = next(iter(items(ctx)))
    path = tmp_path / "a.allow"
    path.write_text(f"bearing | {item} | the post is pressed into its base on purpose\n")
    verdict = run_gate([Bearing()], ctx, Allowlist.load(path))
    assert verdict.status == "passed"
    assert "pressed into its base on purpose" in verdict.allowed[0]


@pytest.mark.parametrize("piece", PUSHED_PIECES)
def test_the_sink_rule_has_a_plant_and_it_is_caught(piece):
    ctx = pushed_post(piece, 0.0)
    units = [u for u in Bearing().plants(ctx) if "sinks into" in u.item]
    assert len(units) == 1 and not units[0].not_applicable
    assert f"{THING} post sinks into base {CALIBRATION_FAIL * TOUCH * 1000:.1f} mm" == units[0].item
    assert plants_caught(Bearing(), ctx)


@pytest.mark.parametrize("piece", PUSHED_PIECES)
def test_a_part_that_rests_with_a_small_gap_is_still_planted_and_caught(piece):
    """The push is the seat's own gap plus the depth: a seat 0.3 or 0.6 contact lengths off the
    surface still ends at the depth the item names, so the gate does not stop on it."""
    for lift in (0.3, 0.6):
        ctx = pushed_post(piece, -lift * TOUCH)
        (unit,) = [u for u in Bearing().plants(ctx) if "sinks into" in u.item]
        assert unit.candidates and not unit.not_applicable
        assert first_caught(unit) is not None, (lift, unit.item)
        assert run_gate([Bearing()], ctx, None).status == "passed"


def test_a_pair_whose_depth_band_is_empty_is_not_judged_by_the_sink_rule():
    """Half the thinner part's thickness (here 5 mm) is under the contact length (21 mm): no depth
    lies between a seat and crossings' limit, so the rule has nothing to judge and no unit."""
    parts = {"slab": box((-0.3, 0.0, -0.3), (0.3, 0.01, 0.3)),
             "block": box((-0.1, 0.01, -0.1), (0.1, 0.4, 0.1))}
    ctx = make_ctx(parts, {"block": {"on": "slab"}})
    got = entry(ctx, "block", "sink")
    assert got.status == "na" and "not over the contact length" in got.note
    assert not [u for u in Bearing().plants(ctx) if "sinks into" in u.item]


@pytest.mark.parametrize("host", [box((-0.05, 0.0, -0.3), (0.05, 0.5, 0.3)),
                                  box((-0.04, 0.0, -0.2), (0.04, 0.4, 0.2))],
                         ids=["thick-edged host", "short-edged host"])
def test_the_seat_direction_is_the_parts_own_and_a_host_edge_does_not_tilt_it(host):
    """A part hangs over a host's long side face. That face is in reach of the part's side and
    outweighs the top in the host patch, which tilted the seat 68 degrees (a sink reading).
    Each contact point counts the host face it meets only where it meets it (Baraff's contact
    normal), so the top gives the direction the seat lies in."""
    top = float(host[:, :, 1].max())
    part = box((0.0, top, -0.1), (0.15, top + 0.1, 0.1))
    ctx = make_ctx({"host": host, "part": part}, {"part": {"on": "host"}})
    for rule in ("seat", "sink"):
        got = entry(ctx, "part", rule)
        assert got.status != "na"
        assert np.allclose(got.plan["normal"], [0.0, -1.0, 0.0], atol=0.02)
    assert f"{THING} part overhangs host" in items(ctx)


@pytest.mark.parametrize("width", [0.6, 0.9])
def test_a_seat_wider_than_its_host_on_every_side_is_found(width):
    """The seat is cut to the host's box padded by the contact length, so its boundary lies a
    contact length past the host on every side, at the host's top level: it is read, and it
    overhangs."""
    post = box((-0.05, 0.0, -0.05), (0.05, 0.4, 0.05))
    plate = box((-width / 2, 0.4, -width / 2), (width / 2, 0.5, width / 2))
    ctx = make_ctx({"post": post, "plate": plate}, {"plate": {"on": "post"}})
    assert f"{THING} plate overhangs post" in items(ctx)


def fitted(shape: str, *, sunk=0.0, tight=0.0, declared="box"):
    """A 96-sided `ring` or `cap` resting on a 24-sided rod of 0.8 across that its bore fits
    exactly, both of the `declared` shape. The cap is set `sunk` past the rod's top, and the bore
    is `tight` too small."""
    bore, top = 0.4 - tight, 2.0 - sunk
    part = {"ring": lambda: cylinder((0.0, 0.0), 4.0, 0.92, 1.08, sides=96, hole=bore),
            "cap": lambda: cap(0.6, bore, top - 0.4, top, top + 0.1, sides=96)}[shape]()
    return make_ctx({"rod": cylinder((0.0, 0.0), 0.4, 0.0, 2.0, sides=24), "part": part},
                    {"rod": {"shape": declared}, "part": {"on": "rod", "shape": declared}})


def on_a_round_post(radius):
    """A 96-sided disc of `radius` lying on a 24-sided post of radius 0.4: the post's top is a
    polygon whose edges cut 3.4 mm inside its circle."""
    return make_ctx({"rod": cylinder((0.0, 0.0), 0.4, 0.0, 2.0, sides=24),
                     "part": cylinder((0.0, 0.0), radius, 2.0, 2.2, sides=96)},
                    {"part": {"on": "rod"}})


def test_a_seat_as_round_as_its_hosts_rim_overhangs_the_flats_between_its_corners():
    """Neither part is declared turned, so the post's top is the polygon drawn: a
    disc as wide as the circle is reported, by the depth of the flats, and a person looks at it."""
    for ctx in (fitted("cap"), on_a_round_post(0.4)):
        got = entry(ctx, "part", "seat")
        assert got.status == "fail"
        assert mm_in(got.finding.detail, "at least") == pytest.approx(
            400.0 * (1.0 - np.cos(np.pi / 24)), abs=0.1)


@pytest.mark.parametrize("past", [0.004, 0.1])
def test_a_seat_wider_than_its_hosts_rim_overhangs_it(past):
    ctx = on_a_round_post(0.4 + past)
    got = entry(ctx, "part", "seat")
    assert got.status == "fail" and mm_in(got.finding.detail, "at least") >= past * 1000


def test_the_facets_of_a_round_rim_excuse_nothing_at_a_straight_edge():
    """1 mm past a square post, under a round post's 3.4 mm of facets, is an overhang."""
    post = box((-0.4, 0.0, -0.4), (0.4, 2.0, 0.4))
    plate = box((-0.401, 2.0, -0.4), (0.4, 2.2, 0.4))
    ctx = make_ctx({"post": post, "plate": plate}, {"plate": {"on": "post"}})
    assert f"{THING} plate overhangs post" in items(ctx)


@pytest.mark.parametrize(("turn", "past"), [(30.0, 0.002), (30.0, 0.019), (10.0, 0.005)])
def test_a_bearing_surfaces_own_curve_excuses_nothing_past_its_straight_end(turn, past):
    """The host is a long block whose top is three flat facets, 0.3 m wide, that turn by `turn`
    at each join. The plate lies on the middle one and hangs past the block's cut end. The facets
    lie up to 19.7 mm off their curve, which runs across the block and not along it."""
    s, w = np.radians(turn), 0.3
    x, y = w / 2 + w * np.cos(s), 0.5 + w * np.sin(s)
    host = prism([(-x, 0.0), (x, 0.0), (x, 0.5), (w / 2, y), (-w / 2, y), (-x, 0.5)], -0.5, 0.5)
    plate = box((-0.12, y, -0.2), (0.12, y + 0.05, 0.5 + past))
    got = entry(make_ctx({"host": host, "plate": plate}, {"plate": {"on": "host"}}),
                "plate", "seat")
    assert got.status == "fail"
    assert mm_in(got.finding.detail, "at least") == pytest.approx(past * 1000, abs=0.01)


@pytest.mark.parametrize(("sides", "past"), [(12, 0.013), (12, 0.01), (24, 0.002)])
def test_a_seat_with_its_hosts_own_facets_overhangs_by_all_it_is_wider(sides, past):
    """The two outlines have their corners at the same angles, so the rim's facets explain none
    of the 2 to 13 mm, though they cut 13.6 mm (12 sides) and 3.4 mm (24) inside the circle."""
    ctx = make_ctx({"rod": cylinder((0.0, 0.0), 0.4, 0.0, 2.0, sides=sides),
                    "disc": cylinder((0.0, 0.0), 0.4 + past, 2.0, 2.2, sides=sides)},
                   {"disc": {"on": "rod"}})
    got = entry(ctx, "disc", "seat")
    assert got.status == "fail"
    assert mm_in(got.finding.detail, "at least") == pytest.approx(past * 1000, abs=0.01)


@pytest.mark.parametrize("sides", [4, 12])
def test_a_seat_that_runs_into_its_pockets_wall_is_not_let_go(sides):
    """A disc on the floor of a pocket, its wall square or round, that it enters by 2 mm: past the
    floor's rim it lies in the wall, where no curve of the host explains it. The knob on the
    host's side has facets 14 mm off their curve, so a point this near the rim is read."""
    pocket = cap(0.6, 0.4, 0.0, 0.5, 1.0, sides=sides) * [1.0, -1.0, 1.0]
    knob = cylinder((1.0, 0.0), 0.4, -1.0, -0.8, sides=12)
    disc = cylinder((0.0, 0.0), 0.402, -0.5, -0.45, sides=sides)
    got = entry(make_ctx({"pocket": np.concatenate([pocket[:, ::-1], knob]), "disc": disc}, {"disc": {"on": "pocket"}}),
                "disc", "seat")
    assert got.status == "fail"


@pytest.mark.parametrize(("sides", "tight"), [(12, 0.026), (24, 0.005)])
def test_a_sleeve_with_its_rods_own_facets_sinks_when_it_is_too_tight(sides, tight):
    ctx = make_ctx({"rod": cylinder((0.0, 0.0), 0.4, 0.0, 2.0, sides=sides),
                    "ring": cylinder((0.0, 0.0), 0.6, 0.8, 1.2, sides=sides, hole=0.4 - tight)},
                   {"ring": {"on": "rod"}})
    assert entry(ctx, "ring", "sink").status == "fail"


@pytest.mark.parametrize("shape", ["ring", "cap"])
def test_a_part_that_fits_round_its_host_exactly_reads_as_sunk_by_its_facets(shape):
    """The faceted bore and rod cross by a sliver all the way round, and the way out of a sliver all
    the way round is the pull-off. Crossings lets the facets' own error go; bearing reads them as
    drawn, since a rod of 24 sides may be a prism that is too wide for its bore, unless both parts
    are declared turned."""
    ctx = fitted(shape)
    assert Crossings().run(ctx) == []
    got = entry(ctx, "part", "sink")
    assert got.status == "fail" and got.plan["depth"] > 2 * TOUCH
    got = entry(fitted(shape, declared="lathe"), "part", "sink")
    assert got.status == "pass" and got.plan["depth"] == got.plan["level"] == 0.0


@pytest.mark.parametrize("shape", ["ring", "cap"])
def test_the_gate_passes_a_turned_part_that_fits_round_its_turned_host_exactly(shape):
    """The record says that both stand for rounds, so the fit is exact and nothing is reported."""
    ctx = fitted(shape, declared="lathe")
    assert Bearing().run(ctx) == []
    assert run_gate([Bearing(), Crossings()], ctx, None).status == "passed"


@pytest.mark.parametrize("shape", ["ring", "cap"])
def test_the_gate_reports_a_part_that_fits_round_its_host_exactly_until_it_is_allowed(shape, tmp_path):
    """An exact fit on a faceted post not declared turned is a finding to look at. An allow line
    with the reason passes it."""
    ctx = fitted(shape)
    verdict = run_gate([Bearing(), Crossings()], ctx, None)
    assert verdict.status == "failed"
    assert {f.item.split()[2] for f in Bearing().run(ctx)} == (
        {"sinks"} if shape == "ring" else {"sinks", "overhangs"})
    path = tmp_path / "fit.allow"
    path.write_text("".join(f"{f.check} | {f.item} | the bore is turned to the round the "
                            "rod stands for\n" for f in Bearing().run(ctx)))
    assert run_gate([Bearing(), Crossings()], ctx, Allowlist.load(path)).status == "passed"

@pytest.mark.parametrize("declared", ["box", "lathe"])
@pytest.mark.parametrize("fault", [{"shape": "cap", "sunk": 0.06}, {"shape": "cap", "tight": 0.04},
                                   {"shape": "ring", "tight": 0.04}], ids=str)
def test_a_cap_sunk_or_a_sleeve_too_tight_on_its_host_still_sinks(fault, declared):
    got = entry(fitted(**fault, declared=declared), "part", "sink")
    assert got.status == "fail" and got.plan["depth"] > 2 * TOUCH


def _sink_unit(ctx):
    (unit,) = [u for u in Bearing().plants(ctx) if "sinks into" in u.item]
    return unit


@pytest.mark.parametrize("piece", TALL_PIECES)
def test_a_part_taller_than_it_is_wide_is_as_deep_as_its_foot_and_planted(piece):
    """The part's side faces outweigh its foot. The depth is where it has gone into its host,
    not along the side faces' direction, and the contact direction is the foot's."""
    by = CALIBRATION_FAIL * TOUCH
    assert findings(tall_post(piece, 0.0)) == []
    ctx = tall_post(piece, by)
    got = entry(ctx, "post", "sink")
    assert got.status == "fail" and got.plan["depth"] == pytest.approx(by, abs=1e-6)
    assert np.allclose(got.plan["normal"], [0.0, -1.0, 0.0], atol=0.02)
    assert Crossings().run(ctx) == []
    unit = _sink_unit(tall_post(piece, 0.0))
    assert unit.item == f"{THING} post sinks into base {by * 1000:.1f} mm"
    assert first_caught(unit) is not None


@pytest.mark.parametrize("piece", STRADDLE_PIECES)
def test_a_part_straddling_its_hosts_edge_is_as_deep_as_it_lies_under_the_top(piece):
    """As a fret hangs over a fingerboard's end: pushed `by` into the top, it is `by` deep, the
    shortest way out, and not the length it runs over the top along the slab."""
    by = CALIBRATION_FAIL * TOUCH
    ctx = straddling(piece, by)
    got = entry(ctx, "part", "sink")
    assert got.status == "fail" and got.plan["depth"] == pytest.approx(by, abs=1e-6)
    assert f"{THING} part sinks into slab {by * 1000:.1f} mm" in items(ctx)
    unit = _sink_unit(straddling(piece, 0.0))
    assert unit.item == f"{THING} part sinks into slab {by * 1000:.1f} mm"
    assert first_caught(unit) is not None


@pytest.mark.parametrize("host", [box((-0.3, 0.0, -0.3), (0.3, 0.4, 0.3)),
                                  cylinder((0.0, 0.0), 0.3, 0.0, 0.4, sides=24)],
                         ids=["box host", "round host"])
def test_a_rod_set_into_its_host_past_crossings_limit_is_never_a_pass(host):
    """A rod's end set 100 mm into its host, past half its 50 mm thickness: rule 5 may leave the
    pair to crossings, but it never reads it as a pass (TremArm_001 in its elbow)."""
    rod = box((-0.025, 0.3, -0.025), (0.025, 0.9, 0.025))
    ctx = make_ctx({"host": host, "rod": rod}, {"rod": {"on": "host"}})
    got = entry(ctx, "rod", "sink")
    assert got.status != "pass"
    assert got.status == "fail" and got.plan["depth"] == pytest.approx(0.1, abs=0.005)


@pytest.mark.parametrize(("radius", "sides"), [(1.0, 24), (1.5, 36)])
def test_a_flat_end_against_a_faceted_round_host_bears_on_the_round(radius, sides):
    """A cable meeting a lamp base: a flat end centred on the crease of two facets of a lathed host. Each
    facet's far corner lies further than the contact length off the end's plane, but the facets
    turn under the crease angle: one round surface, and the end bears on it."""
    ctx = against_a_faceted_round(radius, sides)
    got = entry(ctx, "block", "seat")
    assert got.status == "pass", got.note
    assert not [i for i in items(ctx) if "overhangs" in i]


@pytest.mark.parametrize("angle", [40.0, 60.0])
def test_a_seat_past_a_bevel_turned_more_than_the_crease_angle_overhangs(angle):
    """The knob pointer class: a plate flush on a block's top runs out over a bevel turned more
    than the style's crease angle (35). The bevel is an edge of the host, not more of its top."""
    host = bevelled_block(angle)
    plate = box((-0.1, 0.2, -0.05), (0.27, 0.22, 0.05))
    ctx = make_ctx({"host": host, "plate": plate}, {"plate": {"on": "host"}})
    assert f"{THING} plate overhangs host" in items(ctx)
    clear = box((-0.1, 0.2, -0.05), (0.15, 0.22, 0.05))  # wholly on the flat top
    assert findings(make_ctx({"host": host, "plate": clear}, {"plate": {"on": "host"}})) == []


def test_a_style_with_no_crease_angle_cannot_read_a_seat():
    ctx = stack(x=0.25)
    dials = {**ctx.style.dials, "edges": {"outline": "runtime"}}
    ctx = dataclasses.replace(ctx, style=dataclasses.replace(ctx.style, dials=dials))
    got = entry(ctx, "block", "seat")
    assert got.status == "unmeasured" and "crease_deg" in got.note


@functools.cache
def strat_bar():
    return load_scene(BARS / "01-strat" / "scene")


def strat_entry(part: str, rule: str):
    ctx = strat_bar()
    view = next(v for v in pieces.contact_pieces(ctx, Bearing.kinds) if v.key == "strat:Strat")
    return next(e for e in bearing.measure(ctx, view, {part}) if e.rule == rule)


@pytest.mark.held("bars/01-strat")
def test_strat_bar_fret_22_is_as_deep_as_it_lies_under_the_board_not_its_run_off_the_end():
    """Fret_22 hangs over the board's end: 0.60 mm under the top, 0.82 mm along the board. The
    shortest way out is under 0.62 mm (along the top's normal, or slant through its corner)."""
    got = strat_entry("Fret_22", "sink")
    mm = got.plan["depth"] * 2000  # this scene is 0.5 units a metre
    assert got.status == "fail" and 0.5 < mm < 0.62


@pytest.mark.held("bars/01-strat")
def test_strat_bar_trem_arm_set_into_its_elbow_is_not_a_pass():
    got = strat_entry("TremArm_001", "sink")
    assert got.status == "fail" and got.plan["depth"] * 2000 > 2.5


@pytest.mark.held("bars/01-strat")
def test_strat_bar_switch_tip_wider_than_its_blade_is_not_a_pass():
    """The tip rests flush on the blade's 1.4 by 3.2 mm flat top and runs 1.4 mm past it each
    side: a seat read nowhere is never a pass, and here it is read and overhangs."""
    got = strat_entry("SwitchTip", "seat")
    assert got.status == "fail"


@pytest.mark.held("bars/01-strat")
def test_strat_bar_dot_03_inlay_is_not_an_overhang():
    """Every seat-side corner of the inlay lies 0.10 mm inside the radiused board."""
    assert strat_entry("Dot_03", "seat").status == "pass"


def test_lamp_bar_seats_are_judged_and_pass():
    """The lamp as built: the arms and the cable's end are judged by rule 3, not skipped, and bear.
    The cable's flat end meets the base's 72-gon side across a facet crease (4.19 degrees)."""
    ctx = load_scene(BARS / "05-lamp" / "scene")
    view = next(v for v in pieces.contact_pieces(ctx, Bearing.kinds) if v.key == "lamp:Lamp")
    seats = {e.part: e.status for e in bearing.measure(ctx, view) if e.rule == "seat"}
    assert {seats[p] for p in ("arm_lower", "arm_upper", "cable")} == {"pass"}, seats


def test_sink_source_cites_the_contact_rule_and_the_other_rules_a_source():
    check = Bearing()
    assert "Baraff" in check.source and "Nonpenetration" in check.source
    assert "Make It Stand" in check.source and "Bicchi" in check.source
    assert "no outside source" not in check.source


def test_lamp_bar_resting_parts_are_quiet():
    """Known good: the lamp. Its one live `rests` row is the switch on the strip's body, which no
    up/down patch test judges (its patch faces neither up nor down as a whole, so rule 1 prints
    not-applicable); rule 5 judges it by depth, so the unit is not blind."""
    ctx = load_scene(BARS / "05-lamp" / "scene")
    assert findings(ctx) == []
    judged = []
    for view in pieces.contact_pieces(ctx, Bearing.kinds):
        for e in bearing.measure(ctx, view):
            if e.rule == "sink" and e.status in ("pass", "fail"):
                judged.append((view.key, e.part, e.status))
    assert judged == [("lamp:Strip", "switch", "pass")]
    view = next(v for v in pieces.contact_pieces(ctx, Bearing.kinds) if v.key == "lamp:Strip")
    rest = next(e for e in bearing.measure(ctx, view, {"switch"}) if e.rule == "rest")
    assert rest.status == "na" and "neither up nor down" in rest.note
    units = [u for u in Bearing().plants(ctx) if "sinks into" in u.item]
    assert [u.item.split(" sinks")[0] for u in units] == ["lamp:Strip switch"]
    assert plants_caught(Bearing(), ctx)
    assert run_gate([Bearing()], ctx, None).status == "passed"


def test_a_sink_plan_with_no_finite_level_is_proved_on_a_dummy(monkeypatch):
    """`level` is -inf when no contact normal lies within 45 degrees of the contact direction. A
    plant pushed by `_sink_push - level` would then move the part an infinite distance, so that
    part is skipped and the unit lands on the next, or holds the dummy alone: the rule judges these parts,
    so it needs a proof."""
    ctx = tabletop_on_legs()
    real = bearing._sink_plan

    def no_level(piece, part, host):
        entry = real(piece, part, host)
        if entry.status == "ready":
            entry.plan["level"] = -np.inf
        return entry

    assert [u.item for u in Bearing().plants(ctx) if "sinks into" in u.item]  # there is one
    monkeypatch.setattr(bearing, "_sink_plan", no_level)
    (sink,) = units_of(ctx, "sink")
    assert sink.candidates == () and sink.dummy is not None
    verdict = run_gate([Bearing()], ctx, None)
    assert any("proved on a dummy" in x and "(sink rule)" in x for x in verdict.coverage)
    for unit in Bearing().plants(ctx):  # nothing else is moved by an infinite distance either
        for plant in unit.candidates:
            geometry = plant.ctx.pieces[piece_key("kit", "Thing")].parts
            assert all(np.isfinite(tris).all() for tris in geometry.values())


# --- a part that rests on several supports ---------------------------------------------------

# the part that is slid, its supports, and the outer support, for each bridging piece
_TIPPING = {"pallet": ("top_1", ("stringer_1", "stringer_2", "stringer_3"), "stringer_3"),
            "bench": ("seat", ("trestle_l", "trestle_r"), "trestle_r")}


def _slid_past_the_outer_support(piece):
    """The piece with its bridging part slid +x until its centre of mass is `CALIBRATION_FAIL`
    contact lengths past the outer support's far x edge (the seat stays on that support), worked
    out from the fixture's own boxes."""
    make, parts_of = BRIDGES[piece]
    parts = parts_of()
    part, _, outer = _TIPPING[piece]
    far = float(parts[outer].reshape(-1, 3)[:, 0].max())
    shift = far + CALIBRATION_FAIL * SUPPORT_TOUCH - float(geom.centre_of_mass(parts[part])[0])
    return make({part: parts[part] + np.array([shift, 0.0, 0.0])})


def _bridging(ctx):
    """The bridging parts of `kit:Thing` and their supports, from the manifest."""
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    return {p.name: p.rests_on for p in view.parts if p.rests_on}


@pytest.mark.parametrize("piece", sorted(BRIDGES))
def test_an_honest_bridging_piece_passes_bearing(piece):
    ctx = BRIDGES[piece][0]()
    assert Bearing().run(ctx) == []
    text = lines(ctx)
    assert any("rests on several supports: no single surface holds its whole seat; seat rule"
               in line for line in text)
    assert run_gate([Floaters(), Bearing()], ctx, None).status == "passed"


@pytest.mark.parametrize("piece", sorted(_TIPPING))
def test_a_bridging_part_that_would_tip_names_every_support(piece):
    part, supports, _ = _TIPPING[piece]
    moved = _slid_past_the_outer_support(piece)
    assert f"{THING} {part} tips off {', '.join(supports)}" in {f.item for f in findings(moved)}


@pytest.mark.parametrize("piece", sorted(_TIPPING))
def test_a_scoped_run_returns_the_tips_off_item(piece):
    part, supports, _ = _TIPPING[piece]
    moved = _slid_past_the_outer_support(piece)
    item = f"{THING} {part} tips off {', '.join(supports)}"
    assert [f.item for f in findings(moved, only={item})] == [item]


def test_a_bridging_part_sunk_into_one_support_is_judged_per_support():
    depth = CALIBRATION_FAIL * SUPPORT_TOUCH
    bench = bench_ctx({"trestle_l": raised(bench_parts()["trestle_l"], depth)})
    sunk = [f.item for f in findings(bench) if " sinks into " in f.item]
    assert any(i.startswith(f"{THING} seat sinks into trestle_l") for i in sunk)
    assert not any("trestle_r" in i for i in sunk)
    pallet = pallet_ctx({"stringer_2": raised(pallet_parts()["stringer_2"], depth)})
    sunk = [f.item for f in findings(pallet) if f.item.startswith(f"{THING} top_1 sinks")]
    assert any(i.startswith(f"{THING} top_1 sinks into stringer_2") for i in sunk)
    assert not any("stringer_1" in i or "stringer_3" in i for i in sunk)


def test_a_bonded_bridging_part_skips_rest_and_sink():
    glued = bond(bench_ctx())
    assert findings(glued) == []
    text = lines(glued)
    assert any("held bonded" in x and "rest rule" in x and "seat" in x for x in text)
    assert any("held bonded" in x and "sink rule" in x and "seat" in x for x in text)
    short = bond(bench_ctx({"trestle_r": shortened(bench_parts()["trestle_r"], 0.01)}))
    assert f"{THING} seat off trestle_r" in {f.item for f in Floaters().run(short)}


@pytest.mark.parametrize("piece", sorted(BRIDGES))
def test_bridging_plants_are_caught_on_two_pieces_bearing(piece):
    ctx = BRIDGES[piece][0]()
    caught = tried_and_caught(Bearing(), ctx)
    parts = BRIDGES[piece][1]()
    named = _bridging(ctx)
    small = min(named, key=lambda n: float(np.linalg.norm(np.ptp(parts[n].reshape(-1, 3), axis=0))))
    assert f"{THING} {small} tips off {', '.join(named[small])}" in caught
    assert any(i.startswith(f"{THING} {small} sinks into {named[small][0]}") for i in caught)


def test_a_bridging_support_with_no_geometry_raises():
    ctx = bench_ctx(parts={"trestle_r": np.zeros((0, 3, 3))})
    with pytest.raises(ManifestError, match="rests on 'trestle_r', which has no geometry"):
        Bearing().run(ctx)


def test_a_piece_with_no_bridging_part_gets_the_same_bearing_units():
    assert [u.item for u in Bearing().plants(stack()) if not u.not_applicable] == [
        "kit:Thing block tips off slab", "kit:Thing block overhangs slab",
        "kit:Thing block sinks into slab 42.6 mm"]


def solid_part_names(ctx) -> list[str]:
    return [p.name for view in pieces.contact_pieces(ctx, Bearing.kinds)
            for p in view.parts if p.solid and len(p.tris)]


def same_geometry(a, b) -> bool:
    return a.pieces.keys() == b.pieces.keys() and all(
        a.pieces[k].parts.keys() == b.pieces[k].parts.keys()
        and all(np.array_equal(a.pieces[k].parts[n], b.pieces[k].parts[n])
                for n in a.pieces[k].parts)
        for k in a.pieces)


def test_a_real_run_and_its_plants_plan_each_part_once(monkeypatch):
    ctx = stack()
    calls = []
    real = bearing._plan_part
    monkeypatch.setattr(bearing, "_plan_part",
                        lambda piece, part: calls.append(part.name) or real(piece, part))
    check = Bearing()
    check.run(ctx)
    check.coverage(ctx)
    check.plants(ctx)
    assert sorted(calls) == sorted(solid_part_names(ctx))


@pytest.mark.parametrize("make", [
    stack, tabletop_on_legs, hanging_clamp, lambda: bolted_post(sunk=0.012), wedge_on_block])
def test_plants_after_a_real_run_equal_plants_of_a_fresh_check(make):
    ctx = make()
    used = Bearing()
    used.run(ctx)
    used_plants, fresh_plants = used.plants(ctx), Bearing().plants(ctx)
    assert used_plants
    for mine, fresh in zip(used_plants, fresh_plants, strict=True):
        assert mine.item == fresh.item
        assert [p.label for p in mine.candidates] == [p.label for p in fresh.candidates]
        for a, b in zip(mine.candidates, fresh.candidates, strict=True):
            assert same_geometry(a.ctx, b.ctx)


def _builds(monkeypatch, scope) -> int:
    from model_kit.core.checks.coverage import Coverage
    from model_kit.core.errors import BlindCheck
    count = [0]
    original = bearing._Piece.__init__

    def counted(self, *args, **kwargs):
        count[0] += 1
        original(self, *args, **kwargs)

    monkeypatch.setattr(bearing._Piece, "__init__", counted)
    check = Bearing()
    try:
        run_gate([check, Coverage([check], scope)], stack(), None, scope=scope)
    except BlindCheck:
        pass
    return count[0]


def test_a_run_scoped_to_every_piece_builds_no_more_plans_than_the_full_run(monkeypatch):
    from model_kit.core.scope import Scope
    keys = frozenset(stack().pieces)
    full = _builds(monkeypatch, None)
    assert _builds(monkeypatch, Scope(keys)) <= full


# --- a contact by an edge alone -----------------------------------------------------------------


def _just_past(piece, off, up):
    """The piece with its bridging part level with its supports' ends and `off` clear of them,
    `up` above their tops: nothing lies under it."""
    make, parts_of = BRIDGES[piece]
    parts = parts_of()
    part, supports, _ = _TIPPING[piece]
    end = max(float(parts[s].reshape(-1, 3)[:, 2].max()) for s in supports)
    start = float(parts[part].reshape(-1, 3)[:, 2].min())
    return make({part: parts[part] + np.array([0.0, up, end + off - start])})


@pytest.mark.parametrize("up", [0.0, 0.5])
@pytest.mark.parametrize("off", [0.2, 0.8])
@pytest.mark.parametrize("piece", sorted(BRIDGES))
def test_a_bridging_part_just_past_its_supports_tips(piece, off, up):
    """Offsets in contact lengths: the least is well over float noise."""
    part, supports, _ = _TIPPING[piece]
    ctx = _just_past(piece, off * SUPPORT_TOUCH, up * SUPPORT_TOUCH)
    deep = float(np.ptp(BRIDGES[piece][1]()[part].reshape(-1, 3)[:, 2]))
    got = items(ctx)[f"{THING} {part} tips off {', '.join(supports)}"]
    assert "by an edge alone" in got
    assert mm_in(got, "outline") == pytest.approx(1000 * (deep / 2 + off * SUPPORT_TOUCH), abs=0.01)
    assert run_gate([Bearing(), Floaters()], ctx, None).status == "failed"


EASE = 0.25 * SUPPORT_TOUCH  # a fixture's eased corner, a fifth of a millimetre


def _eased(tris, chords):
    """The box of these bounds with its lower edge at the least z cut back by `EASE`: a chamfer
    (one chord) or a round."""
    (x0, y0, z0), (x1, y1, z1) = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
    turn = np.radians(180.0 + 90.0 * np.arange(chords + 1) / chords)
    low = list(zip(z0 + EASE * (1.0 + np.cos(turn)), y0 + EASE * (1.0 + np.sin(turn)), strict=True))
    return prism(low + [(z1, y0), (z1, y1), (z0, y1)], x0, x1)[:, ::-1][..., [2, 1, 0]]


@pytest.mark.parametrize("chords", [1, 3])
@pytest.mark.parametrize("off", [0.2, 0.5])
@pytest.mark.parametrize("piece", sorted(BRIDGES))
def test_an_eased_bridging_part_just_past_its_supports_tips(piece, off, chords):
    """The eased corner reaches the supports' side faces within float noise, over an area that is
    all height: it is still an edge."""
    make, parts_of = BRIDGES[piece]
    part, supports, _ = _TIPPING[piece]
    moved = _just_past(piece, off * SUPPORT_TOUCH, 0.0)
    tris = next(p for p in next(pieces.measured_pieces(moved, {"assembly"})).parts
                if p.name == part).tris
    ctx = make({part: _eased(tris, chords)})
    got = items(ctx)[f"{THING} {part} tips off {', '.join(supports)}"]
    assert "by an edge alone" in got
    assert run_gate([Bearing(), Floaters()], ctx, None).status == "failed"
    in_place = make({part: _eased(parts_of()[part], chords)})
    assert entry(in_place, part, "rest").status == "pass"


@pytest.mark.parametrize("chords", [1, 3])
@pytest.mark.parametrize(("host", "block"), [
    (((-0.1, 0.0, -0.1), (0.1, 0.5, 0.1)), ((-0.1, 0.5, 0.1), (0.1, 0.6, 0.3))),
    (((-0.6, 0.0, -0.05), (0.6, 0.9, 0.05)), ((-0.3, 0.9, 0.05), (0.3, 0.93, 0.25)))])
def test_an_eased_part_just_past_its_one_support_tips(host, block, chords):
    """With one support the corner's height alone would give the whole patch a width."""
    past = np.array([0.0, 0.0, 0.3 * SUPPORT_TOUCH])
    ctx = viewed(make_ctx({"post": box(*host), "block": _eased(box(*block) + past, chords)},
                          {"block": {"on": "post"}}), SUPPORT_TOUCH)
    assert "by an edge alone" in items(ctx)[f"{THING} block tips off post"]


def _along_x(profile, x0, x1):
    """The convex (z, y) `profile` run along x."""
    return prism(profile, x0, x1)[:, ::-1][..., [2, 1, 0]]


def _bench_on(profile, off, low=0.0):
    """The bench on trestles of this (z, y) profile, its seat `off` past their +z side at the top and
    `low` under it."""
    seat = bench_parts()["seat"]
    trestles = {name: _along_x(profile, x, x + 0.08)
                for name, x in (("trestle_l", -0.74), ("trestle_r", 0.66))}
    assert all(geom.is_closed(t) and geom.signed_volume(t) > 0.0 for t in trestles.values())
    return bench_ctx({**trestles, "seat": seat + np.array([0.0, -low, 0.3 + off])})


def _splayed(degrees):
    """A trestle's (z, y) profile, 0.42 m high, whose sides lean out to the floor."""
    out = 0.15 + 0.42 * np.tan(np.radians(degrees))
    return [(-out, 0.0), (out, 0.0), (0.15, 0.42), (-0.15, 0.42)]


def _eased_top(ease, chords):
    """A trestle's (z, y) profile whose +z top edge is cut back by `ease`: a chamfer (one chord) or a
    round."""
    turn = np.radians(90.0 * np.arange(chords + 1) / chords)
    top = zip(0.15 - ease * (1.0 - np.cos(turn)), 0.42 - ease * (1.0 - np.sin(turn)), strict=True)
    return [(-0.15, 0.0), (0.15, 0.0), *top, (-0.15, 0.42)]


def _shelf_on_turned_legs(degrees, off):
    """A shelf `off` past the tops of two turned legs that widen to the floor."""
    foot = 0.05 + 0.4 * np.tan(np.radians(degrees))
    leg = lathe([(0.0, 0.0), (foot, 0.0), (0.05, 0.4), (0.0, 0.4)], sides=32)
    parts = {"leg_l": leg - [0.4, 0.0, 0.0], "leg_r": leg + [0.4, 0.0, 0.0],
             "shelf": box((-0.5, 0.4, 0.05 + off), (0.5, 0.42, 0.25 + off))}
    return viewed(make_ctx(parts, {"shelf": {"rests_on": ["leg_l", "leg_r"]}}), SUPPORT_TOUCH)


@pytest.mark.parametrize("off", [-0.3, 0.1, 0.3, 0.8])
@pytest.mark.parametrize("degrees", [0.5, 2, 5, 15, 35])
@pytest.mark.parametrize(("make", "item"), [
    (lambda deg, off: _bench_on(_splayed(deg), off), "seat tips off trestle_l, trestle_r"),
    (_shelf_on_turned_legs, "shelf tips off leg_l, leg_r")], ids=["bench", "shelf"])
def test_a_part_past_supports_that_lean_out_to_the_floor_tips(make, item, degrees, off):
    """Offsets in contact lengths, the first still on the tops by a third of one. The leaning sides
    lie within the contact length of the part over a strip that only its offset makes."""
    ctx = make(degrees, off * SUPPORT_TOUCH)
    got = items(ctx)[f"{THING} {item}"]
    assert off < 0.2 or "by an edge alone" in got
    assert run_gate([Bearing(), Floaters()], ctx, None).status == "failed"


@pytest.mark.parametrize("off", [-0.0004, 0.0, 0.0003])
@pytest.mark.parametrize(("ease", "chords"), [(0.0003, 1), (0.0005, 1), (0.0002, 3), (0.001, 4)])
def test_a_part_past_an_eased_support_tips(ease, chords, off):
    ctx = _bench_on(_eased_top(ease, chords), off)
    assert f"{THING} seat tips off trestle_l, trestle_r" in items(ctx)


@pytest.mark.parametrize("low", [0.05, 0.2, 0.4])
@pytest.mark.parametrize("off", [-0.3, 0.0, 0.2])
def test_a_part_a_little_lower_than_a_chamfered_support_still_tips(low, off):
    """In contact lengths. Its side does not reach down to the support's, so nothing joins them."""
    ctx = _bench_on(_eased_top(0.0005, 1), off * SUPPORT_TOUCH, low * SUPPORT_TOUCH)
    assert f"{THING} seat tips off trestle_l, trestle_r" in items(ctx)


@pytest.mark.parametrize("profile", [_splayed(5), _splayed(35), _eased_top(0.0005, 1)])
def test_a_part_in_its_place_on_such_supports_passes(profile):
    assert entry(_bench_on(profile, -0.3), "seat", "rest").status == "pass"


def test_a_hanging_part_past_supports_that_lean_out_to_the_top_swings():
    beam = [(-0.15, 1.0), (0.15, 1.0), (0.17, 1.1), (-0.17, 1.1)]
    parts = {"beam_l": _along_x(beam, -0.74, -0.66), "beam_r": _along_x(beam, 0.66, 0.74),
             "sign": box((-0.9, 0.96, 0.1504), (0.9, 1.0, 0.4504))}
    ctx = viewed(make_ctx(parts, {"sign": {"rests_on": ["beam_l", "beam_r"]}},
                          hosts=["beam_l", "beam_r"]), SUPPORT_TOUCH)
    got = items(ctx)[f"{THING} sign swings off beam_l, beam_r"]
    assert got.startswith("hangs on ") and "by an edge alone" in got


def _trim_on_a_shelf_edge():
    """A trim strip stuck on a shelf's front edge: a flange under one contact length high on the
    face, and a lip a tenth of one over the top."""
    t = SUPPORT_TOUCH
    lip = box((-0.3, 0.42, -0.1 * t), (0.3, 0.42 + 4 * t, 4 * t))
    flange = box((-0.29, 0.42 - 0.7 * t, 0.0), (0.29, 0.42 + t, 3 * t))
    return viewed(make_ctx({"shelf": box((-0.3, 0.0, -0.2), (0.3, 0.42, 0.0)),
                            "trim": np.concatenate([lip, flange])}, {"trim": {"on": "shelf"}}),
                  SUPPORT_TOUCH)


@pytest.mark.parametrize(("make", "part"), [
    (_trim_on_a_shelf_edge, "trim"),
    # set lower than the tops, by less than a contact length: beside them, a limit the rules state
    (lambda: _bench_on(_splayed(0), 0.0, low=0.5 * SUPPORT_TOUCH), "seat"),
    (lambda: _bench_on(_splayed(5), 0.0, low=0.5 * SUPPORT_TOUCH), "seat")])
def test_a_side_contact_near_the_top_edge_may_be_a_joint(make, part):
    got = entry(make(), part, "rest")
    assert (got.status, got.note) == ("na", "its patch faces neither up nor down as a whole")


def test_a_face_is_read_by_the_piece_and_by_the_run():
    """A square face on a long edge line: only the piece's own extent shows it. A disc cut into
    thin sectors: only the run of them does. A line shows neither way."""
    def patch(*polygons):
        out = np.full((len(polygons), 8, 3), np.nan)
        for k, corners in enumerate(polygons):
            out[k, : len(corners)] = corners
        return out

    noise = 0.01
    square = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    line = [(1, 0, 0), (1000, 0, 0)]
    turn = 2.0 * np.pi * np.arange(401) / 400
    disc = [[(0, 0, 0), (np.cos(a), np.sin(a), 0), (np.cos(b), np.sin(b), 0)]
            for a, b in itertools.pairwise(turn)]
    assert _faces.has_face(patch(square, line), noise)
    assert _faces.has_face(patch(*disc), noise)
    assert not _faces.has_face(patch(line, line), noise)


def _sign_past_its_beams():
    """A sign 0.4 mm past the ends of two beams, level with their undersides: nothing is over it."""
    parts = {"beam_l": box((-0.74, 1.0, -0.15), (-0.66, 1.1, 0.15)),
             "beam_r": box((0.66, 1.0, -0.15), (0.74, 1.1, 0.15)),
             "sign": box((-0.9, 0.96, 0.1504), (0.9, 1.0, 0.4504))}
    return viewed(make_ctx(parts, {"sign": {"rests_on": ["beam_l", "beam_r"]}},
                           hosts=["beam_l", "beam_r"]), SUPPORT_TOUCH)


def _clamp_past_its_rail():
    """A clamp 100 mm wide under a rail that ends at x 0.4, half a contact length past that end."""
    return hanging_clamp(x=0.45 + 0.5 * TOUCH)


@pytest.mark.parametrize(("make", "item", "outline"), [
    (_sign_past_its_beams, "sign swings off beam_l, beam_r", 0.1504),
    (_clamp_past_its_rail, "clamp swings off rail", 0.05 + 0.5 * TOUCH)])
def test_a_hanging_part_just_past_its_support_swings(make, item, outline):
    got = items(make())[f"{THING} {item}"]
    assert got.startswith("hangs on ") and "by an edge alone" in got
    assert mm_in(got, "outline") == pytest.approx(1000 * outline, abs=0.01)
    assert run_gate([Bearing(), Floaters()], make(), None).status == "failed"


def _corner_bar():
    posts = {"post_l": box((-0.5, 0.0, -0.1), (-0.4, 0.6, 0.1)),
             "post_r": box((0.4, 0.0, -0.1), (0.5, 0.6, 0.1))}
    return make_ctx(posts | {"bar": box((-0.4, 0.2, 0.1), (0.4, 0.3, 0.2))},
                    {"bar": {"rests_on": ["post_l", "post_r"]}})


def _corner_block():
    return make_ctx({"post": box((-0.1, 0.0, -0.1), (0.1, 0.5, 0.1)),
                     "block": box((0.1, 0.2, 0.1), (0.3, 0.4, 0.3))}, {"block": {"on": "post"}})


@pytest.mark.parametrize(("make", "item"), [(_corner_bar, "bar tips off post_l, post_r"),
                                            (_corner_block, "block tips off post")])
def test_a_part_that_touches_only_an_upright_edge_is_held_by_nothing(make, item):
    assert "by an edge alone" in items(make())[f"{THING} {item}"]


def test_a_board_short_of_both_supports_is_named_and_never_a_pass():
    gap = 0.3 * SUPPORT_TOUCH
    ctx = bench_ctx({"seat": box((-0.66 + gap, 0.42, -0.15), (0.66 - gap, 0.46, 0.15))})
    got = entry(ctx, "seat", "rest")
    assert got.status == "na" and "by edges alone" in got.note


def _side_dot():
    """A marker dot 1.2 mm across set on a neck's side, 0.2 mm under its top edge, seen from so far
    that the contact length is wider than the dot. Its contact is small and has an area."""
    neck = box((-0.3, 0.0, -0.025), (0.3, 0.02, 0.025))
    dot = box((-0.0006, 0.0186, 0.025), (0.0006, 0.0198, 0.027))
    return viewed(make_ctx({"neck": neck, "dot": dot}, {"dot": {"on": "neck"}}, hosts=["neck"]),
                  0.0016)


def _long_rail(on_posts):
    """A closed rail 1.5 m long on two 2 mm square feet, on a wall or across two posts: each foot
    is a face, though the feet's area is under float noise times the 1.5 m between them."""
    foot, xs, zs = 0.002, (-0.75, -0.748, 0.748, 0.75), (0.0, 0.05, 0.052)
    cells, tris = {(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)}, []
    for i, k in sorted(cells):
        faces = box((xs[i], 1.0, zs[k]), (xs[i + 1], 1.0 + foot, zs[k + 1]))
        tris += [*faces[:4]]
        for near, at in (((i + 1, k), 4), ((i - 1, k), 6), ((i, k + 1), 8), ((i, k - 1), 10)):
            tris += [] if near in cells else [*faces[at:at + 2]]
    if not on_posts:
        return viewed(make_ctx({"wall": box((-1.0, 0.0, -0.1), (1.0, 2.0, 0.0)),
                                "rail": np.array(tris)}, {"rail": {"on": "wall"}},
                               hosts=["wall"]), SUPPORT_TOUCH)
    return viewed(make_ctx({"post_l": box((-0.78, 0.0, -0.08), (-0.70, 1.2, 0.0)),
                            "post_r": box((0.70, 0.0, -0.08), (0.78, 1.2, 0.0)),
                            "rail": np.array(tris)},
                           {"rail": {"rests_on": ["post_l", "post_r"]}}), SUPPORT_TOUCH)


def _round_footed_rail(sides, on_posts):
    """A closed rail 6 m long on two round feet 2 mm across, on a wall or across two posts. Each
    foot's cap is a fan of triangles thinner than float noise; the cap is a face."""
    feet = [cylinder((x, 1.0), 0.001, 0.0, 0.002, sides=sides)[:, ::-1][..., [0, 2, 1]]
            for x in (-2.99, 2.99)]
    rail = np.concatenate([box((-3.0, 0.98, 0.002), (3.0, 1.02, 0.05)), *feet])
    if not on_posts:
        return viewed(make_ctx({"wall": box((-3.25, 0.0, -0.1), (3.25, 2.0, 0.0)), "rail": rail},
                               {"rail": {"on": "wall"}}, hosts=["wall"]), SUPPORT_TOUCH)
    return viewed(make_ctx({"post_l": box((-3.03, 0.0, -0.08), (-2.95, 1.2, 0.0)),
                            "post_r": box((2.95, 0.0, -0.08), (3.03, 1.2, 0.0)), "rail": rail},
                           {"rail": {"rests_on": ["post_l", "post_r"]}}), SUPPORT_TOUCH)


@pytest.mark.parametrize(("make", "part"), [
    (frame_ctx, "rail"), (sideways, "shelf"), (_side_dot, "dot"),
    (lambda: _long_rail(False), "rail"), (lambda: _long_rail(True), "rail"),
    (lambda: _round_footed_rail(64, False), "rail"),
    (lambda: _round_footed_rail(96, True), "rail")])
def test_a_side_contact_with_an_area_is_not_an_edge(make, part):
    got = entry(make(), part, "rest")
    assert (got.status, got.note) == ("na", "its patch faces neither up nor down as a whole")


# --- a thin ring with no room to overhang -------------------------------------------------------


def _lone_hub():
    """The snug hub with no ring over it: 0.5 mm of play, and 0.5 mm from its rim to the
    shoulder's, so it meets the sleeve before it can overhang."""
    ctx = lamp_fitter(snug=True)
    view = next(pieces.measured_pieces(ctx, {"assembly"}))
    ctx = pieces.with_geometry(ctx, view, {p.name: p.tris for p in view.parts if p.name != "ring"})
    return pieces.with_piece(ctx, "kit", "Thing", dataclasses.replace(
        view.piece, parts=tuple(p for p in view.piece.parts if p.name != "ring")))


def _square_trim():
    """A trim ring 1 mm thick on the ledge of a square post, with the hub's play and room."""
    def ring(half, y):
        return np.array([(-half, y, -half), (-half, y, half), (half, y, half), (half, y, -half)])

    (ob, ot), (ib, it) = ([ring(half, y) for y in (0.3, 0.32)] for half in (0.0395, 0.0385))
    tris = []
    for k in range(4):
        j = (k + 1) % 4
        for a, b, c, d in ((ob[k], ob[j], ot[j], ot[k]), (ib[j], ib[k], it[k], it[j]),
                           (ot[k], ot[j], it[j], it[k]), (ib[k], ib[j], ob[j], ob[k])):
            tris += [[a, b, c], [a, c, d]]
    post = np.concatenate([box((-0.04, 0.0, -0.04), (0.04, 0.3, 0.04)),
                           box((-0.038, 0.3, -0.038), (0.038, 0.5, 0.038))])
    return viewed(make_ctx({"post": post, "trim": np.array(tris)}, {"trim": {"on": "post"}},
                           hosts=["post"]), CLAMP_CONTACT)


@pytest.mark.parametrize(("make", "part"), [(_lone_hub, "hub"), (_square_trim, "trim")])
def test_a_thin_ring_with_no_room_to_overhang_is_gated_on_the_dummy(make, part, monkeypatch):
    """No slide can show an overhang on it, so the added specimen proves the seat rule and a line
    says so; a seat rule that sees nothing still stops the gate."""
    verdict = run_gate([Bearing(), Floaters()], make(), None)
    assert verdict.status == "passed"
    assert any("proved on a dummy" in x and f" {part} overhangs " in x for x in verdict.coverage)
    monkeypatch.setitem(bearing._JUDGE, bearing.SEAT, lambda piece, mesh, entry: bearing.Entry(
        bearing.SEAT, mesh.name, "pass", plan=entry.plan))
    with pytest.raises(BlindCheck, match=f"{part} overhangs"):
        run_gate([Bearing(), Floaters()], make(), None)


def test_the_overlap_of_many_faces_is_the_same_by_either_route(monkeypatch):
    # past a block of pairs the faces are paired by a search, not each against every other
    under = wavy_grid(11, 12)
    part = wavy_grid(14, 14)[:, ::-1] + [0.013, 0.0005, 0.017]
    dense = bearing.contact_overlap(part, under, 0.004, 0.004, 1e-6)
    asked, near = [], geom.near_pairs
    monkeypatch.setattr(geom, "near_pairs", lambda *a: asked.append(1) or near(*a))
    monkeypatch.setattr(geom, "PAIR_BLOCK", 256)
    searched = bearing.contact_overlap(part, under, 0.004, 0.004, 1e-6)
    assert asked and len(dense[0]) > 256
    for one, other in zip(dense, searched, strict=True):
        np.testing.assert_array_equal(one, other)


# --- a fastener in an open host -----------------------------------------------------------------


def opened(ctx, row=2):
    """The scene with one triangle of the post's underside gone."""
    post = ctx.pieces["kit:Thing"].parts["post"]
    assert np.ptp(post[row][:, 1]) == 0.0 and post[row][0, 1] == 0.0
    return with_parts(ctx, post=np.delete(post, row, axis=0))


def test_a_bolt_in_an_open_post_is_unmeasured_and_not_a_loose_bolt():
    sound = bolted_post(0.02)
    assert findings(sound) == []
    ctx = opened(sound)
    assert findings(ctx) == []
    (line,) = [x for x in Bearing().coverage(ctx) if "whether bolt lies in it" in x]
    assert isinstance(line, Unmeasured) and "post is an open mesh" in line
    assert run_gate([Bearing()], ctx, None).status == "partial"  # and no BlindCheck: the dummy is caught


def test_a_bored_open_post_that_rings_the_bolt_still_holds_it():
    # a hole down from the top, and a triangle gone from the outer wall
    bored = (cap(0.05, 0.0055, -0.4, -0.34, 0.0) * [1.0, -1.0, 1.0])[:, ::-1]
    ctx = with_parts(bolted_post(0.05), post=bored)
    assert findings(ctx) == []
    open_post = with_parts(ctx, post=bored[1:])
    assert findings(open_post) == []
    assert not [x for x in Bearing().coverage(open_post) if "bolt lies in it" in x]
