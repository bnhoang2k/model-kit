"""The rules of a check whose rules share an item: each is tried, caught and lost on its own.

A finding on an item names no rule in its line, so before a plant named its rule a sibling's finding
could answer for a blind one. Here each rule in turn is made blind by dropping only its findings, on a
clean scene, and the gate must stop and name it. The tests that patch a check's core
(`test_*_plants_blind.py`) stay beside this one: a plant built from the check's own verdict would
vanish with a blind core, and only they show that.
"""

import ast
import dataclasses
import inspect
from functools import cache, partial
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import checks, gate
from model_kit.core.allow import Allowlist
from model_kit.core.checks import (
    bake_files,
    bearing,
    bend_quality,
    clearance,
    clip_hygiene,
    connectors,
    coplanar,
    coverage,
    detail,
    done,
    export_hygiene,
    floaters,
    frames,
    inset_seat,
    lightmap_overlap,
    markings,
    material_export,
    mirror_pair,
    near_crease,
    no_fallback,
    overlap,
    receiver,
    sides,
    stress_poses,
    topology,
    trace,
)
from model_kit.core.checks.bake_files import BakeFiles
from model_kit.core.checks.bearing import Bearing
from model_kit.core.checks.bend_quality import BendQuality
from model_kit.core.checks.branching import (
    FloorOrganic,
    LeafAngle,
    LimbSeat,
    ReferenceRange,
    SkeletonMatch,
    floor,
    leaf_angle,
    limb_seat,
    reference_range,
    skeleton_match,
)
from model_kit.core.checks.clearance import Clearance
from model_kit.core.checks.clip_hygiene import ClipHygiene
from model_kit.core.checks.connectors import Connectors
from model_kit.core.checks.coplanar import Coplanar
from model_kit.core.checks.coverage import Coverage
from model_kit.core.checks.detail import Detail
from model_kit.core.checks.done import Done
from model_kit.core.checks.export_hygiene import ExportHygiene
from model_kit.core.checks.floaters import Floaters
from model_kit.core.checks.frames import Frames
from model_kit.core.checks.inset_seat import InsetSeat
from model_kit.core.checks.lightmap_overlap import LightmapOverlap
from model_kit.core.checks.markings import Markings
from model_kit.core.checks.material_export import MaterialExport
from model_kit.core.checks.mirror_pair import MirrorPair
from model_kit.core.checks.near_crease import NearCrease
from model_kit.core.checks.no_fallback import NoFallback
from model_kit.core.checks.overlap import Overlap
from model_kit.core.checks.receiver import Receiver
from model_kit.core.checks.sides import Sides
from model_kit.core.checks.stress_poses import StressPoses
from model_kit.core.checks.topology import Topology
from model_kit.core.checks.trace import Trace
from model_kit.core.errors import BlindCheck
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured, run_gate
from model_kit.core.scope import Scope

from ..bodies.humanoid import humanoid_scene
from ..bodies.worm import worm_scene
from . import manifest_scenes
from . import test_clip_hygiene as hygienic
from . import test_coplanar as flat
from . import test_export_hygiene as hygiene
from . import test_frame_joint_plants_blind as frame_joint
from . import test_inset_seat as insets
from . import test_near_crease as creases
from . import test_no_fallback as fallback
from . import test_overlap as overlaps
from .assembly_scenes import make_ctx, with_mount, with_piece, with_stool
from .bake_scenes import LAID_OUT
from .bake_scenes import REFLECTION_SCENES as REFLECTING
from .bake_scenes import SCENES as BAKED
from .bake_scenes import SEAM_SCENES as SEAMED
from .bearing_scenes import bolted_post, hanging_clamp, held_bar, sideways, stack
from .branching import test_reference_range as ranges
from .branching.test_branching_plants_blind import bud, card, leafless, tree
from .furniture_scenes import furniture_ctx
from .material_scenes import panel_row, plank_shelf
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base
from .support_scenes import bench_ctx, pallet_ctx
from .test_clearance import THIN, fixed_to_wall, plugged, shop_with_lamp_resting
from .test_detail import leg

TRACE = frame_joint.SCENES["trace"][2]

def norooted():
    """The small tree with no limb marked rooted or buried: a dummy shows those rules."""
    ctx = leafless()
    (key, sk), = ctx.skeletons.items()
    none = np.zeros(len(sk.limb_id), dtype=bool)
    # lifted clear of the soil, as every limb is then a free one
    up = dataclasses.replace(sk, rooted=none, buried=none, pts=sk.pts + np.array([0.0, 1.0, 0.0]))
    return dataclasses.replace(ctx, skeletons={key: up})


def selfish():
    """A lead whose two ends are both on its own piece: no plug seats."""
    ctx = make_ctx()
    (conn,) = ctx.packs["kit"].pieces["Lead"].connectors
    return with_piece(ctx, "Lead", connectors=(dataclasses.replace(
        conn, ends=(conn.ends[1], conn.ends[1])),))


def unread():
    """A guest on a mount that names no host part: its touch cannot be read."""
    return with_mount(make_ctx(), "Rack", "cup", part=None)


def deck(**fields):
    """The deck and the doll that stands at it, with these fields of the scene replaced."""
    return lambda: dataclasses.replace(manifest_scenes.make_ctx(), **fields)


def bare_deck():
    """The deck with a use station and no hold, seat or mount, placed by a clip with no holds."""
    ctx = manifest_scenes.make_ctx()
    ctx = manifest_scenes.with_piece(ctx, "Deck", holds=(), seats=(), mounts=())
    play = dataclasses.replace(ctx.clips["play"], holds=())
    return dataclasses.replace(ctx, clips={"play": play})


def holdless():
    """The deck whose clip and mirrored clip have key targets and no hold."""
    ctx = manifest_scenes.make_ctx()
    return dataclasses.replace(ctx, clips={
        name: dataclasses.replace(clip, holds=()) for name, clip in ctx.clips.items()})


class Covered(Coverage):
    """Coverage in a run beside floaters, which measures every part of the scenes below."""

    def __init__(self):
        super().__init__([Floaters()])


# name: (the check, its module, its clean scenes). On each scene every rule the check lists in
# `rules` must have a unit, and each rule that plants a fault is made blind in turn.
TAGGED = {
    "trace": (Trace, trace, (TRACE,)),
    "floor-organic": (FloorOrganic, floor, (bud("tiny-spiral"), card("tiny-spiral"), leafless,
                                            norooted)),
    "limb-seat": (LimbSeat, limb_seat, (bud("tiny-buds"), leafless)),
    "skeleton-match": (SkeletonMatch, skeleton_match, (bud("tiny-buds"), card("tiny-buds"))),
    "leaf-angle": (LeafAngle, leaf_angle, (tree(0),)),
    "connectors": (Connectors, connectors, (make_ctx, lambda: with_mount(
        make_ctx(), "Rack", "jack", kind="rest"), selfish)),
    "receiver": (Receiver, receiver, (make_ctx, with_stool, unread)),
    "frames": (Frames, frames, (manifest_scenes.make_ctx, deck(clips={}, layouts={}), bare_deck)),
    "sides": (Sides, sides, (manifest_scenes.make_ctx, deck(clips={}), deck(samples={}))),
    "bearing": (Bearing, bearing, (stack, hanging_clamp, sideways, lambda: bolted_post(0.03),
                                   held_bar)),
    "export-hygiene": (ExportHygiene, export_hygiene, (hygiene.clean, hygiene.placed,
                                                       hygiene.clean_with_idle_clip)),
    "no-fallback": (NoFallback, no_fallback, (fallback.scene,)),
    "material-export": (MaterialExport, material_export, (panel_row, plank_shelf)),
    "bake-files": (BakeFiles, bake_files, (*BAKED.values(), *REFLECTING.values(), *LAID_OUT.values())),
    "reference-range": (ReferenceRange, reference_range, (
        *(partial(ranges.piece_scene, path, 1) for path in ranges.SPECIES), ranges.leafless_scene,
        ranges.branched_from_above_the_soil)),
    "coplanar": (Coplanar, coplanar, (flat.lifted_mark_scene, partial(flat.slabs, 0.02))),
    "overlap": (Overlap, overlap, (overlaps.make_ctx, overlaps.thin_rod,
                                   partial(overlaps.make_ctx, rod=False))),
    "clip-hygiene": (ClipHygiene, clip_hygiene, (hygienic.make_ctx,
                                                 partial(hygienic.make_ctx, loop=True))),
    "coverage": (Covered, coverage, (overlaps.make_ctx, lambda: piece_ctx(post_on_base()))),
    "done": (Done, done, (manifest_scenes.make_ctx,)),
    "mirror-pair": (MirrorPair, mirror_pair, (manifest_scenes.make_ctx, holdless)),
    "markings": (Markings, markings, (lambda: furniture_ctx("Label"),
                                      lambda: piece_ctx(post_on_base()))),
    "stress-poses": (StressPoses, stress_poses, (worm_scene, humanoid_scene)),
    "bend-quality": (BendQuality, bend_quality, (worm_scene,)),
    "lightmap-overlap": (LightmapOverlap, lightmap_overlap, (*BAKED.values(), SEAMED["slab"])),
    "clearance": (Clearance, clearance, (lambda: plugged(touch=THIN), shop_with_lamp_resting,
                                         fixed_to_wall)),
    "topology": (Topology, topology, (lambda: piece_ctx(post_on_base()),
                                      lambda: furniture_ctx("Label"))),
    "floaters": (Floaters, floaters, (lambda: piece_ctx(post_on_base(), {"post": {"on": "base"}}),
                                      bench_ctx, pallet_ctx)),
    "near-crease": (NearCrease, near_crease, (
        lambda: creases.scene(creases.lathe_parts(), bits=14), creases.animal)),
    "inset-seat": (InsetSeat, inset_seat, (
        insets.thing_scene, insets.plaque_scene,
        lambda: insets.scene({"mark": insets.patch()}, insets.MARK_SPEC))),
    "detail": (Detail, detail, (lambda: leg(32)[0], lambda: leg(20, distance=5.0)[0])),
}

# The checks of one rule, with what it says. Each finding and each plant is of that rule, so any
# plant the check catches proves it and a tag would add nothing. A second rule needs `TAGGED`.
ONE_RULE = {
    "must-touch": "a hold's hand is no further from its surface than the budget",
    "reach": "a target is no further than its chain reaches",
    "crossings": "two solid parts do not share more depth than the limit",
    "take-apart": "two groups do not cut through each other as they move apart",
    "solver-error": "an effector is on its target at the target's key",
    "crossing-organic": "two limbs do not overlap",
    "near-miss-organic": "two limbs do not almost touch",
    "taper": "a limb's radius does not rise toward its tip",
    "keep-off": "a mount is clear of a keep-off point",
    "mirror-exact": "a mirrored part has its source's triangles",
    "seat-fit": "a bone's head is past the seat's front edge",
    "markings-flush": "a solid part does not lie flush with its host",
    "lightmap-density": "a placement's light does not change with density",
    "seam-jump": "light does not step across a seam",
    "standing": "a placement nothing holds has its lowest point at the layout's floor",
    "pattern-blank": "a picture is not of one code",
}
SCENES = [(name, k) for name, (_, _, scenes) in TAGGED.items() for k in range(len(scenes))]


def finding_calls(module) -> list[ast.Call]:
    return finding_calls_in(inspect.getsource(module))


def finding_calls_in(source: str) -> list[ast.Call]:
    return [node for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Finding"]


def tagged(call: ast.Call) -> bool:
    return len(call.args) == 4 or any(k.arg == "rule" for k in call.keywords)


def test_every_registered_check_names_its_rules_or_is_listed_as_one_rule():
    """Over the gate's own registry, so a new check cannot be left out."""
    assert not set(TAGGED) & set(ONE_RULE)
    assert set(TAGGED) | set(ONE_RULE) == set(gate.CHECKS)
    assert {n for n, check in gate.CHECKS.items() if getattr(check, "rules", ())} == set(TAGGED)
    assert all(issubclass(make, gate.CHECKS[name]) for name, (make, _, _) in TAGGED.items())


def test_every_finding_of_a_check_module_names_a_rule_but_the_one_of_a_one_rule_check():
    """Every module of the checks package, so a finding made in a helper is read too. One untagged
    finding is allowed in the module of a one-rule check; a second one may be a second rule."""
    untagged = {}
    for path in Path(checks.__file__).parent.rglob("*.py"):
        calls = [c for c in finding_calls_in(path.read_text()) if not tagged(c)]
        if calls:
            untagged[path] = len(calls)
    assert untagged == {Path(inspect.getfile(gate.CHECKS[name])): 1 for name in ONE_RULE}


@cache
def units_of(name, scene) -> list[PlantUnit]:
    make_check, _, scenes = TAGGED[name]
    return list(make_check().plants(scenes[scene]()))


def planted_rules(name, scene) -> list[str]:
    """The rules a fault is planted for, in the order the check lists them."""
    return [r for r in TAGGED[name][0].rules if any(
        u.rule == r and (u.candidates or u.dummy) for u in units_of(name, scene))]


@pytest.mark.parametrize("name", sorted(TAGGED))
def test_every_finding_names_a_rule_and_every_rule_is_planted_somewhere(name):
    make_check, module, scenes = TAGGED[name]
    calls = finding_calls(module)
    assert calls and all(tagged(c) for c in calls)
    assert len(set(make_check.rules)) == len(make_check.rules)
    assert set(make_check.rules) == {r for k in range(len(scenes)) for r in planted_rules(name, k)}


@pytest.mark.parametrize(("name", "scene"), SCENES)
def test_every_rule_has_a_unit_on_every_scene(name, scene):
    """A planted fault, or a not-applicable line that names the rule: none is left out."""
    units = units_of(name, scene)
    assert {r for u in units for r in (*u.rules, u.rule) if r} == set(TAGGED[name][0].rules)
    assert all(u.rule or u.rules for u in units)


# scenes with findings of their own: a tree whose limb floats, a body that folds at its ranges' ends
FOLDED = {("limb-seat", 1), ("stress-poses", 1)}
# checks whose rules may have one item to plant on, so an allowed finding there needs a dummy
DUMMIED = ("frames", "sides", "receiver", "connectors")
DUMMIES = [(name, k) for name, k in SCENES if any(u.dummy for u in units_of(name, k))]


@pytest.mark.parametrize(("name", "scene"), DUMMIES)
def test_every_dummy_is_seen_on_an_item_of_its_own(name, scene):
    """The gate tries a dummy only when a real plant fails or was skipped, so this tries them all."""
    check, units = TAGGED[name][0](), units_of(name, scene)
    if name in DUMMIED:
        assert all(u.dummy for u in units if u.candidates)
    for dummy in {(u.dummy.item, u.dummy.rule): u.dummy for u in units if u.dummy}.values():
        found = check.run(dummy.ctx, only=dummy.scope, samples=dummy.samples)
        assert any((f.item, f.rule) == (dummy.item, dummy.rule) for f in found), dummy.label


CASES = [(name, k, rule) for name, k in SCENES for rule in planted_rules(name, k)]


def blind_to(monkeypatch, make_check, rule):
    real = make_check.run
    monkeypatch.setattr(make_check, "run", lambda self, *a, **k: [
        f for f in real(self, *a, **k) if f.rule != rule])


@pytest.mark.parametrize(("name", "scene", "rule"), CASES)
def test_one_blind_rule_stops_the_run_and_is_named(name, scene, rule, monkeypatch):
    make_check, _, scenes = TAGGED[name]
    ctx = scenes[scene]()
    clean = run_gate([make_check()], ctx, None)
    assert clean.lines == [] or (name, scene) in FOLDED
    blind_to(monkeypatch, make_check, rule)
    with pytest.raises(BlindCheck) as e:
        run_gate([make_check()], ctx, None)
    assert e.value.blind and all(b.endswith(f"({rule} rule)") for b in e.value.blind)


@pytest.mark.parametrize("rule", LimbSeat.rules)
def test_a_scoped_run_plants_every_rule_of_the_named_piece(rule, monkeypatch):
    """`--pieces` narrows a piece check to the named tree, and its plants with it."""
    ctx = bud("tiny-buds")()
    scope = Scope(frozenset({"grove:Tree"}))
    verdict = run_gate([LimbSeat()], ctx, None, scope=scope)
    assert verdict.status == "partial" and verdict.lines == []
    assert [x for x in verdict.coverage if isinstance(x, Unmeasured)] == [scope.line()]
    blind_to(monkeypatch, LimbSeat, rule)
    with pytest.raises(BlindCheck) as e:
        run_gate([LimbSeat()], ctx, None, scope=scope)
    assert all(b.startswith("limb-seat: grove:Tree ") and b.endswith(f"({rule} rule)")
               for b in e.value.blind)


def test_a_flipped_triangle_is_seen_by_its_normal_alone(monkeypatch):
    """Two corners swapped on one triangle leave every corner matched. With the normals read as
    always facing the same way, only the flipped rule goes blind."""
    ctx = bud("tiny-buds")()
    monkeypatch.setattr(skeleton_match, "matched", facing_ignored(skeleton_match.matched))
    with pytest.raises(BlindCheck) as e:
        run_gate([SkeletonMatch()], ctx, None)
    assert e.value.blind and all(b.endswith("(flipped triangle rule)") for b in e.value.blind)


def facing_ignored(matched):
    def loose(a, b, tol):
        _, ok_b, placed = matched(a, b, tol)
        return placed, ok_b, placed
    return loose


def test_a_part_moved_whole_stands_in_where_no_vertex_stands_clear():
    """With no lone vertex the lost-vertex and skeleton-triangle rules are shown by the whole part
    moved past its own box."""
    check = SkeletonMatch()
    ctx = bud("tiny-buds")()
    holes = [u for u in check.plants(ctx)
             if u.rule in (skeleton_match.LOST_VERTEX, skeleton_match.GROWN_TRIANGLE)]
    assert len(holes) == 2
    for unit in holes:
        last = unit.candidates[-1]
        found = check.run(last.ctx, only=last.scope)
        assert any(f.item == unit.item and f.rule == unit.rule for f in found), last.label


# --- the gate's own rule ------------------------------------------------------------------------


class TwoRules:
    """A check of two rules on one item. The context maps a rule to whether it is broken."""

    name = "two"

    def __init__(self, units, rules=()):
        self.units, self.rules, self.runs = units, rules, 0

    def plants(self, ctx):
        return self.units

    def run(self, ctx, only=None, samples=frozenset()):
        self.runs += 1
        return [Finding(self.name, "a", "bad", rule) for rule, bad in ctx.items() if bad]

    def coverage(self, ctx):
        return []


def one(rule, **ctx):
    return PlantUnit("a", (Plant(f"plant {rule}", "a", ctx, rule=rule),))


def allowing(tmp_path):
    path = tmp_path / "a.allow"
    path.write_text("two | a | a known outlier\n")
    return Allowlist.load(path)


def test_a_sibling_does_not_answer_for_a_blind_rule():
    with pytest.raises(BlindCheck, match=r"two: a \(x rule\)$"):
        run_gate([TwoRules([one("x", y=True)])], {}, None)
    assert run_gate([TwoRules([one("x", x=True)])], {}, None).status == "passed"
    assert run_gate([TwoRules([one("", y=True)])], {}, None).status == "passed"  # no rule: any


def test_a_siblings_allowed_finding_does_not_skip_a_rules_plant(tmp_path):
    with pytest.raises(BlindCheck, match=r"two: a \(x rule\)$"):
        run_gate([TwoRules([one("x", y=True)])], {"y": True}, allowing(tmp_path))


def test_each_rule_needs_its_own_proof(tmp_path):
    units = [one("x", x=True), one("y", y=True)]
    verdict = run_gate([TwoRules(units)], {"y": True}, allowing(tmp_path))
    (line,) = verdict.coverage
    assert verdict.status == "partial" and isinstance(line, Unmeasured)
    assert line.endswith(": a (y rule)")


def test_units_that_share_a_planted_copy_measure_it_once():
    both = {"x": True, "y": True}
    units = [PlantUnit("a", (Plant("both", "a", both, rule=r),)) for r in "xy"]
    check = TwoRules(units)
    assert run_gate([check], {}, None).status == "passed"
    assert check.runs == 2  # the real run, then the one copy


BARE = "two: no fault planted for these rules, so a blind one would not show: z"
SILENT = "two: no fault planted and no reason given, so a blind check would not show"


def status_of(verdict):
    return verdict.status, [(str(x), isinstance(x, Unmeasured)) for x in verdict.coverage]


def test_a_rule_with_no_plant_makes_the_run_partial():
    verdict = run_gate([TwoRules([one("x", x=True)], rules=("x", "z"))], {}, None)
    assert status_of(verdict) == ("partial", [(BARE, True)])
    bare = PlantUnit("a", (), not_applicable="empty")  # it names no rule, so it speaks for none
    assert status_of(run_gate([TwoRules([bare], rules=("z",))], {}, None)) == (
        "partial", [("two: not applicable (empty): a", False), (BARE, True)])
    named = PlantUnit("a", (), not_applicable="empty", rules=("z",))
    assert run_gate([TwoRules([named], rules=("z",))], {}, None).status == "passed"


@pytest.mark.parametrize("rules", [(), ("z",)])
def test_a_check_that_plants_nothing_needs_a_reason(rules):
    """No unit at all: its own coverage says why, or the scene lacks the table it reads."""
    class Says(TwoRules):
        def coverage(self, ctx):
            return ["two: not applicable (no clip)"]

    class Measured(Says):
        def measured(self, ctx):
            return {"kit:a part"}

    class Reads(TwoRules):
        reads = "clips"

        def run(self, ctx, only=None, samples=frozenset()):
            return []

    @dataclasses.dataclass
    class Scene:
        clips: dict

    silent = ("partial", [(SILENT, True)])
    assert status_of(run_gate([TwoRules([], rules)], {}, None)) == silent
    assert run_gate([Says([], rules)], {}, None).status == "passed"
    assert run_gate([Measured([], rules)], {}, None).status == "partial"  # it had parts to plant on
    assert run_gate([Reads([], rules)], Scene({}), None).status == "passed"
    assert status_of(run_gate([Reads([], rules)], Scene({"play": 1}), None)) == silent


def test_a_rule_that_does_not_apply_is_a_plain_line_said_once():
    class Said(TwoRules):
        def coverage(self, ctx):
            return ["two: not applicable (no z here): a"]

    units = [one("x", x=True), PlantUnit("a", (), not_applicable="no z here", rules=("z",))]
    for make in (TwoRules, Said):
        verdict = run_gate([make(units, rules=("x", "z"))], {}, None)
        assert verdict.status == "passed"
        assert verdict.coverage == ["two: not applicable (no z here): a"]


def test_a_skipped_line_says_why_a_rule_has_no_plant():
    """One reason is not printed twice under two words; the run stays partial by the first."""
    class Skipped(TwoRules):
        def coverage(self, ctx):
            return [Unmeasured("two: skipped (no z here): a")]

    units = [one("x", x=True), PlantUnit("a", (), not_applicable="no z here", rules=("z",))]
    verdict = run_gate([Skipped(units, rules=("x", "z"))], {}, None)
    assert verdict.status == "partial" and verdict.coverage == ["two: skipped (no z here): a"]


def test_a_unit_proves_one_rule_and_a_line_names_none():
    with pytest.raises(ValueError, match="different rules"):
        PlantUnit("a", (Plant("p", "a", {}, rule="x"), Plant("q", "a", {}, rule="y")))
    with pytest.raises(ValueError, match="must be empty"):
        PlantUnit("a", (Plant("p", "a", {}, rule="x"),), rules=("y",))
    assert Finding("two", "a", "bad", "x").line() == "two | a | bad"
