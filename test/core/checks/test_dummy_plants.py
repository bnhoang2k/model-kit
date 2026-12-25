"""The gate's fallback: a unit whose real part cancels every planted fault is proved on a dummy.

A dummy (`PlantUnit.dummy`) is a small specimen added beside the piece with the fault built in. The
gate tries it last, says so in a line, and still stops when the check misses the dummy too.

The scenes here are sound models on which no fault planted on the real part shows: a shelf in a
dado, two caps whose largest faces are pressed onto their base, a bake of slivers, a tube cut once.
"""

import dataclasses

import numpy as np
import pytest

from model_kit.core.checks.bearing import RULES, Bearing
from model_kit.core.checks.coplanar import Coplanar
from model_kit.core.checks.floaters import Floaters
from model_kit.core.checks.lightmap_overlap import LightmapOverlap
from model_kit.core.checks.seam_jump import SeamJump
from model_kit.core.errors import BlindCheck
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured, run_gate

from ..shapes import box
from . import bake_scenes
from . import test_assembly_plants_blind as assembly
from . import test_bake_plants_blind as bake
from .bake_scenes import SEAM_SCENES, island, slab_and_boxes
from .bearing_scenes import (
    PUSHED_PIECES,
    bolted_post,
    hanging_clamp,
    held_bar,
    pushed_post,
    stack,
    tabletop_on_legs,
)
from .piece_scenes import caught, make_ctx, post_on_base
from .sight_scenes import viewed
from .support_scenes import bench_ctx, frame_ctx, pallet_ctx
from .test_coplanar import seen
from .test_floaters import peg_block, slot_rail

PROVED = "self-test proved on a dummy, not on this part"


def dado_shelf():
    """Two side boards, each with a groove across its inner face, and a shelf whose ends sit in the
    grooves: every move of a contact length leaves the shelf in both."""
    def board(outer, face, floor):
        """A board from x `outer` to its inner `face`, grooved at y 0.2 to 0.22 down to `floor`."""
        return np.concatenate([
            box((min(a, b), low, 0.0), (max(a, b), high, 0.3))
            for a, b, low, high in ((outer, floor, 0.0, 0.5), (floor, face, 0.0, 0.2),
                                    (floor, face, 0.22, 0.5))])
    meshes = {"left": board(0.0, 0.03, 0.02), "right": board(0.33, 0.30, 0.31),
              "shelf": box((0.02, 0.2, 0.0), (0.31, 0.22, 0.3))}
    return viewed(make_ctx(meshes, {"shelf": {"rests_on": ["left", "right"]}}), 0.0005)


def tapered_cap(x):
    """A low cap centred at `x` that narrows upwards, so its underside is its largest face."""
    def ring(half, y):
        return [(x - half, y, -half), (x + half, y, -half), (x + half, y, half),
                (x - half, y, half)]
    low, top = ring(0.02, 0.0), ring(0.01, 0.005)
    tris = [(low[0], low[1], low[2]), (low[0], low[2], low[3]),
            (top[0], top[2], top[1]), (top[0], top[3], top[2])]
    for i in range(4):
        j = (i + 1) % 4
        tris += [(low[i], top[i], low[j]), (low[j], top[i], top[j])]
    return np.array(tris, dtype=float)


def caps_before_their_base():
    """Two tapered caps set on a base, the caps listed first: a copy of one's largest face lies on
    the base's top and faces into it, where nobody sees it."""
    meshes = {"cap_1": tapered_cap(-0.05), "cap_2": tapered_cap(0.05),
              "base": box((-0.1, -0.02, -0.1), (0.1, 0.0, 0.1))}
    return seen(make_ctx(meshes, {"cap_1": {"on": "base"}, "cap_2": {"on": "base"}}))


def thin_film():
    """A film on a slab, 2.1 contact lengths thick: a push that stays under crossings' limit goes
    less than a contact length deep, so no push of the film itself is a sink."""
    touch = 0.0005
    meshes = {"slab": box((-0.1, 0.0, -0.1), (0.1, 0.02, 0.1)),
              "film": box((-0.05, 0.02, -0.05), (0.05, 0.02 + 2.1 * touch, 0.05))}
    return viewed(make_ctx(meshes, {"film": {"on": "slab"}}), touch)


def slivers():
    """A bake of two rods too thin to own a texel: no move of one onto the other shares any."""
    return bake_scenes._with(bake_scenes._bake({"a/rod": island(10.05, 10.05, 0.4, 9),
                                                "b/rod": island(20.05, 10.05, 0.4, 9)}))


# (the check, how its core is blinded, the scene, each real item no fault shows on)
CANCELLED = {
    "floaters, a shelf in a dado": (
        Floaters, assembly.blind_floaters, dado_shelf, "kit:Thing shelf off left (support rule)"),
    "floaters, a panel in a slot": (
        Floaters, assembly.blind_floaters, slot_rail, "kit:Thing panel (on part rule)"),
    "floaters, a peg in a hole": (Floaters, assembly.blind_floaters, peg_block, "kit:Thing peg (on part rule)"),
    "floaters, a rail between posts": (
        Floaters, assembly.blind_floaters, frame_ctx, "kit:Thing rail off post_l (support rule)"),
    "bearing, a film on a slab": (
        Bearing, assembly.blind_bearing, thin_film, "kit:Thing film sinks into slab 0.5 mm (sink rule)"),
    "coplanar, caps on a base": (
        Coplanar, assembly.blind_coplanar, caps_before_their_base,
        "kit:Thing cap_1 x cap_2 flicker (two parts rule)"),
    "lightmap-overlap, slivers": (
        LightmapOverlap, bake.blind_overlap, slivers, "lightmap a/rod x b/rod overlap (two parts rule)",
        "lightmap a/rod islands overlap (islands of one part rule)"),
}


@pytest.mark.parametrize("name", sorted(CANCELLED))
def test_a_sound_model_that_cancels_every_real_plant_passes_and_says_so(name):
    check, _, make, *items = CANCELLED[name]
    ctx = make()
    verdict = run_gate([check()], ctx, None)
    assert (verdict.status, verdict.lines) == ("passed", [])
    stated = [line for line in verdict.coverage if PROVED in line]
    assert stated == [
        f"{check.name}: {PROVED} (no fault planted on the part itself showed): {item}"
        for item in items]
    assert not isinstance(stated[0], Unmeasured)


@pytest.mark.parametrize("name", sorted(CANCELLED))
def test_a_blind_core_misses_the_dummy_too_and_stops_the_run(name, monkeypatch):
    check, blind, make, item, *_ = CANCELLED[name]
    ctx = make()
    blind(monkeypatch)
    with pytest.raises(BlindCheck) as e:
        run_gate([check()], ctx, None)
    assert f"{check.name}: {item}" in e.value.blind


# --- every dummy is a fault its check sees -----------------------------------------------------

DUMMIED = {
    "floaters on": (Floaters, lambda: make_ctx(post_on_base(), {"post": {"on": "base"}})),
    "floaters floor": (Floaters, lambda: make_ctx(
        {"a": box((0, 0, 0), (1, 1, 1)), "b": box((2, 0, 0), (3, 2, 1))})),
    "floaters supports": (Floaters, bench_ctx),
    "coplanar": (Coplanar, caps_before_their_base),
    "bearing stack": (Bearing, stack),
    "bearing hang": (Bearing, hanging_clamp),
    "bearing bolt": (Bearing, lambda: bolted_post(0.2)),
    "bearing retainer": (Bearing, held_bar),
    "bearing legs": (Bearing, tabletop_on_legs),
    "bearing pallet": (Bearing, pallet_ctx),
    **{f"bearing {p}": (Bearing, lambda p=p: pushed_post(p, 0.0)) for p in sorted(PUSHED_PIECES)},
    "lightmap-overlap": (LightmapOverlap, slab_and_boxes),
    **{f"seam-jump {n}": (SeamJump, make) for n, make in SEAM_SCENES.items()},
}


def only_dummies(check, monkeypatch):
    """The check with every real candidate taken from its units: what is left is the dummy."""
    real = type(check).plants
    monkeypatch.setattr(type(check), "plants", lambda self, ctx: [
        u if u.not_applicable else dataclasses.replace(u, candidates=())
        for u in real(self, ctx) if u.not_applicable or u.dummy])
    return check


@pytest.mark.parametrize("name", sorted(DUMMIED))
def test_every_dummy_is_caught_on_its_own_item(name, monkeypatch):
    make_check, make = DUMMIED[name]
    ctx = make()
    units = [u for u in make_check().plants(ctx) if u.dummy is not None]
    assert units
    for unit in units:
        assert caught(make_check(), unit.dummy), unit.dummy.label
        found = make_check().run(unit.dummy.ctx, only=unit.dummy.scope)
        assert [f.item for f in found] == [unit.dummy.item]  # that fault, and no other
    verdict = run_gate([only_dummies(make_check(), monkeypatch)], ctx, None)
    assert sum(PROVED in line for line in verdict.coverage) == len({u.name for u in units})


def test_every_bearing_rule_has_a_dummy():
    labels = {u.dummy.label.split(": ")[0] for name, (check, make) in DUMMIED.items()
              if check is Bearing for u in check().plants(make()) if u.dummy}
    assert labels == {f"dummy, {rule}" for rule in RULES}


@pytest.mark.parametrize("make", [make for check, make in DUMMIED.values()
                                  if check in (Floaters, Bearing, Coplanar)])
def test_a_dummy_leaves_the_real_parts_alone(make):
    """The specimen is added beside the piece: every real mesh, record and the view stay."""
    ctx = make()
    for check in (Floaters(), Bearing(), Coplanar()):
        for unit in check.plants(ctx):
            if unit.dummy is None:
                continue
            for key, piece in ctx.pieces.items():
                planted = unit.dummy.ctx.pieces[key].parts
                assert all(planted[n] is t or np.array_equal(planted[n], t)
                           for n, t in piece.parts.items())
            old, new = (c.packs["kit"].pieces["Thing"] for c in (ctx, unit.dummy.ctx))
            assert new.view == old.view and new.parts[:len(old.parts)] == old.parts


@pytest.mark.parametrize("size", [1, 2, 7, 64])
def test_the_lightmap_dummy_shares_a_texel_on_a_picture_of_any_size(size):
    ctx = slivers()
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, size=size))
    for unit in LightmapOverlap().plants(ctx):
        assert caught(LightmapOverlap(), unit.dummy)


def test_the_seam_dummy_is_over_a_line_of_no_noise():
    ctx = SEAM_SCENES["slab"]()
    layers = {n: dataclasses.replace(one, noise=dict.fromkeys(one.noise, 0.0), error={})
              for n, one in ctx.bake.layers.items()}
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=layers))
    (unit,) = SeamJump().plants(ctx)
    assert caught(SeamJump(), unit.dummy)


# --- the gate's own rule ------------------------------------------------------------------------


class Reads:
    """A check that fails each item its context marks bad, and records what each run looked at."""

    name = "reads"

    def __init__(self, *units):
        self.units, self.asked = units, []

    def plants(self, ctx):
        return self.units

    def run(self, ctx, only=None, samples=frozenset()):
        self.asked.append(only)
        return [Finding(self.name, i, "bad") for i, bad in ctx.items()
                if bad and (only is None or i in only)]

    def coverage(self, ctx):
        return []


def test_the_dummy_is_tried_last_and_only_when_no_real_candidate_is_caught():
    real = Plant("real", "a", {"a": True})
    miss = Plant("miss", "a", {"a": False})
    dummy = Plant("dummy", "d", {"d": True})
    check = Reads(PlantUnit("a", (miss, real), dummy=dummy))
    assert run_gate([check], {"a": False}, None).coverage == []
    assert check.asked == [None, {"a"}, {"a"}]  # the dummy never ran
    check = Reads(PlantUnit("a", (miss,), dummy=dummy))
    (line,) = run_gate([check], {"a": False}, None).coverage
    assert PROVED in line and line.endswith(": a")
    assert check.asked == [None, {"a"}, {"d"}]
    blind = Reads(PlantUnit("a", (miss,), dummy=Plant("dummy", "d", {"d": False})))
    with pytest.raises(BlindCheck, match="reads: a$"):
        run_gate([blind], {"a": False}, None)


def test_a_unit_that_does_not_apply_holds_no_dummy():
    with pytest.raises(ValueError, match="not-applicable"):
        PlantUnit("a", (), not_applicable="no part", dummy=Plant("dummy", "d", {}))
