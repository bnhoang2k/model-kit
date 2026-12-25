"""Bearing on two parts declared turned: judged as the rounds they stand for, and only where the
answer is that no space is shared or nothing overhangs. Everything else keeps the reading of the
facets as drawn.

The host is a lathed post, and the part a lathed cap, ring, sleeve, collar or disc on it. The same
meshes under another shape word are the control: there every finding stays."""

import numpy as np
import pytest

from model_kit.core.checks.bearing import Bearing
from model_kit.core.checks.crossings import Crossings
from model_kit.core.metagate import run_gate

from ..shapes import box, cap, cylinder, turned
from .piece_scenes import make_ctx
from .test_turned import EXACT, MM, STEPPED, bore, cut, post

SLAB = box((-1.0, -0.2, -1.0), (1.0, 0.0, 1.0))


def scene(host, part, shape="lathe", host_shape=None):
    return make_ctx({"post": host, "part": part},
                    {"post": {"shape": host_shape or shape}, "part": {"shape": shape, "on": "post"}})


def said(ctx):
    return {f.item.split()[2] for f in Bearing().run(ctx)}


def texts(ctx):
    return [(f.item, f.detail) for f in Bearing().run(ctx)]


def tilted(tris, degrees, about=(0.0, 1.0, 0.0)):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return (tris - about) @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + about


# --- an exact fit, declared and not ----------------------------------------------------------------


@pytest.mark.parametrize("name", EXACT)
def test_an_exact_fit_of_two_turned_parts_is_no_finding(name):
    host, part, _ = EXACT[name]
    assert Bearing().run(scene(host, part)) == []
    # Crossings has its own reading, and a ring flush with the side of its step is a finding there.
    checks = [Bearing()] if name == "ring as wide as its step" else [Bearing(), Crossings()]
    assert run_gate(checks, scene(host, part), None).status == "passed"


@pytest.mark.parametrize("shapes", [("extrude", "extrude"), ("box", "box"), ("lathe", "extrude"),
                                    ("box", "lathe")], ids="-".join)
@pytest.mark.parametrize("name", EXACT)
def test_the_same_meshes_not_both_declared_turned_keep_their_findings(name, shapes):
    host, part, want = EXACT[name]
    assert said(scene(host, part, *shapes)) == want


def test_a_plug_sunk_in_a_rim_with_a_hub_inside_stays_a_finding():
    """The two solids of the host overlap, so the metal the plug sits in is covered twice."""
    host = np.concatenate([turned([(0.0, 0.0), (r, 0.0), (r, 1.0), (0.0, 1.0)], 16)
                           for r in (1.0, 0.5)])
    plug = turned([(0.0, 0.8), (0.5, 0.8), (0.5, 2.0), (0.0, 2.0)], 14)
    assert texts(scene(host, plug)) == texts(scene(host, plug, "extrude")) != []


def test_a_collar_on_a_post_both_on_a_slab():
    def ctx(shape, inner=0.4):
        return make_ctx({"slab": SLAB, "post": post(), "collar": bore(0.5, inner, 0.0, 0.3, 48)},
                        {"post": {"shape": shape, "on": "slab"},
                         "collar": {"shape": shape, "on": "post"}})
    assert run_gate([Bearing(), Crossings()], ctx("lathe"), None).status == "passed"
    assert said(ctx("extrude")) == {"sinks"}
    assert texts(ctx("lathe", 0.4 - MM)) == texts(ctx("extrude", 0.4 - MM)) != []


@pytest.mark.parametrize("sides", [11, 24, 40, 97])
def test_the_sides_of_the_two_need_not_match(sides):
    ctx = scene(post(), bore(0.5, 0.4, 0.5, 1.5, sides))
    assert Bearing().run(ctx) == []


# --- a fault on turned parts keeps the reading as drawn ----------------------------------------------


FAULTS = {
    "tight": (post(), bore(0.5, 0.4 - MM, 0.5, 1.5)),
    "tight cap": (post(), cap(0.6, 0.4 - MM, 1.6, 2.0, 2.1, sides=96)),
    "sunk cap": (post(), cap(0.6, 0.4, 1.6, 2.0 - MM, 2.1, sides=96)),
    "sunk ring": (post(STEPPED), bore(0.5, 0.4, 1.0 - MM, 1.5)),
    "off axis": (post(), bore(0.5, 0.4, 0.5, 1.5) + [MM, 0.0, 0.0]),
    "tilted": (post(), tilted(bore(0.5, 0.4, 0.5, 1.5), 0.01)),
    "past the round": (post(), cylinder((0.0, 0.0), 0.4 + MM, 2.0, 2.2, sides=96)),
    "a step past the step": (post(STEPPED), bore(0.6 + MM, 0.4, 1.0, 1.5)),
}


@pytest.mark.parametrize("name", FAULTS)
def test_a_tenth_of_a_millimetre_keeps_every_finding_and_its_depth(name):
    drawn = texts(scene(*FAULTS[name], "extrude"))
    assert drawn and set(texts(scene(*FAULTS[name]))) <= set(drawn)
    kept = {"past the round": "overhangs", "a step past the step": "overhangs"}.get(name, "sinks")
    assert [t for t in drawn if kept in t[0]] == [t for t in texts(scene(*FAULTS[name]))
                                                  if kept in t[0]] != []


@pytest.mark.parametrize("name", [n for n in EXACT if "sinks" in EXACT[n][2]])
def test_the_sink_plant_on_an_exact_fit_is_a_fault_the_check_reports(name):
    """The pushed part is off its host's axis, so its fit is gone and it sinks. Out of a bore it is
    pulled further than it was pushed, so the item names another depth than the plant's, and the
    dummy proves the rule."""
    host, part, _ = EXACT[name]
    (unit,) = [u for u in Bearing().plants(scene(host, part)) if "sinks into" in u.item]
    (pushed,) = unit.candidates
    assert any(f.rule == pushed.rule and "part sinks into post" in f.item
               for f in Bearing().run(pushed.ctx))
    assert unit.dummy.item in {f.item for f in Bearing().run(unit.dummy.ctx)}


def test_a_disc_over_the_hollow_of_a_ring_is_not_on_it():
    """The disc is as wide as the tube's end and covers its hole. The round it stands for lies on
    the ring, not on the hollow, so nothing is let go."""
    tube, disc = bore(0.4, 0.3, 0.0, 2.0, 24), cylinder((0.0, 0.0), 0.4, 2.0, 2.2, sides=96)
    assert texts(scene(tube, disc)) == texts(scene(tube, disc, "extrude")) != []
    ring = bore(0.4, 0.3, 2.0, 2.2, 96)
    assert said(scene(tube, ring, "extrude")) == {"overhangs"} and not said(scene(tube, ring))


def test_a_half_moon_and_a_c_ring_keep_their_findings():
    """A disc over the flat back of a half-moon, and one over the mouth of an open C."""
    steps = bore(0.4, 0.2, 0.0, 2.0, 24).reshape(24, 8, 3, 3)[:18]
    # a wall across each side of the mouth, at 0 and at 270 degrees
    first = [[(0.2, 0, 0), (0.2, 2, 0), (0.4, 2, 0)], [(0.2, 0, 0), (0.4, 2, 0), (0.4, 0, 0)]]
    last = [[(0, 0, -0.2), (0, 2, -0.4), (0, 2, -0.2)], [(0, 0, -0.2), (0, 0, -0.4), (0, 2, -0.4)]]
    c_ring = np.concatenate([steps.reshape(-1, 3, 3), first, last]).round(9) + 0.0  # one zero
    disc = cylinder((0.0, 0.0), 0.4, 2.0, 2.2, sides=96)
    for host in (cut(post()), c_ring):
        drawn = texts(scene(host, disc, "extrude"))
        assert texts(scene(host, disc)) == drawn and any("overhangs" in item for item, _ in drawn)
