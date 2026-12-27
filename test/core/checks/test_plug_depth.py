"""How deep a seated plug has gone in, against depths worked out by hand.

Each case is a plug and the part of the host it is seated on, with the shortest move that takes the
two apart. `LIMIT` is the contact length of the scene, and also the samples' spacing."""

import dataclasses

import numpy as np
import pytest

from model_kit.core.checks import clearance
from model_kit.core.checks.clearance import Clearance
from model_kit.core.scene import PieceGeom

from ..shapes import box, cylinder
from .test_clearance import plugged

LIMIT = 0.0107  # `plugged`'s contact length, to 0.05 mm
W = 0.02  # the plug's width
HAIR = 1e-5
NOISE = 1e-7


def plug(down=0.0, right=0.0, back=0.0, width=W, height=0.05):
    """An upright plug whose bottom is `down` under y = 0, moved `right` along x and `back` along z."""
    return box((right, -down, back), (right + width, height - down, back + width))


def floor(thick=0.1):
    return box((-0.2, -thick, -0.2), (0.3, 0.0, 0.3))


WALL = box((W, 0.0, -0.2), (0.3, 0.1, 0.3))
STEP = np.concatenate([floor(), WALL])
CORNER = np.concatenate([STEP, box((-0.2, 0.0, W), (W, 0.1, 0.3))])

CASES = {
    "apart": (plug(-0.001), floor(), 0.0),
    "on one face": (plug(), floor(), 0.0),
    "on two faces": (plug(), STEP, 0.0),
    "on three faces": (plug(), CORNER, 0.0),
    "a hair into two faces": (plug(HAIR, HAIR), STEP, HAIR * 2 ** 0.5),
    "a hair into three faces": (plug(HAIR, HAIR, HAIR), CORNER, HAIR * 3 ** 0.5),
    "1 mm into two faces": (plug(0.001, 0.001), STEP, 0.001 * 2 ** 0.5),
    "sunk under the limit": (plug(0.9 * LIMIT), floor(), 0.9 * LIMIT),
    "sunk over the limit": (plug(1.1 * LIMIT), floor(), 1.1 * LIMIT),
    "sunk under the limit, a side flush": (
        plug(0.9 * LIMIT), box((-0.2, -0.1, -0.2), (W, 0.0, 0.3)), 0.9 * LIMIT),
    "sunk over the limit, a side flush": (
        plug(1.1 * LIMIT), box((-0.2, -0.1, -0.2), (W, 0.0, 0.3)), 1.1 * LIMIT),
    "sunk over the limit beside a wall": (plug(1.1 * LIMIT), STEP, 1.1 * LIMIT),
    "fills a block": (plug(W, height=W), box((0.0, -W, 0.0), (W, 0.0, W)), W),
    "fills the top of a post of its section": (
        plug(1.5 * LIMIT), box((0.0, -0.1, 0.0), (W, 0.0, W)), 1.5 * LIMIT),
    "inside a post of its section": (  # the way out is to the side
        plug(3 * LIMIT, height=2 * LIMIT), box((0.0, -0.1, 0.0), (W, 0.0, W)), W),
    "driven through a plate": (plug(0.03, height=0.08), floor(1.2 * LIMIT), 0.03),
    "round, sunk under the limit": (
        cylinder((0.0, 0.0), 0.01, -0.9 * LIMIT, 0.04), floor(), 0.9 * LIMIT),
    "round, sunk over the limit": (
        cylinder((0.0, 0.0), 0.01, -1.1 * LIMIT, 0.04), floor(), 1.1 * LIMIT),
    "thin, sunk under the limit": (plug(0.9 * LIMIT, width=0.004), floor(), 0.9 * LIMIT),
    "thin, sunk over the limit": (plug(1.1 * LIMIT, width=0.004), floor(), 1.1 * LIMIT),
}


def test_through_a_plate_thinner_than_the_spacing_the_depth_can_read_short_by_a_spacing():
    # No sample of the plug need lie in so thin a plate, so its corners there are not read.
    inner, host = plug(0.03, height=0.08), floor(0.4 * LIMIT)
    for turn in (np.eye(3), turned(30)):
        read = clearance._shared_depth(solid(inner, turn), solid(host, turn), LIMIT, NOISE)
        assert LIMIT < 0.03 - LIMIT <= read <= 0.03 + 5 * NOISE


def turned(degrees, axis=(1.0, 0.4, 0.3)):
    x, y, z = np.array(axis) / np.linalg.norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    t = np.radians(degrees)
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * k @ k


def solid(tris, turn):
    return clearance._Solid(tris @ turn.T, closed=True)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("swapped", [False, True], ids=["plug first", "host first"])
def test_the_depth_is_the_shortest_move_that_takes_the_two_apart(case, swapped):
    inner, host, depth = CASES[case]
    pair = [solid(t, np.eye(3)) for t in ((host, inner) if swapped else (inner, host))]
    assert clearance._shared_depth(*pair, LIMIT, NOISE) == pytest.approx(depth, abs=5 * NOISE)


@pytest.mark.parametrize("case", CASES)
def test_a_tilt_does_not_change_the_depth(case):
    """A plug pressed into several tilted faces leaves by the nearest way tried, not by the one that
    halves the angle between them, so its small depth can read up to twice as large."""
    inner, host, depth = CASES[case]
    read = clearance._shared_depth(solid(inner, turned(30)), solid(host, turned(30)), LIMIT, NOISE)
    most = 2.0 * depth if "into" in case else depth
    assert depth - 5 * NOISE <= read <= most + 5 * NOISE


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("named", ["strip", None], ids=["rests on it", "not named"])
def test_the_check_reports_the_plugs_past_the_limit_and_no_other(case, named):
    inner, host, depth = CASES[case]
    ctx = plugged()
    strip = {**ctx.pieces["kit:Strip"].parts, "housing": host}
    strip["switch"] = box((0.25, 0.3, 0.25), (0.28, 0.33, 0.28))  # clear of every plug
    cord = {"base": box((0.0, 0.5, 0.0), (0.1, 0.6, 0.1)), "plug": inner,
            "blade": inner + [0.0, 0.2, 0.0], "wire": box((0.0, 0.4, 0.0), (0.01, 0.5, 0.01))}
    layout = ctx.layouts["yard"]
    held = dataclasses.replace(layout.placements["cord"], rests_on=named)
    ctx = dataclasses.replace(
        ctx, layouts={"yard": dataclasses.replace(
            layout, placements={**layout.placements, "cord": held})},
        pieces={**ctx.pieces, "kit:Strip": PieceGeom("Strip", strip),
                "kit:Cord": PieceGeom("Cord", cord)})
    sunk = [f.detail for f in Clearance().run(ctx) if "of depth" in f.detail]
    assert len(sunk) == (depth > LIMIT), sunk
    if sunk:
        said = float(sunk[0].split("share ")[1].split(" ")[0])
        assert said == pytest.approx(depth, abs=1.1e-4)  # printed to 0.1 mm
