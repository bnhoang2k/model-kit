"""Round and nearly round hosts, against exact answers: what bearing must report, whatever the host's
facets may stand for. A wall of facets can be a coarse round, a prism, or a flat beside an arc, and the
mesh does not say which, so no overhang and no depth is excused by them."""

import itertools

import numpy as np
import pytest

from model_kit.core.checks.bearing import Bearing
from model_kit.core.checks.crossings import Crossings
from model_kit.core.metagate import run_gate

from ..shapes import cylinder, prism, rounded_outline, upright
from .piece_scenes import TOUCH, make_ctx
from .test_bearing import entry, mm_in


def reads_as(read, exact):
    """The seat is read out to a contact length past the box round the surface it bears on, so a
    longer overhang can read short, and never under that length."""
    assert min(exact, 0.99 * TOUCH) - 1e-4 <= read <= exact + 1e-4


def on(host, part):
    return make_ctx({"host": host, "part": part}, {"part": {"on": "host"}})


# --- a seat past a wall that is not round there ---------------------------------------------------

TOP = 0.3


def past_a_wall(foot, out, past, wide=0.01, back=0.2):
    """A small plate on top of a host, its outer edge `past` beyond the wall that stands at `foot`
    (x, z) and looks along `out`."""
    foot, out = np.asarray(foot, dtype=float), np.asarray(out, dtype=float)
    along = np.array([-out[1], out[0]])
    corners = [foot + a * along * wide / 2 + b * out
               for a, b in ((-1, -back), (1, -back), (1, past), (-1, past))]
    return upright(corners, TOP, TOP + 0.05)


def prow(turn):
    """Two flats 1 m wide that meet at `turn` degrees, and a square back."""
    s, c = np.sin(np.radians(turn / 2)), np.cos(np.radians(turn / 2))
    host = upright([(0.0, 0.0), (c, -s), (c, -1.5), (-c, -1.5), (-c, -s)], 0.0, TOP)
    return host, (0.5 * c, -0.5 * s), (s, c)


def three_flats(turn):
    """Three equal flats, the seat on the middle one: four corners that lie on a circle."""
    s, c, w = np.sin(np.radians(turn)), np.cos(np.radians(turn)), 0.3
    front = [(w / 2 + w * c, -w * s), (w / 2, 0.0), (-w / 2, 0.0), (-w / 2 - w * c, -w * s)]
    host = upright([*front, (front[-1][0], -1.0), (front[0][0], -1.0)], 0.0, TOP)
    return host, (0.0, 0.0), (0.0, 1.0)


def beside_an_arc(chords):
    """A straight side that runs into a rounded corner, half a chord before the corner starts."""
    host = upright(rounded_outline(0.6, 0.4, 0.5, chords), 0.0, TOP)
    return host, (0.6 - 0.5 * np.sin(np.pi / 4 / chords), 0.9), (0.0, 1.0)


def narrowing(top):
    """A post whose front wall is 1 m wide at its foot and `top` at its top, and meets the wall
    beside it at 20 degrees."""
    s, c = np.sin(np.radians(20.0)), np.cos(np.radians(20.0))
    foot, head = ([(0.0, 0.0), (w, 0.0), (w, -1.2), (-c, -1.2), (-c, -s)] for w in (1.0, top))
    low, high = (np.array([(x, y, z) for x, z in ring]) for ring, y in ((foot, 0.0), (head, TOP)))
    n = len(low)
    tris = [t for i in range(n) for j in [(i + 1) % n]
            for t in ([low[i], low[j], high[j]], [low[i], high[j], high[i]])]
    tris += [t for i in range(1, n - 1)
             for t in ([high[0], high[i], high[i + 1]], [low[0], low[i + 1], low[i]])]
    return np.array(tris), (0.8 * top, 0.0), (0.0, 1.0)


WALLS = {"a prow of 10 degrees": (prow, 10.0), "a prow of 30 degrees": (prow, 30.0),
         "three flats at 20 degrees": (three_flats, 20.0),
         "three flats at 30 degrees": (three_flats, 30.0),
         "beside an arc of 4 chords": (beside_an_arc, 4),
         "beside an arc of 8 chords": (beside_an_arc, 8),
         "a wall that narrows by half": (narrowing, 0.5),
         "a wall that narrows by a fifth": (narrowing, 0.8)}


@pytest.mark.parametrize("past", [0.002, 0.008, 0.019])
@pytest.mark.parametrize("wall", WALLS)
def test_a_seat_past_a_flat_wall_overhangs_by_all_of_it(wall, past):
    make, value = WALLS[wall]
    host, foot, out = make(value)
    got = entry(on(host, past_a_wall(foot, out, past)), "part", "seat")
    assert got.status == "fail"
    assert mm_in(got.finding.detail, "at least") == pytest.approx(past * 1000, abs=0.02)


@pytest.mark.parametrize("past", [0.0005, 0.002, 0.3])
@pytest.mark.parametrize(("sides", "radius"), [(12, 0.5), (12, 1.0), (16, 1.4), (24, 2.6)])
def test_a_bar_past_a_round_post_overhangs(sides, radius, past):
    """The bar lies over the middle of one facet and passes the circle by `past`: it passes the facet
    by that and by how far the facet lies inside the circle."""
    host = cylinder((0.0, 0.0), radius, 0.0, TOP, sides=sides)
    half = np.pi / sides
    out = np.array([np.cos(half), np.sin(half)])
    bar = past_a_wall(radius * out, out, past, wide=0.02, back=1.5 * radius)
    got = entry(on(host, bar), "part", "seat")
    assert got.status == "fail"
    reads_as(mm_in(got.finding.detail, "at least") / 1000, past + radius * (1.0 - np.cos(half)))


# --- a plate that hangs into the middle of the circle its host's wall is part of ------------------


def arc(radius, degrees, chords):
    t = np.radians(np.linspace(-degrees / 2, degrees / 2, chords + 1))
    return np.stack([radius * np.cos(t), radius * np.sin(t)], axis=1)


def seat_fault(ctx):
    """The seat finding, which the gate must fail on as well."""
    assert run_gate([Bearing(), Crossings()], ctx, None).status == "failed"
    got = entry(ctx, "part", "seat")
    assert got.status == "fail"
    return mm_in(got.finding.detail, "at least") / 1000


@pytest.mark.parametrize("hang", [0.01, 0.2])
@pytest.mark.parametrize("radius", [0.5, 1.0])
def test_a_plate_over_the_flat_back_of_a_half_moon_overhangs_it(radius, hang):
    """The host is a slice of a disc 120 degrees wide. The plate stays inside the disc's circle and
    hangs past the slice's flat back, `hang` radii toward the circle's centre."""
    host = upright(arc(radius, 120.0, 20), 0.0, TOP)
    back, wide = radius * np.cos(np.radians(60.0)), 0.12 * radius
    near, far = back - hang * radius, 0.93 * radius
    plate = upright([(near, -wide), (far, -wide), (far, wide), (near, wide)], TOP, TOP + 0.05)
    reads_as(seat_fault(on(host, plate)), hang * radius)


@pytest.mark.parametrize("radius", [0.5, 1.0])
@pytest.mark.parametrize("degrees", [180, 300])
def test_a_plate_that_reaches_into_an_open_ring_overhangs_it(degrees, radius):
    """The host is a curved wall, 15 percent of its radius thick. The plate reaches from its rim 0.7 of
    a radius into the open middle, inside the circle all the way."""
    outer, inner = (arc(r * radius, degrees, degrees // 6) for r in (1.0, 0.85))
    host = np.concatenate([prism([a, b, c, d], -TOP, 0.0) for a, b, c, d in zip(
        outer[:-1], outer[1:], inner[1:], inner[:-1], strict=True)])
    shared = np.array([any(np.ptp(np.arctan2(t[:, 1], t[:, 0])) < 1e-9
                           and abs(np.arctan2(t[0, 1], t[0, 0]) - x) < 1e-9
                           for x in np.arctan2(outer[1:-1, 1], outer[1:-1, 0])) for t in host])
    host = host[~shared][..., [0, 2, 1]] * [1.0, -1.0, 1.0]  # its top at y = TOP, like `upright`
    host = host[:, ::-1] if _volume(host) < 0.0 else host
    s, w = 0.95 * radius * np.cos(0.2), 0.95 * radius * np.sin(0.2)
    plate = upright([(0.1 * radius, -w), (s, -w), (s, w), (0.1 * radius, w)], TOP, TOP + 0.05)
    assert seat_fault(on(host, plate)) >= 0.99 * TOUCH


def _volume(tris):
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()) / 6.0


# --- a post that really has its sides --------------------------------------------------------------


@pytest.mark.parametrize("radius", [0.5, 1.4])
@pytest.mark.parametrize("sides", [11, 12])
def test_a_plate_as_wide_as_a_prisms_circle_overhangs_its_flats(sides, radius):
    host = cylinder((0.0, 0.0), radius, 0.0, TOP, sides=sides)
    t = np.pi / 2 * np.arange(4) + np.pi / sides  # one corner over the middle of a flat
    plate = upright(0.9999 * radius * np.stack([np.cos(t), np.sin(t)], axis=1), TOP, TOP + 0.05)
    reads_as(seat_fault(on(host, plate)), radius * (0.9999 - np.cos(np.pi / sides)))


@pytest.mark.parametrize("radius", [0.7, 1.0])
@pytest.mark.parametrize("sides", [11, 12])
def test_a_bore_with_a_prisms_sides_turned_half_a_side_sinks_into_it(sides, radius):
    """Every corner of the post lies 24 to 41 mm inside the wall of the bore: over the contact length."""
    host = cylinder((0.0, 0.0), radius, 0.0, 1.0, sides=sides)
    ring = turned(cylinder((0.0, 0.0), 1.3 * radius, 0.4, 0.6, sides=sides, hole=radius),
                  np.pi / sides)
    got = entry(on(host, ring), "part", "sink")
    assert got.status == "fail" and got.plan["depth"] > 2 * TOUCH


def turned(tris, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * tris[..., 0] - s * tris[..., 2], tris[..., 1],
                     s * tris[..., 0] + c * tris[..., 2]], axis=-1).round(12)


# --- a part sunk into a wall that is not round there ------------------------------------------------


def trough(turns, wide=1.0):
    """A block 1 m long whose top is a row of flats `wide` across that turn up by `turns` degrees
    from one to the next, and `(middle, way out)` of each flat."""
    at = np.radians(np.cumsum([0.0, *turns]) - sum(turns) / 2)
    knots = np.concatenate([[(0.0, 0.0)], np.cumsum(
        wide * np.stack([np.cos(at), np.sin(at)], axis=1), axis=0)])
    base = knots[:, 1].min() - 0.5
    inner = knots[1:-1, 0]
    cells = np.concatenate([prism([(a[0], base), (b[0], base), b, a], -0.5, 0.5)
                            for a, b in itertools.pairwise(knots)])
    shared = np.array([any((np.abs(t[:, 0] - x) < 1e-12).all() for x in inner) for t in cells])
    flats = [((a + b) / 2, np.array([-np.sin(t), np.cos(t)]))
             for a, b, t in zip(knots[:-1], knots[1:], at, strict=True)]
    return cells[~shared], flats


@pytest.mark.parametrize("sunk", [0.025, 0.04])
@pytest.mark.parametrize("turns", [(20.0,), (30.0,), (25.0, 25.0), (15.0, 30.0, 10.0)], ids=str)
def test_a_block_sunk_in_a_flat_of_a_trough_is_as_deep_as_it_lies(turns, sunk):
    host, flats = trough(turns)
    middle, out = flats[0]
    along = np.array([out[1], -out[0]])
    corners = [middle + a * 0.1 * along + b * out
               for a, b in ((-1, -sunk), (1, -sunk), (1, 0.2), (-1, 0.2))]
    block = prism(corners, -0.1, 0.1)
    got = entry(on(host, block), "part", "sink")
    assert got.status == "fail" and got.plan["depth"] == pytest.approx(sunk, abs=1e-6)


def hourglass(radius, sides, turn, waist=0.9):
    """A post 1 m tall of two cones that meet at a waist."""
    rows = [cylinder((0.0, 0.0), radius, low, low + 0.5, sides=sides) for low in (0.0, 0.5)]
    tris = np.concatenate([r[(np.ptp(r[..., 1], axis=1) > 0.0) | (r[..., 1] == end).all(axis=1)]
                           for r, end in zip(rows, (0.0, 1.0), strict=True)])
    tris[..., [0, 2]] *= waist + (1.0 - waist) * 2.0 * np.abs(tris[..., 1:2] - 0.5)
    return turned(tris, turn)


@pytest.mark.parametrize(("sides", "bore"), [(24, 36), (16, 24)])
@pytest.mark.parametrize("turn", [0.02, 0.03, 0.06])
def test_a_collar_locked_onto_the_waist_of_its_post_sinks(sides, bore, turn):
    """The bore is 1 mm too small for the post at both its ends, and the waist holds it there."""
    post = hourglass(0.47, sides, turn)
    ring = cylinder((0.0, 0.0), 0.6, 0.4, 0.6, sides=bore, hole=0.47 * 0.92 - 0.001)
    assert entry(on(post, ring), "part", "sink").status == "fail"
