"""Two meshes as the rounds they stand for (`checks/_turned.py`): when there is an exact fit to ask,
and what it answers. `test_turned_contact.py` holds what bearing says of the same pairs."""

import numpy as np
import pytest

from model_kit.core.checks._contact import fit_of
from model_kit.core.checks._turned import _share

from ..shapes import cap, cylinder, turned

NOISE = 1e-5
CREASE = 35.0
POST = [(0.0, 0.0), (0.4, 0.0), (0.4, 2.0), (0.0, 2.0)]
STEPPED = [(0.0, 0.0), (0.6, 0.0), (0.6, 1.0), (0.4, 1.0), (0.4, 2.0), (0.0, 2.0)]
CONE = [(0.0, 0.0), (0.6, 0.0), (0.4, 2.0), (0.0, 2.0)]
MM = 0.0001  # a tenth of a millimetre: well over float noise, well under the contact length


def post(profile=POST):
    return turned(profile, 24)


def bore(outer, inner, y0, y1, sides=36):
    return cylinder((0.0, 0.0), outer, y0, y1, sides=sides, hole=inner)


# name: (the post, the part that fits it exactly, what bearing says of the two as drawn)
EXACT = {
    "cap": (post(), cap(0.6, 0.4, 1.6, 2.0, 2.1, sides=96), {"overhangs", "sinks"}),
    "ring": (post(), bore(4.0, 0.4, 0.92, 1.08, 96), {"sinks"}),
    "sleeve": (post(), bore(0.5, 0.4, 0.5, 1.5), {"sinks"}),
    "disc": (post(), cylinder((0.0, 0.0), 0.4, 2.0, 2.2, sides=96), {"overhangs"}),
    "ring on a step": (post(STEPPED), bore(0.5, 0.4, 1.0, 1.5), {"sinks"}),
    "ring as wide as its step": (post(STEPPED), bore(0.6, 0.4, 1.0, 1.5), {"overhangs", "sinks"}),
}


def cut(tris):
    """The half of a mesh with x above 0, closed over the cut: every face on the other side is
    folded flat onto the cut plane."""
    out = tris.copy()
    out[..., 0] = np.maximum(out[..., 0], 0.0)
    return out


# --- what a mesh must be to count as turned ------------------------------------------------------------


def exact(a, b, declared=True, crease=CREASE):
    return fit_of(a, b, declared, crease, NOISE)


@pytest.mark.parametrize("name", EXACT)
def test_the_fit_is_found_in_any_pose(name):
    host, part, _ = EXACT[name]
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    for pose in (np.eye(3), q):
        fit = exact(np.float32(part @ pose + 0.3).astype(float),
                    np.float32(host @ pose + 0.3).astype(float))
        assert fit is not None and fit.apart()


@pytest.mark.parametrize("tie", ["corners", "faces"])
def test_the_axis_is_found_on_a_post_that_spreads_alike_every_way(tie):
    """At one height the corners of a drum of radius 1 spread as far along the axis as across it,
    and at another its faces do. Each alone would leave no direction that stands apart."""
    n = 24
    high = {"corners": np.sqrt(2 * n / (n + 1)),
            "faces": np.sqrt(2) * np.sin(2 * np.pi / n) / (2 * np.sin(np.pi / n))}[tie]
    drum = turned([(0.0, 0.0), (1.0, 0.0), (1.0, high), (0.0, high)], n)
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    fit = exact(drum @ q, drum @ q)
    assert fit is not None and abs(fit.axis @ (np.array([0.0, 1.0, 0.0]) @ q)) > 1 - 1e-9


def test_a_fit_needs_the_declaration_and_a_crease_angle():
    host, part, _ = EXACT["sleeve"]
    assert exact(part, host, declared=False) is None and exact(part, host, crease=None) is None


def gear(sides=48, low=0.45, high=0.5):
    """A closed wheel of teeth: at every step both radii have a corner, so each ring is full, and
    the walls between the teeth run along the radius."""
    outline = []
    for i in range(sides):
        a = 2 * np.pi * i / sides
        radii = (low, high) if i % 2 else (high, low)
        outline += [(r * np.cos(a), r * np.sin(a)) for r in radii]
    n, tris = len(outline), []
    for i in range(n):
        (x0, z0), (x1, z1) = outline[i], outline[(i + 1) % n]
        a, b, c, d = (x0, 0, z0), (x1, 0, z1), (x1, 1, z1), (x0, 1, z0)
        tris += [[a, c, b], [a, d, c], [(0, 0, 0), a, b], [(0, 1, 0), c, d]]
    return np.array(tris, dtype=float)


def moved_corner(tris, out_by, round_by):
    """One corner moved away from the axis and round it."""
    out, corner = tris.copy(), tris[0, 0]
    away = corner * [1.0, 0.0, 1.0] / np.hypot(corner[0], corner[2])
    out[(tris == corner).all(axis=-1)] += out_by * away + round_by * np.cross(away, [0.0, 1.0, 0.0])
    return out


def flaps(tris):
    """The mesh and, apart from it, three steps of a flat band, each folded onto itself: closed, on
    full rings with the rest and even about the axis, but not there all the way round."""
    def corner(r, step):
        return [r * np.cos(np.pi / 18 * step), 1.5, r * np.sin(np.pi / 18 * step)]
    out = []
    for k in (0, 12, 24):
        a, b, c, d = corner(0.6, k), corner(0.7, k), corner(0.7, k + 1), corner(0.6, k + 1)
        out += [[a, b, c], [a, c, d], [a, d, b], [b, d, c]]
    return np.concatenate([tris, out])


def uneven(tris):
    """Every corner slid round its ring by up to a thousandth of its radius, alike on each ring."""
    angle = np.arctan2(tris[..., 2], tris[..., 0])
    angle, radius = angle + 0.001 * np.sin(3 * angle), np.hypot(tris[..., 0], tris[..., 2])
    return np.stack([radius * np.cos(angle), tris[..., 1], radius * np.sin(angle)], axis=-1).round(12)


def wrung(tris):
    """The top ring turned by five steps on the bottom one: every corner is still in a place of its
    ring, and the walls between them cut in towards the axis."""
    out, turn = tris.copy(), np.radians(50.0)
    x, z, top = tris[..., 0], tris[..., 2], tris[..., 1] == 1.5
    out[top, 0] = (x * np.cos(turn) - z * np.sin(turn))[top]
    out[top, 2] = (x * np.sin(turn) + z * np.cos(turn))[top]
    return out


def without_ends(tris):
    """A solid drum with both ends gone, each made of faces that join corners of its rim alone."""
    drum = cylinder((0.0, 0.0), 0.5, 0.5, 1.5, sides=36)
    return drum[(np.hypot(drum[..., 0], drum[..., 2]) > 0.1).all(axis=1)]


NOT_ROUND = {
    "cut in half": lambda t: cut(t),
    "a wedge gone": lambda t: t[np.arctan2(t[..., 2], t[..., 0]).max(axis=1) < 2.5],
    "a corner moved": lambda t: moved_corner(t, MM, 0.0),
    "a corner slid round": lambda t: moved_corner(t, 0.0, MM),
    "squashed": lambda t: t * [1.001, 1.0, 1.0],
    "sheared": lambda t: t + t[..., 1:2] * [0.001, 0.0, 0.0],
    "a face gone": lambda t: t[1:],
    "a face twice": lambda t: np.concatenate([t, t[:1]]),
    "a knob on its side": lambda t: np.concatenate(
        [t, cylinder((0.5, 0.0), 0.05, 0.9, 1.0, sides=24)]),
    "teeth": lambda t: gear(),
    "flaps beside it": flaps,
    "uneven steps": uneven,
    "no ends": without_ends,
    "wrung": wrung,
}


@pytest.mark.parametrize("name", NOT_ROUND)
def test_a_part_that_is_not_the_round_it_is_declared_as_has_no_fit(name):
    host, sleeve = post(), bore(0.5, 0.4, 0.5, 1.5)
    assert exact(sleeve, host) is not None
    broken = NOT_ROUND[name](sleeve)
    assert exact(broken, host) is None and exact(host, broken) is None


def test_few_sides_are_a_prism_whatever_made_them():
    nut, hole = turned(POST, 8), bore(0.6, 0.4, 0.5, 1.5, 8)
    assert exact(hole, nut) is None and exact(hole, nut, crease=46.0) is not None


# --- the two profiles ------------------------------------------------------------------------------------


def apart(a, b, sides=(36, 24)):
    fit = exact(turned(a, sides[0]), turned(b, sides[1]))
    assert fit is not None
    assert fit.apart() == exact(turned(b, sides[1]), turned(a, sides[0])).apart()
    return fit.apart()


def test_a_cone_in_its_cone():
    def sleeve(tight):
        a, b = 0.55 - tight, 0.45 - tight
        return [(a, 0.5), (0.8, 0.5), (0.8, 1.5), (b, 1.5), (a, 0.5)]
    assert apart(sleeve(0.0), CONE) and not apart(sleeve(MM), CONE)
    waist = [(0.0, 0.0), (0.4, 0.0), (0.4 + 1.5 * NOISE, 1.0), (0.4, 2.0), (0.0, 2.0)]
    ring = [(0.4, 0.5), (0.8, 0.5), (0.8, 1.5), (0.4, 1.5), (0.4, 0.5)]
    assert not apart(ring, waist)  # shared at the waist alone, to more than noise at its widest
    straight = [(0.5, 0.5), (0.8, 0.5), (0.8, 1.5), (0.5, 1.5), (0.5, 0.5)]
    assert not apart(straight, CONE)  # it meets the cone half way: the lines cross between corners


def test_a_rib_and_a_groove():
    """A post with a rib, and a sleeve with a groove that takes it or is a hair too narrow."""
    rib = [(0.0, 0.0), (0.4, 0.0), (0.4, 0.9), (0.45, 0.9), (0.45, 1.1), (0.4, 1.1), (0.4, 2.0),
           (0.0, 2.0)]

    def groove(low, deep=0.45):
        return [(0.4, 0.5), (0.6, 0.5), (0.6, 1.5), (0.4, 1.5), (0.4, 1.1), (deep, 1.1),
                (deep, low), (0.4, low), (0.4, 0.5)]
    assert apart(groove(0.9), rib)
    assert not apart(groove(0.9 + MM), rib) and not apart(groove(0.9, 0.45 - MM), rib)


def test_a_plug_in_a_blind_bore_and_a_drum_in_a_closed_hollow():
    pocket = [(0.0, 0.0), (0.6, 0.0), (0.6, 1.0), (0.3, 1.0), (0.3, 0.4), (0.0, 0.4)]

    def plug(foot):
        return [(0.0, foot), (0.3, foot), (0.3, 1.2), (0.0, 1.2)]
    assert apart(plug(0.4), pocket) and not apart(plug(0.4 - MM), pocket)
    assert not apart([(0.0, 0.5), (0.1, 0.5), (0.1, 0.6), (0.0, 0.6)], POST)  # wholly inside
    # A closed hollow is a shell of its own, and each shell counts as filled: never called apart.
    hollow = np.concatenate([turned(POST, 24), turned(
        [(0.0, 1.5), (0.3, 1.5), (0.3, 0.5), (0.0, 0.5)], 24)])
    drum = turned([(0.0, 0.5), (0.3, 0.5), (0.3, 1.5), (0.0, 1.5)], 36)
    assert not exact(drum, hollow).apart()


def test_a_profile_that_runs_through_itself_has_no_fit():
    """The band from radius 0.2 to 0.5 is covered twice; by turns it would read as a hollow."""
    loop = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.2, 1.0), (0.2, 0.4), (0.7, 0.4), (0.7, 1.4),
            (0.0, 1.4)]
    assert exact(turned([(0.0, 0.5), (0.4, 0.5), (0.4, 0.9), (0.0, 0.9)], 36),
                 turned(loop, 24)) is None


LOOPS = {
    "a rim and a hub that meet on the axis": [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (0.5, 0),
                                              (0.5, 1), (0, 1)],
    "a flat top drawn twice": [(0, 0), (1, 0), (1, 1), (0.2, 1), (0.2, 0.8), (0.5, 0.8), (0.5, 1),
                               (0, 1)],
    "a corner on the middle of a wall": [(0, 0), (0.5, 0), (0.5, 0.4), (0.5, 1), (0.2, 1), (0.2, 0.4),
                                         (0.7, 0.4), (0.7, 1.4), (0, 1.4)],
}


@pytest.mark.parametrize("name", LOOPS)
def test_a_profile_that_meets_itself_has_no_fit(name):
    """Each covers some of its metal twice without one line crossing another, so counted by turns
    that metal is a hollow, and a plug sunk into it is clear."""
    host = turned(LOOPS[name], 24)
    plug = turned([(0.0, 0.8), (0.5, 0.8), (0.5, 2.0), (0.0, 2.0)], 36)
    assert exact(plug, host) is None


@pytest.mark.parametrize("gap", [0.0, 0.2])
def test_two_shells_that_share_a_corner_on_the_axis_have_no_fit(gap):
    """The rim and the hub are two closed solids of the same height. Their fans share the axis
    corner, so they come as one shell."""
    rim = turned([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 24)
    hub = turned([(0.0, gap), (0.5, gap), (0.5, 1.0), (0.0, 1.0)], 24)
    plug = turned([(0.0, 0.8), (0.5, 0.8), (0.5, 2.0), (0.0, 2.0)], 36)
    assert exact(plug, np.concatenate([rim, hub])) is None


def test_shells_that_overlap_hide_nothing():
    """A post of two shells sunk into each other: counted by turns, the space both fill would read as
    a hollow, and the ring that sits in it as clear."""
    low = turned([(0.0, 0.0), (0.4, 0.0), (0.4, 1.2), (0.0, 1.2)], 24)
    high = turned([(0.0, 0.8), (0.39, 0.8), (0.39, 2.0), (0.0, 2.0)], 24)
    part = turned([(0.0, 0.9), (0.3, 0.9), (0.3, 1.1), (0.0, 1.1)], 36)
    fit = exact(part, np.concatenate([low, high]))
    assert fit is not None and not fit.apart()
    foot = turned([(0.0, -0.5), (0.4, -0.5), (0.4, -0.1), (0.0, -0.1)], 24)  # clear of the part
    for host in (np.concatenate([foot, high]), np.concatenate([high, foot])):
        assert not exact(part, host).apart() and not exact(host, part).apart()


def test_many_thin_slices_add_up():
    """A sunk plug whose wall has a corner every half hair of its height: no slice between two
    corners is over float noise, and their sum is."""
    def drum(foot, top, steps=1):
        y = np.linspace(foot, top, steps + 1)
        ends = np.column_stack([np.full(steps + 1, 0.3), y])
        return np.stack([ends[:-1], ends[1:]], axis=1)
    low = drum(0.0, 1.0)
    for sunk, shared in ((0.5 * NOISE, False), (20 * NOISE, True)):
        assert _share(drum(1.0 - sunk, 1.0 + sunk, 80), low, NOISE) == shared


def test_a_seat_lies_over_its_host_only_along_the_axis_and_over_whole_rings():
    ring, host = bore(0.6, 0.4, 1.0, 1.5), post(STEPPED)
    fit = exact(ring, host)
    seat = np.flatnonzero((ring[..., 1] == 1.0).all(axis=1))
    step = np.flatnonzero((host[..., 1] == 1.0).all(axis=1))
    down = np.array([0.0, -1.0, 0.0])
    assert fit.seated(seat, step, down) and fit.seated(seat, step, -down)
    assert not fit.seated(seat, step[1:], down)  # a face of the step gone: no round to lie on
    assert not fit.seated(seat, step, np.array([0.001, -1.0, 0.0]))
    top = np.flatnonzero((host[..., 1] == 2.0).all(axis=1))
    assert not fit.seated(seat, top, down)
    wide = exact(turned([(0.0, 1.0), (0.6, 1.0), (0.6, 1.5), (0.0, 1.5)], 36), host)
    foot = np.flatnonzero((wide.a.span[:, 1] > 0.0) & (np.arange(len(wide.a.span)) < 36))
    assert wide.seated(foot, np.concatenate([step, top]), down)  # the two rounds join at 0.4
