"""The seat memo: a seat length is worked out once per distinct input in a run, and never reused
for an input that differs."""

import dataclasses

import numpy as np

from model_kit.core import memo
from model_kit.core.checks.branching._pairs import Zones, _seat_of
from model_kit.core.grow.segments import seat_length
from model_kit.core.grow.skeleton import load_skeleton

from .tiny_trees import REDBUD_SEED1

OPENS = 1.2


def seats(sk, clearance=OPENS):
    z = Zones(sk, clearance)
    return [z.seat(i) for i in range(len(sk.limb_id))]


def direct(sk, i, clearance=OPENS):
    p = int(sk.parent[i])
    if p < 0:
        return 0.0
    return seat_length(sk.limb_points(i), sk.limb_radii(i), sk.limb_points(p), sk.limb_radii(p),
                       clearance)


def test_a_session_gives_the_unmemoized_values_and_a_second_pass_hits():
    sk = load_skeleton(REDBUD_SEED1)
    want = [direct(sk, i) for i in range(len(sk.limb_id))]
    assert seats(sk) == want  # outside a session: nothing stored
    assert memo.stats() == {}
    seated = int((sk.parent >= 0).sum())
    with memo.session():
        assert seats(sk) == want
        hits, misses = memo.stats()["seat"]
        assert hits + misses == seated
        assert seats(sk) == want  # a new Zones, as the next check builds
        assert memo.stats()["seat"] == (hits + seated, misses)
    assert misses > 100


def test_a_planted_skeleton_reuses_only_the_limbs_it_left_alone():
    sk = load_skeleton(REDBUD_SEED1)
    x = next(i for i in range(len(sk.limb_id)) if sk.parent[i] >= 0)
    pts = np.array(sk.pts)
    pts[sk.start[x]:sk.start[x + 1]] += np.array([0.0, 0.05, 0.0])
    moved = dataclasses.replace(sk, pts=pts)
    with memo.session():
        seats(sk)
        misses = memo.stats()["seat"][1]
        got = seats(moved)
        new = memo.stats()["seat"][1] - misses
    assert got == [direct(moved, i) for i in range(len(moved.limb_id))]
    kids = {i for i in range(len(sk.limb_id)) if sk.parent[i] == x} | {x}
    assert 1 <= new <= len(kids)  # only the moved limb and its children read the moved points


def test_a_different_clearance_is_a_different_key():
    sk = load_skeleton(REDBUD_SEED1)
    differs = [i for i in range(len(sk.limb_id)) if sk.parent[i] >= 0
               and direct(sk, i, 0.2) != direct(sk, i, 3.0)]
    assert differs, "the fixture must have a limb whose seat depends on the clearance"
    with memo.session():
        for clearance in (0.2, 3.0, 0.2, 3.0):
            for i in differs:
                p = int(sk.parent[i])
                got = _seat_of(sk.limb_points(i), sk.limb_radii(i), sk.limb_points(p),
                               sk.limb_radii(p), clearance)
                assert got == direct(sk, i, clearance)


def test_each_input_array_is_part_of_the_key():
    """For a limb whose seat moves when any one of the four arrays changes, a memo that left one
    array out of its key would hand back the first answer for all five."""
    sk = load_skeleton(REDBUD_SEED1)
    nudge = np.array([0.0, 0.0, 0.01])
    for i in (k for k in range(len(sk.limb_id)) if sk.parent[k] >= 0):
        p = int(sk.parent[i])
        pts, radii, ppts, pradii = (sk.limb_points(i), sk.limb_radii(i), sk.limb_points(p),
                                    sk.limb_radii(p))
        cases = [(pts + nudge, radii, ppts, pradii), (pts, radii * 1.5, ppts, pradii),
                 (pts, radii, ppts + nudge, pradii), (pts, radii, ppts, pradii * 0.5)]
        base = seat_length(pts, radii, ppts, pradii, OPENS)
        if all(seat_length(*c, OPENS) != base for c in cases):
            break
    else:
        raise AssertionError("no limb of the fixture has a seat that every array moves")
    with memo.session():
        assert _seat_of(pts, radii, ppts, pradii, OPENS) == base
        for c in cases:
            assert _seat_of(*c, OPENS) == seat_length(*c, OPENS) != base
        assert _seat_of(pts, radii, ppts, pradii, OPENS) == base
