"""`_box_pairs`: the grid route finds the x sweep's pairs, in the sweep's order, bit for bit."""

import numpy as np
import pytest

from model_kit.core.checks.branching import _pairs
from model_kit.core.checks.branching._pairs import _box_pairs, _box_pairs_grid, limb_pairs
from model_kit.core.grow.skeleton import load_skeleton
from model_kit.core.tolerances import NEAR_OF_RADIUS, SEAT_ZONE_OPENS_OF_RADIUS

from .tiny_trees import REDBUD_SEED1


def sweep(lo, hi):
    """The x-only sweep as it was before the grid route (the reference)."""
    order = np.argsort(lo[:, 0], kind="stable")
    lo_s, hi_s = lo[order], hi[order]
    end = np.searchsorted(lo_s[:, 0], hi_s[:, 0], side="right")
    count = np.maximum(end - np.arange(len(order)) - 1, 0)
    i = np.repeat(np.arange(len(order)), count)
    if not len(i):
        return i, i
    j = i + 1 + np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
    meet = np.all((lo_s[j, 1:] <= hi_s[i, 1:]) & (lo_s[i, 1:] <= hi_s[j, 1:]), axis=1)
    i, j = order[i[meet]], order[j[meet]]
    return np.minimum(i, j), np.maximum(i, j)


def same(lo, hi):
    got, want = _box_pairs(lo, hi), sweep(lo, hi)
    assert got[0].dtype == want[0].dtype and got[1].dtype == want[1].dtype
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    return len(want[0])


def test_the_grid_route_runs_on_ordinary_boxes():
    rng = np.random.default_rng(3)
    lo = rng.random((50, 3))
    assert _box_pairs_grid(lo, lo + 0.1) is not None


def test_the_redbud_boxes_give_the_sweeps_pairs_in_its_order(monkeypatch):
    """The boxes a real redbud skeleton (seed 1, 5 m) hands to `_box_pairs`, from both checks'
    reach, whole and with a limb pair asked for alone."""
    seen = []
    real = _pairs._box_pairs
    monkeypatch.setattr(_pairs, "_box_pairs", lambda lo, hi: seen.append((lo, hi)) or real(lo, hi))
    sk = load_skeleton(REDBUD_SEED1)
    for reach in (0.0, NEAR_OF_RADIUS):
        limb_pairs(sk, reach=reach, opens=SEAT_ZONE_OPENS_OF_RADIUS)
        limb_pairs(sk, {(1, 2), (3, 7)}, reach=reach, opens=SEAT_ZONE_OPENS_OF_RADIUS)
    assert len(seen) == 4 and len(seen[0][0]) > 1000
    assert all(same(lo, hi) > 0 for lo, hi in seen)


@pytest.mark.parametrize("seed", range(120))
def test_random_boxes_with_ties_match(seed):
    """Boxes on a coarse lattice: shared faces, equal corners, zero-size boxes, and points on
    cell boundaries all meet at once."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 300))
    scale = rng.choice([0.5, 0.1, 1.0, 0.25])
    if seed % 3 == 0:
        lo, size = rng.normal(size=(n, 3)), rng.random((n, 3)) * 0.3
    else:
        lo = rng.integers(0, 6, (n, 3)) * scale
        size = rng.integers(0, 4, (n, 3)) * rng.choice([0.5, 0.1, 1.0]) * scale
    same(lo, lo + size)


def test_boxes_touching_on_a_cell_boundary_pair():
    """Cells are twice the median y/z extent (2 here), so a face on y = 2 is a cell boundary."""
    lo = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 1.0], [5.0, 2.0, 0.0]])
    hi = lo + np.array([1.0, 2.0, 2.0])
    hi[0, 1] = 2.0  # box 0 ends exactly where box 1 starts
    assert same(lo, hi) >= 2
    assert (0, 1) in set(zip(*[a.tolist() for a in _box_pairs(lo, hi)]))


def test_x_ties_keep_the_sweeps_order():
    lo = np.zeros((6, 3))
    hi = np.ones((6, 3))
    assert same(lo, hi) == 15


def test_one_box_and_no_box():
    assert same(np.zeros((1, 3)), np.ones((1, 3))) == 0
    empty = np.zeros((0, 3))
    got = _box_pairs(empty, empty)
    assert len(got[0]) == 0 and len(got[1]) == 0
    assert _box_pairs_grid(empty, empty) is None


def test_boxes_that_are_all_points_use_the_sweep():
    """A median y/z extent of zero would make a cell of nothing: the grid refuses it."""
    lo = np.tile(np.array([[0.0, 1.0, 1.0]]), (4, 1)) + np.arange(4)[:, None] * [0.0, 0.0, 0.0]
    assert _box_pairs_grid(lo, lo.copy()) is None
    assert same(lo, lo.copy()) == 6


def test_a_box_that_is_not_finite_or_is_inside_out_uses_the_sweep():
    lo = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    hi = lo + 1.0
    nan = hi.copy()
    nan[1, 1] = np.nan
    assert _box_pairs_grid(lo, nan) is None
    inf = hi.copy()
    inf[0, 0] = np.inf
    assert _box_pairs_grid(lo, inf) is None
    flipped = hi.copy()
    flipped[0, 2] = -1.0
    assert _box_pairs_grid(lo, flipped) is None
    same(lo, inf)
    same(lo, flipped)


def test_indices_that_would_overflow_use_the_sweep():
    """Boxes so far apart, in cells, that cell x box index would pass int64."""
    n = 40
    lo = np.zeros((n, 3))
    lo[:, 1] = np.arange(n) * 1e-3
    lo[0, 1], lo[0, 2] = 0.0, 0.0
    hi = lo + 1e-3
    hi[1, 1], hi[1, 2] = 1e12, 1e12  # one giant box
    assert _box_pairs_grid(lo, hi) is None
    same(lo, hi)


def test_a_box_over_too_many_cells_uses_the_sweep():
    lo = np.zeros((10, 3))
    hi = np.full((10, 3), 1e-3)
    hi[0] = 1.0
    assert _box_pairs_grid(lo, hi) is None
    same(lo, hi)
