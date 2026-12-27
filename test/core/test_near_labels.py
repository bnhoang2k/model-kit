"""`geom._near_labels`: integer cell keys give the row-wise `np.unique` form's seeds, exactly."""

import itertools
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import geom
from model_kit.core.geom import _near_labels
from model_kit.core.grow.mesh import grown_parts
from model_kit.core.grow.skeleton import load_skeleton
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE

REDBUD = Path(__file__).resolve().parent / "grow" / "fixtures" / "redbud-seed1.skeleton.npz"


def by_rows(pts, tol):
    """`_near_labels` as it was before: a row-wise np.unique per neighbour step, and a loop over
    every point."""
    cells = np.floor(pts / tol).astype(np.int64)
    table, cell_of = np.unique(cells, axis=0, return_inverse=True)
    cell_of = cell_of.reshape(-1)
    order = np.argsort(cell_of, kind="stable")
    start = np.searchsorted(cell_of[order], np.arange(len(table)))
    count = np.bincount(cell_of, minlength=len(table))
    ends_a, ends_b = [], []
    for step in itertools.product((-1, 0, 1), repeat=3):
        if step < (0, 0, 0):
            continue
        _, ids = np.unique(np.vstack([table, table + step]), axis=0, return_inverse=True)
        ids = ids.reshape(-1)
        where = np.full(ids.max() + 1, -1)
        where[ids[: len(table)]] = np.arange(len(table))
        neighbour = where[ids[len(table):]]
        cell_a = np.nonzero(neighbour >= 0)[0]
        cell_b = neighbour[cell_a]
        pairs = count[cell_a] * count[cell_b]
        which = np.repeat(np.arange(len(cell_a)), pairs)
        local = np.arange(pairs.sum()) - np.repeat(np.cumsum(pairs) - pairs, pairs)
        a = order[start[cell_a][which] + local // count[cell_b][which]]
        b = order[start[cell_b][which] + local % count[cell_b][which]]
        keep = (a < b if step == (0, 0, 0) else slice(None))
        a, b = a[keep], b[keep]
        close = np.linalg.norm(pts[a] - pts[b], axis=1) <= tol
        ends_a.append(a[close])
        ends_b.append(b[close])
    a, b = np.concatenate(ends_a), np.concatenate(ends_b)
    swap = a > b
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    first = np.searchsorted(a, np.arange(len(pts) + 1))
    seed = np.full(len(pts), -1)
    for i in range(len(pts)):
        if seed[i] < 0:
            seed[i] = i
            near = b[first[i]: first[i + 1]]
            seed[near[seed[near] < 0]] = i
    return seed


def same(pts, tol):
    got, want = _near_labels(pts, tol), by_rows(pts, tol)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got, want)
    return got


def distinct(raw):
    return np.unique(raw, axis=0)


def test_the_parts_of_a_real_redbud_at_the_weld_and_around_it():
    sk = load_skeleton(REDBUD)
    parts = grown_parts(sk, None)
    every = np.concatenate([t.reshape(-1, 3) for t in parts.values()])
    size = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))
    merged = 0
    for tris in parts.values():
        pts = distinct(tris.reshape(-1, 3))
        for factor in (0.01, 1.0, 30.0):
            seed = same(pts, WELD_OF_PIECE_SIZE * size * factor)
            merged += int((seed != np.arange(len(pts))).sum())
    assert merged > 0  # some points really merged, so the check is not on lone points only


@pytest.mark.parametrize("seed", range(80))
def test_random_points(seed):
    """Lattice points (on cell boundaries, at distance exactly tol), clusters, and scales that
    put coordinates a rounding either side of a boundary."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 250))
    tol = float(10.0 ** rng.uniform(-6, -1))
    kind = seed % 4
    if kind == 0:
        raw = rng.integers(-4, 5, (n, 3)) * tol
    elif kind == 1:
        raw = rng.integers(-4, 5, (n, 3)) * tol * rng.choice([0.999999, 1.000001, 0.5, 2.0])
    elif kind == 2:
        raw = rng.normal(size=(n, 3)) * tol * 3.0
    else:
        raw = rng.normal(size=(n, 3)) * 0.1 + rng.integers(0, 3, (n, 1)) * 0.5
    same(distinct(raw), tol)


def test_edge_cases():
    same(np.zeros((1, 3)), 0.1)  # one point
    same(distinct(np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])), 0.1)  # exactly tol apart
    same(distinct(np.array([[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])), 0.1)  # a row
    same(distinct(np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])), 0.1)  # far apart: all alone
    same(distinct(np.array([[-1e-9, 0.0, 0.0], [1e-9, 0.0, 0.0]])), 0.1)  # across a cell boundary
    same(distinct(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.1], [0.0, -0.1, 0.1]])), 0.1)


def test_no_points_still_raise():
    with pytest.raises(ValueError, match="no points"):
        _near_labels(np.zeros((0, 3)), 0.1)


@pytest.mark.parametrize("seed", range(20))
def test_cells_too_many_for_one_key_give_the_same_seeds(monkeypatch, seed):
    """Past the limit the (x, y) pair is ranked first. The keys step to the same neighbours."""
    rng = np.random.default_rng(seed)
    pts = distinct(rng.integers(-4, 5, (200, 3)) * 0.01 + rng.integers(0, 2, (200, 1)) * 0.004)
    monkeypatch.setattr(geom, "_RANK_KEY_LIMIT", 1.0)
    seeds = same(pts, 0.01)
    assert (seeds != np.arange(len(pts))).any()  # points merged across cells
