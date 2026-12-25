"""The kernel queries a gate run repeats (`Bvh.closest`, `Bvh.inside`, `geom.footprint_distance`,
`geom.weld`) are remembered by content inside one `memo.session()`: the same answer as computing,
fresh copies for every caller, a key that holds every argument, and nothing kept past the run."""

import numpy as np
import pytest

from model_kit.core import bvh as bvh_module
from model_kit.core import geom, memo
from model_kit.core.bvh import Bvh

from .shapes import blob


def _same(got, want):
    got = got if isinstance(got, tuple) else (got,)
    want = want if isinstance(want, tuple) else (want,)
    for g, w in zip(got, want, strict=True):
        assert g.dtype == w.dtype and g.shape == w.shape and np.array_equal(g, w)


def _queries():
    """Each kernel as (name, call(args), two argument sets that differ in one argument only)."""
    tris = blob(8, 12)
    other = blob(8, 12) * 1.1  # same shape and dtype, other content
    rng = np.random.default_rng(3)
    pts = rng.uniform(-1.2, 1.2, size=(60, 3))
    pts2 = pts[::-1].copy()  # same shape and dtype, other content
    up, tilted = np.array([0.0, 1.0, 0.0]), np.array([0.3, 1.0, 0.2])
    return [
        ("closest: points", lambda t, p: Bvh(t).closest(p), (tris, pts), (tris, pts2)),
        ("closest: triangles", lambda t, p: Bvh(t).closest(p), (tris, pts), (other, pts)),
        ("inside: points", lambda t, p: Bvh(t).inside(p), (tris, pts), (tris, pts2)),
        ("inside: triangles", lambda t, p: Bvh(t).inside(p), (tris, pts), (other, pts)),
        ("footprint: triangles", geom.footprint_distance, (tris, up, pts), (other, up, pts)),
        ("footprint: n", geom.footprint_distance, (tris, up, pts), (tris, tilted, pts)),
        ("footprint: points", geom.footprint_distance, (tris, up, pts), (tris, up, pts2)),
        ("weld: triangles", geom.weld, (tris, 0.05), (other, 0.05)),
        ("weld: tolerance", geom.weld, (tris, 0.05), (tris, 0.3)),
    ]


@pytest.mark.parametrize("case", _queries(), ids=lambda c: c[0])
def test_a_remembered_query_answers_what_computing_answers_for_every_argument(case):
    """The planted fault this guards: a key that leaves out an argument returns the first answer
    for the second question. Each pair differs in one argument only."""
    _, call, first, second = case
    want_first, want_second = call(*first), call(*second)
    with memo.session():
        _same(call(*first), want_first)
        _same(call(*second), want_second)
        _same(call(*first), want_first)  # a hit
        assert sum(h for h, _ in memo.stats().values()) >= 1


def test_each_pair_really_differs_so_the_test_above_can_fail():
    for name, call, first, second in _queries():
        a, b = call(*first), call(*second)
        a = a if isinstance(a, tuple) else (a,)
        b = b if isinstance(b, tuple) else (b,)
        assert any(x.shape != y.shape or not np.array_equal(x, y)
                   for x, y in zip(a, b, strict=True)), name


def test_a_hit_hands_out_copies_and_restores_last_pairs():
    tris = blob(8, 12)
    pts = np.random.default_rng(4).uniform(-1, 1, size=(40, 3))
    want = Bvh(tris).closest(pts)
    with memo.session():
        tree = Bvh(tris)
        first = tree.closest(pts)
        pairs = tree.last_pairs
        first.dist[:] = -1.0  # a caller that writes to its answer
        first.point[:] = 0.0
        other = Bvh(tris)  # another tree over the same triangles hits the memo
        again = other.closest(pts)
        assert other.last_pairs == pairs > 0
        assert memo.stats()["bvh.closest"] == (1, 1)
        _same(tuple(again), tuple(want))
        verts, faces = geom.weld(tris, 0.05)
        verts[:] = 0.0
        _same(geom.weld(tris, 0.05), geom._weld(tris, 0.05))


def test_the_memo_does_not_outlive_its_run_so_a_planted_kernel_fault_shows(monkeypatch):
    """A fault patched into the kernel after one run is seen by the next run and outside any run:
    the memo lives inside one `memo.session()` (run_gate opens one per run)."""
    tris = blob(14, 24)
    pts = np.random.default_rng(5).uniform(-1.2, 1.2, size=(300, 3))
    with memo.session():
        sound = Bvh(tris).closest(pts)
    real = bvh_module._far2
    monkeypatch.setattr(bvh_module, "_far2", lambda lo, hi, p: real(lo, hi, p) * 0.5)
    with pytest.raises((AssertionError, IndexError)):
        with memo.session():
            _same(tuple(Bvh(tris).closest(pts)), tuple(sound))
    with pytest.raises((AssertionError, IndexError)):
        _same(tuple(Bvh(tris).closest(pts)), tuple(sound))
