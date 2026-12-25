"""`point_gaps`: the per-coordinate form gives the 3-axis form's values to the last bit."""

from pathlib import Path

import numpy as np
import pytest

from model_kit.core.grow.segments import first_open, parent_radius, point_gaps, seat_length
from model_kit.core.grow.shape import SEGMENT_EPS
from model_kit.core.grow.skeleton import load_skeleton

REDBUD = Path(__file__).resolve().parent / "fixtures" / "redbud-seed1.skeleton.npz"


def three_axis(pts, radii, other_pts, other_radii):
    """`point_gaps` as it was before: (points, segments, 3) temporaries summed over the last axis."""
    a, ab = other_pts[:-1], other_pts[1:] - other_pts[:-1]
    den = np.maximum((ab * ab).sum(axis=1), SEGMENT_EPS)
    f = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(axis=2) / den, 0.0, 1.0)
    dist = np.sqrt(((a[None] + ab[None] * f[..., None] - pts[:, None, :]) ** 2).sum(axis=2))
    k = np.argmin(dist, axis=1)
    rows = np.arange(len(pts))
    r_other = other_radii[k] + (other_radii[k + 1] - other_radii[k]) * f[rows, k]
    return dist[rows, k] - r_other - radii, np.minimum(r_other, radii)


def assert_same(args):
    got, want = point_gaps(*args), three_axis(*args)
    for x, y in zip(got, want):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(x, y)
        assert np.array_equal(np.signbit(x), np.signbit(y))  # -0.0 and 0.0 differ here
        assert np.array_equal(x.view(np.uint64), y.view(np.uint64))


def test_every_limb_of_a_real_redbud_against_its_parent():
    sk = load_skeleton(REDBUD)
    calls = 0
    for i in range(len(sk.limb_id)):
        p = int(sk.parent[i])
        if p >= 0:
            pts, radii = sk.limb_points(i), sk.limb_radii(i)
            assert_same((pts, radii, sk.limb_points(p), sk.limb_radii(p)))
            assert_same((pts[:1], np.full(1, np.inf), sk.limb_points(p), sk.limb_radii(p)))
            calls += 1
    assert calls > 100


def test_every_limb_of_a_real_redbud_against_every_other_limb_it_could_meet():
    sk = load_skeleton(REDBUD)
    rng = np.random.default_rng(0)
    n = len(sk.limb_id)
    for _ in range(200):
        i, j = (int(v) for v in rng.integers(0, n, 2))
        assert_same((sk.limb_points(i), sk.limb_radii(i), sk.limb_points(j), sk.limb_radii(j)))


@pytest.mark.parametrize("seed", range(40))
def test_random_limbs_and_scales(seed):
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.integers(-6, 4)
    n_pts, n_other = rng.integers(1, 40), rng.integers(2, 30)
    pts = rng.normal(size=(n_pts, 3)) * scale
    other = np.cumsum(rng.normal(size=(n_other, 3)) * scale * 0.3, axis=0)
    radii, other_radii = rng.random(n_pts) * scale, rng.random(n_other) * scale
    assert_same((pts, radii, other, other_radii))


def test_edge_cases():
    line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    radii = np.array([0.1, 0.1, 0.05])
    on = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 1.0, 0.0],
                   [2.0, 0.0, 0.0], [0.5, -0.0, -0.0], [-1.0, -1.0, 0.0]])
    assert_same((on, np.full(len(on), 0.02), line, radii))  # on the axis, at joints, past the ends
    degenerate = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert_same((on, np.full(len(on), 0.02), degenerate, radii))  # a zero-length segment
    mirrored = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [2.0, -1.0, 0.0]])
    assert_same((np.array([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.zeros(2), mirrored,
                 np.array([0.1, 0.1, 0.1, 0.1])))  # equal gaps to two segments: the first wins
    empty = np.zeros((0, 3))
    got, want = point_gaps(empty, np.zeros(0), line, radii), three_axis(empty, np.zeros(0), line, radii)
    assert all(len(g) == 0 and len(w) == 0 for g, w in zip(got, want))


def test_the_callers_get_the_same_values(monkeypatch):
    """seat_length, first_open and parent_radius read point_gaps: their values do not move."""
    from model_kit.core.grow import segments

    sk = load_skeleton(REDBUD)
    cases = [(sk.limb_points(i), sk.limb_radii(i), sk.limb_points(int(sk.parent[i])),
              sk.limb_radii(int(sk.parent[i]))) for i in range(len(sk.limb_id))
             if sk.parent[i] >= 0]

    def read():
        return [(seat_length(*c, 1.2), first_open(*c, 1.2), parent_radius(c[0], c[2], c[3]))
                for c in cases]

    now = read()
    monkeypatch.setattr(segments, "point_gaps", three_axis)
    assert now == read()
