"""Rings round a joint: the outlines at one blend level and the one that is kept."""

import math

import numpy as np
import pytest

from model_kit.core.errors import Unmeasurable
from model_kit.core.slices import (
    crossing_triangles,
    find_ring,
    find_rings,
)

from .bodies.build import sweep

SEGMENTS = 16


def polygon_area(radius: float) -> float:
    """The area of the regular polygon `sweep` makes for a round ring."""
    return 0.5 * SEGMENTS * radius**2 * math.sin(2 * math.pi / SEGMENTS)


def polygon_perimeter(radius: float) -> float:
    return SEGMENTS * 2 * radius * math.sin(math.pi / SEGMENTS)


def tube(radius: float, x: float = 0.0, y0: float = 0.0, y1: float = 1.0, rings: int = 11):
    """A closed tube along y: (triangles (T, 3, 3), the vertex y of every corner (T, 3))."""
    stations = [(y, x, 0.0, radius, radius) for y in np.linspace(y0, y1, rings)]
    verts, faces = sweep(stations, "y", caps=("flat", "flat"))
    tris = verts[faces].astype(float)
    return tris, tris[:, :, 1]


def soup(tris):
    """(vertices, faces) of a triangle soup: every corner a vertex of its own."""
    return tris.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3)


def ring_loop(tris, weights, head, level):
    """The points of the ring at `level`."""
    verts, faces = soup(tris)
    return find_ring(verts, faces, weights.reshape(-1), head, level).on(verts)


def ring_slices(tris, weights, head, n, posed=None):
    """The sizes of the `n` rings found on `tris`, with the triangles at `posed`."""
    verts, faces = soup(tris)
    now = verts if posed is None else soup(posed)[0]
    return [ring.measure(now) for ring in find_rings(verts, faces, weights.reshape(-1), head, n)]


def ramp(y, lo=0.25, hi=0.75):
    """A weight that is 0 under `lo`, 1 over `hi` and rises evenly between."""
    return np.clip((y - lo) / (hi - lo), 0.0, 1.0)


def test_ring_slices_of_a_cylinder():
    tris, y = tube(0.05)
    found = ring_slices(tris, ramp(y), (0, 0.5, 0), 7)
    assert [s.offset for s in found] == pytest.approx([k / 8 for k in range(1, 8)])
    for s in found:
        assert s.area == pytest.approx(polygon_area(0.05), rel=1e-9)
        assert s.perimeter == pytest.approx(polygon_perimeter(0.05), rel=1e-9)


def test_a_ring_through_the_corners_of_the_mesh_is_one_closed_outline():
    """Two triangles that share an edge get the same point on it, to the bit, or the outline would
    have a gap or a double there."""
    tris, y = tube(0.05, rings=11)
    loop = ring_loop(tris, y, (0, 0.5, 0), 0.5)  # y = 0.5 is a ring of corners of the tube
    assert len(np.unique(loop, axis=0)) == SEGMENTS
    turned = np.random.default_rng(0).permuted(np.tile(np.arange(3), (len(tris), 1)), axis=1)
    mixed = np.take_along_axis(tris, turned[..., None], axis=1)
    weights = np.take_along_axis(ramp(y), turned, axis=1)
    found = ring_slices(mixed, weights, (0, 0.5, 0), 7)
    assert [s.area for s in found] == pytest.approx([polygon_area(0.05)] * 7, rel=1e-9)


def test_a_ring_keeps_the_outline_nearest_the_joint():
    limb, y = tube(0.05)
    other, y2 = tube(0.08, x=0.4)
    tris = np.concatenate([limb, other])
    weights = np.concatenate([ramp(y), ramp(y2)])
    near = ring_slices(tris, weights, (0, 0.5, 0), 3)
    assert [s.area for s in near] == pytest.approx([polygon_area(0.05)] * 3)
    far = ring_slices(tris, weights, (0.4, 0.5, 0), 3)
    assert [s.area for s in far] == pytest.approx([polygon_area(0.08)] * 3)


def test_a_ring_is_the_same_ring_wherever_the_part_goes():
    """Turn the whole part: each ring keeps its area and perimeter, however sharply the limb
    bends in the world (a plane cut across it would not)."""
    tris, y = tube(0.05)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    before = ring_slices(tris, ramp(y), (0, 0.5, 0), 5)
    head = np.array([0.0, 0.5, 0.0]) @ turn.T + 3.0
    after = ring_slices(tris @ turn.T + 3.0, ramp(y), head, 5)
    assert [s.area for s in after] == pytest.approx([s.area for s in before])
    assert [s.perimeter for s in after] == pytest.approx([s.perimeter for s in before])


def test_a_pinched_ring_is_smaller():
    """Pull the middle rings of a tube toward its axis: the ring at the middle weight shrinks by
    the same share, the rings at the ends of the band do not."""
    tris, y = tube(0.05)
    pinched = tris.copy()
    middle = np.isclose(y, 0.5)
    pinched[..., [0, 2]] = np.where(middle[..., None], tris[..., [0, 2]] * 0.5,
                                    tris[..., [0, 2]])
    now = ring_slices(tris, ramp(y), (0, 0.5, 0), 7, posed=pinched)
    then = ring_slices(tris, ramp(y), (0, 0.5, 0), 7)
    assert now[3].perimeter == pytest.approx(0.5 * then[3].perimeter)
    assert now[3].area == pytest.approx(0.25 * then[3].area)
    assert now[0].perimeter > 0.7 * then[0].perimeter


def test_a_ring_that_closes_nowhere_raises():
    tris, y = tube(0.05)
    with pytest.raises(Unmeasurable, match="no closed outline"):
        ring_slices(tris, np.zeros_like(y), (0, 0.5, 0), 3)  # the weight never rises
    one = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)  # an open sheet
    with pytest.raises(Unmeasurable, match="no closed outline"):
        ring_loop(one, np.array([[0.0, 1.0, 0.0]]), (0, 0, 0), 0.5)


def test_a_nan_triangle_has_no_ring():
    tris, y = tube(0.05)
    weights = ramp(y)
    weights[y > 0.55] = np.nan
    assert not crossing_triangles(weights, 0.9).any()
    assert len(ring_loop(tris, weights, (0, 0.5, 0), 0.3)) >= SEGMENTS  # the lower half has rings
    with pytest.raises(Unmeasurable, match="no closed outline"):
        ring_loop(tris, weights, (0, 0.5, 0), 0.9)


def test_a_ring_is_followed_and_not_chosen_again_in_each_pose():
    """A tube with two walls: moved so that the inner wall's outline is nearer the joint, the ring
    stays on the outer wall it was found on."""
    outer, y = tube(0.05)
    inner, y2 = tube(0.03, x=0.01)
    tris, weights = np.concatenate([outer, inner]), np.concatenate([ramp(y), ramp(y2)])
    for by in ([0.0, 0.0, 0.0], [-0.01, 0.0, 0.0]):  # the joint stays at x = 0
        found = ring_slices(tris, weights, (0, 0.5, 0), 3, posed=tris + by)
        assert [s.area for s in found] == pytest.approx([polygon_area(0.05)] * 3)
