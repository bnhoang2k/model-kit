"""The strip maths: widths, a band laid on a rectangle, a Tutte relaxation and a stretch."""

import itertools

import numpy as np
import pytest

from model_kit.core import strips
from model_kit.core.checks import seam_jump


def test_strip_texels_is_the_least_width_rounded_up_to_the_check_step():
    step = seam_jump.INSETS[1] - seam_jump.INSETS[0]
    got = strips.strip_texels()
    assert got >= seam_jump.least_readable_width()
    assert got - seam_jump.least_readable_width() < step
    assert got / step == round(got / step)


def test_mean_width_of_a_long_rectangle():
    assert strips.mean_width(100 * 2, 2 * (100 + 2)) == pytest.approx(2 * 200 / 204)


def test_lay_band_keeps_each_sides_arc_length_shares_and_the_rectangles_size():
    a = np.array([[0.0, 0, 0], [1, 0, 0], [4, 0, 0], [10, 0, 0]])  # shares 0, .1, .4, 1
    b = np.array([[0.0, 1, 0], [0, 2, 0], [3, 2, 0], [3, 2, 4]])  # lengths 1, 3, 4: 0, 1/8, 4/8, 1
    ua, ub = strips.lay_band(a, b, length=50.0, width=3.0)
    assert ua.shape == (4, 2) and ub.shape == (4, 2)
    np.testing.assert_allclose(ua[:, 0], np.array([0.0, 0.1, 0.4, 1.0]) * 50.0)
    np.testing.assert_allclose(ub[:, 0], np.array([0.0, 1 / 8, 4 / 8, 1.0]) * 50.0)
    assert (ua[:, 1] == 0.0).all() and (ub[:, 1] == 3.0).all()


def test_lay_band_takes_points_of_two_dimensions_too():
    ua, ub = strips.lay_band(np.array([[0.0, 0], [2, 0]]), np.array([[0.0, 1], [2, 1]]), 8.0, 1.0)
    np.testing.assert_allclose(ua, [[0, 0], [8, 0]])
    np.testing.assert_allclose(ub, [[0, 1], [8, 1]])


def test_relax_puts_one_free_point_at_the_mean_of_its_four_fixed_corners():
    corners = {0: np.array([0.0, 0.0]), 1: np.array([4.0, 0.0]), 2: np.array([4.0, 2.0]),
               3: np.array([0.0, 2.0])}
    edges = np.array([[4, 0], [4, 1], [4, 2], [4, 3]])
    out = strips.relax(5, edges, corners)
    np.testing.assert_allclose(out[4], np.mean(list(corners.values()), axis=0))
    for i, p in corners.items():
        assert (out[i] == p).all()


def test_relax_chain_spaces_free_points_evenly():
    out = strips.relax(4, np.array([[0, 1], [1, 2], [2, 3]]),
                       {0: np.array([0.0, 0.0]), 3: np.array([3.0, 6.0])})
    np.testing.assert_allclose(out, [[0, 0], [1, 2], [2, 4], [3, 6]])


def test_stretch_a_turned_sliver_to_width_three():
    turn = np.radians(30.0)
    along = np.array([np.cos(turn), np.sin(turn)])
    across = np.array([-np.sin(turn), np.cos(turn)])
    sliver = np.array([(x, y) for x in (0.0, 10.0) for y in (0.0, 1.0)]) @ np.array([along, across])
    out = strips.stretch(sliver, 3.0)
    assert np.ptp(out @ across) == pytest.approx(3.0)
    assert np.ptp(out @ along) == pytest.approx(10.0)


def test_hull_extents_of_a_turned_rectangle_and_of_a_line():
    turn = np.radians(30.0)
    along = np.array([np.cos(turn), np.sin(turn)])
    across = np.array([-np.sin(turn), np.cos(turn)])
    box = np.array([(x, y) for x in (0.0, 10.0) for y in (0.0, 1.0)]) @ np.array([along, across])
    narrow, long = strips.hull_extents(box)
    assert narrow == pytest.approx(1.0)
    assert long == pytest.approx(10.0)
    assert strips.hull_extents(np.array([[0.0, 0.0], [3.0, 4.0]])) == (0.0, 0.0)


def test_stretch_leaves_a_wide_enough_set_and_a_point_alone():
    wide = np.array([[0.0, 0], [10, 0], [10, 5], [0, 5]])
    assert (strips.stretch(wide, 3.0) == wide).all()
    one = np.array([[1.0, 2.0]])
    assert (strips.stretch(one, 3.0) == one).all()


# A triangle of three corners on one line, to within float32: the corners of a lampholder's sleeve
# edge, 0.45 m from the piece's origin, where `noise_height` is about 9e-8 m.
AT = 0.45
# no corner below is nearer the origin, so the line is at least this
LINE = float(strips.noise_height(AT))


def tri_area(points, tri):
    p = points[tri]
    return 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))


def outline(tris):
    """The edges used by exactly one triangle, as sorted index pairs."""
    count = {}
    for t in tris:
        for i in range(3):
            e = tuple(sorted((t[i - 1], t[i])))
            count[e] = count.get(e, 0) + 1
    return sorted(e for e, n in count.items() if n == 1)


def test_noise_height_is_twice_a_corners_float32_reach():
    assert strips.noise_height(1.0) == pytest.approx(np.sqrt(3.0) * seam_jump.F32_EPS)
    assert strips.noise_height(4.0) == pytest.approx(4.0 * strips.noise_height(1.0))


def test_a_triangle_is_flat_only_under_the_noise_line():
    """At 1.5 times the line a triangle has area: a line doubled by mistake would call it flat.
    The line is stated here from float32 itself (twice a corner's reach, sqrt(3)/2 eps m, at the
    largest coordinate m = 0.46 m), not read from `noise_height`, so a wrong line cannot move it."""
    line = np.sqrt(3.0) * seam_jump.F32_EPS * (AT + 0.01)
    corners = np.array([[[AT, 0, 0], [AT + 0.01, 0, 0], [AT + 0.004, h, 0]]
                        for h in (0.0, 0.5 * line, 1.5 * line, 3.0 * line)])
    assert strips.flat_triangles(corners).tolist() == [True, True, False, False]


def test_a_flat_triangle_is_turned_into_its_neighbour_and_covers_the_same():
    # a and c on a straight edge, b split onto it and rounded a hair outward; x across a c
    points = np.array([[AT, 0, 0], [AT + 0.005, 0.3 * LINE, 0], [AT + 0.01, 0, 0],
                       [AT + 0.005, -0.004, 0]])
    a, b, c, x = range(4)
    tris = [[a, b, c], [c, a, x]]
    got, _, turned, dropped, left = strips.mend_flat(tris, points)
    assert (turned, dropped, left) == (1, 0, 0)
    assert not strips.flat_triangles(points[np.array(got)]).any()
    assert sum(tri_area(points, t) for t in got) == pytest.approx(
        sum(tri_area(points, t) for t in tris), rel=1e-9)
    assert outline(got) == outline(tris)


def test_a_flat_triangle_along_the_outline_is_dropped():
    # a fin: the real triangles already run along a b and b c; the flat one adds the edge a c,
    # which nothing lies across
    points = np.array([[AT, 0, 0], [AT + 0.005, 0.3 * LINE, 0], [AT + 0.01, 0, 0],
                       [AT + 0.005, -0.004, 0]])
    a, b, c, x = range(4)
    real = [[a, b, x], [b, c, x]]
    got, _, turned, dropped, left = strips.mend_flat([[a, c, b]] + real, points)
    assert (turned, dropped, left) == (0, 1, 0)
    assert got == real


def test_a_triangulation_with_no_flat_triangle_is_returned_as_it_is():
    points = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    tris = [[0, 1, 2], [0, 2, 3]]
    assert strips.mend_flat(tris, points) == (tris, set(), 0, 0, 0)


def regions(tris, segments) -> int:
    """How many regions: triangles joined across every edge that is not a segment."""
    parent = list(range(len(tris)))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    across = {}
    for ti, t in enumerate(tris):
        for i in range(3):
            e = tuple(sorted((t[i - 1], t[i])))
            if e in segments:
                continue
            if e in across:
                parent[find(ti)] = find(across[e])
            else:
                across[e] = ti
    return len({find(i) for i in range(len(tris))})


def test_a_turn_across_a_segment_keeps_the_regions_it_parts():
    """Blender's CDT on a 10 by 20 mm facet of a sleeve 0.45 m from its origin, with two segments:
    4-5 across it at 10 mm, and 6-7 up from 4-5 to the top, its foot 6 rounded 5e-8 m above 4-5.
    The CDT leaves the flat triangle 6 4 5 on the segment 4-5, which joins the two pieces above
    across the foot of 6-7: two regions, where three are drawn. Turning it into 4 0 5 below
    removes the edge 4-5; 4-6 and 6-5 then draw its line and must part the regions, or the
    hidden piece below joins the seen ones above (one region)."""
    flat2 = np.array([[0, 0], [0.01, 0], [0.01, 0.02], [0, 0.02], [0, 0.01], [0.01, 0.01],
                      [0.005, 0.01 + 5e-8], [0.005, 0.02]])
    tris = [[1, 5, 0], [6, 3, 4], [5, 2, 6], [2, 7, 6], [3, 6, 7], [6, 4, 5], [4, 0, 5]]
    segments = {tuple(sorted(e)) for e in [(0, 4), (3, 4), (5, 2), (5, 1), (2, 7), (1, 0), (7, 6),
                                           (7, 3), (4, 5)]}
    points = np.array([0.017, 0.45, 0.0]) + flat2[:, :1] * [0, 0, 1] + flat2[:, 1:] * [0, 1, 0]
    assert 5e-8 < float(strips.noise_height(np.abs(points).max()))  # 6 is flat on 4-5
    assert regions(tris, segments) == 2
    got, parts, turned, dropped, left = strips.mend_flat(tris, points, segments)
    assert regions(got, segments) == 1  # the segment's role not handed on
    assert (turned, dropped, left) == (1, 0, 0)
    assert {(4, 6), (5, 6)} <= parts and (4, 5) not in parts
    assert regions(got, parts) == 3


def test_a_flat_pair_left_on_one_line_joins_no_two_pieces():
    """Two flat triangles a b c and a c d share their longest edge a c (b a hair above it, d a
    hair below), so neither can be turned. Above lie two pieces parted by the segment b-y, below
    one piece. Joined across their short edges, the pair would join both pieces above into one
    region with the piece below: one region. Left to their longest edge, the pieces keep apart:
    the two flats are a region of no area that joins nothing."""
    h = 0.3 * LINE
    a, b, c, d, y, z = range(6)
    points = np.array([[AT, 0, 0], [AT + 0.005, h, 0], [AT + 0.01, 0, 0], [AT + 0.004, -h, 0],
                       [AT + 0.005, 0.004, 0], [AT + 0.005, -0.004, 0]])
    tris = [[a, b, c], [a, c, d], [a, b, y], [b, c, y], [a, d, z], [d, c, z]]
    segments = {(b, y)}
    assert regions(tris, segments) == 1
    got, parts, turned, dropped, left = strips.mend_flat(tris, points, segments)
    assert (turned, dropped, left) == (0, 0, 2)
    assert regions(got, parts) == 4  # left of b-y, right of b-y, below, and the flat pair


def rod(at=(0.0, 0.0, 0.0)):
    """An open rod 2 m long and 12.5 mm in radius, turned off the axes, with one line of corners
    0.1 mm beside another, cut open along its length: (float32 points, polygons, cut edges)."""
    turns = sorted([2 * np.pi * k / 12 for k in range(12)] + [1e-4 / 0.0125])
    rings, n = (0.0, 0.4, 0.4254, 1.3, 2.0), len(turns)
    points = np.array([(x, 0.0125 * np.cos(a), 0.0125 * np.sin(a)) for x in rings for a in turns])
    spin = np.linalg.qr(np.array([[1.0, 0.3, 0.2], [-0.4, 1.0, 0.1], [0.1, -0.2, 1.0]]))[0]
    faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
             for i in range(len(rings) - 1) for k in range(n)]
    cut = {(i * n, (i + 1) * n) for i in range(len(rings) - 1)}
    return np.float32(points @ spin.T + at), faces, cut


def unrolled(points, faces, cut):
    """`strips.unroll` of a region given by each polygon's vertices: each polygon's (k, 2)."""
    verts = np.array([v for f in faces for v in f])
    ends = np.cumsum([0] + [len(f) for f in faces])
    polygons = [np.arange(a, b) for a, b in itertools.pairwise(ends)]
    uv = strips.unroll(points, verts, polygons, cut)
    return [uv[p] for p in polygons]


@pytest.mark.parametrize("at", [(0.0, 0.0, 0.0), (4.0, 1.0, 2.0)])
def test_unroll_keeps_every_length_of_a_rod(at):
    """Every side and diagonal of every polygon keeps its length, to within what float32 storage
    holds them: each corner is within half of `noise_height` of its place (`m` the largest
    coordinate magnitude), so no length between two corners is held tighter than that. Laid the
    shortest edge first, a hair off a short edge swings a long polygon past it on the rod far from
    its origin."""
    points, faces, cut = rod(at)
    limit = float(strips.noise_height(np.abs(points).max()))
    laid = unrolled(points, faces, cut)
    worst = 0.0
    for face, uv in zip(faces, laid, strict=True):
        q = points[list(face)].astype(np.float64)
        was = np.linalg.norm(q[:, None] - q[None], axis=2)
        now = np.linalg.norm(uv[:, None] - uv[None], axis=2)
        worst = max(worst, float(np.abs(now - was).max()))
    assert worst <= limit, (worst, limit)


def test_unroll_lays_a_polygon_of_no_area_and_an_edge_of_no_length():
    """A triangle on one line has no normal, and two vertices at one place make an edge with no
    direction: neither may leave a corner with no place."""
    points = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]], dtype=float)
    no_area = [(0, 1, 2), (2, 1, 3)]  # three corners on one line, then a triangle across 1-2
    # vertices 1 and 2 at one place, and the two quads share only the edge between them
    pinched = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [2, -1, 0], [2, 0, 0]],
                       dtype=float)
    no_length = [(0, 1, 2, 3), (2, 1, 4, 5)]
    for q_all, faces in ((points, no_area), (pinched, no_length)):
        laid = unrolled(q_all, faces, set())
        assert all(np.isfinite(uv).all() for uv in laid), laid
        for face, uv in zip(faces, laid, strict=True):
            q = q_all[list(face)]
            assert np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1) == pytest.approx(
                np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)), (face, uv)


def test_unroll_keeps_every_length_of_a_dense_sheet_with_needles():
    """A flat sheet of 7,320 triangles with a column of needles 0.1 mm wide, turned off the axes
    4.6 m from its origin. Turned by where an edge's corners were laid, each polygon carried the
    error of the one before it over a needle's width, and the lengths came out a hundred times
    further off than float32 holds the corners."""
    n, strip = 60, 1e-4
    xs = [0.0, strip, *np.linspace(0.0, 1.0, n + 1)[1:]]
    ys, wide = np.linspace(0.0, 1.0, n + 1), n + 2
    spin = np.linalg.qr(np.array([[1.0, 0.3, 0.2], [-0.4, 1.0, 0.1], [0.1, -0.2, 1.0]]))[0]
    points = np.float32(np.array([(x, y, 0.0) for y in ys for x in xs]) @ spin.T + (4.0, 1.0, 2.0))
    faces = [f for i in range(n) for k in range(i * wide, i * wide + wide - 1)
             for f in ((k, k + 1, k + wide + 1), (k, k + wide + 1, k + wide))]
    laid = np.array(unrolled(points, faces, set()))
    q = points[np.array(faces)].astype(np.float64)
    was = np.linalg.norm(q - np.roll(q, 1, axis=1), axis=2)
    now = np.linalg.norm(laid - np.roll(laid, 1, axis=1), axis=2)
    limit = float(strips.noise_height(np.abs(points).max()))
    assert np.abs(now - was).max() <= limit, (np.abs(now - was).max(), limit)


def test_unroll_refuses_a_polygon_wound_against_its_neighbour():
    """Each polygon is laid by its own winding, so two that run their shared edge the same way
    would be laid on top of each other, both with a positive area: nothing later would see it."""
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 2, 0]], dtype=float)
    right, wrong = [(0, 1, 2, 3), (3, 2, 4)], [(0, 1, 2, 3), (2, 3, 4)]
    for faces, laid in ((right, True), (wrong, False)):
        verts = np.array([v for f in faces for v in f])
        polygons = [np.arange(0, 4), np.arange(4, 7)]
        assert (strips.unroll(points, verts, polygons) is not None) is laid, faces


def test_unroll_refuses_polygons_that_are_not_one_piece():
    """A polygon that no uncut edge joins would be left with no place."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]],
                      dtype=float)
    assert strips.unroll(points, np.arange(6), [np.arange(0, 3), np.arange(3, 6)]) is None
