"""The strip layout's choices for one island, on islands built in plain Python (no Blender).

`lay_island` reads a stand-in's mesh and the islands' pixels, so a small stand-in with the same
fields as Blender's mesh stands for it. Each island is flat (its pixels are its metres times
`PPU`), so the pixels are what an unwrap would give, and the test knows each island's true shape.
`WIDTH` is the strip width the bake uses (twice `strip_texels`, in pixels at the doubled size).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from model_kit.blender import bake_strips
from model_kit.core import strips
from model_kit.core.checks import seam_jump
from model_kit.core.strips import strip_texels

WIDTH = 2.0 * strip_texels()
PPU = 100.0  # pixels per metre: any density does; a 4 mm cell is then 0.4 px, so see CELL
CELL = WIDTH / 1.5 / PPU  # a cell's side in metres: an arm of one cell is 2/3 of the strip width


class Numbers:
    """Just enough of Blender's mesh array API: `foreach_get`."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def __len__(self):
        return len(self.a)

    def foreach_get(self, name, out):
        out[:] = self.a.reshape(-1) if name == "co" else self.a


def stand_in(polys, coords):
    """(stand-in object, loop -> polygon) for polygons given as lists of vertex indices."""
    loops = [v for p in polys for v in p]
    loop_poly = np.array([i for i, p in enumerate(polys) for _ in p])
    data = SimpleNamespace(vertices=Numbers(coords), loops=Numbers(loops),
                           polygons=[None] * len(polys))
    return SimpleNamespace(name="part/body", data=data, matrix_world=np.eye(4)), loop_poly


def island(polys, coords):
    """(mesh, pixels, loop_poly, stand-in) of a flat island whose pixels are metres times PPU."""
    coords = np.asarray(coords, dtype=float)
    stand, loop_poly = stand_in(polys, coords)
    loops = [v for p in polys for v in p]
    return bake_strips.Mesh(stand, loop_poly), coords[loops, :2] * PPU, loop_poly, stand


def cells(where):
    """(polygons, coords) of unit cells (ix, iy), CELL metres a side, sharing their corners."""
    ids, coords, polys = {}, [], []

    def vertex(x, y):
        if (x, y) not in ids:
            ids[(x, y)] = len(coords)
            coords.append((x * CELL, y * CELL, 0.0))
        return ids[(x, y)]

    for x, y in where:
        polys.append([vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1), vertex(x, y + 1)])
    return polys, coords


def lay(polys, coords):
    """(kind, why, pixels before, pixels after) of `lay_island` on the whole island."""
    mesh, px, _, _ = island(polys, coords)
    before = px.copy()
    kind, why = bake_strips.lay_island(mesh, np.arange(len(polys)), px, PPU, WIDTH)
    return kind, why, before, px


def thick_of(px, polys):
    """The inscribed width of one polygon's outline, `bake_strips.thickness`, on a grid a
    fifteenth of the strip width wide (the grid's step comes from the width given, and a coarse
    one reads a thin triangle several per cent short)."""
    return bake_strips.thickness(px, np.roll(px, -1, axis=0), WIDTH * 8.0 / 15.0)


def flat_triangles(px, polys, tol=1e-6):
    """How many triangles of `polys` (their loops in order in `px`) have an area under `tol`."""
    count, at = 0, 0
    for p in polys:
        q = px[at:at + len(p)]
        at += len(p)
        if len(p) == 3 and abs(bake_strips.signed_area(q)) < tol:
            count += 1
    return count


def extents(px, frame=None) -> np.ndarray:
    """(along, across) the extents of `px` in `frame` (default: its own hull frame)."""
    frame = strips.hull_frame(px) if frame is None else frame
    return np.ptp(np.asarray(px) @ frame.T, axis=0)


def within_bound(before, after) -> bool:
    """Laid, the island is no longer along or across its own hull frame than its own length at
    the density (its extent along that frame) plus the strip width."""
    frame = strips.hull_frame(before)
    return bool(extents(after, frame).max() <= extents(before, frame)[0] + WIDTH + 1e-9)


# The width `seam-jump` reads an island's seams in, in the pixels the strips are laid in: the
# doubled grid, where WIDTH is twice the strip's shipped texels.
READABLE = 2.0 * seam_jump.least_readable_width()


def least_height(px) -> float:
    """A laid triangle's least height: twice its area over its longest edge."""
    a, b, c = np.asarray(px)
    area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return area2 / max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c))


def at_the_bound(before, after) -> bool:
    """Laid on the square of side its own length plus the strip width."""
    frame = strips.hull_frame(before)
    side = extents(before, frame)[0] + WIDTH
    return bool(np.allclose(extents(after, frame), [side, side]))


def test_a_speck_is_widened_on_a_square_within_its_bound():
    # A speck: a triangle whose legs are a third of the strip width, so both extents of its
    # convex hull are under the strip width. It is laid on a square of its own length plus the
    # strip width: no longer than the bound, and every edge wide enough to read.
    leg = WIDTH / 3.0 / PPU
    polys, coords = [[0, 1, 2]], [(0, 0, 0), (leg, 0, 0), (0, leg, 0)]
    kind, _, before, after = lay(polys, coords)
    assert kind == "widened"
    assert within_bound(before, after) and at_the_bound(before, after)
    assert least_height(after) >= READABLE  # its length is over (sqrt(2) - 1) of the strip
    assert after.mean(axis=0) == pytest.approx(before.mean(axis=0))


def test_a_thin_sliver_that_is_no_band_is_stretched_and_keeps_its_length():
    # A triangle (3 corners, so no band) 10 strip widths long and a twelfth of one high.
    long, high = 10.0 * WIDTH / PPU, WIDTH / 12.0 / PPU
    polys, coords = [[0, 1, 2]], [(0, 0, 0), (long, 0, 0), (long / 2, high, 0)]
    kind, _, before, after = lay(polys, coords)
    assert kind == "stretched"
    assert thick_of(after, polys) >= WIDTH * (1.0 - 1e-3)
    assert np.ptp(after[:, 0]) == pytest.approx(np.ptp(before[:, 0]))  # the length did not change


def test_a_reachable_width_is_reached():
    # A triangle 12.5 by 0.3 px high at the doubled size (and one twice as big): the inscribed
    # width of a triangle grows less than its hull width, so a try scaled by the width over the
    # width reached stops short. A width the stretch can reach is reached, to the tolerance
    # the test above uses, and the length is kept.
    for scale in (1.0, 2.0):
        long, high = 12.5 * scale / PPU, 0.3 * scale / PPU
        polys, coords = [[0, 1, 2]], [(0, 0, 0), (long, 0, 0), (long / 2, high, 0)]
        kind, why, before, after = lay(polys, coords)
        assert kind == "stretched", why
        assert thick_of(after, polys) >= WIDTH * (1.0 - 1e-3)
        assert np.ptp(after[:, 0]) == pytest.approx(np.ptp(before[:, 0]))


def sliver(long_px, high_px):
    """(polygons, coords) of a triangle `long_px` by `high_px` pixels, its apex centred."""
    long, high = long_px / PPU, high_px / PPU
    return [[0, 1, 2]], [(0, 0, 0), (long, 0, 0), (long / 2, high, 0)]


def test_a_triangle_shorter_than_twice_the_strip_is_reached_too():
    # Its inscribed width tends to its length (10 px) as it is stretched, so it needs a target
    # well over the strip width (about 9.4 px here): a try in proportion stops short of it.
    polys, coords = sliver(10.0, 0.3)
    kind, why, before, after = lay(polys, coords)
    assert kind == "stretched", why
    assert thick_of(after, polys) >= WIDTH * (1.0 - 1e-3)
    assert np.ptp(after[:, 0]) == pytest.approx(np.ptp(before[:, 0]))


def test_no_try_falls_outside_the_bracket_of_the_stretch(monkeypatch):
    # 100 by 4.5 px: the width read is flat near the strip width (5.93 on two nearby targets), so
    # a step from the last two tries' slope jumped to a target of 9.9 and the island ended 65%
    # wider than the strip. Once a target is known to reach the width, every later try is inside
    # the bracket that target closes: none is wider than it. (No bound on the final width is
    # asserted: the read is noisy at about 1% of its grid, and over the swept slivers the loop's
    # read and a finer one differ by up to 2%, in both directions, so no bound follows from the
    # tolerance.)
    polys, coords = sliver(100.0, 4.5)
    targets, reads = [], []
    real_stretch, real_thick = bake_strips.strips.stretch, bake_strips.thickness
    monkeypatch.setattr(bake_strips.strips, "stretch",
                        lambda uv, t: targets.append(t) or real_stretch(uv, t))
    monkeypatch.setattr(bake_strips, "thickness",
                        lambda *a: reads.append(real_thick(*a)) or reads[-1])
    kind, why, _, after = lay(polys, coords)
    assert kind == "stretched", why
    assert thick_of(after, polys) >= WIDTH * (1.0 - 1e-3)
    first = next(i for i, r in enumerate(reads[1:]) if r >= WIDTH * (1.0 - 1e-3))
    assert max(targets[first:]) <= targets[first]


def test_a_width_that_cannot_be_read_ends_the_stretch_as_out_of_reach(monkeypatch):
    # A `thickness` that reads NaN reaches nothing and falls short of nothing: the stretch ends as
    # a stall does, and the island, thin, no band and 30 px long, is widened on a square.
    polys, coords = sliver(30.0, 0.3)
    calls = []

    def unreadable(*args):
        calls.append(1)
        assert len(calls) < 50, "the stretch kept trying after a read that is not a number"
        return float("nan") if len(calls) > 1 else 0.15  # the island's own first read is finite

    monkeypatch.setattr(bake_strips, "thickness", unreadable)
    kind, _, before, after = lay(polys, coords)
    assert kind == "widened" and len(calls) < 50
    assert within_bound(before, after)


def test_a_width_the_island_is_too_short_to_hold_is_not_tried(monkeypatch):
    # 5 by 0.3 px: the inscribed width is never over the hull's long extent, which is under the
    # strip width, so no stretch can reach it: it is a speck, widened on a square.
    polys, coords = sliver(5.0, 0.3)
    tried = []
    real = bake_strips.strips.stretch
    monkeypatch.setattr(bake_strips.strips, "stretch", lambda *a: tried.append(1) or real(*a))
    kind, _, before, after = lay(polys, coords)
    assert kind == "widened" and not tried
    assert within_bound(before, after) and least_height(after) >= READABLE


def test_a_thin_cross_that_no_stretch_widens_is_named_and_left_as_it_is():
    # A plus of cells, 11 across: its arms are 2/3 of the strip width wide (thin), its hull is
    # 11 cells square (5 strip widths: far more than a speck), and it is no band.
    arm = [(i, 5) for i in range(11)] + [(5, j) for j in range(11) if j != 5]
    polys, coords = cells(arm)
    kind, why, before, after = lay(polys, coords)
    assert kind == "not laid"
    assert "no band" in why and "cannot be widened" in why
    assert (after == before).all()  # its edge lengths are the unwrap's, unchanged
    # and `lay_strips` names it, with its part
    _, px, loop_poly, stand = island(polys, coords)
    flags = np.ones(len(polys), dtype=bool)
    report = bake_strips.lay_strips([(stand, flags, PPU)], {stand.name: stand}, {stand.name: px},
                                    {stand.name: loop_poly}, strip_texels())
    one = report[stand.name]
    assert (one["bands"], one["stretched"], one["widened"]) == (0, 0, 0)
    assert len(one["not_laid"]) == 1 and one["not_laid"][0].startswith("part/body: an island of")
    assert (px == before).all()


def wave(ears: set[int], count=24, amp=0.05, period=0.4, half=0.02, length=0.6):
    """(polygons, coords) of a flat strip along a sine wave, `count` cells long. Where `ears`
    names a node of the lower side, a triangle there cuts that node off (its two neighbours and it
    are three nodes of one side), so laid straight the triangle would be a line."""
    t = np.linspace(0.0, length, count + 1)
    centre = np.stack([t, amp * np.sin(2 * np.pi * t / period)], axis=1)
    slope = amp * 2 * np.pi / period * np.cos(2 * np.pi * t / period)
    along = np.stack([np.ones_like(t), slope], axis=1)
    along /= np.linalg.norm(along, axis=1)[:, None]
    normal = np.stack([-along[:, 1], along[:, 0]], axis=1)
    coords = [(*p, 0.0) for p in np.vstack([centre - half * normal, centre + half * normal])]
    low, high = (lambda i: i), (lambda i: count + 1 + i)
    polys, i = [], 0
    while i < count:
        if i + 1 in ears:
            polys.append([low(i), low(i + 1), low(i + 2)])
            polys.append([low(i), low(i + 2), high(i + 2), high(i + 1), high(i)])
            i += 2
        else:
            polys.append([low(i), low(i + 1), high(i + 1), high(i)])
            i += 1
    return polys, coords


def test_a_wave_strip_with_no_ears_is_a_band():
    # The control for the next test: the wave on its own lays as a band.
    kind, _, _, _ = lay(*wave(set()))
    assert kind == "bands"


def test_a_band_whose_bow_folds_is_not_laid_flat():
    # Ears on a wave: the lower side turns both ways, so one parabola cannot bend every ear the
    # way its corner turns, and the bowed band folds. It must not come back as a band with ears
    # laid on a line.
    polys, coords = wave({5, 13})
    kind, _, _, after = lay(polys, coords)
    assert kind != "bands"
    assert flat_triangles(after, polys) == 0


def test_a_flat_speck_is_laid_as_one_point_not_scaled_a_million_times():
    # A triangle 9 mm long, 0.45 m from the origin, whose third corner is 5e-8 m off the line
    # through the other two: under `noise_height` there (about 9e-8 m), so it has no area beyond
    # the float noise of its corners. Scaled whole by the strip width over its width it would grow
    # about two million times.
    at, line = 0.45, float(strips.noise_height(0.459))
    polys = [[0, 1, 2]]
    coords = [(at, 0, 0), (at + 0.009, 0, 0), (at + 0.003, 0.5 * line, 0)]
    kind, _, before, after = lay(polys, coords)
    assert kind == "flat"
    assert (after == after[0]).all()
    assert after[0] == pytest.approx(before.mean(axis=0))


@pytest.mark.parametrize("times", [1.5, 4.0, 20.0])
def test_a_speck_over_the_noise_line_is_laid_within_its_bound(times):
    """A triangle 9 mm long, 0.45 m from the origin, its third corner `times` the noise line off
    the line through the other two: it has area, so it is laid, but never longer than its own
    length at the density plus the strip width (a whole scale by the width over its width grew one
    150,060 px long). At 0.9 px long it is shorter than (sqrt(2) - 1) of the strip, so it is laid
    at the bound and not every edge reaches the width `seam-jump` reads: the check names those."""
    at, line = 0.45, float(strips.noise_height(0.459))
    polys = [[0, 1, 2]]
    coords = [(at, 0, 0), (at + 0.009, 0, 0), (at + 0.003, times * line, 0)]
    kind, _, before, after = lay(polys, coords)
    assert kind == "widened"
    assert within_bound(before, after) and at_the_bound(before, after)


def test_the_curtain_clips_thin_triangle_is_laid_short_and_readable():
    """Triangle 41 of a curtain clip: 20.9 by 0.8 mm, an island of its own, at 64 texels per
    metre (128 px per metre on the doubled grid the strips are laid on) about 2.7 by 0.1 px. A
    whole scale laid it 1630 by 1092 shipped px and doubled the light map's side, and `seam-jump`
    could not read its edges. Laid on the square of its bound, every height is over the width
    `seam-jump` reads."""
    polys, coords = sliver(0.0209 * 128.0, 0.0008 * 128.0)
    kind, _, before, after = lay(polys, coords)
    assert kind == "widened"
    assert within_bound(before, after) and at_the_bound(before, after)
    assert least_height(after) >= READABLE
