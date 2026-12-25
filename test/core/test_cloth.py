"""Cloth goods cut from sizes (`core.cloth`): closed, outward, faceted by the eye limit, and
mapped in real metres."""

import itertools
import math
from collections import Counter

import numpy as np
import pytest

from model_kit.core import cloth, edges, geom
from model_kit.core.errors import ManifestError
from model_kit.core.sight import Sight
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE

# One arcminute at 1.08 m, the first consumer's nearest view, and the bars' crease angle.
SIGHT = Sight(1.08 * math.tan(math.radians(1.0 / 60.0)), 35.0)
# How far a panel's UV area may stray from its real area. A domed panel cannot be laid flat
# without some stretch: the unwrap keeps each ray's arc length, so the stretch is round the
# rings, and a band stretches at its bulging corners. Measured: under 1.5 % on these sizes; the
# line is 3 %, under the give of a woven cloth on the bias.
AREA_TOLERANCE = 0.03


def _cushion(**kw):
    args = {"corner": 0.04, "crown": 0.015, "pinch": 0.008, "sight": SIGHT, "piping": 0.0015}
    args.update(kw)
    return cloth.box_cushion(0.56, 0.56, 0.10, **args)


def _pillow(**kw):
    args = {"waist": 0.02, "corner": 0.025, "sight": SIGHT, "piping": 0.0015}
    args.update(kw)
    return cloth.knife_pillow(0.40, 0.40, 0.12, **args)


def _wound_closed(m: cloth.ClothMesh) -> bool:
    """Every directed edge once and its reverse once: closed and wound one way."""
    count = Counter((f[k], f[(k + 1) % len(f)]) for f in m.faces for k in range(len(f)))
    return all(n == 1 for n in count.values()) and all((b, a) in count for a, b in count)


def _area_ratio(m: cloth.ClothMesh, region: str) -> float:
    uv_area = real = 0.0
    for f, uv, r in zip(m.faces, m.uvs, m.regions, strict=True):
        if r != region:
            continue
        for k in range(1, len(f) - 1):
            p = m.verts[[f[0], f[k], f[k + 1]]]
            real += 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
            u = np.array([uv[0], uv[k], uv[k + 1]])
            d1, d2 = u[1] - u[0], u[2] - u[0]
            uv_area += 0.5 * abs(d1[0] * d2[1] - d1[1] * d2[0])
    return uv_area / real


@pytest.mark.parametrize("make", [_cushion, _pillow], ids=["cushion", "pillow"])
def test_parts_are_closed_and_outward(make):
    sewn = make()
    for m in (sewn.body, sewn.piping):
        assert _wound_closed(m)
        assert geom.is_closed(m.tris())
        assert geom.signed_volume(m.tris()) > 0.0


def test_cushion_sizes():
    sewn = _cushion(crown_bottom=0.012)
    lo, hi = sewn.body.verts.min(axis=0), sewn.body.verts.max(axis=0)
    assert lo[1] == pytest.approx(0.0, abs=1e-12)  # y 0 is the bottom face's lowest point
    assert hi[1] == pytest.approx(0.012 + 0.10 + 0.015)
    assert hi[0] == pytest.approx(0.28 + 0.008)  # half the width plus the band's bulge
    assert set(sewn.body.regions) == {"face", "band"}
    assert set(sewn.piping.regions) == {"piping"}


@pytest.mark.parametrize(("make", "regions"), [(_cushion, ("face", "band")), (_pillow, ("face",))],
                         ids=["cushion", "pillow"])
def test_uv_scale_is_metres(make, regions):
    sewn = make()
    for region in regions:
        assert _area_ratio(sewn.body, region) == pytest.approx(1.0, abs=AREA_TOLERANCE)
    assert _area_ratio(sewn.piping, "piping") == pytest.approx(1.0, abs=AREA_TOLERANCE)
    # along each ray of a face, and down a band's straight run, the UV is exact
    flat = cloth.box_cushion(0.5, 0.4, 0.1, corner=0.03, crown=0.0, pinch=0.0, sight=SIGHT)
    assert np.allclose(flat.body.uv_stretch(), 1.0, atol=1e-9)


def test_uv_follows_units_per_metre():
    a = cloth.box_cushion(0.5, 0.4, 0.1, corner=0.03, crown=0.0, pinch=0.0, sight=SIGHT)
    b = cloth.box_cushion(0.5, 0.4, 0.1, corner=0.03, crown=0.0, pinch=0.0, sight=SIGHT,
                          units_per_metre=2.0)
    for ua, ub in zip(a.body.uvs, b.body.uvs, strict=True):
        assert np.allclose(np.array(ub) * 2.0, np.array(ua))


def _worst_smooth_sagitta(m: cloth.ClothMesh) -> float:
    tris = m.tris()
    es = edges.interior_edges(tris, 1e-9)
    keep = es.turn_deg < SIGHT.crease_deg
    return float(edges.sagittas(tris, es)[keep].max())


def _plump_pillow(**kw):
    """The first consumer's pillow: full, so its faces turn hard just inside the seam."""
    args = {"waist": 0.02, "corner": 0.03, "sight": SIGHT, "piping": 0.003, "plump": 3.5}
    args.update(kw)
    return cloth.knife_pillow(0.44, 0.44, 0.13, **args)


def _plump_cushion(**kw):
    args = {"corner": 0.06, "crown": 0.04, "crown_bottom": 0.01, "pinch": 0.01, "sight": SIGHT,
            "piping": 0.004, "plump": 4.0}
    args.update(kw)
    return cloth.box_cushion(0.62, 0.76, 0.13, **args)


SEWN_MAKERS = pytest.mark.parametrize(
    "make", [_cushion, _pillow, _plump_cushion, _plump_pillow],
    ids=["cushion", "pillow", "plump-cushion", "plump-pillow"])


@SEWN_MAKERS
def test_facets_meet_the_eye_limit(make):
    """No smooth facet is blockier than the eye sees, and a sight twice as far gives fewer."""
    sewn = make()
    for m in (sewn.body, sewn.piping):
        assert _worst_smooth_sagitta(m) <= SIGHT.gap
    far = make(sight=Sight(SIGHT.gap * 4.0, SIGHT.crease_deg))
    assert len(far.body.verts) < len(sewn.body.verts)
    assert len(far.piping.verts) < len(sewn.piping.verts)


@SEWN_MAKERS
def test_piping_stands_clear_of_the_cover(make):
    """A cord shares no space with the cover it is sewn to (neither has a point in the other),
    and it stands a hair off the seam: nearer than the eye resolves, so it reads as sewn on."""
    sewn = make()
    body, pipe = sewn.body.tris(), sewn.piping.tris()
    assert not geom.inside(body, sewn.piping.verts).any()
    assert not geom.inside(pipe, sewn.body.verts).any()
    gap = geom.closest_points(pipe, sewn.body.verts).dist.min()
    assert 0.0 < gap <= SIGHT.gap
    assert geom.signed_volume(pipe) > 0


@SEWN_MAKERS
def test_a_cord_draws_no_line(make):
    """Every edge of a cord turns less than the crease angle, so the outline draws no line on it.
    A section that twisted along the seam would turn some long edges past it."""
    tris = make().piping.tris()
    assert edges.interior_edges(tris, 1e-9).turn_deg.max() < SIGHT.crease_deg


def test_an_open_tube_has_two_creased_caps_and_is_closed():
    """A cord along an open path (a straight run, a quarter turn, a straight run) ends in a flat
    cap at each end, square to the path, that meets the tube at a crease: one closed shell, wound
    outward, whose side draws no line and whose caps lie in real metres."""
    radius = 0.0015
    turn = np.radians(np.linspace(0.0, 90.0, 12))
    path = np.vstack([[[-0.1, 0.0, 0.0]],
                      np.stack([0.05 * np.sin(turn), 0.05 * (1 - np.cos(turn)),
                                np.zeros_like(turn)], axis=1),
                      [[0.05, 0.15, 0.0]]])
    bld = cloth._Builder()
    cloth._tube(bld, path, radius, SIGHT, 1.0, "piping", closed=False,
                piece=cloth.piece_of(cloth._extent(path)))
    tube = bld.done()
    assert _wound_closed(tube) and geom.signed_volume(tube.tris()) > 0.0
    sides = cloth.ring_sides(radius, SIGHT)
    assert len(tube.verts) == len(path) * sides + 2  # the rings, then the two cap centres
    cap = [k for k, f in enumerate(tube.faces) if len(f) == 3]
    assert len(cap) == 2 * sides                     # a fan of `sides` triangles at each end
    for end, toward in ((0, path[0] - path[1]), (-1, path[-1] - path[-2])):
        centre = tube.verts[len(path) * sides + (0 if end == 0 else 1)]
        assert np.allclose(centre, path[end])
        ring = tube.verts[(end % len(path)) * sides:][:sides]
        assert np.allclose((ring - centre) @ toward, 0.0, atol=1e-15)  # flat, square to the path
    es = edges.interior_edges(tube.tris(), 1e-9)
    drawn = es.turn_deg > SIGHT.crease_deg
    assert drawn.sum() == 2 * sides                    # the two cap rims, and nothing else
    assert np.allclose(es.turn_deg[drawn], 90.0)
    caps = cloth.ClothMesh(tube.verts, [tube.faces[k] for k in cap], [tube.uvs[k] for k in cap],
                           [tube.regions[k] for k in cap])
    assert np.allclose(caps.uv_stretch(), 1.0, atol=1e-9)
    # Each cap's corners are listed counter-clockwise seen from outside (the shell is wound
    # outward), so a cap laid as seen from outside winds counter-clockwise in UV too: neither end's
    # disk is mirrored.
    uv = np.asarray(caps.uvs)                          # (2 x sides, 3, 2)
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0.0).all()


def test_a_flat_bottom_lies_on_its_support():
    """`flat_bottom` presses the middle of the bottom face flat at y 0, out to that share of the
    way to the seam; a fully domed bottom touches y 0 at its centre alone. The cords stay above
    it, and the facets still meet the eye limit."""
    low = lambda m: m.verts[np.abs(m.verts[:, 1]) < 1e-12]
    domed, flat = _plump_cushion(), _plump_cushion(flat_bottom=0.6)
    assert len(low(domed.body)) == 1
    patch = low(flat.body)
    assert len(patch) > 20
    assert np.abs(patch[:, 0]).max() == pytest.approx(0.6 * 0.31, rel=0.1)
    assert flat.body.verts[:, 1].min() == 0.0
    assert flat.piping.verts[:, 1].min() > 0.0
    assert _worst_smooth_sagitta(flat.body) <= SIGHT.gap
    with pytest.raises(ManifestError, match="flat share"):
        _plump_cushion(flat_bottom=1.0)


def test_whole_is_the_cover_and_its_cords():
    sewn = _cushion()
    whole = sewn.whole()
    assert len(whole.tris()) == len(sewn.body.tris()) + len(sewn.piping.tris())
    assert set(whole.regions) == {"face", "band", "piping"}
    assert geom.signed_volume(whole.tris()) == pytest.approx(
        geom.signed_volume(sewn.body.tris()) + geom.signed_volume(sewn.piping.tris()))
    bare = _cushion(piping=None)
    assert bare.whole() is bare.body


def test_pillow_corners_are_points():
    """The sides bow in by the waist, so the corners reach past the sides' middles."""
    m = _pillow(piping=None).body
    assert m.verts[:, 0].max() == pytest.approx(0.20, abs=0.02)
    mid_side = np.abs(m.verts[np.abs(m.verts[:, 2]) < 1e-9][:, 0]).max()
    assert mid_side == pytest.approx(0.20 - 0.02, abs=1e-9)


def test_seam_that_fades_through_the_crease_is_refused():
    """A seam whose turn crosses the crease angle would draw a line that stops part way round;
    one wholly over it (a knife edge folds back by far more) or wholly under it is a clean read."""
    with pytest.raises(ManifestError, match="crease angle"):
        cloth._check_seam("seam", np.array([30.0, 40.0]), SIGHT)
    cloth._check_seam("seam", np.array([120.0, 160.0]), SIGHT)
    cloth._check_seam("seam", np.array([10.0, 20.0]), SIGHT)


def test_tassel_is_closed_and_long():
    t = cloth.tassel((0, 0, 0), (0, -1, 0), (1, 0, 0), length=0.06, thick=0.004, knot=0.008,
                     sink=0.001, sight=SIGHT)
    assert _wound_closed(t) and geom.signed_volume(t.tris()) > 0
    assert t.verts[:, 1].min() == pytest.approx(-0.06)
    assert t.verts[:, 1].max() == pytest.approx(0.001)
    assert np.abs(t.verts[:, 0]).max() == pytest.approx(0.004, rel=1e-6)  # the knot's radius


@pytest.mark.parametrize(("edge", "pitch", "count"), [(0.40, 0.012, 33), (0.40, 0.02, 20),
                                                      (0.40, 0.5, 0)])
def test_fringe_spots_follow_the_pitch(edge, pitch, count):
    spots = cloth.fringe_spots(edge, pitch)
    assert len(spots) == count
    if count:
        assert np.allclose(np.diff(spots), pitch)
        assert spots[0] == pytest.approx(edge - spots[-1])  # centred


def test_pose_turns_without_mirroring():
    m = cloth.pose((1, 2, 3), yaw_deg=90)
    assert np.allclose(m[:3, :3] @ [0, 0, 1], [1, 0, 0])
    with pytest.raises(ManifestError):
        _cushion().body.posed(np.diag([-1.0, 1, 1, 1]))


def test_a_filled_face_rounds_toward_its_middle():
    """A stuffed panel keeps its corners only at the seam: its inner rings turn to an ellipse, so
    no ridge runs from each corner to the centre (a pyramid)."""
    line = cloth.outline(0.44, 0.44, 0.03, SIGHT, waist=0.02)
    bld = cloth._Builder()
    seam = [bld.vert((x, 0.0, z)) for x, z in line.points]
    rhos = cloth._fill_rhos(0.065, 0.31, 3.5, SIGHT)
    loops = cloth._dome(bld, line, seam, 0.0, 0.065, 1.0, rhos, 1.0, 3.5)
    verts = bld.done().verts

    def pointed(ring):  # the farthest corner over the nearest side, seen in plan: 1 is a circle
        r = np.hypot(verts[ring][:, 0], verts[ring][:, 2])
        return float(r.max() / r.min())

    half = min(range(len(rhos)), key=lambda k: abs(rhos[k] - 0.5))
    assert pointed(loops[0]) > 1.3                # the seam: a square with soft points
    assert pointed(loops[half]) < 1.05            # half way in: all but an ellipse
    assert max(a - b for a, b in itertools.pairwise(rhos)) <= cloth.RING_STEP + 1e-9


def test_a_cord_round_a_corner_tighter_than_itself_is_refused():
    # A 1 mm corner: the 4 mm cord's centre line turns there on a circle about 3.6 mm in radius,
    # so the cord's inner side would pass through itself.
    with pytest.raises(ManifestError, match="tighter than the cord"):
        _cushion(corner=0.001, piping=0.004)


# --- how close two sections of a cord may stand ------------------------------------------------

RADIUS = 0.0025


def _kinked(first: float) -> np.ndarray:
    """A long straight step, then a step `first` long turned 5 degrees, then 10 mm steps turning 5
    degrees each: the turn at the second point leans its section across the short step."""
    heading = np.radians(5.0 * np.arange(1, 7))
    steps = np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], axis=1)
    steps *= np.r_[first, [0.01] * 5][:, None]
    return np.vstack([[[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]], 0.3 * np.eye(3)[0] + np.cumsum(steps, 0)])


def _tube(path: np.ndarray, closed: bool = False) -> cloth.ClothMesh:
    bld = cloth._Builder()
    cloth._tube(bld, path, RADIUS, SIGHT, 1.0, "piping", closed=closed,
                piece=cloth.piece_of(cloth._extent(path)))
    return bld.done()


def test_two_sections_stand_at_least_the_radius_times_the_tan_of_their_turn_apart():
    """The step after the kink is shorter than `RADIUS x tan(a)`, a the turn between its two
    tangents: `_rings_meet` reads it, and a tube on that path crosses its own faces. A step twice
    as long stands clear."""
    short, long_ = _kinked(0.0002), _kinked(0.0012)
    t = cloth._tangents(short, closed=False)
    a = math.acos(float(t[1] @ t[2]))
    assert 0.0002 < RADIUS * math.tan(a) < 0.0006
    assert cloth._rings_meet(short, RADIUS, SIGHT, closed=False, piece=cloth.piece_of(cloth._extent(short)))[1]
    assert not cloth._rings_meet(long_, RADIUS, SIGHT, closed=False, piece=cloth.piece_of(cloth._extent(long_))).any()


def test_a_point_whose_section_stands_too_close_is_dropped_and_the_tube_is_clean(monkeypatch):
    """`_tube` drops the point after the kink (it lies well within the cord's clearance of the
    line past it), so its faces neither cross nor fold to no area under a weld of the cord's
    clearance. Without the drop they cross."""
    path = _kinked(0.0002)
    assert len(cloth._spaced(path, RADIUS, SIGHT, closed=False, piece=cloth.piece_of(cloth._extent(path)))) == len(path) - 1
    tube = _tube(path)
    assert len(geom.self_crossings(tube.tris())) == 0
    welded = cloth.PIPING_CLEAR_OF_EYE * SIGHT.gap
    corners = tube.verts[np.array(tube.faces[:-2 * cloth.ring_sides(RADIUS, SIGHT)])]
    assert np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1).min() >= welded
    monkeypatch.setattr(cloth, "_spaced", lambda path, radius, sight, closed, piece, sides=None: path)
    monkeypatch.setattr(cloth, "_rings_meet", lambda *a, **k: np.zeros(1, dtype=bool))
    assert len(geom.self_crossings(_tube(path).tris())) > 0


def test_a_smooth_path_keeps_every_point():
    """On a circle cut evenly, and on the kinked path with a long step, no two sections stand too
    close: the path comes back as it went in, so a tube along it is unchanged."""
    t = 2.0 * np.pi * np.arange(48) / 48
    circle = 0.1 * np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    assert cloth._spaced(circle, RADIUS, SIGHT, closed=True, piece=cloth.piece_of(cloth._extent(circle))) is circle
    path = _kinked(0.0012)
    assert cloth._spaced(path, RADIUS, SIGHT, closed=False, piece=cloth.piece_of(cloth._extent(path))) is path


def test_a_cord_that_would_fold_on_the_inside_of_its_turn_is_refused():
    """A centre line bending at 1.05 times the cord's radius leaves the inner corners of two
    sections a few micrometres apart, under the cord's clearance, and no point can be dropped
    without moving the cord off its line: refused."""
    t = np.radians(5.0) * np.arange(20)
    arc = 1.05 * RADIUS * np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    with pytest.raises(ManifestError, match=r"stand closer than .* \(its clearance\)"):
        _tube(arc)


def test_a_piece_is_the_size_given_or_four_of_its_cover():
    """The clearance follows the piece's size where the weld passes the eye's margin. A piece holds
    its cover, so a size under the cover's own is read as the cover's."""
    assert cloth.piece_of(2.0) == cloth.PIECE_OF_COVER * 2.0
    assert cloth.piece_of(2.0, 30.0) == 30.0
    assert cloth.piece_of(2.0, 0.5) == 2.0
    assert cloth.clearance(SIGHT, 40.0) == WELD_OF_PIECE_SIZE * 40.0 > cloth.clearance(SIGHT, 1.0)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ManifestError, match="piece_size"):
            cloth.piece_of(2.0, bad)


@pytest.mark.parametrize("make", [
    lambda **kw: cloth.box_cushion(0.6, 0.5, 0.1, corner=0.07, crown=0.03, pinch=0.01,
                                   sight=SIGHT, piping=0.004, **kw),
    lambda **kw: cloth.knife_pillow(0.45, 0.45, 0.15, waist=0.02, corner=0.05,
                                    sight=SIGHT, piping=0.004, **kw)])
def test_a_cushion_s_cord_stands_clear_for_the_piece_the_caller_names(make):
    """Given `piece_size`, the cord stands off by the weld of a piece that large, not of one
    `cloth.PIECE_OF_COVER` times its cover: at 40, where the weld passes the eye's margin, each
    cord moves out by the change in clearance (more in a notch), and the cover does not move."""
    near, far = make(), make(piece_size=40.0)
    more = cloth.clearance(SIGHT, 40.0) - cloth.clearance(
        SIGHT, cloth.piece_of(cloth._extent(near.body.verts)))
    assert more > 0.0 and np.array_equal(near.body.verts, far.body.verts)
    moved = np.linalg.norm(far.piping.verts - near.piping.verts, axis=1)
    assert np.median(moved) >= more * (1.0 - 1e-3)       # float noise and the sections' turn


@pytest.mark.parametrize("sizes", [
    {"width": 0.56, "depth": 0.76, "height": 0.1, "corner": 0.03, "crown": 0.03, "pinch": 0.008,
     "piping": 0.0025},
    {"width": 0.3658, "depth": 0.6966, "height": 0.155, "corner": 0.0426, "crown": 0.0165,
     "pinch": 0.0042, "piping": 0.0019}])
def test_a_cord_along_a_nearly_straight_side_crosses_nothing(sizes):
    """Along a side drawn in by a hair, the cord's rings turn by about a millionth of a radian,
    and faces two rings apart share no corner. They are nearly flush and do not touch."""
    near = Sight(0.5 * math.tan(math.radians(1.0 / 60.0)), 35.0)        # seen from half a metre
    sewn = cloth.box_cushion(**sizes, sight=near)
    assert len(geom.self_crossings(sewn.piping.tris())) == 0


def test_the_bend_radii_of_a_closed_and_an_open_path():
    """Each point of a regular polygon in a circle bends at the circle's radius. A point given
    twice has no direction between its two copies, so the path may turn there in no length: 0."""
    turn = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ring = 0.2 * np.stack([np.cos(turn), np.sin(turn), 0.0 * turn], axis=1)
    assert np.allclose(cloth.bend_radii(ring), 0.2) and len(cloth.bend_radii(ring)) == 12
    assert len(cloth.bend_radii(ring, closed=False)) == 10
    twice = np.vstack([ring[:4], ring[3:]])
    assert list(np.flatnonzero(cloth.bend_radii(twice) == 0.0)) == [3, 4]
    line = np.stack([turn, 0.0 * turn, 0.0 * turn], axis=1)
    assert np.isinf(cloth.bend_radii(line, closed=False)).all()
