"""The rolled arm's flat padded front, and a cord's round ends (`core.upholstery`, `core.cloth`)."""

import math
import random

import numpy as np
import pytest

from model_kit.core import cloth, edges, geom, upholstery
from model_kit.core.checks import detail, topology
from model_kit.core.errors import ManifestError
from model_kit.core.sight import Sight

SIGHT = Sight(0.5 * math.tan(math.radians(1.0 / 60.0)), 35.0)
# About the armchair bar's arm.
ARM = {"length": 0.616, "height_back": 0.31, "height_front": 0.467, "thick": 0.112,
       "front_pad": 0.0112, "roll": 0.0627, "overhang": 0.0235, "lean_deg": 0.0,
       "thick_foot": 0.0392, "piping": 0.0028, "cord_ends": "round", "sight": SIGHT}
WING = {"width_top": 0.90, "width_foot": 0.67, "height": 0.45, "thick": 0.067, "wing": 0.056,
        "wing_radius": 0.224, "wing_deg": 20.0, "corner": 0.09, "foot_corner": 0.045,
        "lean_deg": 14.0, "crown": 0.034, "piping": 0.0028, "sight": SIGHT}


def _arm(**kw) -> cloth.Sewn:
    return upholstery.rolled_arm(**{**ARM, **kw})


def _shells(tris: np.ndarray) -> list[np.ndarray]:
    """The triangles of each connected shell, by shared corners."""
    _, ids = np.unique(np.round(tris.reshape(-1, 3), 12), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    label = np.arange(ids.max() + 1)
    while True:
        least = label[ids].min(axis=1)
        new = label.copy()
        np.minimum.at(new, ids.ravel(), np.repeat(least, 3))
        if (new == label).all():
            break
        label = new
    of = label[ids[:, 0]]
    return [tris[of == k] for k in np.unique(of)]


def _clean(sewn: cloth.Sewn, sight: Sight, shells: int) -> None:
    """As it ships, in float32, each quad cut by either diagonal: closed shells wound outward, no
    face wrong as `topology` reads it, none cutting another, no smooth edge blockier than the eye
    sees, and every line of edges past the crease angle a loop or a run from corner to corner."""
    whole = sewn.whole()
    size = float(np.linalg.norm(np.ptp(whole.verts, axis=0)))
    parts = _shells(whole.tris())
    assert len(parts) == shells
    assert all(geom.is_closed(p) and geom.signed_volume(p) > 0.0 for p in parts)
    v = whole.verts.astype(np.float32).astype(float)
    for turn in (0, 1):
        tris = cloth.ClothMesh(v, whole.faces).tris(turn)
        assert topology.problems(tris, size) == []
        assert detail._read(tris, size, sight.crease_deg, ()).sagitta.max() <= sight.gap
        found = edges.interior_edges(tris, cloth.EDGE_WELD)
        rim = np.zeros(found.v.max() + 1, dtype=bool)        # a closed shell has no open rim
        assert len(edges.line_ends(found, found.turn_deg > sight.crease_deg, rim)) == 0
    assert len(geom.self_crossings(whole.tris())) == 0


@pytest.mark.parametrize("ends", ["flat", "round"])
@pytest.mark.parametrize("lean", [-5.0, 0.0, 6.0])
def test_a_padded_front_is_four_clean_shells(lean, ends):
    """The arm, its pad, the cord in the notch and the cord round the pad."""
    _clean(_arm(lean_deg=lean, cord_ends=ends), SIGHT, 4)


def test_no_step_of_the_pad_s_edge_comes_near_the_crease_angle(monkeypatch):
    """A quarter ellipse turns most where it is tightest. This arm's pad, cut by its radius alone,
    has a step that turns 35 degrees there and draws a line that stops: `PAD_TURN` cuts it finer."""
    sizes = {"thick": 0.14626561963059148, "roll": 0.09256600013942959,
             "overhang": 0.051613788678897876, "length": 0.4206715072433011,
             "height_back": 0.4748416184990339, "height_front": 0.6181526070666906,
             "lean_deg": 3.6297807423657353, "thick_foot": 0.045742536137752955,
             "front_pad": 0.009288821172784045, "piping": 0.0015}
    sight = Sight(1.08 * math.tan(math.radians(1.0 / 60.0)), 35.0)
    _clean(_arm(**sizes, sight=sight), sight, 4)
    monkeypatch.setattr(upholstery, "PAD_TURN", 2.0)
    with pytest.raises(AssertionError):
        _clean(_arm(**sizes, sight=sight), sight, 4)


def test_the_padded_front_ends_flat_at_the_length():
    sewn = _arm()
    whole, body = sewn.whole(), sewn.body.tris()
    lo, hi = whole.verts.min(axis=0), whole.verts.max(axis=0)
    assert lo[2] == pytest.approx(0.0, abs=1e-9) and hi[2] == pytest.approx(ARM["length"], abs=1e-12)
    assert lo[1] >= -1e-9 and hi[1] == pytest.approx(ARM["height_front"], abs=SIGHT.gap)
    # most of the front is one flat face at `length`, and the cord stands behind it
    front = body[(body[:, :, 2] > ARM["length"] - 1e-9).all(axis=1)]
    area = 0.5 * np.linalg.norm(np.cross(front[:, 1] - front[:, 0], front[:, 2] - front[:, 0]),
                                axis=1).sum()
    back = body[(body[:, :, 2] < 1e-9).all(axis=1)]
    whole_end = 0.5 * np.linalg.norm(np.cross(back[:, 1] - back[:, 0], back[:, 2] - back[:, 0]),
                                     axis=1).sum()
    assert area > 0.4 * whole_end
    assert sewn.piping.verts[:, 2].max() < ARM["length"]


def test_the_cord_lies_within_the_inside_panel():
    """The seat's rail lies against the inside panel past the arm's front, so nothing of the arm
    may stand out past that panel."""
    assert _arm().whole().verts[:, 0].max() <= 1e-12


def test_the_front_is_laid_near_its_real_size():
    """The pad's flat face is laid exactly; across its rounded edge each ring is laid at the edge's
    own length, so only the way round a corner stretches."""
    body = _arm().body
    flat = [k for k, f in enumerate(body.faces)
            if (body.verts[list(f), 2] > ARM["length"] - 1e-9).all()]
    part = cloth.ClothMesh(body.verts, [body.faces[k] for k in flat], [body.uvs[k] for k in flat],
                           ["face"] * len(flat))
    assert part.uv_stretch() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_every_padded_arm_a_person_might_size_is_clean_or_refused(seed):
    rng, built = random.Random(seed), 0
    for _ in range(25):
        thick = rng.uniform(0.08, 0.18)
        roll = thick * rng.uniform(0.52, 0.9)
        back = rng.uniform(0.25, 0.5)
        sight = Sight(rng.choice((0.5, 1.08)) * math.tan(math.radians(1.0 / 60.0)), 35.0)
        kw = {"thick": thick, "roll": roll, "overhang": roll * rng.uniform(0.2, 0.7),
              "length": rng.uniform(0.4, 0.9), "height_back": back,
              "height_front": back + rng.uniform(-0.05, 0.15), "lean_deg": rng.uniform(-6.0, 10.0),
              "thick_foot": thick * rng.uniform(0.25, 1.0), "front_pad": rng.uniform(0.007, 0.025),
              "piping": rng.choice((0.0015, 0.0025, 0.0035)), "sight": sight}
        try:
            sewn = _arm(**kw)
        except ManifestError:
            continue
        built += 1
        _clean(sewn, sight, 4)
    assert built >= 8


@pytest.mark.parametrize("make, sizes", [(upholstery.rolled_arm, ARM), (upholstery.wing_back, WING)])
def test_a_round_end_stays_inside_the_flat_end_s_length(make, sizes):
    """Each cord's round end stops where the flat cap stood: no part of the round-ended cord lies
    past the flat-ended one, and it loses what the ball takes off the cylinder's rim."""
    flat = make(**{**sizes, "cord_ends": "flat"})
    ball = make(**{**sizes, "cord_ends": "round"})
    assert np.array_equal(flat.body.verts, ball.body.verts)
    assert (ball.piping.verts.min(axis=0) >= flat.piping.verts.min(axis=0) - SIGHT.gap).all()
    assert (ball.piping.verts.max(axis=0) <= flat.piping.verts.max(axis=0) + SIGHT.gap).all()
    ends = 2 * len(_shells(flat.piping.tris()))
    # from the tip's rim (cos c) to the full width, a cylinder holds pi r^3 c, the ball between
    # pi r^3 (c - c^3 / 3): the round end is short of the flat one by pi r^3 c^3 / 3
    c = math.cos(math.radians(cloth.BALL_TIP * SIGHT.crease_deg))
    lost = geom.signed_volume(flat.piping.tris()) - geom.signed_volume(ball.piping.tris())
    assert lost == pytest.approx(ends * math.pi * sizes["piping"] ** 3 * c ** 3 / 3.0, rel=0.35)


def test_the_front_s_visible_strip_is_a_border_of_its_own():
    """The arm's front shows only between its edge and the cord on it. Each face on that edge
    keeps to the strip: its middle lies nearer the edge than the cord's own middle does, so a ray
    from outside meets it, and the bake lights it."""
    body = _arm().body
    front_z = ARM["length"] - ARM["front_pad"]
    flat = [f for f in body.faces if np.allclose(body.verts[list(f)][:, 2], front_z, atol=1e-9)]
    count: dict[tuple[int, int], list[int]] = {}
    for k, f in enumerate(flat):
        for a, b in zip(f, (*f[1:], f[0]), strict=True):
            count.setdefault((min(a, b), max(a, b)), []).append(k)
    rim = [(e, ks[0]) for e, ks in count.items() if len(ks) == 1]
    assert len(rim) > 8
    for (a, b), k in rim:
        p, q = body.verts[a][:2], body.verts[b][:2]
        way = (q - p) / np.linalg.norm(q - p)
        off = body.verts[list(flat[k])][:, :2].mean(axis=0) - p
        assert abs(off[0] * way[1] - off[1] * way[0]) < ARM["piping"] / 2.0


@pytest.mark.parametrize("make, sizes", [(upholstery.rolled_arm, ARM), (upholstery.wing_back, WING)])
def test_a_round_ended_cord_is_a_tube_with_two_caps(make, sizes):
    """Cut along its creases, each round-ended cord is one tube (two open rims, Euler
    characteristic 0) and two disks, so the bake opens it with one cut along it."""
    piping = make(**{**sizes, "cord_ends": "round"}).piping
    for cord in _shells(piping.tris()):
        found = edges.interior_edges(cord, cloth.EDGE_WELD)
        turned = found.turn_deg[found.turn_deg > SIGHT.crease_deg]
        assert (turned > 1.1 * SIGHT.crease_deg).all()   # every crease is well clear of the angle
        _, ids = np.unique(np.round(cord.reshape(-1, 3), 12), axis=0, return_inverse=True)
        ids = ids.reshape(-1, 3)
        normal = np.cross(cord[:, 1] - cord[:, 0], cord[:, 2] - cord[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        faces: dict[tuple[int, int], list[int]] = {}
        for f, tri in enumerate(ids):
            for a, b in zip(tri, np.roll(tri, -1), strict=True):
                faces.setdefault((min(a, b), max(a, b)), []).append(f)
        label = np.arange(len(ids))
        smooth = [p for p in faces.values()
                  if normal[p[0]] @ normal[p[1]] > math.cos(math.radians(SIGHT.crease_deg))]
        while True:
            was = label.copy()
            for f, g in smooth:
                label[f] = label[g] = min(label[f], label[g])
            if (was == label).all():
                break
        shapes = []
        for part in np.unique(label):
            mine = ids[label == part]
            sides = {(min(a, b), max(a, b)) for t in mine
                     for a, b in zip(t, np.roll(t, -1), strict=True)}
            shapes.append(len(np.unique(mine)) - len(sides) + len(mine))
        assert sorted(shapes) == [0, 1, 1]


def test_a_crease_angle_too_wide_for_a_round_end_is_refused():
    with pytest.raises(ManifestError, match="no room for a round cord end"):
        cloth._ball_ends(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]]), 0.003,
                         Sight(SIGHT.gap, 80.0), 1e-4)


@pytest.mark.parametrize("kw, said", [
    ({"nose": 0.14}, "give one of them"),
    ({"front_pad": None}, "give one of them"),
    ({"piping": None}, "needs piping"),
    ({"front_pad": 0.004}, "no farther than the cord"),
    ({"front_pad": 0.61}, "too short for its cord"),
    ({"front_pad": -0.01}, "front_pad -0.01: each size must be above 0"),
    ({"cord_ends": "tucked"}, "must be 'flat' or 'round'"),
    ({"height_back": 0.08}, "too low for its roll"),
    ({"overhang": 0.05, "thick_foot": 0.0135}, "too thin for a front pad"),
    # a piece so large that its weld, not the eye, sets how far the cord stands off
    ({"thick_foot": 0.0275, "piece_size": 200.0}, "too thin for the cord"),
])
def test_a_padded_front_refusal_names_what_failed(kw, said):
    with pytest.raises(ManifestError, match=said):
        _arm(**kw)


@pytest.mark.parametrize(("piping", "foot_corner"), [(0.006, 0.045), (0.010, 0.03)])
def test_a_thick_round_ended_cord_keeps_its_line_round_a_tight_foot(piping, foot_corner):
    """The ends' sections stand close together where the foot's corner bends the cord. Drawn through
    them alone the cord would cut the corner, into the cover or into itself."""
    for ends in ("flat", "round"):
        sewn = upholstery.wing_back(**{**WING, "piping": piping, "foot_corner": foot_corner,
                                       "cord_ends": ends})
        assert len(geom.self_crossings(sewn.whole().tris())) == 0, ends


@pytest.mark.parametrize("seed", [14, 43])  # of 70 backs, the two that cross when both are kept
def test_a_point_put_back_by_a_ball_end_crosses_none_of_its_sections(seed):
    """A bend that stands beside a section of the ball: were both kept, the two would cross."""
    rng = np.random.default_rng(seed)
    kw = {"piping": rng.uniform(0.002, 0.012), "foot_corner": rng.uniform(0.018, 0.07),
          "lean_deg": rng.uniform(0, 18), "wing_deg": rng.uniform(5, 25),
          "crown": rng.uniform(0, 0.034)}
    sewn = upholstery.wing_back(**{**WING, **{k: float(v) for k, v in kw.items()},
                                   "cord_ends": "round"})
    assert len(geom.self_crossings(sewn.whole().tris())) == 0


def test_a_cord_too_short_for_two_round_ends_is_refused():
    with pytest.raises(ManifestError, match="too short for two round ends"):
        cloth._ball_ends(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.006]]), 0.003, SIGHT, 1e-4)
