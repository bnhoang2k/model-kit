"""An upholstered chair arm cut from sizes (`core.upholstery`): one closed shell in panels, each seam
a drawn crease all along, the cloth mapped in real metres, and a piping cord in the notch under
the roll that stands clear of both faces."""

import hashlib
import itertools
import math
import random
import re
from collections import Counter

import numpy as np
import pytest

from model_kit.core import cloth, edges, geom, upholstery
from model_kit.core.checks import detail, topology
from model_kit.core.errors import ManifestError
from model_kit.core.sight import Sight
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE

# One arcminute at 1.08 m, the cloth tests' sight, and the bars' crease angle.
SIGHT = Sight(1.08 * math.tan(math.radians(1.0 / 60.0)), 35.0)
# Test sizes, not the fixture's: a short arm that leans out a little.
ARM = {"length": 0.60, "height_back": 0.30, "height_front": 0.34, "thick": 0.10, "nose": 0.14,
       "roll": 0.055, "overhang": 0.015, "lean_deg": 6.0}
PIPING = 0.0015


def _arm(**kw):
    return upholstery.rolled_arm(**{**ARM, "sight": SIGHT, "piping": PIPING, **kw})


def _normals(tris: np.ndarray) -> np.ndarray:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.linalg.norm(n, axis=1)[:, None]


def _outside_normal(lean_deg: float) -> np.ndarray:
    """The outside panel looks out (-x) and, leaning out toward its top, a little down."""
    lean = math.radians(lean_deg)
    return np.array([-math.cos(lean), -math.sin(lean), 0.0])


def _parts(body: cloth.ClothMesh):
    """The body's triangles and, per triangle, which panel it is of: `roll`, `outside`, `inside`
    or `other` (the back end and the foot)."""
    tris = body.tris()
    region = [r for f, r in zip(body.faces, body.regions, strict=True) for _ in range(len(f) - 2)]
    n = _normals(tris)
    out = _outside_normal(ARM["lean_deg"])
    part = np.where(np.array(region) == "band", "roll",
                    np.where(n @ out > 1 - 1e-12, "outside",
                             np.where(n @ -out > 1 - 1e-12, "inside", "other")))
    return tris, part


def _rings() -> int:
    """How many rings the roll has along its run: one at the back end, one at each of the nose's
    facet ends, and one on the floor. `cloth.facets` cuts the nose by the crown's turn round it, a
    quarter turn plus the crown's rise from back to front, read in the leaning panels' plane."""
    lean = math.radians(ARM["lean_deg"])
    rise = math.atan((ARM["height_front"] - ARM["height_back"]) / (ARM["length"] * math.cos(lean)))
    return cloth.facets(ARM["nose"], 90.0 + math.degrees(rise), SIGHT) + 3


def test_the_arm_is_one_closed_shell_wound_outward():
    sewn = _arm()
    for m in (sewn.body, sewn.piping):
        count = Counter((f[k], f[(k + 1) % len(f)]) for f in m.faces for k in range(len(f)))
        assert all(n == 1 for n in count.values())          # every edge once each way:
        assert all((b, a) in count for a, b in count)       # used by exactly two faces
        assert geom.is_closed(m.tris())
        assert geom.signed_volume(m.tris()) > 0.0
    assert set(sewn.body.regions) == {"face", "band"}
    assert set(sewn.piping.regions) == {"piping"}


def test_every_seam_turns_past_the_crease_angle_all_along():
    """Both seams of the roll, to the outside panel (a notch under the roll) and to the inside
    panel (a plain crease), turn past the crease angle on every edge, so each draws a whole line."""
    body = _arm().body
    tris, part = _parts(body)
    es = edges.interior_edges(tris, 1e-9)
    sides = {tuple(sorted(p)) for p in part[es.faces]}
    assert {("outside", "roll"), ("inside", "roll")} <= sides
    for seam in (("outside", "roll"), ("inside", "roll")):
        on = np.array([tuple(sorted(p)) == seam for p in part[es.faces]])
        assert on.sum() == _rings() - 1, seam  # one edge between each two rings, end to end
        assert es.turn_deg[on].min() > SIGHT.crease_deg, seam


def _uv_and_real(m: cloth.ClothMesh, region: str):
    """Per face edge of the faces in `region`: its (u, v) step, its v, and its length in the
    mesh."""
    steps, at, real = [], [], []
    for f, uv, r in zip(m.faces, m.uvs, m.regions, strict=True):
        if r != region:
            continue
        for k in range(len(f)):
            steps.append(np.subtract(uv[(k + 1) % len(f)], uv[k]))
            at.append(uv[k][1])
            real.append(float(np.linalg.norm(m.verts[f[(k + 1) % len(f)]] - m.verts[f[k]])))
    return np.array(steps), np.array(at), np.array(real)


def test_uvs_are_real_metres():
    """Flat panels, the back end and the foot: every UV edge is its real length. The roll: across
    its section every edge is exact; along its run the straight parts are exact. Round the nose
    the roll bends both ways and cannot be laid flat: u is laid at the crown, so the crown's own
    edges are exact and an edge nearer the nose's middle is stretched by the crown's radius over
    its own, most at the notch."""
    body = _arm().body
    steps, _, real = _uv_and_real(body, "face")
    assert np.allclose(np.linalg.norm(steps, axis=1), real, rtol=0.0, atol=1e-12)

    steps, at, real = _uv_and_real(body, "band")
    length = np.linalg.norm(steps, axis=1)
    run = steps[:, 1] == 0.0                     # along the run: v does not change
    assert np.allclose(length[~run], real[~run], rtol=0.0, atol=1e-12)
    stretch = length[run] / real[run]
    exact = np.isclose(stretch, 1.0, rtol=0.0, atol=1e-12)
    assert stretch.min() > 1.0 - 1e-12           # never shorter than the cloth
    rows = {v: exact[at[run] == v] for v in np.unique(at[run])}
    assert len(rows) > 10
    assert all(row.sum() >= 2 for row in rows.values())  # the top run and the front run
    assert sum(row.all() for row in rows.values()) == 1  # and the crown, round the nose too
    alpha = math.acos(1.0 - ARM["overhang"] / ARM["roll"])
    notch = ARM["nose"] - ARM["roll"] * (1.0 + math.sin(alpha))  # the notch's radius at the nose
    assert stretch.max() == pytest.approx(ARM["nose"] / notch, rel=1e-9)


def _cord_centres(sewn: upholstery.Sewn) -> np.ndarray:
    """The cord's centre line: the middle of each of its rings (`cloth._tube` adds the rings first,
    `ring_sides` corners each, then the two cap centres)."""
    sides = cloth.ring_sides(PIPING, SIGHT)
    rings = (len(sewn.piping.verts) - 2) // sides
    return sewn.piping.verts[:rings * sides].reshape(rings, sides, 3).mean(axis=1)


def test_the_cord_lies_outside_the_cover():
    """The cord sits in the notch between the outside panel and the roll's underside: no corner of
    either is inside the other, its centre's nearest gap to each of the two faces is the clearance
    the kit leaves a cord, all along, and no edge or face of either crosses the other."""
    sewn = _arm()
    body, pipe = sewn.body.tris(), sewn.piping.tris()
    assert not geom.inside(body, sewn.piping.verts).any()
    assert not geom.inside(pipe, sewn.body.verts).any()
    tris, part = _parts(sewn.body)
    centres = _cord_centres(sewn)
    clear = PIPING + cloth.PIPING_CLEAR_OF_EYE * SIGHT.gap
    for face in ("outside", "roll"):
        dist = geom.closest_points(tris[part == face], centres).dist
        # 1e-8: the two end centres are moved along the cord's own end segment, which leans off
        # the seam's run by the nose's first step: a few nanometres against a 79 um clearance
        assert np.allclose(dist, clear, rtol=0.0, atol=1e-8), face
    # Surface to surface, edges and faces included, the cord stands off the cover by at least the
    # eye's margin: its facets lie inside the round section the clearance was set for.
    assert geom.surface_gap(pipe, body, clear) >= cloth.PIPING_CLEAR_OF_EYE * SIGHT.gap


def test_the_roll_passes_the_outside_panel_by_the_overhang():
    """At every ring of the roll, its outermost point stands `overhang` out from the outside
    panel's plane."""
    body = _arm().body
    tris, part = _parts(body)
    out = _outside_normal(ARM["lean_deg"])
    plane = float(tris[part == "outside"][0, 0] @ out)
    roll = np.unique(np.array([i for f, r in zip(body.faces, body.regions, strict=True)
                               if r == "band" for i in f]))
    proud = body.verts[roll] @ out - plane
    assert proud.max() == pytest.approx(ARM["overhang"], abs=1e-12)
    # the section has one corner at its outermost point, so one point on every ring
    assert np.isclose(proud, ARM["overhang"], rtol=0.0, atol=1e-12).sum() == _rings()


ALPHA = math.acos(1.0 - ARM["overhang"] / ARM["roll"])  # where the roll leaves the outside panel


@pytest.mark.parametrize("nose", [0.8 * ARM["roll"], ARM["roll"],
                                  ARM["roll"] * (1.0 + 0.5 * math.sin(ALPHA)),
                                  ARM["roll"] * (1.0 + math.sin(ALPHA))])
def test_a_nose_tighter_than_the_roll_reaches_is_refused(nose):
    # The roll reaches roll x (1 + sin alpha) below its crown, down to the notch, so a nose up to
    # that would cross the section over itself, not only one under the roll's own radius.
    with pytest.raises(ManifestError, match="tighter than the roll reaches"):
        _arm(nose=nose)


@pytest.mark.parametrize("thick", [2.0 * ARM["roll"], 0.12])
def test_an_arm_the_roll_cannot_span_is_refused(thick):
    with pytest.raises(ManifestError, match="cannot reach"):
        _arm(thick=thick)


def test_a_nose_too_tight_for_the_cord_is_refused():
    # Between the roll's own limit, roll x (1 + sin alpha) = 0.0927, and the cord's, about 0.0948
    # (measured): the bare arm builds, but the cord's centre line bends tighter than its radius.
    nose = 0.094
    upholstery.rolled_arm(**{**ARM, "sight": SIGHT, "nose": nose})
    with pytest.raises(ManifestError, match="cord's centre line bends"):
        _arm(nose=nose)


@pytest.mark.parametrize(("kw", "named"), [({"roll": 0.0}, "roll 0.0"),
                                           ({"length": -0.6, "nose": float("nan")},
                                            "length -0.6, nose nan"),
                                           ({"lean_deg": 90.0}, "lean_deg 90.0"),
                                           ({"piping": 0.0}, "piping 0.0")])
def test_a_refusal_names_the_value_that_failed(kw, named):
    with pytest.raises(ManifestError, match=f"rolled_arm: {named}"):
        _arm(**kw)


# --- the arm that narrows toward its foot ---------------------------------------------------------

# The test arm narrowing to 3 cm at its foot. Its outside panel then leans out about 12 degrees
# more than the arm and closes the notch on top by as much, so its roll overhangs 2.5 cm, not 1.5 cm: at 1.5 cm the
# notch turns under the crease angle and the arm is refused.
TAPER = {**ARM, "overhang": 0.025, "thick_foot": 0.03}
# Arms as they were cut before `thick_foot` existed: sha256 over the whole's vertices and UVs, rounded
# to 9 decimals, and its faces and regions. The code before `thick_foot` gives these same digests.
# Rounded, because the last bits are the processor's: the same code on OpenBLAS's kernels for other
# processors moves a value by up to 6e-17. 9 decimals is a nanometre, and no value here lies
# within 1e-13 of where two rounded ones part. The thin arm's cord is thick against its
# overhang: too thick for any narrowing of it, so a cord rule for the taper must leave it alone.
THIN = {"thick": 0.052, "roll": 0.04, "overhang": 0.015, "nose": 0.2, "piping": 0.008}
BEFORE = [({"lean_deg": 6.0}, "bd8030d018d5a475bde677778f75e76b3d1745f46cb71c42264e28667af18b31"),
          ({"lean_deg": 0.0}, "734bc48891c8b179b391ef89c985d8a6c178cdc8c30269f0a8aaadd7c9fd9eda"),
          ({"lean_deg": -8.0, "piping": None},
           "baa49e593b4c41511d2c5e7dde5028130cdd52116dc8d19216a77ac914017ac4"),
          ({**THIN, "lean_deg": 0.0}, "fab7c683d47554eca70000907d731b0a0f25e2fe8cbd9b770acade27f38f977c"),
          ({**THIN, "lean_deg": 6.0}, "03bea924aa206bd3f00455cacfcac5700788c9bf0ba34dd438603181b587b877")]


def _taper(**kw):
    return upholstery.rolled_arm(**{**TAPER, "sight": SIGHT, "piping": PIPING, **kw})


def _digest(m: cloth.ClothMesh) -> str:
    rounded = lambda values: np.round(np.asarray(values, dtype=float), 9) + 0.0  # no -0.0
    h = hashlib.sha256(np.ascontiguousarray(rounded(m.verts)).tobytes())
    uvs = [None if uv is None else rounded(uv).tolist() for uv in m.uvs]
    h.update(repr((m.faces, uvs, m.regions)).encode())
    return h.hexdigest()


@pytest.mark.parametrize(("kw", "digest"), BEFORE)
def test_an_arm_that_does_not_narrow_is_cut_as_before(kw, digest):
    for foot in ({}, {"thick_foot": None}):
        assert _digest(_arm(**{"piping": PIPING, **kw, **foot}).whole()) == digest


@pytest.mark.parametrize("lean", [-6.0, 0.0, 8.0])
@pytest.mark.parametrize("foot", [0.022, 0.03, 0.06, 0.10])
def test_the_foot_is_as_wide_as_asked(lean, foot):
    """On the floor, the arm reaches `thick_foot` out from its inside panel, square to it."""
    verts = _taper(thick_foot=foot, lean_deg=lean).body.verts
    on_floor = verts[np.abs(verts[:, 1]) < 1e-12]
    inward = np.array([math.cos(math.radians(lean)), math.sin(math.radians(lean)), 0.0])
    assert float((on_floor @ -inward).max()) == pytest.approx(foot, rel=0.0, abs=1e-12)


def _panels(body: cloth.ClothMesh):
    """The body's triangles and, per triangle, `roll`, `outside` (a panel facing -x), `inside`
    (facing +x) or `other` (the back end and the foot)."""
    tris = body.tris()
    region = np.array([r for f, r in zip(body.faces, body.regions, strict=True)
                       for _ in range(len(f) - 2)])
    x = _normals(tris)[:, 0]
    return tris, np.where(region == "band", "roll",
                          np.where(x < -0.5, "outside", np.where(x > 0.5, "inside", "other")))


@pytest.mark.parametrize("lean", [-6.0, 6.0])
@pytest.mark.parametrize("foot", [0.022, 0.06])
def test_a_narrowing_arm_keeps_each_seam_one_line_and_its_roll_smooth(lean, foot):
    """Both seams of the roll turn past the crease angle on every edge from the back end to the
    foot, and no edge inside the roll turns as far: the roll is one smooth region."""
    tris, part = _panels(_taper(thick_foot=foot, lean_deg=lean).body)
    es = edges.interior_edges(tris, 1e-9)
    pairs = np.array([tuple(sorted(p)) for p in part[es.faces]])
    for seam in (("outside", "roll"), ("inside", "roll")):
        on = (pairs == seam).all(axis=1)
        assert on.sum() == _rings() - 1, seam
        assert es.turn_deg[on].min() > SIGHT.crease_deg, seam
    assert es.turn_deg[(pairs == ("roll", "roll")).all(axis=1)].max() < SIGHT.crease_deg


def _uv_spread(quads: np.ndarray, uvs: np.ndarray) -> float:
    """The paint's spread over the flat quads `quads` (k, 4, 3) laid at `uvs` (k, 4, 2): in each
    of their triangles, the UV's length per real length in every direction lies between the two
    singular values of the map from the triangle to its UV; this is the largest over the least."""
    scales = []
    for tri in ((0, 1, 2), (0, 2, 3)):
        e = quads[:, tri[1:]] - quads[:, tri[:1]]                       # (k, 2, 3)
        x = e[:, 0] / np.linalg.norm(e[:, 0], axis=1)[:, None]
        y = e[:, 1] - np.einsum("kj,kj->k", e[:, 1], x)[:, None] * x
        y /= np.linalg.norm(y, axis=1)[:, None]
        flat = np.stack([np.einsum("kij,kj->ki", e, x), np.einsum("kij,kj->ki", e, y)], axis=2)
        scales.append(np.linalg.svd(np.linalg.solve(flat, uvs[:, tri[1:]] - uvs[:, tri[:1]]),
                                    compute_uv=False))
    scales = np.concatenate(scales)
    return float(scales.max() / scales.min())


def _straight_runs(body: cloth.ClothMesh):
    """The roll's faces on its two straight runs (each touches the back end or the floor), as
    (corners (4, 3), UVs (4, 2)), each quad's corners two on one ring then two on the next."""
    out = []
    for f, uv, r in zip(body.faces, body.uvs, body.regions, strict=True):
        p = body.verts[list(f)]
        if r == "band" and ((np.abs(p[:, 1]) < 1e-12).any() or (np.abs(p[:, 2]) < 1e-12).any()):
            out.append((p, np.array(uv)))
    return out


@pytest.mark.parametrize("lean", [-6.0, 0.0, 8.0])
@pytest.mark.parametrize("foot", [0.022, 0.03, 0.06])
def test_the_strip_s_straight_runs_are_laid_as_they_are(lean, foot):
    """Each straight run of the roll is a cone, which lies flat without stretch: every side and
    diagonal of every face there, the ones across the back end and the floor included, is laid at
    its length."""
    runs = _straight_runs(_taper(thick_foot=foot, lean_deg=lean).body)
    assert runs
    for p, t in runs:
        for a, b in itertools.combinations(range(4), 2):
            assert math.dist(t[a], t[b]) == pytest.approx(math.dist(p[a], p[b]), rel=1e-9)


@pytest.mark.parametrize("lean", [-6.0, 0.0, 8.0])
@pytest.mark.parametrize("foot", [0.022, 0.03, 0.06])
def test_the_strip_round_the_nose_moves_evenly_from_run_to_run(lean, foot):
    """Round the nose the crown is laid along +u at its own run, in the plane the arm stands in,
    from the end of the back run to the start of the front one. Each ring there is laid at its own
    width, then moved by an even share of what laying the two runs flat moved the first and the
    last of them."""
    body = _taper(thick_foot=foot, lean_deg=lean).body
    strip = [(f, uv) for f, uv, r in zip(body.faces, body.uvs, body.regions, strict=True)
             if r == "band"]
    # the faces run ring by ring, each (ring i, ring i + 1, ring i + 1, ring i): the nose's rings
    span = sum(1 for f, _ in strip if (np.abs(body.verts[list(f), 2]) < 1e-12).any())
    rows = np.arange(len(strip)).reshape(-1, span)[1:]
    points, laid = (np.array([[at[j][0] for j in row] + [at[row[-1]][3]] for row in rows])
                    for at in ([body.verts[list(f)] for f, _ in strip], [uv for _, uv in strip]))
    assert len(points) > 3
    crown = int(points[-1, :, 2].argmax())      # the last ring stands level: the crown is foremost
    up = np.array([-math.sin(math.radians(lean)), math.cos(math.radians(lean)), 0.0])
    run = np.hypot(np.diff(points[:, crown] @ up), np.diff(points[:, crown, 2]))
    assert np.diff(laid[:, crown, 0]) == pytest.approx(run, rel=1e-9)
    assert laid[:, crown, 1] == pytest.approx(laid[0, crown, 1], rel=1e-9)
    width = np.linalg.norm(np.diff(points, axis=1), axis=2).cumsum(axis=1)
    width = np.pad(width, ((0, 0), (1, 0)))
    own = laid[:, [crown]] + np.stack([np.zeros_like(width), width - width[:, [crown]]], axis=2)
    moved, share = laid - own, np.linspace(0.0, 1.0, len(laid))[:, None, None]
    assert np.abs(moved[[0, -1]]).max() > 1e-4
    assert moved == pytest.approx((1.0 - share) * moved[0] + share * moved[-1], abs=1e-12)


@pytest.mark.parametrize(("kw", "said"), [
    ({"thick_foot": 0.12}, "thick_foot 0.12 is wider than thick 0.1"),
    ({"thick_foot": 0.0}, "rolled_arm: thick_foot 0.0: each size must be above 0"),
    ({"thick_foot": 0.012}, "thick_foot 0.012 is too thin for the cord"),
    # a piece so large that its weld, not the eye, sets how far the cord stands off
    ({"piece_size": 0.009 / WELD_OF_PIECE_SIZE}, "thick_foot 0.03 is too thin for the cord"),
    ({"thick_foot": 0.03, "overhang": 0.015}, "the notch under the roll")])
def test_a_foot_wider_than_the_roll_or_too_thin_for_the_cord_is_refused(kw, said):
    with pytest.raises(ManifestError, match=said):
        _taper(**kw)


@pytest.mark.parametrize("piping", [0.0015, 0.002, 0.0025])
@pytest.mark.parametrize("overhang", [0.03, 0.035, 0.04])
def test_the_cord_refusal_names_the_least_foot_and_that_foot_builds(piping, overhang):
    """The cord stands `2 x piping` plus its clearance out from the outside panel; at the foot the
    roll passes the panel by its overhang times thick_foot / thick, so the least foot that keeps
    the cord under the roll is that stand over the overhang, times thick. The value printed is
    rounded up, so the foot it names builds as printed."""
    with pytest.raises(ManifestError) as refused:
        _taper(thick_foot=0.004, piping=piping, overhang=overhang)
    least = float(re.search(r"least thick_foot for this cord is (\d+\.\d+)", str(refused.value))[1])
    stand = 2.0 * piping + cloth.PIPING_CLEAR_OF_EYE * SIGHT.gap
    assert 0.0 <= least - stand / overhang * TAPER["thick"] < 1e-4
    _taper(thick_foot=least, piping=piping, overhang=overhang)
    upholstery.rolled_arm(**{**TAPER, "sight": SIGHT, "thick_foot": 0.004, "overhang": overhang})


# Arms the review found faulty before each rule. Each is a size a person could choose.
WIDE_ROLL = {"length": 0.55, "height_back": 0.28, "height_front": 0.40, "thick": 0.14,
             "roll": 0.08, "overhang": 0.06, "nose": 0.20, "lean_deg": 0.0, "piping": 0.0025}
BIG_ROLL = {"length": 0.6, "height_back": 0.44, "height_front": 0.457, "thick": 0.174,
            "roll": 0.115, "overhang": 0.065, "nose": 0.22, "lean_deg": -6.0}
LONG_NOSE = {"length": 0.858495985665533, "height_back": 0.2778189162342977,
             "height_front": 0.28653114906931293, "thick": 0.08321304433881295,
             "roll": 0.04667430162892446, "overhang": 0.017644342180651966,
             "nose": 0.2832708554860478, "lean_deg": 0.0, "piping": 0.0025}


def test_a_wide_roll_narrowed_to_a_thin_foot_is_painted_without_stretch():
    """Narrowing a wide roll to 2 cm is no reason to refuse it: its straight runs still lie flat."""
    runs = _straight_runs(upholstery.rolled_arm(**WIDE_ROLL, thick_foot=0.02, sight=SIGHT).body)
    assert _uv_spread(np.array([p for p, _ in runs]),
                      np.array([t for _, t in runs])) == pytest.approx(1.0, abs=1e-9)


def test_an_edge_in_the_roll_past_the_crease_is_refused():
    """A big roll narrowed to 2.5 cm, leaning in, has a band edge at 36.2 degrees as built, before
    any rounding to float32: it would draw a line across the roll. The guard reads the build
    first, so it does not blame float32."""
    with pytest.raises(ManifestError, match=r"edge inside the band turns 36\.2 degrees .* as built"):
        upholstery.rolled_arm(**BIG_ROLL, thick_foot=0.025, sight=SIGHT)


def _cord_is_clean(cord: cloth.ClothMesh) -> None:
    """The cord crosses no face of its own, and stays on or over the floor and the back end."""
    assert len(geom.self_crossings(cord.tris())) == 0
    assert cord.verts[:, 1].min() >= -cloth.EDGE_WELD
    assert cord.verts[:, 2].min() >= -cloth.EDGE_WELD


@pytest.mark.parametrize("foot", [0.075, 0.0705])
def test_a_cord_whose_point_before_the_foot_reaches_the_floor_ends_there(foot):
    """A nose about as tall as the front leaves the seam's last point but one a fraction of a
    millimetre over the floor, and the outside panel's lean pushes the cord's path down past it:
    the cord ends at that point, uncrossed and over the floor, instead of a step later."""
    _cord_is_clean(upholstery.rolled_arm(**LONG_NOSE, thick_foot=foot, sight=SIGHT).piping)


def _centres(cord: cloth.ClothMesh, radius: float) -> np.ndarray:
    """A cord's centre line: the middle of each of its rings, as `_cord_centres` reads them."""
    sides = cloth.ring_sides(radius, SIGHT)
    rings = (len(cord.verts) - 2) // sides
    return cord.verts[:rings * sides].reshape(rings, sides, 3).mean(axis=1)


# The long-nose arm at fronts a fraction of a millimetre apart: the trimmed last step of its cord
# falls on either side of `piping x tan(a)`, a the turn between the last two tangents.
@pytest.mark.parametrize(("front", "foot", "early"), [
    (0.28679, 0.0705, True), (0.2866, 0.075, True), (0.28705, 0.065, True),
    (0.2870, 0.0705, False)])
def test_a_cord_ends_a_point_early_where_its_last_step_is_shorter_than_its_rim_leans(front, foot,
                                                                                    early):
    """Trimmed to the floor, the cord's last step is shorter than its last section but one leans
    across it at the first three fronts: the end point is dropped and the cord ends at the point
    before, uncrossed. At 0.2870 the step is twice the lean and the end point stays."""
    sewn = upholstery.rolled_arm(**{**LONG_NOSE, "height_front": front}, thick_foot=foot,
                                 sight=SIGHT)
    _cord_is_clean(sewn.piping)
    path = _centres(sewn.piping, LONG_NOSE["piping"])
    t = cloth._tangents(path, closed=False)
    step = float(np.linalg.norm(path[-1] - path[-2]))
    assert step >= LONG_NOSE["piping"] * math.tan(math.acos(float(t[-1] @ t[-2])))
    assert (step > 0.01) == early and (step < 0.001) != early


# A narrowing arm whose cord's centre line bends round the nose at about 1.07 times its radius.
CROWDED = {"thick": 0.08743, "roll": 0.06738, "overhang": 0.02850, "thick_foot": 0.03461,
           "nose": 0.12563, "lean_deg": -5.41, "length": 0.6020, "height_back": 0.4606,
           "height_front": 0.4886, "piping": 0.0025}


@pytest.mark.parametrize("metres", [0.5, 1.08, 2.0])
def test_a_cord_that_folds_on_the_inside_of_the_nose_is_refused_by_name(metres):
    """Round this nose two of the cord's sections stand micrometres apart on the inside of its
    turn, a fold the gate's weld closes to faces of no area: refused at every view, naming the
    nose and the cord. A nose of 0.14 builds clean."""
    sight = Sight(metres * math.tan(math.radians(1.0 / 60.0)), 35.0)
    with pytest.raises(ManifestError, match=r"cord's sections cross, or stand closer than its "
                       r"clearance .* Give the nose more radius than 0\.12563, or the cord less "
                       r"than 0\.0025\."):
        upholstery.rolled_arm(**CROWDED, sight=sight)
    whole = upholstery.rolled_arm(**{**CROWDED, "nose": 0.14}, sight=sight).whole()
    size = float(np.linalg.norm(np.ptp(whole.verts, axis=0)))
    assert topology.problems(whole.tris(), size) == []


def _person_sizes(rng: random.Random):
    """Sizes a person might give a narrowing arm, and the sight it is seen at."""
    thick = rng.uniform(0.08, 0.18)
    roll = thick * rng.uniform(0.52, 0.98)
    overhang = roll * rng.uniform(0.1, 0.8)
    reach = roll * (1.0 + math.sin(math.acos(1.0 - overhang / roll)))
    back = rng.uniform(0.25, 0.6)
    return ({"thick": thick, "roll": roll, "overhang": overhang, "nose": reach * rng.uniform(1.02, 2.5),
             "length": rng.uniform(0.4, 0.9), "height_back": back,
             "height_front": back + rng.uniform(-0.15, 0.15), "lean_deg": rng.uniform(-8.0, 12.0),
             "thick_foot": thick * rng.uniform(0.15, 1.0),
             "piping": rng.choice((None, 0.0015, 0.0025, 0.004))},
            Sight(rng.choice((0.5, 1.08, 2.0)) * math.tan(math.radians(1.0 / 60.0)), 35.0))


@pytest.mark.parametrize("seed", range(4))
def test_every_narrowing_arm_a_person_might_size_is_clean_or_refused(seed):
    """Of random sizes, each arm that builds is one closed shell with no face crossing another and
    none of no area, with no facet the eye sees, smooth inside its roll in float32, its strip's straight runs laid without
    stretch and none of its strip's faces turned over in the paint, and its cord clean."""
    rng, built = random.Random(seed), 0
    for _ in range(50):
        kw, sight = _person_sizes(rng)
        try:
            sewn = upholstery.rolled_arm(**kw, sight=sight)
        except ManifestError:
            continue
        built += 1
        whole = sewn.whole()
        size = float(np.linalg.norm(np.ptp(whole.verts, axis=0)))
        assert topology.problems(whole.tris(), size) == [], kw
        assert len(geom.self_crossings(whole.tris())) == 0, kw
        for turn in (0, 1):
            tris = cloth.ClothMesh(whole.verts.astype(np.float32).astype(float),
                                   whole.faces).tris(turn)
            assert detail._read(tris, size, sight.crease_deg, ()).sagitta.max() <= sight.gap, kw
        band = whole.verts.astype(np.float32).astype(float)[
            [(f[0], f[k], f[k + 1]) for f, r in zip(sewn.body.faces, sewn.body.regions, strict=True)
             if r == "band" for k in range(1, len(f) - 1)]]
        assert edges.interior_edges(band, cloth.EDGE_WELD).turn_deg.max() < sight.crease_deg, kw
        runs = _straight_runs(sewn.body)
        assert _uv_spread(np.array([p for p, _ in runs]),
                          np.array([t for _, t in runs])) < 1.0 + 1e-9, kw
        strip = np.array([t for t, r in zip(sewn.body.uvs, sewn.body.regions, strict=True)
                          if r == "band"])
        for j, k in ((1, 2), (2, 3)):
            a, b = strip[:, j] - strip[:, 0], strip[:, k] - strip[:, 0]
            assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).min() > 0.0, kw
        if sewn.piping is not None:
            _cord_is_clean(sewn.piping)
    assert built >= 10


@pytest.mark.parametrize("lean", [-6.0, 0.0, 6.0, 12.0])
def test_a_sweep_of_narrowing_arms_builds_clean(lean):
    """Over feet from the cord's least to no taper, and noses from the roll's reach up: one closed
    shell each, no face crossing another, and no face of no area as topology welds and reads the
    part."""
    for foot, nose in itertools.product((0.022, 0.03, 0.045, 0.07, 0.10), (0.12, 0.14, 0.2)):
        whole = _taper(thick_foot=foot, nose=nose, lean_deg=lean).whole()
        tris = whole.tris()
        size = float(np.linalg.norm(np.ptp(whole.verts, axis=0)))
        assert topology.problems(tris, size) == [], (foot, nose)
        assert len(geom.self_crossings(tris)) == 0, (foot, nose)


def test_the_bend_radius_of_a_path():
    """On a circle, evenly spaced points give its radius; a straight path gives no bend; a point
    given twice, or a path that turns back on itself, gives 0, not nan."""
    t = np.linspace(0.0, math.pi / 2.0, 7)
    circle = np.stack([0.2 * np.cos(t), 0.2 * np.sin(t), np.zeros_like(t)], axis=1)
    assert upholstery._bend_radius(circle) == pytest.approx(0.2, rel=1e-12)
    line = np.outer(np.arange(5.0), [1.0, 2.0, 0.5])
    assert upholstery._bend_radius(line) == math.inf
    assert upholstery._bend_radius(np.vstack([circle[:3], circle[2:]])) == 0.0
    assert upholstery._bend_radius(np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]])) == 0.0


# --- the wing back --------------------------------------------------------------------------------

# Test sizes of the order of the measured chair the arm's sizes come from (100 x 80 x 89 cm, seat
# 45 cm): a back 0.62 m from its foot under the seat cushion to the chair's top, 0.10 m through,
# padded 2 cm, leaning back 12 degrees. `shallow` turns its wings half a right angle and its large
# top corners run back over the bends, as in the look the owner picked; `square` turns them a full
# right angle, its top corners on the straight wings. Both have foot corners over the bends.
WING = {"height": 0.62, "thick": 0.10, "lean_deg": 12.0, "crown": 0.02}
WINGS = {
    "shallow": {**WING, "width_top": 0.92, "width_foot": 0.80, "wing": 0.12, "wing_radius": 0.18,
                "wing_deg": 45.0, "corner": 0.15},
    "square": {**WING, "width_top": 1.10, "width_foot": 0.90, "wing": 0.35, "wing_radius": 0.14,
               "wing_deg": 90.0, "corner": 0.08},
}


def _wing(shape: str, **kw) -> cloth.Sewn:
    return upholstery.wing_back(**{**WINGS[shape], "sight": SIGHT, "piping": PIPING, **kw})


def _closed_shell(m: cloth.ClothMesh) -> None:
    count = Counter((f[k], f[(k + 1) % len(f)]) for f in m.faces for k in range(len(f)))
    assert all(n == 1 for n in count.values())          # every edge once each way:
    assert all((b, a) in count for a, b in count)       # used by exactly two faces
    assert geom.is_closed(m.tris())
    assert geom.signed_volume(m.tris()) > 0.0


def _seam_loops(body: cloth.ClothMesh) -> list[list[int]]:
    """The vertex ids round each seam between a panel (`face`) and the band, in order, the front
    seam first (it stands farther toward the sitter, +z)."""
    region = {}
    for f, r in zip(body.faces, body.regions, strict=True):
        for k in range(len(f)):
            region[(f[k], f[(k + 1) % len(f)])] = r
    ahead = {a: b for (a, b), r in region.items() if r == "band" and region.get((b, a)) == "face"}
    loops = []
    while ahead:
        a = next(iter(ahead))
        loop = [a]
        while (a := ahead.pop(a)) != loop[0]:
            loop.append(a)
        loops.append(loop)
    return sorted(loops, key=lambda loop: -body.verts[loop][:, 2].mean())


def _band_edges(body: cloth.ClothMesh):
    """Per band face edge: its UV step and its length in the mesh."""
    steps, real = [], []
    for f, uv, r in zip(body.faces, body.uvs, body.regions, strict=True):
        if r == "band":
            for k in range(len(f)):
                steps.append(np.subtract(uv[(k + 1) % len(f)], uv[k]))
                real.append(float(np.linalg.norm(body.verts[f[(k + 1) % len(f)]]
                                                 - body.verts[f[k]])))
    return np.array(steps), np.array(real)


@pytest.mark.parametrize("shape", list(WINGS))
def test_the_wing_back_is_one_closed_shell_wound_outward(shape):
    sewn = _wing(shape)
    _closed_shell(sewn.body)
    _closed_shell(sewn.piping)
    assert set(sewn.body.regions) == {"face", "band"}
    assert set(sewn.piping.regions) == {"piping"}


@pytest.mark.parametrize("shape", list(WINGS))
def test_both_wing_back_seams_turn_past_the_crease_angle_all_round(shape):
    """The band meets each panel along one closed seam, and every edge of it turns past the crease
    angle, so each draws one whole line."""
    body = _wing(shape).body
    loops = _seam_loops(body)
    assert len(loops) == 2
    assert sum(map(len, loops)) == len({v for loop in loops for v in loop})  # two apart
    for loop in loops:
        turns = upholstery._edge_turns(body, loop)
        assert turns.min() > SIGHT.crease_deg


@pytest.mark.parametrize(("shape", "kw"), [("shallow", {}), ("square", {}),
                                           ("square", {"foot_corner": 0.002})])
def test_the_band_is_one_smooth_tube(shape, kw):
    """Every edge inside the band turns under the crease angle, its foot corners too, even a foot
    corner of 2 mm, and the band is a ring with two borders (its seams): an annulus, which the bake
    unrolls whole."""
    body = _wing(shape, **kw).body
    band = [f for f, r in zip(body.faces, body.regions, strict=True) if r == "band"]
    tris = body.verts[[(f[0], f[k], f[k + 1]) for f in band for k in range(1, len(f) - 1)]]
    es = edges.interior_edges(tris, cloth.EDGE_WELD)
    assert es.turn_deg.max() < SIGHT.crease_deg
    verts = {v for f in band for v in f}
    sides = {frozenset((f[k], f[(k + 1) % len(f)])) for f in band for k in range(len(f))}
    assert len(verts) - len(sides) + len(band) == 0          # Euler characteristic 0
    assert {v for loop in _seam_loops(body) for v in loop} == verts  # every corner on a seam


def _smooth_inside_in_float32(mesh: cloth.ClothMesh) -> None:
    """Every edge inside one region of `mesh` turns under the crease angle with its corners
    rounded to float32, as the shipped file keeps them, and each quad cut by either diagonal."""
    v = mesh.verts.astype(np.float32).astype(float)
    for region in set(mesh.regions):
        faces = [f for f, r in zip(mesh.faces, mesh.regions, strict=True) if r == region]
        for turn in (0, 1):
            tris = cloth.ClothMesh(v, faces).tris(turn)
            assert edges.interior_edges(tris, cloth.EDGE_WELD).turn_deg.max() < SIGHT.crease_deg


def _sound(sewn: cloth.Sewn, size: float, sight: Sight) -> None:
    """The back as it ships, in float32, with each quad cut by either diagonal: no face
    `topology` finds wrong at the piece's `size` (none of no area), no smooth edge off its curve
    by more than the eye limit as `detail` reads it, the body and the cord each one closed shell,
    no two faces of the body cutting each other, the cord in the body by less than the eye limit
    (a touch, of no depth, is no cut), and no edge inside one region of the body past the crease
    angle."""
    whole = sewn.whole()
    v = whole.verts.astype(np.float32).astype(float)
    for turn in (0, 1):
        tris = cloth.ClothMesh(v, whole.faces).tris(turn)
        assert topology.problems(tris, size) == []
        assert detail._read(tris, size, sight.crease_deg, ("bottom",)).sagitta.max() <= sight.gap
    assert geom.is_closed(sewn.body.tris())
    assert sewn.piping is None or geom.is_closed(sewn.piping.tris())
    _, depth = geom.self_cuts(sewn.body.tris())
    assert depth.max(initial=0.0) <= cloth.EDGE_WELD
    _, depth = geom.self_cuts(whole.tris())
    assert depth.max(initial=0.0) < sight.gap
    _smooth_inside_in_float32(sewn.body)


def _least_named(refusal: str) -> dict:
    """The sizes a refusal names as found to build."""
    named = refusal.split("Sizes found that build: ")[1].rstrip(".")
    return {k: float(v) for k, v in (part.split(" ") for part in named.split(", "))}


def _refused_at(which: str, times: float, piping: float | None) -> bool:
    """Which of the corners below are refused, the same on both shapes: each at the floor itself
    (two places of the cut stand nearer than the cover's clearance), and a top corner of twice
    the floor with a cord (its sections fold round it). All the others build."""
    return times == 1.0 or (which == "corner" and times == 2.0 and piping is not None)


@pytest.mark.parametrize("shape", list(WINGS))
@pytest.mark.parametrize("which", ["foot_corner", "corner"])
@pytest.mark.parametrize("times", [1.0, 2.0, 10.0])
@pytest.mark.parametrize("piping", [None, PIPING])
def test_a_corner_at_or_over_the_floor_builds_sound_or_names_one_that_does(shape, which, times,
                                                                          piping):
    """A corner of the eye's limit (`sight.gap`, the floor), twice it or ten times it either
    builds sound, or is refused naming the corner to grow and the sizes found that build; built
    at those, it is sound. Sound: as it ships and with each quad cut by either diagonal, no face
    of no area at a piece `cloth.PIECE_OF_COVER` times the cover's extent, no smooth edge off its
    curve by more than the eye limit, and no edge inside one region past the crease angle. Which
    are refused is pinned (`_refused_at`), and each refusal names the corner that was too small
    and no other size."""
    kw = {"piping": piping, which: times * SIGHT.gap}
    if _refused_at(which, times, piping):
        with pytest.raises(ManifestError) as refused:
            _wing(shape, **kw)
        said = str(refused.value)
        assert f"Grow {which} " in said
        named = _least_named(said)
        assert list(named) == [which] and named[which] > kw[which]
        kw |= named
    sewn = _wing(shape, **kw)
    _sound(sewn, cloth.PIECE_OF_COVER * cloth._extent(sewn.body.verts), SIGHT)


UNDER = 0.99 * SIGHT.gap


@pytest.mark.parametrize(("shape", "which", "radius", "lean"), [
    ("shallow", "foot_corner", UNDER, 12.0), ("square", "foot_corner", UNDER, 12.0),
    ("shallow", "corner", UNDER, 12.0), ("square", "corner", UNDER, 12.0),
    # without the floor this one builds, and float32 tips two panel edges at the top corner to
    # 56 degrees (12.6 in float64): the guard after the build refuses it
    ("shallow", "corner", 3e-5, 0.0)])
def test_a_corner_under_the_floor_is_refused_by_name(shape, which, radius, lean):
    """A corner smaller than the eye's limit at the nearest view cannot be told from a sharp one,
    and the maker cuts round corners only: refused, naming the corner and the floor."""
    with pytest.raises(ManifestError) as refused:
        _wing(shape, piping=None, lean_deg=lean, **{which: radius})
    said = str(refused.value)
    assert f"{which} {radius}" in said
    assert f"under the eye's limit at the nearest view, {SIGHT.gap:.3g}" in said


def test_an_edge_that_float32_tips_past_the_crease_angle_is_refused():
    """A sliver beside a face, in one region: 31 degrees apart as built, 48.8 once its corners are
    rounded to float32 (near z 1 float32 steps by 1.2e-7, near y 0.25 by 3e-8, so its 0.6e-7 rise
    rounds up and its 1e-7 run stays). The same two faces in two regions are a seam, not refused."""
    verts = np.array([[0.5, 0.25, 1.0], [0.75, 0.25, 1.0], [0.625, 0.5, 1.0],
                      [0.625, 0.25 - 1e-7, 1.0 + 0.6e-7]])
    faces, uvs = [(0, 1, 2), (1, 0, 3)], [((0.0, 0.0),) * 3] * 2
    built = edges.interior_edges(verts[faces], cloth.EDGE_WELD).turn_deg
    assert built.max() < SIGHT.crease_deg
    with pytest.raises(ManifestError, match=r"turns 48\.8 degrees .* once rounded to float32"):
        upholstery._check_smooth_in_float32(cloth.ClothMesh(verts, faces, uvs, ["face"] * 2),
                                            SIGHT)
    upholstery._check_smooth_in_float32(cloth.ClothMesh(verts, faces, uvs, ["face", "band"]),
                                        SIGHT)


def test_the_wing_back_reads_itself_in_float32_as_it_ships(monkeypatch):
    """The guard reads the back leaned, as it ships, once per build."""
    read = []
    monkeypatch.setattr(upholstery, "_check_smooth_in_float32",
                        lambda mesh, sight: read.append(mesh))
    sewn = _wing("square")
    assert len(read) == 1 and read[0] is sewn.body


def test_the_front_seam_has_no_corner_over_the_bends():
    """Over a bend the front panel's cut is the rear's squeezed across by 1 - thick x the
    curvature, so where the curvature jumps a sloping outline turns a corner. The bend's
    curvature rises and falls without a jump, so the front seam is smooth: cut for a sight four
    times finer its largest turn shrinks as a curve's does (by about the square root of 1/4,
    `edges.segments_for`), where a corner keeps its angle. 0.75 lies between the two. `shallow`
    slopes over both ends of each bend, at its top and its foot corners."""
    def largest_turn(sight: Sight) -> float:
        body = upholstery.wing_back(**WINGS["shallow"], sight=sight).body
        p = body.verts[_seam_loops(body)[0]]
        d = np.roll(p, -1, axis=0) - p
        d /= np.linalg.norm(d, axis=1)[:, None]
        return float(np.degrees(np.arccos(np.clip((d * np.roll(d, 1, axis=0)).sum(axis=1),
                                                  -1.0, 1.0))).max())

    coarse = largest_turn(SIGHT)
    assert largest_turn(Sight(SIGHT.gap / 4.0, SIGHT.crease_deg)) < 0.75 * coarse


@pytest.mark.parametrize("shape", list(WINGS))
def test_wing_back_uvs_are_real_metres(shape):
    """Each panel is laid as it was cut: the rear one, and the front one unpadded, are exact on
    every edge; padded, the front one's seam edges are exact (the padding moves the cloth inside
    the seam off its cut). The band: across exactly `thick`; along, laid at its
    middle line, exact on the straights and, over a bend, between the rear edge's and the front
    edge's share of the middle."""
    body = _wing(shape, crown=0.0).body
    padded = _wing(shape).body
    for m, exact in ((body, True), (padded, False)):
        seam = {v for loop in _seam_loops(m) for v in loop}
        checked = 0
        for f, uv, r in zip(m.faces, m.uvs, m.regions, strict=True):
            for k in range(len(f) if r == "face" else 0):
                a, b = f[k], f[(k + 1) % len(f)]
                if exact or {a, b} <= seam:
                    laid = math.dist(uv[k], uv[(k + 1) % len(f)])
                    assert laid == pytest.approx(float(np.linalg.norm(m.verts[a] - m.verts[b])),
                                                 rel=0.0, abs=1e-12)
                    checked += 1
        assert checked > len(seam)
    steps, real = _band_edges(body)
    across = steps[:, 0] == 0.0
    assert np.allclose(np.abs(steps[across, 1]), WING["thick"], rtol=0.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(steps[across], axis=1), real[across], rtol=0.0, atol=1e-12)
    ratio = np.abs(steps[~across, 0]) / real[~across]
    r, t = WINGS[shape]["wing_radius"], WING["thick"]
    assert ratio.min() >= (r - t / 2.0) / r - 1e-12      # the rear edge at its tightest
    assert ratio.max() <= (r - t / 2.0) / (r - t) + 1e-12  # the front edge at its tightest
    assert np.isclose(ratio, 1.0, rtol=0.0, atol=1e-12).any()


def _pad_at_tightest(sizes: dict) -> tuple[float, float]:
    """The front panel's padding on its middle row at the rear face's tightest place, the bend's
    middle, and how fast it falls along the cut there (per metre of the rear face), worked out
    here from the sizes as the maker's docstring states the cut: the outline's farthest run
    `s_max`, the bend's reach by a fine trapezoid sum over its turn, and the crown's parabola
    across the cut."""
    h, c = sizes["height"], sizes["corner"]
    slope, half_f = (sizes["width_top"] - sizes["width_foot"]) / 2.0, sizes["width_foot"] / 2.0
    s_max = half_f + ((h - c) * slope - c * math.hypot(slope, h)) / h + c
    radius, turn = sizes["wing_radius"], math.radians(sizes["wing_deg"])
    bend = 2.0 * radius * turn
    u = np.linspace(0.0, bend, 200_001)
    phi = np.where(u <= bend / 2.0, u * u / (radius * bend),
                   turn - (bend - u) ** 2 / (radius * bend))
    reach = float(np.sum((np.sin(phi[1:]) + np.sin(phi[:-1])) / 2.0 * np.diff(u)))
    tightest = s_max - bend - (sizes["wing"] - reach) / math.sin(turn) + bend / 2.0
    return (sizes["crown"] * (1.0 - (tightest / s_max) ** 2),
            2.0 * sizes["crown"] * tightest / s_max ** 2)


@pytest.mark.parametrize("shape", list(WINGS))
def test_the_padded_panel_is_drawn_denser_inside_each_bend_by_a_stated_bound(shape):
    """Padding on a concave bend cannot lie flat: along the run the cloth is shorter than its UV
    by (r - thick - pad) / (r - thick). The least ratio over the front panel's run edges lies
    between two bounds. Below: the worst the docstring states, 1 - pad / (wing_radius - thick)
    at the tightest place, itself never under 1 - crown / (wing_radius - thick). Above: the same
    with the radius a facet sees there. A facet next to the tightest place spans at most one
    bend step, (wing_radius x turn) / `cloth.facets` at the coarsest cut, and the curvature
    falls from its peak by 2 / (wing_radius x bend) per metre, so the facet's mean curvature is
    at least (1 / wing_radius) x (1 - 1 / (2 x facets)). The padding also falls along that
    facet, by its slope times the facet's rear length, which adds a step square to the run:
    over the facet's front length, at least (1 - thick / wing_radius) of its rear length, that
    step is at most slope / (1 - thick / wing_radius), and the edge's ratio at most the root of
    the sum of both squared."""
    sizes = WINGS[shape]
    body = _wing(shape, piping=None).body
    seam = {v for loop in _seam_loops(body) for v in loop}
    ratios = []
    for f, uv, r in zip(body.faces, body.uvs, body.regions, strict=True):
        for k in range(len(f) if r == "face" else 0):
            a, b = f[k], f[(k + 1) % len(f)]
            step = np.subtract(uv[(k + 1) % len(f)], uv[k])
            if not {a, b} <= seam and abs(step[0]) > 10.0 * abs(step[1]):   # along the run
                ratios.append(float(np.linalg.norm(body.verts[b] - body.verts[a]))
                              / float(np.linalg.norm(step)))
    least = min(ratios)
    radius, thick = sizes["wing_radius"], sizes["thick"]
    pad, slope = _pad_at_tightest(sizes)
    worst = 1.0 - pad / (radius - thick)
    seen = radius / (1.0 - 1.0 / (2 * cloth.facets(radius, sizes["wing_deg"], SIGHT)))
    assert 1.0 - sizes["crown"] / (radius - thick) <= worst <= least
    assert least <= math.hypot(1.0 - pad / (seen - thick), slope / (1.0 - thick / radius))


def test_a_top_corner_may_run_back_over_the_bend():
    """`shallow`'s straight wing is shorter than its top corner, so the corner's band runs over
    the bend, where its along edges are laid off their length; `square`'s top corner lies on the
    straight wing, where every one is exact. Both build, and the other tests hold on both."""
    for shape, over in (("shallow", True), ("square", False)):
        body = _wing(shape, crown=0.0, lean_deg=0.0).body
        steps, real = [], []
        top = WING["height"] - WINGS[shape]["corner"]
        for f, uv, r in zip(body.faces, body.uvs, body.regions, strict=True):
            for k in range(len(f) if r == "band" else 0):
                a, b = body.verts[f[k]], body.verts[f[(k + 1) % len(f)]]
                if min(a[1], b[1]) > top and max(a[1], b[1]) < WING["height"] and a[1] != b[1]:
                    steps.append(math.dist(uv[k], uv[(k + 1) % len(f)]))
                    real.append(float(np.linalg.norm(b - a)))
        off = ~np.isclose(np.array(steps) / np.array(real), 1.0, rtol=0.0, atol=1e-12)
        assert off.any() == over, shape


def _cord_ends(sewn: cloth.Sewn) -> np.ndarray:
    """The cord's two cap centres (`cloth._tube` adds them last)."""
    return sewn.piping.verts[-2:]


def test_the_wing_cord_lies_outside_the_cover_and_stops_at_the_foot():
    """The cord on the front seam shares no space with the cover and stands off it by at least
    the eye's margin; it runs from one foot round the top to the other, and its ends stop where
    its section reaches the foot's plane (y 0, the back upright)."""
    sewn = _wing("shallow", lean_deg=0.0)
    body, pipe = sewn.body.tris(), sewn.piping.tris()
    assert not geom.inside(body, sewn.piping.verts).any()
    assert not geom.inside(pipe, sewn.body.verts).any()
    clear = PIPING + cloth.PIPING_CLEAR_OF_EYE * SIGHT.gap
    assert geom.surface_gap(pipe, body, clear) >= cloth.PIPING_CLEAR_OF_EYE * SIGHT.gap
    ends = _cord_ends(sewn)
    assert ends[0, 0] * ends[1, 0] < 0.0                 # one foot each side
    assert (ends[:, 1] <= PIPING).all()
    assert sewn.piping.verts[:, 1].min() >= -1e-12
    assert sewn.piping.verts[:, 1].max() > WING["height"]  # over the top


# The armchair bar's wing back as its build sizes it (every length the picture's times its one
# scale), seen from 0.5 m (one arcminute), and the armchair piece's size, which sets the weld
# length `topology` reads it with.
ARMCHAIR_SIGHT = Sight(0.5 * math.tan(math.radians(1.0 / 60.0)), 35.0)
ARMCHAIR_SIZE = 1.5184277956057985
ARMCHAIR_BACK = {"width_top": 0.8971567099397388, "width_foot": 0.6728675324548041,
                 "height": 0.42016305893751943, "thick": 0.0672867532454804,
                 "wing": 0.05607229437123368, "wing_radius": 0.2242891774849347, "wing_deg": 20.0,
                 "corner": 0.08971567099397389, "foot_corner": 0.04485783549698694,
                 "lean_deg": 14.0, "crown": 0.0336433766227402,
                 "piping": 0.002803614718561684}
# The sizes of an earlier sweep of wing backs, one per row of the grid: widths, height, wing,
# wing radius and top corner; the rest as in `_swept`.
SWEPT = list(itertools.product((1.10, 1.12, 1.22), (0.48, 0.64, 0.80), (0.70, 0.7467, 0.78777, 0.82),
                               (0.16, 0.18), (0.20, 0.22), (0.16, 0.20, 0.22)))


ARMCHAIR_ARM = {"length": 0.6100665627590225, "height_back": 0.3106405108166346,
                "height_front": 0.4676429350560889, "thick": 0.11214458874246735,
                "nose": 0.1233590476167141, "roll": 0.06280096969578172,
                "overhang": 0.023550363635918146, "lean_deg": 0.0,
                "thick_foot": 0.03925060605986358, "piping": 0.002803614718561684}


def _swept(row: tuple) -> dict:
    top, foot, height, wing, radius, corner = row
    return {"width_top": top, "width_foot": foot, "height": height, "thick": 0.06, "wing": wing,
            "wing_radius": radius, "wing_deg": 42.0, "corner": corner, "foot_corner": 0.04,
            "lean_deg": 20.0, "crown": 0.03, "piping": 0.0025}


def _ships_clean(sewn: cloth.Sewn, size: float, sight: Sight) -> None:
    """`_sound`, with a cord."""
    assert sewn.piping is not None
    _sound(sewn, size, sight)


def test_an_arm_that_folds_just_under_the_crease_angle_is_refused():
    """No finer cut changes the angle between two panels: at 34.9 degrees the fold would shade as a
    curve and show as a facet. One degree of crease angle less, and it is a crease."""
    arm = {"thick": 0.1547, "roll": 0.0918, "overhang": 0.0676, "nose": 0.1966, "length": 0.5422,
           "height_back": 0.2675, "height_front": 0.2528, "thick_foot": 0.084, "lean_deg": 7.401}
    gap = 0.5 * math.tan(math.radians(1 / 60))
    with pytest.raises(ManifestError, match="the fold at .* turns 34.9 degrees"):
        upholstery.rolled_arm(**arm, sight=Sight(gap, 35.0))
    assert upholstery.rolled_arm(**arm, sight=Sight(gap, 34.0)).body.faces


@pytest.mark.parametrize("thick_foot", [ARMCHAIR_ARM["thick_foot"], 0.03, 0.05])
def test_a_narrowing_arm_reads_smooth_round_its_nose(thick_foot):
    """The armchair's arm, narrowed as the bar narrows it and more and less: round the nose its
    rings scale as they turn, so the joints between them are not the nose's arc. Read as the
    `detail` check reads the part (float32, the piece's weld, the foot hidden), with each quad
    cut by either diagonal (the file may cut it by either), no smooth edge stands off its curve
    by more than the eye limit at the arm's nearest view."""
    whole = upholstery.rolled_arm(**{**ARMCHAIR_ARM, "thick_foot": thick_foot},
                                  sight=ARMCHAIR_SIGHT).whole()
    for turn in (0, 1):
        rows = []
        for f in whole.faces:
            f = f[turn:] + f[:turn] if len(f) == 4 else f
            rows += [(f[0], f[k], f[k + 1]) for k in range(1, len(f) - 1)]
        tris = whole.verts[np.array(rows)].astype(np.float32).astype(float)
        read = detail._read(tris, ARMCHAIR_SIZE, ARMCHAIR_SIGHT.crease_deg, ("bottom",))
        assert read.sagitta.max() <= ARMCHAIR_SIGHT.gap


def test_the_armchair_s_wing_back_ships_with_no_face_of_no_area():
    """The armchair's own back ships sound (`_sound`) at the armchair's piece size: no two of its
    places, and no two rows of a column, stand nearer than the cover's clearance, so no weld at
    that size closes a face to no area."""
    _ships_clean(upholstery.wing_back(**ARMCHAIR_BACK, sight=ARMCHAIR_SIGHT), ARMCHAIR_SIZE,
                 ARMCHAIR_SIGHT)


def test_the_armchair_s_cord_line_has_no_kink(monkeypatch):
    """The cord's centre line, as the seam's places give it and before any point is dropped,
    keeps each two sections apart (`cloth._rings_meet`): a step no shorter than the cord's
    radius times the tangent of its turn, and no nearer than the cord's clearance. Read in every
    fitting round, each time a line is handed to `cloth._spaced`."""
    lines = []
    spaced = cloth._spaced

    def keep(path, radius, sight, closed, piece, sides):
        lines.append((path.copy(), radius, sight, closed, piece, sides))
        return spaced(path, radius, sight, closed, piece=piece, sides=sides)

    monkeypatch.setattr(cloth, "_spaced", keep)
    upholstery.wing_back(**ARMCHAIR_BACK, sight=ARMCHAIR_SIGHT)
    assert lines
    assert not any(cloth._rings_meet(*line[:4], piece=line[4], sides=line[5]).any()
                   for line in lines)


@pytest.mark.parametrize("seed", range(4))
def test_every_swept_wing_back_builds_and_ships_clean(seed):
    """Three sizes drawn by the seed from the sweep: each builds (no fitting round is left with a
    facet the eye sees: the band's twist over a bend is cut by its own rule) and ships clean."""
    for row in random.Random(seed).sample(SWEPT, 3):
        _ships_clean(upholstery.wing_back(**_swept(row), sight=ARMCHAIR_SIGHT), ARMCHAIR_SIZE,
                     ARMCHAIR_SIGHT)


def _at(d: float) -> Sight:
    """The sight at a nearest view `d` metres away: the eye's limit there, and 35 degrees."""
    return Sight(d * math.tan(math.radians(1.0 / 60.0)), 35.0)


# Backs drawn at random (six figures at most), each with the nearest view it was drawn for.
# The first two built clean, then were refused for a band edge past the crease angle that a
# finer cut cures; they build again. `BUILDS` lists the ones that build; the others are refused.
REVIEWED = {
    "steep_wing": (1.0, {"width_top": 0.883415, "width_foot": 0.654596, "height": 0.681773,
                         "thick": 0.061033, "wing": 0.177427, "wing_radius": 0.0963623,
                         "wing_deg": 69.2313, "corner": 0.00236977, "foot_corner": 0.00623919,
                         "lean_deg": 15.8526, "crown": 0.0, "piping": None}),
    "wide_back": (1.0, {"width_top": 1.0895, "width_foot": 0.843732, "height": 0.601363,
                        "thick": 0.0394897, "wing": 0.107893, "wing_radius": 0.12667,
                        "wing_deg": 51.7388, "corner": 0.0259359, "foot_corner": 0.00862625,
                        "lean_deg": -0.993263, "crown": 0.0, "piping": None}),
    "bench": (0.3, {"width_top": 1.52914, "width_foot": 1.50591, "height": 0.798418,
                    "thick": 0.0848045, "wing": 0.14051, "wing_radius": 0.328967,
                    "wing_deg": 34.0406, "corner": 0.000403735, "foot_corner": 0.000121693,
                    "lean_deg": 0.538246, "crown": 0.0, "piping": None}),
    "tight_wing": (1.0, {"width_top": 0.856499, "width_foot": 0.831652, "height": 0.656716,
                         "thick": 0.0363251, "wing": 0.0615044, "wing_radius": 0.0454063,
                         "wing_deg": 49.9531, "corner": 0.101776, "foot_corner": 0.000778675,
                         "lean_deg": 4.39513, "crown": 0.00461028, "piping": 0.00354311}),
    # the sizes a refusal of this 3 m back named (foot_corner 0.000424483, thick 0.243668): at
    # those the fit cuts finer until the cover comes into the cord by less than the eye limit
    "deep_back": (0.5, {"width_top": 1.86669, "width_foot": 1.8061, "height": 1.39931,
                        "thick": 0.221, "wing": 0.192457, "wing_radius": 0.346367,
                        "wing_deg": 36.7592, "corner": 0.445249, "foot_corner": 0.0137,
                        "lean_deg": 18.1924, "crown": 0.0, "piping": 0.0119189}),
    # a 3 m back whose tiny foot corner runs the side's last columns up one line: faces of no area
    "side_sliver": (0.5, {"width_top": 2.320626, "width_foot": 2.281705, "height": 1.512528,
                          "thick": 0.067466, "wing": 0.19042, "wing_radius": 0.084332,
                          "wing_deg": 75.044871, "corner": 0.000283, "foot_corner": 0.001295,
                          "lean_deg": -1.072219, "crown": 0.012232, "piping": None}),
    # a 3 m back the fit leaves blocky by its other diagonal when it reads only one
    "far_bench": (1.0, {"width_top": 2.46032, "width_foot": 2.43695, "height": 1.12676,
                        "thick": 0.104637, "wing": 0.302552, "wing_radius": 0.130797,
                        "wing_deg": 54.6223, "corner": 0.00749423, "foot_corner": 0.0053448,
                        "lean_deg": -3.6139, "crown": 0.0, "piping": 0.00982075}),
    # one it leaves blocky once rounded to float32 when it reads the back unrounded
    "tall_bench": (0.5, {"width_top": 2.97318, "width_foot": 2.40356, "height": 1.6776,
                         "thick": 0.172589, "wing": 0.491325, "wing_radius": 0.374567,
                         "wing_deg": 64.4928, "corner": 0.229367, "foot_corner": 0.302123,
                         "lean_deg": 14.9668, "crown": 0.0, "piping": 0.00579846}),
    "armchair_sharp": (0.5, {**ARMCHAIR_BACK, "corner": ARMCHAIR_SIGHT.gap, "foot_corner": None,
                             "piping": None}),
    "armchair_narrow": (0.5, {**ARMCHAIR_BACK, "width_top": 0.69287,
                              "corner": 20.0 * ARMCHAIR_SIGHT.gap,
                              "foot_corner": ARMCHAIR_SIGHT.gap}),
    # padding deep for the bend: the front panel's facets turn 39.5 degrees against each other
    "deep_padding": (2.0, {"width_top": 1.7541, "width_foot": 1.72716, "height": 2.20926,
                           "thick": 0.167915, "wing": 0.0659491, "wing_radius": 0.449691,
                           "wing_deg": 21.9238, "corner": 0.00603593, "foot_corner": 0.00508692,
                           "lean_deg": 23.6473, "crown": 0.100638, "piping": 0.00333112}),
    # a side that slopes steeply over a tight bend: the band twists between its two corners
    "twisted_band": (2.0, {"width_top": 2.44, "width_foot": 1.1396, "height": 0.334,
                           "thick": 0.0227, "wing": 0.099, "wing_radius": 0.0234,
                           "wing_deg": 17.2, "corner": 0.0103, "foot_corner": 0.123,
                           "lean_deg": 0.0, "crown": 0.0, "piping": None}),
}
BUILDS = {"steep_wing", "wide_back", "deep_back", "far_bench", "tall_bench"}


@pytest.mark.parametrize("name", list(REVIEWED))
def test_a_reviewed_back_builds_sound_or_names_sizes_that_do(name):
    """Each builds sound (`_sound`, at a piece `cloth.PIECE_OF_COVER` times its cover's
    extent), or is refused naming the sizes to change and the nearest found that builds, which
    build sound. Which do which is pinned (`BUILDS`)."""
    d, sizes = REVIEWED[name]
    sight = _at(d)
    try:
        sewn = upholstery.wing_back(**sizes, sight=sight)
    except ManifestError as refused:
        said = str(refused)
        assert name not in BUILDS, said
        assert "Sizes found that build: " in said, said
        sewn = upholstery.wing_back(**{**sizes, **_least_named(said)}, sight=sight)
    else:
        assert name in BUILDS
    _sound(sewn, cloth.PIECE_OF_COVER * cloth._extent(sewn.body.verts), sight)


@pytest.mark.parametrize("name", [n for n in REVIEWED if n not in BUILDS])
def test_a_refusal_that_starts_a_search_ends_its_sentence(name):
    """`_names_least` prints a sentence of its own after the refusal, on stderr and in the error."""
    d, sizes = REVIEWED[name]
    with pytest.raises(upholstery._Crowded, match=r"\.\Z"):
        upholstery.wing_back.__wrapped__(**sizes, sight=_at(d))


@pytest.mark.parametrize(("name", "fault", "size"), [("side_sliver", "has no area", "corner"),
                                                     ("deep_padding", "inside the face", "crown")])
def test_a_refusal_names_the_one_size_that_cures_it(name, fault, size):
    """`side_sliver`: the face of no area runs up the side to the top corner's first place, where
    the column is as short as that corner is small. Its lowest point is the foot, but a larger
    foot corner leaves it as it is (until 0.558, on a back 1.5 high); the top corner a third
    larger cures it. `deep_padding`: no corner, lean or view cures the crease in the padded face;
    less crown does. Each names its own size, and no other."""
    d, sizes = REVIEWED[name]
    with pytest.raises(ManifestError, match=fault) as refused:
        upholstery.wing_back(**sizes, sight=_at(d))
    assert list(_least_named(str(refused.value))) == [size]


def test_a_face_of_no_area_leaves_the_other_corner_to_try():
    """Where no larger top corner cures it, the search has the foot corner to try next."""
    d, sizes = REVIEWED["side_sliver"]
    with pytest.raises(upholstery._Crowded) as refused:
        upholstery.wing_back.__wrapped__(**sizes, sight=_at(d))
    assert [name for name, _, _ in refused.value.others] == ["foot_corner", "thick"]


def test_the_search_puts_a_size_back_that_need_not_change_and_builds_none_twice():
    """A maker that blames the corner first though only the foot corner matters: the search grows
    the corner, then the foot corner, then finds that the back builds with the corner as given,
    and names the foot corner alone. After the first refusal no sizes are built twice."""
    built = []

    @upholstery._names_least
    def maker(*, corner, foot_corner):
        built.append((corner, foot_corner))
        if foot_corner < 3.0:
            name, value = ("corner", corner) if corner < 2.5 else ("foot_corner", foot_corner)
            raise upholstery._Crowded(f"{name} is crowded.", name, value)

    with pytest.raises(ManifestError) as refused:
        maker(corner=1.0, foot_corner=1.0)
    named = _least_named(str(refused.value))
    assert list(named) == ["foot_corner"] and 3.0 <= named["foot_corner"] <= 3.0 * 1.11
    assert len(built) == len(set(built))


def test_the_refusal_is_on_stderr_before_the_search_builds_again(capsys):
    """The search can take minutes: whoever watches stderr reads which size is refused before the
    maker is called a second time."""
    said = []

    @upholstery._names_least
    def maker(*, thick):
        said.append(capsys.readouterr().err)
        if thick > 0.3:
            raise upholstery._Crowded("too thick.", "thick", thick, 0.5)

    with pytest.raises(ManifestError, match=r"^too thick\. Sizes found that build: thick 0\."):
        maker(thick=1.0)
    assert said[:2] == ["", "too thick. Searching for sizes that build.\n"]
    assert len(said) > 2 and not any(said[2:])


def test_a_search_that_finds_nothing_says_which_way_it_looked():
    @upholstery._names_least
    def maker(*, thick):
        raise upholstery._Crowded("too thick.", "thick", thick, 0.5)

    with pytest.raises(ManifestError, match=r"too thick\. No thick down to 0\.000976562 builds"):
        maker(thick=1.0)


@pytest.mark.parametrize("make", [
    lambda **kw: _arm(piping=PIPING, **kw), lambda **kw: _wing("square", **kw)])
def test_the_cord_stands_clear_for_the_piece_the_caller_names(make):
    """Given `piece_size`, the cord stands off by the weld of a piece that large, not of one
    `cloth.PIECE_OF_COVER` times its cover: at 40, where the weld passes the eye's margin, each
    cord moves out by the change in clearance (more in a notch), and the cover does not move."""
    near, far = make(), make(piece_size=40.0)
    more = cloth.clearance(SIGHT, 40.0) - cloth.clearance(
        SIGHT, cloth.piece_of(cloth._extent(near.body.verts)))
    assert more > 0.0 and np.array_equal(near.body.verts, far.body.verts)
    moved = np.linalg.norm(far.piping.verts - near.piping.verts, axis=1)
    assert np.median(moved) >= more * (1.0 - 1e-3)       # float noise and the sections' turn


def test_a_back_whose_cover_comes_into_its_cord_is_refused_naming_thick():
    """The 3 m back drawn at random, its foot corner grown as its refusal named: a face beside
    the front seam bends across its diagonal into the cord by 0.28 mm, about twice the eye limit,
    and finer cuts do not straighten it. Refused, naming thick (`deep_back` holds the thick the
    search found, which builds sound)."""
    d, sizes = REVIEWED["deep_back"]
    try:
        upholstery.wing_back.__wrapped__(**{**sizes, "thick": 0.243668}, sight=_at(d))
        said = ""
    except ManifestError as refused:
        said = str(refused)
    assert "still comes" in said and "inside the cord" in said and "Give thick less" in said


def test_each_seam_stays_within_the_eye_limit_of_its_true_curve():
    """A back whose foot corner spans more of the cut than its top corner, so some foot-corner
    places are left out and a step runs from the side onto the corner. Upright, each seam's
    chord stays within the eye limit of the same seam cut eight times finer (which stands within
    an eighth of it of the true curve): by 0.25 and 0.29 mm against 0.29 mm, measured. Without
    the rule that reads each step's chord against both true curves, 0.60 mm."""
    sizes = {"width_top": 0.783443, "width_foot": 0.65731, "height": 0.793722, "thick": 0.0633128,
             "wing": 0.121739, "wing_radius": 0.079141, "wing_deg": 47.1312, "corner": 0.116581,
             "foot_corner": 0.13327, "lean_deg": 0.0, "crown": 0.00898074, "piping": 0.00383897}
    sight = _at(1.0)
    coarse = upholstery.wing_back(**sizes, sight=sight).body
    fine = upholstery.wing_back(**sizes, sight=Sight(sight.gap / 8.0, 35.0)).body
    for c, f in zip(_seam_loops(coarse), _seam_loops(fine), strict=True):
        c, f = coarse.verts[c], fine.verts[f]
        t = np.linspace(0.0, 1.0, 33)[:, None, None]
        points = (c[None] + (np.roll(c, -1, axis=0) - c)[None] * t).reshape(-1, 3)
        ab = np.roll(f, -1, axis=0) - f
        w = np.clip(((points[:, None] - f[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
        near = np.linalg.norm(points[:, None] - (f[None] + w[..., None] * ab[None]), axis=2)
        assert near.min(axis=1).max() <= sight.gap


def test_the_back_tips_backward_by_the_lean():
    upright, leant = _wing("square", lean_deg=0.0), _wing("square")
    m = cloth.pose(pitch_deg=-WING["lean_deg"])
    assert np.allclose(leant.body.verts, upright.body.verts @ m[:3, :3].T, rtol=0.0, atol=1e-12)
    top = upright.body.verts[:, 1].argmax()
    assert leant.body.verts[top, 2] < upright.body.verts[top, 2]


@pytest.mark.parametrize("radius", [WING["thick"], 0.5 * WING["thick"]])
def test_a_wing_radius_no_more_than_thick_is_refused(radius):
    with pytest.raises(ManifestError, match="must be more than thick"):
        _wing("square", wing_radius=radius, crown=0.0)


def test_a_wing_shorter_than_its_bend_is_refused():
    # A 90 degree bend of tightest radius 0.14 reaches 0.2618 by itself (measured): a 0.25 wing
    # cannot hold it, and the message names the least wing.
    with pytest.raises(ManifestError, match=r"shorter than the bend alone reaches.*least wing is "
                                            r"0\.2618"):
        _wing("square", wing=0.25)


@pytest.mark.parametrize(("kw", "named"), [
    ({"thick": 0.0}, "thick 0.0"), ({"foot_corner": -0.01}, "foot_corner -0.01"),
    ({"wing_deg": 0.0}, "wing_deg 0.0"), ({"wing_deg": 91.0}, "wing_deg 91.0"),
    ({"lean_deg": 90.0}, "lean_deg 90.0"), ({"crown": -0.01}, "crown -0.01"),
    ({"piping": 0.0}, "piping 0.0"), ({"width_top": 0.80}, "width_top 0.8"),
    ({"crown": 0.05}, "crown 0.05"), ({"corner": 0.5}, "corner 0.5"),
    ({"width_foot": 0.4, "width_top": 0.5}, "the wings take the whole cut")])
def test_a_wing_back_refusal_names_the_value_that_failed(kw, named):
    with pytest.raises(ManifestError, match=f"wing_back: {named}"):
        _wing("square", **kw)


# --- hung cloth -----------------------------------------------------------------------------------

# Test sizes of a real curtain: one ready-made velvet panel 54 x 95 in (1.37 x 2.41 m), gathered 2
# times at its rod and falling a little open toward its hem, in 8 folds, about 1.5 mm thick.
CURTAIN = {"cloth_width": 1.37, "drop": 2.41, "gathered_top": 0.685, "gathered_hem": 0.80,
           "folds": 8, "thick": 0.0015}


def _curtain(seed: int = 1, **kw) -> cloth.ClothMesh:
    return upholstery.hung_cloth(**{**CURTAIN, "seed": seed, "sight": SIGHT, **kw})


def _faces(mesh: cloth.ClothMesh):
    """The front and the rear face as grids (rows from the hem up, columns from the left) of
    vertex ids, and each face corner's UV by vertex id. A face's corners are its own, the front
    face's first: the maker lays the front face's u to +x and the rear face's to -x."""
    uv = {i: q for f, us, r in zip(mesh.faces, mesh.uvs, mesh.regions, strict=True) if r == "face"
          for i, q in zip(f, us, strict=True)}
    ids = np.array(sorted(uv))
    rows = len(np.unique(mesh.verts[ids, 1]))
    front, rear = ids[:len(ids) // 2].reshape(rows, -1), ids[len(ids) // 2:].reshape(rows, -1)
    assert all(uv[i][0] >= 0.0 for i in front.flat) and all(uv[i][0] <= 0.0 for i in rear.flat)
    return front, rear, uv


def _middle(mesh: cloth.ClothMesh) -> np.ndarray:
    """Each row's middle line, halfway between the faces (rows, columns, 3)."""
    front, rear, _ = _faces(mesh)
    return (mesh.verts[front] + mesh.verts[rear]) / 2.0


# The same panel hung as one deep fold, in its 8 folds, and in tight pencil pleats of 30 folds.
FOLDS = [1, 8, 30]


def _twice(**kw) -> tuple[cloth.ClothMesh, cloth.ClothMesh]:
    """The curtain, and the same curtain fitted one round more, with twice its rows: the first
    mesh the maker would keep is read as blocky once. A row's shape does not depend on how many
    rows are cut, so the second mesh's odd rows are the cut made halfway between the first's."""
    real, kept = cloth._blocky, []

    def once(mesh, sight):
        found = real(mesh, sight)
        if not any(found) and not kept:
            kept.append(mesh)
            return [True]
        return found

    cloth._blocky = once
    try:
        finer = _curtain(**kw)
    finally:
        cloth._blocky = real
    return kept[0], finer


@pytest.mark.parametrize("folds", FOLDS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_cloth_keeps_its_width_at_every_height(folds, seed):
    """Each row's middle line, and the straight blend halfway between two rows as the mesh
    draws it, is `cloth_width` long, to 0.1 %."""
    middle = _middle(_curtain(seed, folds=folds))
    assert len(middle) > 1
    for line in (middle, (middle[:-1] + middle[1:]) / 2.0):
        length = np.linalg.norm(np.diff(line, axis=1), axis=2).sum(axis=1)
        assert np.allclose(length, CURTAIN["cloth_width"], rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("folds", FOLDS)
def test_the_blend_between_two_rows_lies_within_the_eye_s_limit_of_the_cut(folds):
    """Halfway between two rows, each face's straight blend lies within `sight.gap` of the cut
    made at that height."""
    mesh, finer = _twice(folds=folds)
    for coarse, fine in zip(_faces(mesh)[:2], _faces(finer)[:2], strict=True):
        p, q = mesh.verts[coarse], finer.verts[fine]
        assert len(q) == 2 * len(p) - 1
        assert np.linalg.norm((p[:-1] + p[1:]) / 2.0 - q[1::2], axis=-1).max() <= SIGHT.gap


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_cloth_is_gathered_to_its_width_at_the_top_and_at_the_hem(seed):
    """The middle line runs from -g / 2 to g / 2 across, g the gathered width at the hem and at
    the top."""
    middle = _middle(_curtain(seed))
    for row, gathered in ((0, CURTAIN["gathered_hem"]), (-1, CURTAIN["gathered_top"])):
        assert middle[row, [0, -1], 0] == pytest.approx([-gathered / 2.0, gathered / 2.0],
                                                        rel=0.0, abs=1e-12)


def test_hung_cloth_uvs_are_real_metres():
    """On each face u is the run along each row and v the run up each thread: a row edge's u step
    and a thread edge's v step are each its length. The hem, the top and the side edges are flat
    and laid as they lie, exact on every edge."""
    mesh = _curtain()
    front, rear, uv = _faces(mesh)
    for grid in (front, rear):
        p, laid = mesh.verts[grid], np.array([[uv[i] for i in row] for row in grid])
        assert np.allclose(np.abs(np.diff(laid[..., 0], axis=1)),
                           np.linalg.norm(np.diff(p, axis=1), axis=2), rtol=0.0, atol=1e-12)
        assert np.allclose(np.diff(laid[..., 1], axis=0),
                           np.linalg.norm(np.diff(p, axis=0), axis=2), rtol=0.0, atol=1e-12)
    steps, real = _band_edges(mesh)
    assert np.allclose(np.linalg.norm(steps, axis=1), real, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("kw", [
    {}, {"gathered_top": 0.32},             # the test panel, and its top bunched to 0.32 m
    {"thick": 0.0003},                      # a voile sheer
    {"folds": 30, "thick": 0.0005}])        # a cotton sheer in pencil pleats
def test_it_is_one_closed_shell_and_does_not_cross_itself(kw):
    """The front and the rear face, a thickness apart, do not cross. In 8 folds some wall leans
    back past upright over its trough (the middle line steps back in x), at the test sizes and at
    0.32 m, a little over the least that fits."""
    mesh = _curtain(**kw)
    _closed_shell(mesh)
    assert set(mesh.regions) == {"face", "band"}
    assert len(geom.self_crossings(mesh.tris())) == 0
    if kw.get("folds", CURTAIN["folds"]) == CURTAIN["folds"]:
        assert (np.diff(_middle(mesh)[..., 0], axis=1) < 0.0).any()


def test_one_seed_gives_one_curtain():
    one = _curtain(1)
    assert np.array_equal(one.verts, _curtain(1).verts)
    other = _curtain(2)
    assert one.verts.shape != other.verts.shape or not np.array_equal(one.verts, other.verts)


def _refused(**kw) -> str:
    with pytest.raises(ManifestError) as refused:
        _curtain(**kw)
    return str(refused.value)


@pytest.mark.parametrize(("kw", "said"), [
    # the panel drawn back and bunched into 20 cm at the rod: two walls would touch
    ({"gathered_top": 0.20}, ["at the top, gathered to 0.2000, it has two walls"]),
    # bunched into 20 cm at the rod and at the hem: both ends are named
    ({"gathered_top": 0.20, "gathered_hem": 0.20},
     ["at the hem, gathered to 0.2000, it has two walls", "at the top, gathered to 0.2000"]),
    # a quilted thermal panel about 3 cm through, hung a little narrower at the hem: its bends
    # would be tighter than half its thickness
    ({"thick": 0.03, "gathered_hem": 0.75}, ["at the hem, gathered to 0.7500, it bends at"]),
    # the same, seed 2: both ends are too tight, and a row between is tighter than both
    ({"thick": 0.03, "gathered_hem": 0.75, "seed": 2},
     ["at the hem, gathered to 0.7500, it bends", "at the top, gathered to 0.6850, it bends"])])
def test_folds_too_tight_to_fit_are_refused(kw, said):
    """Refused, naming each end whose faces would cross and why, and the least gathered widths at
    both ends that fit; at those widths the same cloth builds."""
    message = _refused(**kw)
    assert f"under thick {kw.get('thick', CURTAIN['thick'])}" in message
    assert all(part in message for part in said)
    top, hem = re.search(r"fit are ([\d.]+) at the top and ([\d.]+) at the hem", message).groups()
    _curtain(**{**kw, "gathered_top": float(top), "gathered_hem": float(hem)})


def test_folds_that_fit_at_no_gathered_width_are_refused():
    """A quilted blanket 12 mm through, hung in 30 folds: its faces cross at every width short of
    a fold laid flat, and it says so."""
    message = _refused(folds=30, thick=0.012)
    assert "No gathered width fits" in message
    assert "Use fewer folds or a thinner cloth." in message


def test_a_fold_close_to_lying_flat_is_refused_by_name():
    """The panel gathered only 1.5 times at the rod and falling open to 1.0667 m at the hem, a
    hair under the 1.0668 m at which one of its folds lies flat: that fold's depth changes too
    fast down the drop for straight rows to follow. The fitting rounds end, and the refusal names
    the fold and the end, and what to change."""
    message = _refused(gathered_top=1.37 / 1.5, gathered_hem=1.37 / 1.5 * 1.1679)
    assert re.search(r"fold \d+ of 8 lies almost flat at the hem, gathered to 1\.0667 where it "
                     r"lies flat at 1\.0668", message)
    assert "Gather the cloth more there, or change the seed." in message


@pytest.mark.parametrize(("kw", "named"), [
    ({"thick": 0.0}, "thick 0.0"), ({"folds": 0}, "folds 0"),
    ({"gathered_hem": 1.37}, ("at height 0.0000, gathered to 1.3700, a fold of .* No fold "
                              "hangs flat while the gathered width is under 1.1665 at the top "
                              "and 1.0667 at the hem"))])
def test_a_hung_cloth_refusal_names_the_value_that_failed(kw, named):
    with pytest.raises(ManifestError, match=f"hung_cloth: {named}"):
        _curtain(**kw)
