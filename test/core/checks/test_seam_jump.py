"""Check seam-jump: light does not step across a lightmap seam beyond what the bend explains.

Item: `seam <part> jump`. The scenes are `bake_scenes.seamed`, a flat surface cut into one island
per triangle with a picture made from a light field that is continuous in the world, and
`bake_scenes.bent_strip`, four flat facets round an arc, each its own island, lit by Lambert's law,
and `bake_scenes.profile_part`, a profile (a bevel, an arc, a flat run) cut into two islands.
"""

import dataclasses
import weakref

import numpy as np
import pytest

from model_kit.core import gate, islands, lamp_light, memo
from model_kit.core.bake_data import no_light_map
from model_kit.core.checks import seam_jump
from model_kit.core.checks.seam_jump import SeamJump
from model_kit.core.metagate import Unmeasured, run_gate

from ..scenes import make_ctx as reach_ctx
from . import assembly_scenes, manifest_scenes
from .bake_scenes import (
    BRASS,
    CELL,
    GLASS,
    MARGIN,
    MATT,
    NEAR_MISSES,
    SEAM_SCENES,
    SIZE,
    STRIP_SKY,
    _bake,
    _islands_part,
    arc_profile,
    bent_strip,
    beside,
    finished,
    light,
    measured,
    one_placement,
    profile_part,
    seamed,
    straight_profile,
    strip_facets,
)
from .piece_scenes import make_ctx as piece_ctx
from .piece_scenes import post_on_base, tried_and_caught

CHECK = SeamJump()
ITEMS = {"slab": "seam slab/body jump", "shelf": "seam shelf/body jump",
         "strip": "seam strip/body jump"}
STEPPED = {"slab": lambda: seamed(1, "slab", step=0.3), "shelf": lambda: seamed(2, "shelf", step=0.3),
           "strip": lambda: bent_strip(step=0.5)}


def test_registered_before_coverage_and_cites_its_principle():
    assert gate.CHECKS["seam-jump"] is SeamJump
    assert list(gate.CHECKS)[-1] == "coverage"
    assert CHECK.principle.endswith(".") and ". " not in CHECK.principle
    assert "Lambert" in CHECK.source


@pytest.mark.parametrize("name", SEAM_SCENES)
def test_smooth_seam_quiet(name):
    """The light is continuous in 3D across every flat seam, and steps at each bend of the strip
    only as Lambert's law says: no finding, and the run passes."""
    ctx = SEAM_SCENES[name]()
    assert CHECK.run(ctx) == []
    assert run_gate([SeamJump()], ctx, None).status == "passed"


@pytest.mark.parametrize("name", SEAM_SCENES)
def test_seam_jump_found(name):
    found = CHECK.run(STEPPED[name]())
    assert [f.item for f in found] == [ITEMS[name]]
    assert found[0].check == "seam-jump" and "lamp" in found[0].detail


def test_the_strip_steps_at_every_bend_and_is_judged_there():
    """Every seam of the strip is at a bend (no two facets share a normal), the light really
    steps there, and every seam is read: the bend allowance, not a skip, keeps the run quiet."""
    ctx = bent_strip(grain=False)
    reads = seam_jump._reads(ctx.bake, "strip/body")
    assert len(reads.seams) == 3 and (reads.bends > 0.1).all() and reads.read.all()
    sides = seam_jump._sides(ctx.bake.layers["lamp"].pixels, reads)
    steps = seam_jump._steps(sides)
    assert (steps > 1e-3).all()  # Lambert's step at each bend
    assert (steps <= seam_jump._allowances(sides, reads.bends)).all()


def test_normal_noise_is_the_float32_step_over_the_shortest_corner_gap():
    """A right triangle with 0.2 mm legs, 0.6 m out: k = 3 corners, e = sqrt(3) / 2 x 2^-23 x 0.6,
    over L = 0.2 mm. A quad's diagonal counts as a corner gap; a face with one point has no
    direction and an unbounded noise."""
    tri = np.array([[[0.6, 0.0, 0.0], [0.6002, 0.0, 0.0], [0.6, 0.0002, 0.0]]])
    want = 3 * np.sqrt(3) / 2 * 2.0 ** -23 * 0.6002 / 0.0002
    assert islands.normal_noise(tri) == pytest.approx([want])
    rhombus = np.array([[[0, 0, 0], [1, 0, 0], [1.5, 0.1, 0], [0.5, 0.1, 0]]], float)
    short_diag = np.hypot(0.5, 0.1)  # shorter than the unit sides
    assert islands.normal_noise(rhombus) == pytest.approx(
        [4 * np.sqrt(3) / 2 * 2.0 ** -23 * 1.5 / short_diag])
    assert islands.normal_noise(np.zeros((1, 3, 3))) == [np.inf]


def unit(v) -> np.ndarray:
    return np.asarray(v, float) / np.linalg.norm(v)


def test_a_real_crease_beside_a_sliver_is_not_joined():
    """A fan triangle of three corners in a row 5 mm apart (a cut polygon's, no area to speak of)
    on a crease, beside a fat face at 90 degrees to it, 0.8 m out in float32, each its own island,
    lit by a sun along the thin face's normal (Lambert's law): the light steps by the sun's whole
    strength across the crease, and the bend explains it. The thin face's bound stays far under
    the crease, so the seam keeps its bend and is no finding."""
    a = unit([1.0, 0.3, 0.2])  # the crease line
    side_a = unit(np.cross(a, [0.0, 1.0, 0.0]))
    side_b = unit(np.cross(a, side_a))  # 90 degrees from side_a about the crease
    c = 0.8 * unit([0.4, 0.7, 0.3])
    thin = [c, c + 0.005 * a, c + 0.010 * a]
    fat = [c + 0.005 * a, c, c + 0.006 * side_b]  # across the thin face's first edge
    pos = np.array([thin, fat]).astype(np.float32).astype(np.float64)
    n_a, n_b = unit(np.cross(a, side_a)), unit(np.cross(a, side_b))

    def exported(n):
        r = np.round(n, islands.NORMAL_DIGITS)
        return r / np.linalg.norm(r)

    normals = np.array([np.tile(exported(n_a), (3, 1)), np.tile(exported(n_b), (3, 1))])
    sun, sky = np.array([0.5, 0.4, 0.3]), np.array([0.05, 0.05, 0.05])
    value = [sun * max(0.0, n @ n_a) + sky for n in (n_a, n_b)]
    ctx = _islands_part("fan", pos, normals,
                        lambda i, at: np.broadcast_to(value[i], at.shape[:-1] + (3,)).copy(),
                        grain=False)
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(
        ctx.bake, stored={"fan/body": pos.astype(np.float32)}))
    reads = seam_jump._reads(ctx.bake, "fan/body")
    assert len(reads.seams) == 1
    assert reads.bends[0] >= 1.0 and not reads.need_read[0]
    assert list(CHECK.run(ctx)) == []


# The swatch bar's cap ear (`board/panel_Velvet`): two sides of 6.096 mm, an altitude of
# 0.2815 mm over its 12.18 mm chord, about 1.35 m from its mesh's origin. The second piece's sliver
# is an ear of a round plaque's 128-sided rim, three rim corners in a row, whose radius gives it
# the same altitude: R = height / (1 - cos(2 pi / 128)), sides 2 R sin(pi / 128).
EAR_SIDE, EAR_HEIGHT = 6.096e-3, 0.2815e-3
PLAQUE_SIDES = 128
PLAQUE_RADIUS = EAR_HEIGHT / (1 - np.cos(2 * np.pi / PLAQUE_SIDES))


def plane_frame(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, u, v) a unit normal and two unit directions spanning its plane, u x v = n."""
    n = unit(normal)
    u = unit(np.cross([0.3, 1.0, 0.0], n))
    return n, u, np.cross(n, u)


def ear(side: float = EAR_SIDE, height: float = EAR_HEIGHT) -> list[tuple[float, float]]:
    """A sliver's corners in its plane: two sides of `side` over a chord, `height` high,
    counter-clockwise."""
    half = np.sqrt(side ** 2 - height ** 2)
    return [(-half, 0.0), (half, 0.0), (0.0, height)]


@pytest.mark.parametrize("piece", ["swatch_cap", "plaque"])
def test_a_step_beside_a_sliver_is_still_caught(piece):
    """Guards the check's rule beside a sliver. A sliver and the fat triangle across its chord,
    each its own island, far from the origin on a plane turned off every axis, with float32
    corners: a planted step of light on the fat side is a finding, and without the step the seam
    is quiet. A sliver's bound (`normal_noise`) can only call its seam flatter, so this stays
    green for any bound; it turns red when a change stops reading a seam beside a sliver or
    widens its line past the step (for one, a line that grows with the sliver's bound)."""
    if piece == "swatch_cap":
        (n, u, v), out = plane_frame([1.0, 0.1, 0.05]), 1.35
        points = ear()
    else:
        (n, u, v), out = plane_frame([0.1, 0.3, 1.0]), 0.9
        points = ear(2 * PLAQUE_RADIUS * np.sin(np.pi / PLAQUE_SIDES))
    centre = out * n
    sliver = [centre + a * u + b * v for a, b in points]
    fat = [sliver[1], sliver[0], centre - 0.006 * v]  # across the chord, the other way round
    pos = np.array([sliver, fat]).astype(np.float32).astype(np.float64)
    normals = np.tile(n, (2, 3, 1))
    for step, found in ((0.0, []), (0.3, [f"seam {piece}/body jump"])):
        ctx = _islands_part(piece, pos, normals, lambda i, at, s=step: light(at) + (s if i else 0))
        ctx = dataclasses.replace(ctx, bake=dataclasses.replace(
            ctx.bake, stored={f"{piece}/body": pos.astype(np.float32)}))
        seams = seam_jump._reads(ctx.bake, f"{piece}/body")
        assert len(seams.seams) == 1 and seams.read.all()
        assert [f.item for f in CHECK.run(ctx)] == found


def test_float32_facets_of_one_plane_are_one_surface():
    """Tiny cells of one tilted plane, 0.8 m from the origin, held in float32 as Blender and the
    .glb hold them: their face normals scatter by float32 noise past the exporter's rounding
    alone, and every pair is one surface once each face's float32 tilt is counted. A real bend of
    1e-2 between neighbours is not."""
    n = np.array([0.2, 0.15, 1.0]) / np.linalg.norm([0.2, 0.15, 1.0])
    u = np.cross([0.3, 1.0, 0.0], n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    step, cells = 2e-4, 30
    grid = np.array([[[0.6, 0.4, 0.3] + (i - cells / 2) * step * u + (j - cells / 2) * step * v
                      for j in range(cells + 1)] for i in range(cells + 1)]).astype(np.float32)
    tris = np.array([(grid[i, j], grid[i + 1, j], grid[i + 1, j + 1])
                     for i in range(cells) for j in range(cells)])
    face = np.cross((tris[:, 1] - tris[:, 0]).astype(np.float64),
                    (tris[:, 2] - tris[:, 0]).astype(np.float64))
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    exported = np.round(face, islands.NORMAL_DIGITS)
    exported /= np.linalg.norm(exported, axis=1, keepdims=True)
    noise = islands.normal_noise(tris)
    pairs = [(a, a + 1) for a in range(len(tris) - 1)]
    assert not all(islands.same_normal(exported[a], exported[b]) for a, b in pairs)
    assert all(islands.same_normal(exported[a], exported[b], noise[a], noise[b])
               for a, b in pairs)
    bent = exported[1] + 1e-2 * u
    assert not islands.same_normal(exported[0], bent / np.linalg.norm(bent), noise[0], noise[1])


def test_a_step_under_the_noise_is_quiet():
    """A step well inside the threshold is the bake's own noise."""
    assert CHECK.run(seamed(1, "slab", step=0.01)) == []


def test_a_steep_continuous_gradient_is_quiet():
    """The light is continuous across the seam but climbs 3 x noise per shipped texel (the steepest
    density still calls converged: its loss is 3/4 of the noise), and every texel carries Gaussian
    noise of the recorded level. Reading each side half a texel inside its own triangle would see
    a step of one texel's climb; extrapolating each side to the edge sees none."""
    noise = 0.02
    per_unit = 3 * noise * (CELL - 2 * MARGIN)  # texels per world unit
    across = np.array([1.0, -1.0]) / np.sqrt(2)  # across the slab's diagonal seam

    def field(pos):
        s = 0.5 + per_unit * (pos[..., 0] * across[0] + pos[..., 1] * across[1])
        return np.stack([s, s, s], axis=-1)
    ctx = seamed(1, "slab", noise=noise, field=field)
    assert CHECK.run(ctx) == []
    assert run_gate([SeamJump()], ctx, None).status == "passed"


def out_of_the_dark(pos, climb: float = 0.05, side: float = 1.0, edge: float = 0.0):
    """Light that is 0 on one side of the slab's diagonal seam (and of the shelf's first cell's)
    and climbs from `edge` with the square of the distance on the other (`side` picks which), up
    to a level that then holds. With `edge` 0 it is continuous everywhere, and 0 at the seam."""
    across = side * np.array([1.0, -1.0]) / np.sqrt(2)
    s = pos[..., 0] * across[0] + pos[..., 1] * across[1]
    texels_off = np.maximum(0.0, s) * (CELL - 2 * MARGIN)
    v = np.where(s > 0.0, edge + climb * np.minimum(texels_off, 4.0) ** 2, 0.0)
    return np.stack([v, v, v], axis=-1)


@pytest.mark.parametrize("n, name", [(1, "slab"), (2, "shelf")])
def test_light_climbing_out_of_a_dark_seam_is_quiet(n, name):
    """Light is never negative. The straight line through the two reads of a side whose light
    climbs ever faster passes below 0 at the seam, here by more than the whole threshold; held
    at 0 it meets the dark side."""
    ctx = seamed(n, name, field=out_of_the_dark, grain=False, noise=0.002, error=0.002)
    reads = seam_jump._reads(ctx.bake, f"{name}/body")
    pixels = ctx.bake.layers["lamp"].pixels
    near, far = (seam_jump._bilinear(pixels, reads.points[:, :, k][reads.read].reshape(-1, 2))
                 for k in (0, 1))
    assert (2.0 * near - far).min() < -seam_jump._threshold(ctx.bake, "lamp", name)
    assert CHECK.run(ctx) == []


@pytest.mark.parametrize("n, name", [(1, "slab"), (2, "shelf")])
def test_a_step_beside_light_climbing_out_of_the_dark_is_found(n, name):
    """The same light with a real step of 0.1 on the dark side's islands is found."""
    ctx = seamed(n, name, step=0.1, field=out_of_the_dark, grain=False, noise=0.002, error=0.002)
    assert [f.item for f in CHECK.run(ctx)] == [ITEMS[name]]


@pytest.mark.parametrize("side", [1.0, -1.0])
@pytest.mark.parametrize("n, name", [(1, "slab"), (2, "shelf")])
def test_the_plant_is_caught_where_a_side_reads_below_zero(n, name, side):
    """The light climbs 4 times as fast, so a side's line falls far below 0. The planted step is
    raised by that depth first, so the hold does not swallow it: the check is never blind."""
    ctx = seamed(n, name, grain=False, noise=0.002, error=0.002,
                 field=lambda pos: out_of_the_dark(pos, climb=0.2, side=side))
    run_gate([SeamJump()], ctx, None)  # raises BlindCheck when the plant is missed


@pytest.mark.parametrize("n, name", [(1, "slab"), (2, "shelf")])
def test_a_black_island_beside_steeply_climbing_light_is_not_passed(n, name):
    """One side is black and the other holds 0.05 at the seam, 4 times the threshold, and climbs
    so steeply that its line falls below 0. The read cannot tell 0.05 from 0 there, so the seam
    is unmeasured and the run is partial, never a pass."""
    ctx = seamed(n, name, grain=False, noise=0.002, error=0.002,
                 field=lambda pos: out_of_the_dark(pos, climb=0.2, edge=0.05))
    lines = [ln for ln in CHECK.coverage(ctx) if "cannot be judged" in ln]
    assert len(lines) == 1 and isinstance(lines[0], Unmeasured)
    assert run_gate([SeamJump()], ctx, None).status == "partial"


def flat_light(level: float):
    """A light field of one level everywhere, per channel."""
    return lambda pos: np.full((*pos.shape[:-1], 3), level)


def test_a_step_the_bend_explains_is_quiet_and_a_larger_one_is_found():
    """The odd triangles tilt to (0, 0.6, 0.8): bend |(0, 0, 1) - (0, 0.6, 0.8)| = 0.632. The
    light is 0.5 on the even side and 0.5 + step on the odd, with no grain. The line is
    3 sigma (0.0095 at noise and error 0.002) plus 0.632 x max(0.5, 0.5 + step): a step of 0.3
    is under its line of 0.515 and quiet; with the even side at 0.1 and a step of 1.0 the line
    is 0.705, and the step is found."""
    kw = {"hard": True, "grain": False, "noise": 0.002, "error": 0.002}
    assert CHECK.run(seamed(2, "shelf", step=0.3, field=flat_light(0.5), **kw)) == []
    found = CHECK.run(seamed(2, "shelf", step=1.0, field=flat_light(0.1), **kw))
    assert [f.item for f in found] == [ITEMS["shelf"]] and "bend 0.632" in found[0].detail


def test_a_flat_seam_gets_no_allowance():
    """The same step of 0.3 on the flat shelf (bend 0) is found: the allowance is the bend's."""
    kw = {"grain": False, "noise": 0.002, "error": 0.002}
    assert [f.item for f in CHECK.run(seamed(2, "shelf", step=0.3, field=flat_light(0.5), **kw))
            ] == [ITEMS["shelf"]]


def test_a_corner_never_steps_past_its_allowance():
    """At a 90 degree corner (bend sqrt(2) = 1.41) the allowance is more than the brighter side,
    so no step of real (non-negative) light passes it: from 0 to 10 is quiet."""
    ctx = seamed(1, "slab", step=10.0, field=flat_light(0.0), grain=False, noise=0.002,
                 error=0.002)
    normals = ctx.bake.normals["slab/body"].copy()
    normals[1] = [1.0, 0.0, 0.0]
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(
        ctx.bake, normals={"slab/body": normals}))
    assert seam_jump._reads(ctx.bake, "slab/body").bends == pytest.approx([np.sqrt(2)])
    assert CHECK.run(ctx) == []


def test_normals_one_rounding_apart_are_one_normal():
    """The exporter rounds each component to 4 decimals and normalises: two exported normals of
    one true normal differ by up to sqrt(3) x 1e-4. A true normal is rounded once, then the same
    normal nudged across each component's rounding boundary: the pair is one normal. A pair two
    rounding units apart is not: turned 4e-4 off, it stays more than sqrt(3) x 1e-4 away after
    both are rounded (each rounding moves a normal by at most sqrt(3) / 2 x 1e-4)."""
    true = np.array([0.30005, 0.40005, 0.0])
    true[2] = np.sqrt(1.0 - true[0] ** 2 - true[1] ** 2)

    def exported(n):
        r = np.round(n, islands.NORMAL_DIGITS)
        return r / np.linalg.norm(r)
    a = exported(true - 1e-9)
    b = exported(true + 1e-9)
    assert not np.array_equal(a, b)  # the rounding split them
    assert islands.same_normal(a, b)
    across = np.cross(true, [0.0, 0.0, 1.0])
    turned = true + 4e-4 * across / np.linalg.norm(across)
    assert not islands.same_normal(exported(true), exported(turned / np.linalg.norm(turned)))


def test_unseen_seam_skipped():
    """The second triangle is collapsed (no lightmap): its edges are not sampled, however far its
    texels are from the first's."""
    assert CHECK.run(seamed(1, "slab", step=0.3, collapse_second=True)) == []


def test_only_limits_the_parts():
    ctx = seamed(1, "slab", step=0.3)
    assert [f.item for f in CHECK.run(ctx, only=["seam slab/body jump"])] == [
        "seam slab/body jump"]
    assert CHECK.run(ctx, only=["seam other/body jump"]) == []


def test_the_threshold_is_three_sigma_of_the_extrapolated_noise_and_the_error():
    """A step of 2.5 sigma passes, one of 3.5 sigma fails. Per shipped texel the noise is
    ns = noise / 2; each side's edge value is `2 a - b`, so its noise is sqrt(5) x ns; each side
    also carries the recorded resolution error e. Both sides are one placement, so sigma is
    sqrt(5 (ns^2 + ns^2) + e^2 + e^2). The step is in all three channels (the channel RMS), and
    the picture holds no grain, so only the threshold is measured."""
    noise, error = 0.04, 0.01
    ns = noise / 2
    sigma = np.sqrt(5 * 2 * ns ** 2 + 2 * error ** 2)
    kw = {"noise": noise, "error": error, "grain": False}
    assert CHECK.run(seamed(1, "slab", step=2.5 * sigma, **kw)) == []
    assert len(CHECK.run(seamed(1, "slab", step=3.5 * sigma, **kw))) == 1


def test_a_step_the_picture_cannot_resolve_is_quiet():
    """The bake's noise is tiny but its recorded resolution error is not: a step 10 x over the
    noise-only line, yet under 3 sigma with the error, is the picture's own resolution and is
    quiet (under-resolved light is lightmap-density's finding); a step over the full line is
    found. Line: 3 x sqrt(5 x 2 x 0.001^2 + 2 x 0.05^2) = 0.212; noise-only: 0.0095."""
    kw = {"noise": 0.002, "error": 0.05, "grain": False}
    assert CHECK.run(seamed(1, "slab", step=0.1, **kw)) == []
    assert [f.item for f in CHECK.run(seamed(1, "slab", step=0.3, **kw))] == [ITEMS["slab"]]


@pytest.mark.parametrize("name", ["slab", "shelf"])
def test_a_half_black_margin_is_not_read(name):
    """The islands sit off the texel grid (0.3, 0.6 px) and each one's margin is half black next
    to it and black beyond, as a plain 2 x 2 shrink of a 1-pixel fill leaves it; the light is
    continuous across every seam. The check reads only texels its side's island covers, so it is
    quiet even at a tight line (noise 0.002, no grain), and every seam is read. The reads at 1/2
    and 1 texel inside each triangle, whatever they touched, found a step on both scenes."""
    ctx = seamed({"slab": 1, "shelf": 2}[name], name, offset=(0.3, 0.6), rim=True, noise=0.002,
                 error=0.001, grain=False)
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == []
    assert run_gate([SeamJump()], ctx, None).status == "passed"


def test_a_layer_with_no_picture_is_unmeasured():
    """bake-files reports the missing picture; seam-jump adds no finding, and says that it read
    nothing there."""
    ctx = seamed(1, "slab", step=0.3)
    layer = dataclasses.replace(ctx.bake.layers["lamp"], pixels=None)
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": layer}))
    (line,) = CHECK.coverage(ctx)
    assert CHECK.run(ctx) == [] and isinstance(line, Unmeasured) and "'lamp'" in line


def test_a_placement_with_no_noise_record_is_skipped():
    ctx = seamed(1, "slab", step=0.3)
    layer = dataclasses.replace(ctx.bake.layers["lamp"], noise={})
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": layer}))
    assert CHECK.run(ctx) == []


def test_picture_rows_run_with_v_from_the_top():
    """A texel lit in the picture is the one under the UV of the face you lit: row = v * size,
    column = u * size, no flip."""
    pixels = np.zeros((SIZE, SIZE, 3), np.float32)
    pixels[10, 3] = 1.0  # row 10 (v = 10.5 / SIZE), column 3 (u = 3.5 / SIZE)
    at = np.array([3.5, 10.5])  # (u, v) * size
    assert np.allclose(seam_jump._bilinear(pixels, at[None, :]), [[1.0, 1.0, 1.0]])
    assert np.allclose(seam_jump._bilinear(pixels, at[None, ::-1]), [[0.0, 0.0, 0.0]])


def test_bilinear_blends_and_clamps():
    pixels = np.zeros((4, 4, 3), np.float32)
    pixels[1, 1] = 1.0
    assert np.allclose(seam_jump._bilinear(pixels, np.array([[2.0, 2.0]])), 0.25)
    assert np.allclose(seam_jump._bilinear(pixels, np.array([[-5.0, 99.0]])), 0.0)


@pytest.mark.parametrize("name", SEAM_SCENES)
def test_the_plants_are_caught(name):
    assert tried_and_caught(SeamJump(), SEAM_SCENES[name]()) == [ITEMS[name]]
    assert run_gate([SeamJump()], SEAM_SCENES[name](), None).status == "passed"


def test_a_bake_with_no_seam_has_one_not_applicable_unit():
    ctx = seamed(1, "slab")
    uv = {"slab/body": ctx.bake.uv["slab/body"].copy()}
    uv["slab/body"][1] = uv["slab/body"][0][[0, 2, 1]]  # one island: the shared edge keeps its UV
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, uv=uv))
    units = CHECK.plants(ctx)
    assert [u.item for u in units] == ["seam jump"] and units[0].not_applicable
    verdict = run_gate([SeamJump()], ctx, None)
    assert verdict.status == "passed" and any("not applicable" in c for c in verdict.coverage)


def sliver(ctx):
    """Triangle two shrunk to 0.4 px across: it holds no texel centre. The picture around it is
    one uniform light, so the real run is quiet."""
    pix = ctx.bake.layers["lamp"].pixels.copy()
    pix[38:43, 38:43] = 0.3
    uv = ctx.bake.uv["slab/body"].copy() * SIZE
    c = np.array([40.1, 40.1])
    uv[1] = np.array([c, c + [0.4, 0.4], c + [0.0, 0.4]])
    layer = dataclasses.replace(ctx.bake.layers["lamp"], pixels=pix)
    bake = dataclasses.replace(ctx.bake, layers={"lamp": layer}, uv={"slab/body": uv / SIZE})
    return dataclasses.replace(ctx, bake=bake)


def test_a_side_too_thin_to_read_is_unmeasured():
    """Triangle two is its own island and 0.4 px across: it covers no texel, so it holds no read
    with all 4 taps inside it, at any depth. The seam cannot be read: no finding, even with a large
    step, and one Unmeasured coverage line naming the part, so the run is partial. With no seam to
    plant on, the plant is not applicable, and the gate raises no BlindCheck."""
    ctx = sliver(seamed(1, "slab", grain=False, field=lambda pos: np.full(pos.shape, 0.3)))
    pix = ctx.bake.layers["lamp"].pixels.copy()
    pix[38:43, 38:43] = 0.9  # the sliver's texels: a step no read can see
    layer = dataclasses.replace(ctx.bake.layers["lamp"], pixels=pix)
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": layer}))
    assert CHECK.run(ctx) == []
    lines = CHECK.coverage(ctx)
    assert len(lines) == 1 and isinstance(lines[0], Unmeasured)
    assert "slab/body" in lines[0] and "1 of 1 seam edges" in lines[0]
    units = CHECK.plants(ctx)
    assert [u.item for u in units] == ["seam jump"] and units[0].not_applicable
    assert run_gate([SeamJump()], ctx, None).status == "partial"


def test_an_unreadable_corner_seam_is_not_unmeasured():
    """The same sliver, but at a 90 degree corner (bend 1.41): no light could step past its
    allowance, so no read is needed and no coverage line is written."""
    ctx = sliver(seamed(1, "slab", grain=False, field=lambda pos: np.full(pos.shape, 0.3)))
    normals = ctx.bake.normals["slab/body"].copy()
    normals[1] = [1.0, 0.0, 0.0]
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(
        ctx.bake, normals={"slab/body": normals}))
    reads = seam_jump._reads(ctx.bake, "slab/body")
    assert not reads.read.any() and not reads.need_read.any()
    assert CHECK.coverage(ctx) == []


def test_a_side_read_through_its_own_island_is_measured():
    """Triangle two is a sliver, but it shares its island with a wide triangle beyond it (the UV
    runs on across their shared edge): reads that leave the sliver land on the same surface, so
    the seam is read and a step is found."""
    ctx = seamed(1, "slab", step=0.3, grain=False)
    bake = ctx.bake
    uv = bake.uv["slab/body"] * SIZE
    a, b = uv[1, 0], uv[1, 1]  # the seam edge on side two: (32, 2) to (58, 2)
    sliver_tip = (a + b) / 2 + [0.0, 0.4]
    uv[1] = [a, b, sliver_tip]
    # a wide triangle on the sliver's far edge (b to the tip), in the same island
    pos = bake.positions["slab/body"]
    beyond_pos = np.array([pos[1, 1], pos[1, 2], pos[1, 2] + [0.0, 1.0, 0.0]])
    beyond_uv = np.array([b, sliver_tip, sliver_tip + [0.0, 20.0]])
    bake = dataclasses.replace(
        bake, uv={"slab/body": np.concatenate([uv, beyond_uv[None]]) / SIZE},
        positions={"slab/body": np.concatenate([pos, beyond_pos[None]])},
        normals={"slab/body": np.tile([0.0, 0.0, 1.0], (3, 3, 1))})
    ctx = dataclasses.replace(ctx, bake=bake)
    assert CHECK.coverage(ctx) == []
    assert [f.item for f in CHECK.run(ctx)] == [ITEMS["slab"]]


def test_plants_are_built_from_the_picture_alone(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a plant called the check's own core")
    monkeypatch.setattr(seam_jump, "_jumps", refuse)
    assert len(SeamJump().plants(seamed(1, "slab"))) == 1


def test_a_layer_of_other_size_is_skipped_here():
    """bake-files reports a picture that is not size x size; seam-jump adds nothing."""
    ctx = seamed(1, "slab", step=0.3)
    one = ctx.bake.layers["lamp"]
    layer = dataclasses.replace(one, pixels=one.pixels[:-1, :-1])
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers={"lamp": layer}))
    assert CHECK.run(ctx) == []


@pytest.mark.parametrize("make", [reach_ctx, assembly_scenes.make_ctx, manifest_scenes.make_ctx,
                                  lambda: piece_ctx(post_on_base())])
def test_no_stage_quiet(make):
    ctx = make()
    assert ctx.bake is None
    assert CHECK.run(ctx) == [] and CHECK.plants(ctx) == [] and CHECK.coverage(ctx) == []
    verdict = run_gate([SeamJump()], ctx, None)
    assert verdict.status == "passed" and verdict.coverage == []


# --- the bend as the picture sees it: a cut inside a bevel the picture cannot draw --------------

def narrow_bevel(**kw):
    """A front face and a side face 90 degrees apart, joined by a 2 mm smooth bevel of three
    facets (a texel is 40 mm), cut inside the bevel at its 30 degree vertex. Light along the front
    face's normal: the front face is lit and the side face dark."""
    return profile_part("bev", arc_profile(0.002, 3, lead=1.0), 2, **kw)


def wide_bevel(**kw):
    """The same part with a 0.6 m bevel (many texels wide): the picture draws it."""
    return profile_part("bev", arc_profile(0.6, 3, lead=0.4), 2, **kw)


def smooth_arc(**kw):
    """A smooth arc of six facets, 90 degrees round, cut at its middle vertex."""
    return profile_part("bev", arc_profile(1.0, 6), 3, **kw)


def cord(texels_round: float, wrong: float = 1.0):
    """A smooth closed cord, `texels_round` texels round, cut once along its length where the
    light falls square on it, so the two sides hold one light. `wrong` multiplies the light of
    side two's half of the island: a wrong side the surface itself cannot explain."""
    ctx = profile_part("cord", arc_profile(texels_round / (2.0 * np.pi * 25.0), 24, 360.0), 0)
    across = ctx.bake.uv["cord/body"][:, :, 0] * SIZE
    return lit_from(ctx, round((across.min() + across.max()) / 2.0), wrong)


def lit_from(ctx, column: int, factor: float):
    """The scene with its picture's light multiplied by `factor` from `column` rightwards."""
    one = ctx.bake.layers["lamp"]
    pixels = one.pixels.copy()
    pixels[:, column:] *= factor
    return dataclasses.replace(ctx, bake=dataclasses.replace(
        ctx.bake, layers={"lamp": dataclasses.replace(one, pixels=pixels)}))


def texel_bevel(texels: float, landing: float, wrong: float = 1.0):
    """Two faces joined by a smooth 90 degree bevel `texels` texels wide (a texel is 40 mm), cut at
    its middle, where the light falls square on it. `landing` slides the cut that many texels
    across the picture's grid, and `wrong` multiplies the light of island two."""
    lead = 0.4 + landing / 25.0
    ctx = profile_part("bev", arc_profile(texels / 25.0 / (np.pi / 2.0), 4, lead=lead), 3,
                       toward=(np.sqrt(0.5), 0.0, np.sqrt(0.5)))
    island_one_ends = MARGIN + 25.0 * lead + texels / 2.0
    return lit_from(ctx, int(island_one_ends) + MARGIN, wrong)


def coarse_lines(ctx) -> list[str]:
    return [line for line in CHECK.coverage(ctx)
            if isinstance(line, Unmeasured) and "too few texels" in line]


@pytest.mark.parametrize("make, part", [
    (lambda wrong: cord(3.5, wrong), "cord/body"),
    (lambda wrong: narrow_bevel(step=wrong - 1.0), "bev/body")])
def test_a_seam_the_picture_is_too_coarse_to_judge_makes_the_run_partial(make, part):
    """The surface runs smoothly through the cut (corner bend 0) and the picture turns by 1 or
    more between the reads, so even a grossly wrong side (the cord's lit three times too bright,
    2.0 added to the bevel's) is no finding. The check says that it did not judge it, and names
    the part and the count."""
    for wrong in (1.0, 3.0):
        ctx = make(wrong)
        reads = seam_jump._reads(ctx.bake, part)
        assert reads.read.all() and reads.seams[0].bend == 0.0 and reads.bends[0] >= 1.0
        assert CHECK.run(ctx) == []
        lines = coarse_lines(ctx)
        assert len(lines) == 1 and f"1 of 1 seam edges of {part}" in lines[0]
        assert run_gate([SeamJump()], ctx, None).status == "partial"


def test_a_cord_with_enough_texels_round_is_judged_and_prints_no_line():
    assert CHECK.run(cord(16.0)) == [] and CHECK.coverage(cord(16.0)) == []
    assert run_gate([SeamJump()], cord(16.0), None).status == "passed"
    assert [f.item for f in CHECK.run(cord(16.0, wrong=3.0))] == ["seam cord/body jump"]


# Four landings of the cut, a quarter texel apart, as the read depths in `INSETS` step.
CUT_LANDINGS = (0.125, 0.375, 0.625, 0.875)


@pytest.mark.parametrize("landing", CUT_LANDINGS)
def test_a_bevel_a_texel_and_a_quarter_wide_is_not_judged_and_says_so(landing):
    """Wide enough for the assembly rules' one texel, and still too coarse to judge: a side lit
    black or three times too bright is no finding, and the one line says why."""
    for wrong in (1.0, 0.0, 3.0):
        ctx = texel_bevel(1.25, landing, wrong)
        assert CHECK.run(ctx) == []
        lines = coarse_lines(ctx)
        assert len(lines) == 1 and "1 of 1 seam edges of bev/body" in lines[0]
        assert run_gate([SeamJump()], ctx, None).status == "partial"


@pytest.mark.parametrize("landing", CUT_LANDINGS)
def test_a_bevel_two_and_a_half_texels_wide_is_judged(landing):
    ctx = texel_bevel(2.5, landing)
    assert CHECK.run(ctx) == [] and CHECK.coverage(ctx) == []
    assert run_gate([SeamJump()], ctx, None).status == "passed"
    for wrong in (0.0, 3.0):
        found = CHECK.run(texel_bevel(2.5, landing, wrong))
        assert [f.item for f in found] == ["seam bev/body jump"]


def test_a_cut_inside_a_bevel_narrower_than_a_texel_is_no_finding():
    """The unwrap cuts inside a 2 mm bevel, so both sides of the cut share one vertex normal (the
    corner bend is 0). The light is read 0.5 to 3 texels away, on the front face and on the side
    face, whose normals are 90 degrees apart, and that light change is the corner's own. The bend
    taken from what is read is the normal's change between the two faces."""
    ctx = narrow_bevel()
    reads = seam_jump._reads(ctx.bake, "bev/body")
    assert reads.read.all() and reads.seams[0].bend == 0.0
    assert reads.bends[0] >= 1.0
    assert CHECK.run(ctx) == []


def test_a_cut_inside_a_wide_bevel_is_still_judged():
    """The same cut in a bevel many texels wide: the normal turns linearly into the cut on both
    sides, so the bend stays 0, the light is continuous and quiet, and a step planted on one island
    is found. The rule is no blanket excuse at a bevel."""
    reads = seam_jump._reads(wide_bevel().bake, "bev/body")
    assert reads.read.all() and reads.seams[0].bend == 0.0 and reads.bends[0] == 0.0
    assert CHECK.run(wide_bevel()) == []
    found = CHECK.run(wide_bevel(step=0.3))
    assert [f.item for f in found] == ["seam bev/body jump"] and "(bend 0)" in found[0].detail


def test_a_smooth_curve_keeps_its_bend_of_zero():
    """Six facets round a smooth arc, shared vertex normals, cut at the arc's middle: the normal
    runs linearly into the cut, so the bend is 0 as before and a planted step is found."""
    reads = seam_jump._reads(smooth_arc().bake, "bev/body")
    assert reads.read.all() and reads.seams[0].bend == 0.0 and reads.bends[0] == 0.0
    assert CHECK.run(smooth_arc()) == []
    found = CHECK.run(smooth_arc(step=0.3))
    assert [f.item for f in found] == ["seam bev/body jump"] and "(bend 0)" in found[0].detail


def test_an_unreadable_edge_whose_thin_side_turns_a_corner_is_too_coarse_not_unread():
    """Island two of the narrow bevel is 0.4 texel across, so its edge cannot be read. What the
    thin side holds is the side face: its normal is 90 degrees from the front face's at every
    depth, so the bend is 1 or more and no read would help: the line is the coarse picture's, once,
    and not the thin island's too."""
    ctx = narrow_bevel(per_m=(25.0, 0.4))
    reads = seam_jump._reads(ctx.bake, "bev/body")
    assert not reads.read.any() and reads.bends[0] >= 1.0 and not reads.need_read.any()
    assert CHECK.coverage(ctx) == coarse_lines(ctx) and len(coarse_lines(ctx)) == 1
    assert CHECK.run(ctx) == []


def test_an_unreadable_sliver_on_a_flat_face_is_still_unmeasured():
    """The same thin island on a flat run: the normal is the same on both sides at every depth, so
    the bend is 0 and the edge keeps its coverage line."""
    ctx = profile_part("flat", straight_profile(1.0, 2), 1, per_m=(25.0, 0.4))
    reads = seam_jump._reads(ctx.bake, "flat/body")
    assert not reads.read.any() and reads.bends[0] == 0.0 and reads.need_read.all()
    lines = CHECK.coverage(ctx)
    assert len(lines) == 1 and isinstance(lines[0], Unmeasured) and "1 of 1 seam edges" in lines[0]


def test_the_plant_lands_on_the_seam_whose_new_bend_is_under_one():
    """The narrow bevel (bend 1 or more once read) beside a flat-seam slab: the plant goes to the
    slab's seam, the only one under a bend of 1, and is caught; the run is quiet on both."""
    ctx = beside(narrow_bevel(), seamed(1, "slab", grain=False))
    assert CHECK.run(ctx) == []
    assert [u.item for u in CHECK.plants(ctx)] == ["seam slab/body jump"]
    assert tried_and_caught(CHECK, ctx) == ["seam slab/body jump"]
    assert run_gate([SeamJump()], ctx, None).status == "partial"  # the bevel is not judged


@pytest.mark.parametrize("make", [wide_bevel, smooth_arc])
def test_the_plant_is_caught_on_a_part_cut_inside_a_curve(make):
    assert tried_and_caught(CHECK, make()) == ["seam bev/body jump"]


def _band_reads(width: float, gx: float, gy: float) -> bool:
    """Whether the check reads the one seam of a band `width` texels wide whose seam edge starts
    at the fractions (gx, gy) of a texel. The band (island one, a quad) lies on the +y side of the
    edge; a big quad (island two) lies on the other side, so only the band limits the read."""
    x, y, length, other = 20.0 + gx, 20.0 + gy, 20.0, 20.0
    band = np.array([[(x, y), (x + length, y), (x + length, y + width)],
                     [(x, y), (x + length, y + width), (x, y + width)]])
    big = np.array([[(10.0, 40.0), (10.0 + other, 40.0), (10.0 + other, 40.0 + other)],
                    [(10.0, 40.0), (10.0 + other, 40.0 + other), (10.0, 40.0 + other)]])
    uv = np.concatenate([band, big]) / SIZE
    a, b = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)  # the seam edge, in the world
    c, d, p, q = (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (1.0, -1.0, 0.0), (0.0, -1.0, 0.0)
    pos = np.array([[a, b, c], [a, c, d], [a, b, p], [a, p, q]])
    bake = dataclasses.replace(_bake({"p/body": uv}), positions={"p/body": pos})
    reads = seam_jump._reads(bake, "p/body")
    return len(reads.seams) == 1 and bool(reads.read.all())


def test_strip_texels_reads_at_every_landing():
    """A straight band `strips.strip_texels()` wide is read by the check itself at each of the
    LANDINGS x LANDINGS landings of the seam edge; a band a quarter texel narrower is missed at
    one landing at least; and the width is 3 texels with today's INSETS."""
    from model_kit.core import strips

    wide = strips.strip_texels()
    quarter = islands.INSETS[1] - islands.INSETS[0]
    landings = [(i / islands.LANDINGS, j / islands.LANDINGS)
                for i in range(islands.LANDINGS) for j in range(islands.LANDINGS)]
    assert all(_band_reads(wide, gx, gy) for gx, gy in landings)
    assert not all(_band_reads(wide - quarter, gx, gy) for gx, gy in landings)
    assert wide == 3.0


def test_least_readable_width_is_2_96_texels():
    """The search, replayed through the check's own read points, gives 2.96 texels (the same at
    edges 0.5, 1, 3 and 25 texels long)."""
    assert islands.least_readable_width() == pytest.approx(2.96)


def _near_case(points: int):
    """A fan of 40 triangles on one island, with normals that vary, and `points` lightmap points
    spread over and beyond it (so some are inside a triangle and some are not)."""
    rng = np.random.default_rng(7)
    angle = np.linspace(0.0, 2.0 * np.pi, 41)
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1) * 30.0 + 32.0
    centre = np.full((40, 2), 32.0)
    tris_uv = np.stack([centre, ring[:-1], ring[1:]], axis=1)
    tris_nrm = rng.normal(size=(40, 3, 3))
    at = rng.uniform(-10.0, 74.0, size=(points, 2))
    return tris_uv, tris_nrm, at


def test_near_normals_in_chunks_equal_one_chunk_exactly(monkeypatch):
    """The points are worked in chunks to bound memory: the answer is the one a single chunk
    gives, bit for bit, on a case of several chunks."""
    tris_uv, tris_nrm, at = _near_case(3 * seam_jump.NEAR_CHUNK + 7)
    chunked = seam_jump._near_normals(tris_uv, tris_nrm, at)
    monkeypatch.setattr(seam_jump, "NEAR_CHUNK", len(at))
    whole = seam_jump._near_normals(tris_uv, tris_nrm, at)
    assert chunked.shape == whole.shape == (len(at), 3)
    assert np.array_equal(chunked, whole)


def test_near_normals_memory_is_bounded_by_the_chunk(monkeypatch):
    """The peak allocation of a many-chunk run is well under the peak of a one-chunk run."""
    import tracemalloc

    tris_uv, tris_nrm, at = _near_case(4 * seam_jump.NEAR_CHUNK)

    def peak() -> int:
        tracemalloc.start()
        seam_jump._near_normals(tris_uv, tris_nrm, at)
        _, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top

    chunked = peak()
    monkeypatch.setattr(seam_jump, "NEAR_CHUNK", len(at))
    assert chunked < peak() / 2


# --- a crease under a lamp the bake records: the lamp's own step is explained -------------------

CREASE = np.radians(38.0)  # the crease's angle: the rolled chair arm's
N_A = np.array([0.0, 1.0, 0.0])
N_B = np.array([np.sin(CREASE), np.cos(CREASE), 0.0])
MIDDLE = np.array([0.0, 0.0, 0.5])  # the seam's middle: the edge runs along z from 0 to 1
SKY = 0.02  # light from all round, the same on both sides (no step)
LAMP_NOISE = 0.0005


def toward(degrees_off_a: float) -> np.ndarray:
    """The unit direction in the crease's cross-section, `degrees_off_a` from side a's normal
    toward side b's."""
    t = np.radians(degrees_off_a)
    return np.array([np.sin(t), np.cos(t), 0.0])


def area_lamp(degrees_off_a: float, distance: float = 2.2, size=(1.0, 1.0),
              strength: float = 30.0) -> tuple[dict, dict]:
    """A square area lamp facing the seam's middle from `degrees_off_a` off side a: (its record
    as `bake.json` holds it, its `baked_lights` entry)."""
    w = toward(degrees_off_a)
    light = {"id": "key", "kind": "area", "position": list(MIDDLE + distance * w),
             "direction": list(-w), "size": list(size), "layer": "lamp", "glow": [],
             "scale": 1.0}
    return light, {"kind": "area", "color": [1.0, 1.0, 1.0], "strength": strength}


def lambert(light: dict, baked: dict, normal, seen=None) -> np.ndarray:
    """The lamp's light per channel on `normal` at the seam's middle, by the exact law summed over
    its pieces; `seen(dirs)` says which pieces reach the seam (all, by default)."""
    dirs, light_i = lamp_light.samples(light, baked, MIDDLE)
    keep = np.ones(len(dirs)) if seen is None else seen(dirs).astype(float)
    return (keep * np.maximum(0.0, dirs @ normal)) @ light_i


def crease(name: str, values, lamp=None, *, normal_b=N_B, noise: float = LAMP_NOISE,
           mode: str = "full", full_layers=(), grain: bool = False) -> object:
    """One part `<name>/body`: two flat triangles meeting along z at a crease (side a facing +y,
    side b `normal_b`), each its own island, each holding one light per channel (`values`). With
    `lamp`, the bake records it on layer `lamp`, as `bake.json` does. `grain` adds the picture's
    noise."""
    return with_lamp(_islands_part(name, *crease_facets(normal_b),
                                   lambda i, at: np.broadcast_to(values[i],
                                                                 (*at.shape[:-1], 3)).copy(),
                                   noise=noise, grain=grain), lamp, mode=mode,
                     full_layers=full_layers)


def crease_facets(normal_b=N_B) -> tuple[np.ndarray, np.ndarray]:
    """The crease's two triangles (2, 3, 3) and their vertex normals."""
    side_b = np.cross([0.0, 0.0, 1.0], normal_b)  # along side b's face, away from the edge
    pos = np.array([[(0, 0, 0), (0, 0, 1), (-1, 0, 0.5)],
                    [(0, 0, 0), (0, 0, 1), tuple(np.array([0, 0, 0.5]) - side_b)]], float)
    return pos, np.array([np.tile(N_A, (3, 1)), np.tile(normal_b, (3, 1))])


def with_lamp(ctx, lamp=None, *, mode: str = "full", full_layers=()):
    """The scene `ctx` with its bake's `mode` and `full_layers`, and `lamp` (record, baked entry)
    recorded on layer `lamp` as `bake.json` holds it."""
    bake = dataclasses.replace(ctx.bake, mode=mode, full_layers=tuple(full_layers))
    if lamp is not None:
        light, baked = lamp
        layer = dataclasses.replace(bake.layers["lamp"], lights=(light["id"],),
                                    baked_lights={light["id"]: baked})
        bake = dataclasses.replace(bake, layers={"lamp": layer}, lights={light["id"]: light})
    return dataclasses.replace(ctx, bake=bake)


def lit_crease(name: str, lamp, *, scale_b: float = 1.0, seen=None, rest=SKY, **kw):
    """The crease baked by the exact law under `lamp` (pieces `seen` reach it) plus the sky; side
    b's light times `scale_b`."""
    light, baked = lamp
    values = [lambert(light, baked, N_A, seen) + rest,
              (lambert(light, baked, N_B, seen) + rest) * scale_b]
    return crease(name, values, lamp, **kw)


def lines_of(ctx, part: str, lamps: bool = True) -> tuple[float, float]:
    """(step, line) of the part's one seam, with the lamps the bake records or without them."""
    bake = ctx.bake
    reads = seam_jump._reads(bake, part)
    sides = seam_jump._sides(bake.layers["lamp"].pixels, reads)
    terms = seam_jump._lamps(bake, "lamp", part) if lamps else None
    line = seam_jump._lines(bake, "lamp", part.split("/")[0], reads, sides, terms)
    return float(seam_jump._steps(sides)[0]), float(line[0])


def test_a_crease_under_a_skimming_lamp_is_quiet():
    """The rolled arm's case: a 38 degree crease, a 1 m lamp 81 degrees off side a (43 off side
    b), each side lit by Lambert's law. The step is the lamp's own; today's rule calls it a fault,
    and with the lamp the bake records it is explained."""
    ctx = lit_crease("arm", area_lamp(81.0))
    step, line = lines_of(ctx, "arm/body")
    _, today = lines_of(ctx, "arm/body", lamps=False)
    assert today < step < line
    assert CHECK.run(ctx) == []


def test_a_crease_with_an_island_too_bright_still_fires():
    """The same crease with side b 50% brighter than the law: found."""
    ctx = lit_crease("arm", area_lamp(81.0), scale_b=1.5)
    assert [f.item for f in CHECK.run(ctx)] == ["seam arm/body jump"]


@pytest.mark.parametrize("scale_b, found", [(1.0, []), (1.5, ["seam back/body jump"])])
def test_a_lamp_behind_one_side(scale_b, found):
    """A lamp 110 degrees off side a (wholly behind it) and 72 off side b: side a has only the
    sky, side b the lamp too. Quiet by the law; side b 50% brighter is found."""
    ctx = lit_crease("back", area_lamp(110.0), scale_b=scale_b)
    assert [f.item for f in CHECK.run(ctx)] == found


def test_a_flat_seam_under_the_lamp_keeps_todays_smallest_step():
    """A flat seam (its two normals one rounding apart, so bend 0) under a bright skimming lamp:
    a step 10% over the noise line is found. Where the bend is 0 the lamp explains nothing, even
    though the lamp's bound from the two normals' rounding would pass that step."""
    light, baked = area_lamp(81.0, strength=300.0)

    def exported(n):
        r = np.round(n, islands.NORMAL_DIGITS)
        return r / np.linalg.norm(r)
    near = exported(unit(N_A + [1.5e-4, 0.0, 0.0]))
    assert islands.same_normal(exported(N_A), near)
    base = lambert(light, baked, N_A) + SKY
    noise_line = seam_jump.SEAM_JUMP_SIGMAS * np.sqrt(
        5 * 2 * (LAMP_NOISE / 2) ** 2 + 2 * LAMP_NOISE ** 2)
    ctx = crease("flat", [base, base + 1.1 * noise_line], (light, baked), normal_b=near)
    reads = seam_jump._reads(ctx.bake, "flat/body")
    assert reads.bends[0] == 0.0
    assert seam_jump._lamps(ctx.bake, "lamp", "flat/body") is not None  # the lamp is there
    # what the lamp would wrongly add from the rounding, its bound taken at a bend of 0
    dirs, light_i = lamp_light.samples(light, baked, MIDDLE)
    c = np.maximum(0.0, dirs @ reads.normals[0].T)
    sides = seam_jump._sides(ctx.bake.layers["lamp"].pixels, reads)[0]
    rounding = seam_jump._lamp_bound(seam_jump._Pieces.of(c, light_i, 0.0), 0.0, sides,
                                      noise_line)
    assert rounding.max() > 0.1 * noise_line
    assert [f.item for f in CHECK.run(ctx)] == ["seam flat/body jump"]


def test_a_bake_with_no_lamp_record_keeps_todays_lines():
    """No light records, or an `indirect` layer (its picture holds no direct light): the lines
    are today's, `bend x max(|v_a|, |v_b|)` plus the noise line."""
    light, baked = area_lamp(81.0)
    values = [lambert(light, baked, N_A) + SKY, lambert(light, baked, N_B) + SKY]
    plain = crease("arm", values)
    for ctx in (plain, crease("arm", values, (light, baked), mode="indirect")):
        assert seam_jump._lamps(ctx.bake, "lamp", "arm/body") is None
        assert lines_of(ctx, "arm/body") == lines_of(plain, "arm/body", lamps=False)
    full = crease("arm", values, (light, baked), mode="indirect", full_layers=["lamp"])
    assert seam_jump._lamps(full.bake, "lamp", "arm/body") is not None


def test_a_lamp_that_glows_through_the_part_does_not_light_it():
    light, baked = area_lamp(81.0)
    ctx = crease("arm", [np.full(3, SKY)] * 2, ({**light, "glow": ["arm/body"]}, baked))
    assert seam_jump._lamps(ctx.bake, "lamp", "arm/body") is None


def test_a_crease_under_a_skimming_lamp_with_noise_is_quiet():
    """The skimming lamp wholly seen, with no other light, and the picture's noise on top: a
    side's light may read a little under the lamp's own share of it, and the limit's threshold
    keeps that from trimming the lamp. Quiet."""
    ctx = lit_crease("arm", area_lamp(81.0), rest=0.0, grain=True, noise=0.002)
    reads = seam_jump._reads(ctx.bake, "arm/body")
    sides = seam_jump._sides(ctx.bake.layers["lamp"].pixels, reads)[0]
    assert sides[0, 0] < lambert(*area_lamp(81.0), N_A)[0]  # the noise reads side a low
    assert CHECK.run(ctx) == []


def test_a_lamp_behind_side_a_and_half_blocked_is_quiet():
    """A blocked lamp, one side black: the lamp is wholly behind side a (no sky either) and half
    of it is hidden from the seam. Side a is black, side b holds half the lamp: the step is that
    half, which the lamp explains."""
    light, baked = area_lamp(110.0)
    axis = toward(110.0)
    ctx = lit_crease("half", (light, baked), rest=0.0,
                     seen=lambda dirs: np.cross(axis, dirs)[:, 2] > 0.0)
    pixels = ctx.bake.layers["lamp"].pixels
    assert pixels.max() > 0.0 and lambert(light, baked, N_A).max() == 0.0
    assert CHECK.run(ctx) == []


def brief_line(ctx, part: str, lamp) -> float:
    """The first form of the rule, for comparison: `max(bend x max|v|, D + bend x R)`, D the
    lamp's direct step `sum L |c_a - c_b|` and R the larger side's light beyond the unblocked
    lamp, per channel, channel RMS, plus the noise line."""
    light, baked = lamp
    bake = ctx.bake
    reads = seam_jump._reads(bake, part)
    sides = seam_jump._sides(bake.layers["lamp"].pixels, reads)[0]
    bend = float(reads.bends[0])
    n_a, n_b = reads.normals[0]
    dirs, light_i = lamp_light.samples(light, baked, reads.seams[0].at.mean(axis=0))
    c_a, c_b = np.maximum(0.0, dirs @ n_a), np.maximum(0.0, dirs @ n_b)
    d = np.abs(c_a - c_b) @ light_i
    rest = np.maximum(np.maximum(0.0, sides[0] - c_a @ light_i),
                      np.maximum(0.0, sides[1] - c_b @ light_i))
    allow = np.maximum(bend * np.abs(sides).max(axis=0), d + bend * rest)
    return seam_jump._threshold(bake, "lamp", part.split("/")[0]) + float(
        np.sqrt(np.mean(allow ** 2)))


def test_a_partly_blocked_lamp_that_both_skims_and_faces_is_quiet():
    """A long lamp 1 m from the seam, across the crease's cross-section from 15 degrees off side a
    (near the bisector, where both sides see it alike) to 110 (past side a's horizon), with
    everything under 55 degrees hidden from the seam: its skimming end lights the seam, its facing
    end does not. Bounced light (0.4 of what the hidden part would give side b) comes from 66
    degrees off side a, so it steps by 0.54 of itself, inside today's bound of `bend` (0.668).
    Baked by the law, it is quiet. The first form of the rule credited the hidden part's light
    against the bounce and would have fired."""
    span = (15.0, 110.0)
    middle = sum(span) / 2
    w = toward(middle)
    light = {"id": "key", "kind": "area", "position": list(MIDDLE + w),
             "direction": list(-w), "layer": "lamp", "glow": [], "scale": 1.0,
             "size": [1.5, 2 * np.tan(np.radians((span[1] - span[0]) / 2))]}
    baked = {"kind": "area", "color": [1.0, 1.0, 1.0], "strength": 3.0}

    def off_a(dirs):
        return np.degrees(np.arctan2(dirs[:, 0], dirs[:, 1]))
    lamp_a = lambert(light, baked, N_A, lambda d: off_a(d) > 55.0)
    lamp_b = lambert(light, baked, N_B, lambda d: off_a(d) > 55.0)
    bounce = 0.4 * lambert(light, baked, N_B, lambda d: off_a(d) <= 55.0)
    u = toward(66.0)
    ctx = crease("both", [lamp_a + bounce * (u @ N_A) / (u @ N_B), lamp_b + bounce],
                 (light, baked), noise=0.0001)
    step, line = lines_of(ctx, "both/body")
    assert brief_line(ctx, "both/body", (light, baked)) < step <= line
    assert CHECK.run(ctx) == []


def most_by_duality(gain: np.ndarray, cost: np.ndarray, limit: float) -> float:
    """The most of `sum m_i gain_i`, `0 <= m_i <= 1`, `sum m_i cost_i <= limit`, by the dual of
    the linear programme: the least over `lam >= 0` of `lam x limit + sum max(0, gain_i - lam x
    cost_i)`, which is convex in `lam` (golden-section search). Any `lam` gives a bound."""
    def dual(lam: float) -> float:
        return lam * limit + float(np.maximum(0.0, gain - lam * cost).sum())
    lo, hi = 0.0, float(np.max(gain / np.where(cost > 0.0, cost, np.inf), initial=0.0)) + 1.0
    golden = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):
        x1, x2 = hi - golden * (hi - lo), lo + golden * (hi - lo)
        lo, hi = (lo, x2) if dual(x1) <= dual(x2) else (x1, hi)
    return min(dual(lo), dual(hi), dual(0.0))


def test_the_lamp_bound_is_the_linear_programmes_most():
    """The check's own bound, its order of pieces included, against the dual of the linear
    programme, on random pieces: some reach one side only (no cost there), some are dark."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(1, 400))
        c = rng.random((n, 2)) * (rng.random((n, 2)) > 0.1)
        light = rng.exponential(1.0, (n, 3)) * (rng.random((n, 3)) > 0.1)
        bend, threshold = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 0.1))
        sides = rng.uniform(0.0, 1.2, (2, 3)) * (light[:, None] * c[:, :, None]).sum(axis=0)
        got = seam_jump._lamp_bound(seam_jump._Pieces.of(c, light, bend), bend, sides, threshold)
        gain = [np.maximum(0.0, np.abs(c[:, 0] - c[:, 1]) - bend * c[:, s]) for s in (0, 1)]
        want = [max(bend * sides[s, ch] + min(
            most_by_duality(light[:, ch] * gain[s], light[:, ch] * c[:, k],
                            sides[k, ch] + threshold) for k in (0, 1)) for s in (0, 1))
            for ch in range(3)]
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def explained(ctx, part: str, lamp) -> float:
    """The line of the part's one seam by the rule, worked out apart from the check: per channel
    `max over s of (bend x v_s + min over k of most_by_duality(...))`, channel RMS, plus the
    noise line."""
    light, baked = lamp
    bake = ctx.bake
    reads = seam_jump._reads(bake, part)
    v = seam_jump._sides(bake.layers["lamp"].pixels, reads)[0]
    bend = float(reads.bends[0])
    threshold = seam_jump._threshold(bake, "lamp", part.split("/")[0])
    dirs, light_i = lamp_light.samples(light, baked, reads.seams[0].at.mean(axis=0))
    c = np.maximum(0.0, dirs @ reads.normals[0].T)
    allow = []
    for ch in range(3):
        gains = [light_i[:, ch] * np.maximum(0.0, np.abs(c[:, 0] - c[:, 1]) - bend * c[:, s])
                 for s in (0, 1)]
        allow.append(max(bend * v[s, ch] + min(
            most_by_duality(gains[s], light_i[:, ch] * c[:, k], v[k, ch] + threshold)
            for k in (0, 1)) for s in (0, 1)))
    return threshold + float(np.sqrt(np.mean(np.square(allow))))


def test_a_blocked_lamp_explains_only_what_a_share_of_it_can():
    """The skimming lamp wholly blocked: both sides hold the sky only (0.02), and side b is
    raised. Unblocked, the lamp would give side a 0.095 and side b 0.43. A share of it can still
    reach the seam, and 15% of its light lies behind side a's horizon, lighting side b alone, so
    a step of a few hundredths is real light and stays quiet. Once side b is over what any share
    of the lamp (each side given no more lamp light than it holds) and the bend explain, it is
    found. The line is the one `explained` works out apart from the check."""
    lamp = area_lamp(81.0)

    def raised(b: float):
        return crease("dark", [np.full(3, SKY), np.full(3, b)], lamp)
    for b in (0.07, 0.12):
        ctx = raised(b)
        step, line = lines_of(ctx, "dark/body")
        assert line == pytest.approx(explained(ctx, "dark/body", lamp), rel=1e-6)
        assert step < line and CHECK.run(ctx) == []
    # side b where the step first passes the line: the step grows faster than the line
    lo, hi = SKY, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        step, line = lines_of(raised(mid), "dark/body")
        lo, hi = (mid, hi) if step <= line else (lo, mid)
    assert hi < lambert(*lamp, N_B)[0]  # well short of the unblocked lamp's light on side b
    ctx = raised(hi + 0.01)
    step = lines_of(ctx, "dark/body")[0]
    assert step > explained(ctx, "dark/body", lamp)
    assert [f.item for f in CHECK.run(ctx)] == ["seam dark/body jump"]


# --- a second shape under a recorded lamp: the bent strip, lit by a skimming coloured sun -------

STRIP_LAMP = ({"id": "key", "kind": "sun", "position": [8.0, 0.5, 2.0],
               "direction": list(-unit(np.array([np.sin(np.radians(78.0)), 0.0,
                                                 np.cos(np.radians(78.0))]))),
               "layer": "lamp", "glow": [], "scale": 1.0},
              {"kind": "sun", "color": [1.0, 0.8, 0.6], "strength": 2.0})


def lit_strip(name: str = "strip", *, step: float = 0.0):
    """The bent strip (`bent_strip`'s facets, each its own island) under `STRIP_LAMP`, a sun 78
    degrees off the strip's middle normal, plus the strip's sky; each facet baked by the law,
    `step` added to each odd facet, with the picture's noise."""
    pos, normals = strip_facets()
    light, baked = STRIP_LAMP
    dirs, light_i = lamp_light.samples(light, baked, pos[0, 0])  # a sun: the same everywhere
    lit = np.array([np.maximum(0.0, dirs @ n) @ light_i for n in normals[:, 0]]) + STRIP_SKY

    def value_of(i: int, at: np.ndarray) -> np.ndarray:
        return np.broadcast_to(lit[i] + (step if i % 2 else 0.0), (*at.shape[:-1], 3))
    return with_lamp(_islands_part(name, pos, normals, value_of), STRIP_LAMP)


def test_a_bent_strip_under_a_skimming_sun_is_quiet_and_a_step_is_found():
    """A second shape: three seams of 20 degrees under a coloured sun 78 degrees off the middle.
    Baked by the law it is quiet, and its lamp term is in force on every seam; a step on every
    other facet is found."""
    ctx = lit_strip()
    reads = seam_jump._reads(ctx.bake, "strip/body")
    assert seam_jump._lamps(ctx.bake, "lamp", "strip/body") is not None
    bends = reads.bends[reads.read]
    assert len(bends) == 3 and ((bends > 0.0) & (bends < 1.0)).all()
    assert CHECK.run(ctx) == []
    assert [f.item for f in CHECK.run(lit_strip(step=0.2))] == ["seam strip/body jump"]


@pytest.mark.parametrize("make", [lambda: lit_crease("arm", area_lamp(81.0)),
                                  lambda: lit_crease("back", area_lamp(110.0)),
                                  lambda: lit_strip()])
def test_the_plants_are_caught_under_a_lamp(make):
    """The plants are caught on two shapes lit by a recorded lamp: the crease (under a skimming
    lamp, and under a lamp behind one side) and the bent strip under a skimming sun."""
    ctx = make()
    part = next(iter(ctx.bake.uv))
    assert tried_and_caught(CHECK, ctx) == [f"seam {part} jump"]
    assert run_gate([SeamJump()], ctx, None).status == "passed"


def test_lamp_pieces_do_not_outlive_their_seam(monkeypatch):
    """A seam's lamp pieces hold about 90 bytes a piece, and a near lamp has hundreds of
    thousands, so none is kept: each seam's pieces are dropped before the next seam's are made,
    and none is left once the check and its plants have run. On the bent strip (3 seams under a
    recorded sun)."""
    made = []
    most_alive = [0]
    original = seam_jump._Pieces.of

    def counted(cls, c, light, bend):
        pieces = original(c, light, bend)
        made.append(weakref.ref(pieces))
        most_alive[0] = max(most_alive[0], sum(ref() is not None for ref in made))
        return pieces
    monkeypatch.setattr(seam_jump._Pieces, "of", classmethod(counted))
    ctx = lit_strip()
    assert CHECK.run(ctx) == []
    assert tried_and_caught(CHECK, ctx) == ["seam strip/body jump"]
    assert most_alive[0] == 1
    assert all(ref() is None for ref in made)
    assert len(made) > 3  # the run and each plant's run made pieces for every seam


# --- parts that show no light map: a pure metal, clear glass -------------------------------------
#
# Two pieces: a vase (six facets round a smooth arc, cut at its middle) and a tray (a flat slab cut
# into two islands), side by side in one bake. `step` puts the same fault on one island of each.

def vase(step: float = 0.0):
    return profile_part("vase", arc_profile(1.0, 6), 3, step=step)


def tray(step: float = 0.0):
    return seamed(1, "tray", step=step)


PIECES = {"vase": "vase/body", "tray": "tray/body"}


def pair(step: float = 0.3, **finishes):
    """The vase beside the tray, each with `step` on one island, each part MATT unless `finishes`
    names it (by piece)."""
    ctx = beside(vase(step), tray(step))
    return finished(ctx, {PIECES[p]: finishes.get(p, MATT) for p in PIECES})


def items(ctx) -> list[str]:
    return [f.item for f in CHECK.run(ctx)]


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
@pytest.mark.parametrize("piece", PIECES)
def test_a_step_on_a_part_that_shows_no_light_map_is_quiet_and_the_matt_one_fires(piece, finish):
    """The same step on both pieces: the one whose every material has a diffuse share of 0 is not
    judged and gets one line naming it and why; the matt one beside it still fires. The run fails
    on the matt part and is never partial."""
    other = next(p for p in PIECES if p != piece)
    ctx = pair(**{piece: finish})
    assert items(ctx) == [f"seam {PIECES[other]} jump"]
    lines = CHECK.coverage(ctx)
    why = "metal 1" if finish is BRASS else "transmission 1"
    assert lines == [(f"seam-jump: not applicable (no pixel shows the light map: {finish['name']} "
                      f"{why}, so their seams are not judged): {PIECES[piece]}")]
    assert not any(isinstance(line, Unmeasured) for line in lines)
    assert run_gate([SeamJump()], ctx, None).status == "failed"
    # the same part matt fires
    assert sorted(items(pair())) == sorted(f"seam {p} jump" for p in PIECES.values())


@pytest.mark.parametrize("miss", NEAR_MISSES)
@pytest.mark.parametrize("piece", PIECES)
def test_a_part_whose_diffuse_share_is_not_proven_zero_is_judged(piece, miss):
    """Metal 0.99, transmission 0.99, a clear coat or a sheen on metal, a pattern on metalness,
    transmission or base colour, and an unlit metal are all judged: the step fires, no line."""
    ctx = pair(**{piece: NEAR_MISSES[miss]})
    assert sorted(items(ctx)) == sorted(f"seam {p} jump" for p in PIECES.values())
    assert CHECK.coverage(ctx) == []


@pytest.mark.parametrize("piece", PIECES)
def test_a_part_with_one_matt_primitive_or_none_is_judged(piece):
    """Every material on the part must be diffuse-free: a brass primitive beside a matt one, or
    beside one with no material, keeps the part judged."""
    for entries in ([BRASS, MATT], [GLASS, None]):
        ctx = pair(**{piece: entries})
        assert sorted(items(ctx)) == sorted(f"seam {p} jump" for p in PIECES.values())


LAMP = {"vase/body": "lamp/vase", "tray/body": "lamp/tray"}


def left_out_of(ctx) -> dict[str, str]:
    """What the bake records: the rule read on the parts' materials (`hidden_reason`)."""
    return dict(no_light_map(ctx.bake))


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
def test_a_mixed_placement_still_fails_for_its_matt_part(finish):
    """The vase and the tray as two parts of one placement `lamp`: the glass or brass part is quiet,
    the matt part of the same placement still fires. With `left_out` recorded, one line names the
    hidden part; an older record adds one line per placement saying its line still counts it."""
    ctx = one_placement(pair(vase=finish), LAMP)
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, left_out=left_out_of(ctx)))
    assert items(ctx) == ["seam lamp/tray jump"]
    assert [line.rsplit(": ", 1)[1] for line in CHECK.coverage(ctx)] == ["lamp/vase"]
    ctx = one_placement(pair(tray=finish), LAMP)
    assert items(ctx) == ["seam lamp/vase jump"]
    older = CHECK.coverage(ctx)
    assert len(older) == 2 and older[1] == (
        "seam-jump: placement 'lamp': its line still counts the texels of lamp/tray, which show "
        "no light map: this bake.json has no left_out (an older bake), so a large error there "
        "widens the line of its other parts; bake again to measure them apart")
    assert not any(isinstance(line, Unmeasured) for line in older)


GLASS_ERROR = 1.0  # the checker on the glass vase: its error alone widens the old line past STEP


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
def test_a_large_error_on_the_hidden_part_no_longer_hides_a_step_on_the_matt_one(finish):
    """One placement: a glass or brass vase with a large error (light its shipped density averages
    away) and a matt tray with a step. Measured as an older bake measured it, the vase's error
    is in the placement's `error`, widens the tray's line and hides the step. Measured as the
    bake now does, the vase is left out and the step fires."""
    ctx = one_placement(pair(vase=finish), LAMP)
    old = measured(ctx, {"lamp/vase": GLASS_ERROR}, None)
    new = measured(ctx, {"lamp/vase": GLASS_ERROR}, left_out_of(ctx))
    assert new.bake.layers["lamp"].error["lamp"] < old.bake.layers["lamp"].error["lamp"] / 10
    assert items(old) == []
    assert items(new) == ["seam lamp/tray jump"]
    assert [line.rsplit(": ", 1)[1] for line in CHECK.coverage(new)] == ["lamp/vase"]


@pytest.mark.parametrize("piece", PIECES)
def test_the_plant_moves_to_a_part_that_shows_its_light_map(piece):
    """With no fault, the plant would go to the first part in name order that has a seam to plant
    on; when that part (or the other) is glass, it goes to the part that shows its light map, and
    is caught there."""
    other = next(p for p in PIECES if p != piece)
    ctx = pair(step=0.0, **{piece: GLASS})
    assert items(ctx) == []
    assert [u.item for u in CHECK.plants(ctx)] == [f"seam {PIECES[other]} jump"]
    assert tried_and_caught(CHECK, ctx) == [f"seam {PIECES[other]} jump"]
    assert run_gate([SeamJump()], ctx, None).status == "passed"


def test_with_every_part_hidden_the_plant_is_not_applicable_and_the_run_passes():
    ctx = pair(vase=GLASS, tray=BRASS)
    assert items(ctx) == []
    units = CHECK.plants(ctx)
    assert [u.item for u in units] == ["seam jump"]
    assert "on a part that shows its light map" in units[0].not_applicable
    verdict = run_gate([SeamJump()], ctx, None)
    assert verdict.status == "passed"
    assert [c.rsplit(": ", 1)[1] for c in verdict.coverage[:2]] == ["tray/body", "vase/body"]


@pytest.mark.parametrize("finish", [GLASS, BRASS], ids=["glass", "brass"])
def test_an_unreadable_seam_on_a_hidden_part_is_not_unmeasured(finish):
    """A thin island on a flat run is unmeasured when matt; on glass or brass it is left out with
    its line, so the run is not partial."""
    thin = profile_part("flat", straight_profile(1.0, 2), 1, per_m=(25.0, 0.4))
    assert isinstance(CHECK.coverage(finished(thin, {"flat/body": MATT}))[0], Unmeasured)
    lines = CHECK.coverage(finished(thin, {"flat/body": finish}))
    assert len(lines) == 1 and not isinstance(lines[0], Unmeasured) and "flat/body" in lines[0]


def test_an_indirect_bake_leaves_the_part_out_too():
    """The page draws an `indirect` bake's light map by the same shader path, so the rule holds."""
    ctx = pair(vase=GLASS)
    ctx = dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, mode="indirect"))
    assert items(ctx) == ["seam tray/body jump"]


def test_a_gate_run_reads_each_part_once_and_reads_a_changed_part_again(monkeypatch):
    """The run, the coverage and the plants read the same seams. A plant that changes one part's
    arrays must not get the reads of the part as it was."""
    ctx = beside(bent_strip("strip"), seamed(1, "slab"))
    read, real = [], seam_jump._read_seams
    monkeypatch.setattr(seam_jump, "_read_seams",
                        lambda bake, part: read.append(part) or real(bake, part))

    def said(ctx):
        return (CHECK.run(ctx), CHECK.coverage(ctx), [u.item for u in CHECK.plants(ctx)])

    alone = said(ctx)
    assert len(read) > 2  # with no session, every phase reads again
    read.clear()
    with memo.session():
        assert said(ctx) == alone
        assert sorted(read) == ["slab/body", "strip/body"]
        for table in ("uv", "positions", "normals"):
            read.clear()
            arrays = getattr(ctx.bake, table)
            bake = dataclasses.replace(ctx.bake, **{table: {
                **arrays, "slab/body": arrays["slab/body"].copy()}})
            CHECK.run(dataclasses.replace(ctx, bake=bake))
            assert read == ["slab/body"]
