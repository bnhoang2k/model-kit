"""`core.lamp_light`, against Blender: one plain slab top under each kind of lamp, at two tilts.

The slab's top (2 m square, facing up, nothing above it, the world black) is baked in `full` mode
under one lamp per layer: a sun, a point lamp with a radius (the soft-falloff disc), a spot whose
soft rim crosses the slab, and a 3 x 1 m area lamp, each straight over the slab and tilted 60
degrees off its normal; then skimming light: an area lamp 80 degrees off the normal, and an area
lamp and a point lamp 85 degrees off, each partly under the top's horizon. Nothing blocks a lamp
and nothing bounces onto the top, so each texel holds the lamp's direct light alone. `samples` at
each texel's centre, summed with Lambert's cosine on the top's normal, must give that texel.

What the two may differ by: the picture's noise (the recorded noise per doubled texel, halved for a
shipped texel), its half-float rounding (2^-11 of the value), the sampling's stated error (2^-11 of
the lamp's whole light at the point), and the shipped texel being a mean over its square where the
model is read at its centre. The last is measured, not assumed: the RMS over the face of the
model's own change across one texel's half width. The mean difference over the face is judged
against its standard error; no texel is excused.
"""

import json
import math

import numpy as np
import pytest
from bake_fixtures import make_scene, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core import lamp_light
from model_kit.core.bake_data import load_bake, texels

pytestmark = pytest.mark.blender

TOP_Y = 0.2  # the slab's top, in metres (`box_on_slab`)
TILT = math.radians(60.0)
HEIGHT = 1.5  # metres from the slab's middle to each lamp


def _at(tilt: float) -> list[float]:
    return [HEIGHT * math.sin(tilt), TOP_Y + HEIGHT * math.cos(tilt), 0.0]


def _toward_middle(tilt: float) -> list[float]:
    return [-math.sin(tilt), -math.cos(tilt), 0.0]


LIGHTS = {}
for name, tilt in (("flat", 0.0), ("tilt", TILT)):
    LIGHTS[f"sun_{name}"] = {"kind": "sun", "position": _at(tilt),
                             "direction": _toward_middle(tilt)}
    LIGHTS[f"point_{name}"] = {"kind": "point", "position": _at(tilt), "radius": 0.3}
    LIGHTS[f"spot_{name}"] = {"kind": "spot", "position": _at(tilt),
                              "direction": _toward_middle(tilt), "cone_deg": 30.0, "blend": 0.5}
    LIGHTS[f"area_{name}"] = {"kind": "area", "position": _at(tilt),
                              "direction": _toward_middle(tilt), "size": [3.0, 1.0]}
# Skimming light: a thin area lamp 80 degrees off the top's normal, wholly above its horizon (its
# 0.3 m side stands 0.15 m either side of its middle, 0.26 m over the top), and an area lamp and a
# point lamp 85 degrees off, their middles 0.13 m over the top, so part of each lies under the
# top's horizon.
SKIM = math.radians(80.0)
UNDER = math.radians(85.0)
LIGHTS["area_skim"] = {"kind": "area", "position": _at(SKIM), "direction": _toward_middle(SKIM),
                       "size": [3.0, 0.3]}
LIGHTS["area_under"] = {"kind": "area", "position": _at(UNDER),
                        "direction": _toward_middle(UNDER), "size": [3.0, 1.0]}
LIGHTS["point_under"] = {"kind": "point", "position": _at(UNDER), "radius": 0.3}
for lid, light in LIGHTS.items():
    light["layer"] = lid


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    bar = make_scene(tmp_path_factory.mktemp("lamps"), "box_on_slab")
    stage = write_stage(bar / "stage.json", "box_on_slab", live=["Box", "box_b", "doll"],
                        layers=list(LIGHTS), lights=LIGHTS, mode="full", texels_per_m=16)
    record = json.loads(stage.read_text())
    record["samples"] = 256
    stage.write_text(json.dumps(record))
    out = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    return out.parent, json.loads((out / "bake.json").read_text())


EVERY = 2  # judge every other such texel of the top: the area model is costly per point
GRID = 3  # a texel's mean is read at GRID x GRID points over its square


def top_texels(data) -> tuple[np.ndarray, np.ndarray]:
    """The flat ids of every `EVERY`th texel of the slab's top whose 8 neighbours are on the top
    too and whose square lies in one triangle, and each one's `GRID` x `GRID` world points: the
    middles of equal cells of its square, mapped through its triangle's (affine) UV: (k,) and
    (k, GRID * GRID, 3). The centre is point `GRID * GRID // 2`."""
    part = "slab/body"
    uv, pos, nrm = data.uv[part], data.positions[part], data.normals[part]
    up = (nrm[:, 0] @ [0.0, 1.0, 0.0] > 0.999) & (np.abs(pos[:, :, 1] - TOP_Y) < 1e-6).all(1)
    size = data.size
    covered = np.zeros(size * size, bool)
    covered[texels(uv[up], size, edges=True)] = True
    grid = covered.reshape(size, size)
    inner = grid.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            inner &= np.roll(np.roll(grid, dy, 0), dx, 1)
    offsets = (np.arange(GRID) + 0.5) / GRID - 0.5
    cells = np.array([(ox, oy) for oy in offsets for ox in offsets])
    corners = np.array([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)])
    tri_uv, tri_pos = uv[up] * size, pos[up]
    keep, points = [], []
    for k in np.nonzero(inner.ravel())[0]:
        c = np.array([k % size + 0.5, k // size + 0.5])
        for t_uv, t_pos in zip(tri_uv, tri_pos, strict=True):
            m = np.c_[t_uv[1] - t_uv[0], t_uv[2] - t_uv[0]]
            s, t = np.linalg.solve(m, (c + corners - t_uv[0]).T)
            # the whole square in one triangle: Cycles keeps a bake sample inside its triangle,
            # so a texel a mesh edge crosses is a mean over part of its square only
            if (s >= 0).all() and (t >= 0).all() and (s + t <= 1).all():
                st = np.linalg.solve(m, (c + cells - t_uv[0]).T)  # (2, cells)
                keep.append(k)
                points.append(t_pos[0] + np.outer(st[0], t_pos[1] - t_pos[0])
                              + np.outer(st[1], t_pos[2] - t_pos[0]))
                break
    keep, points = np.array(keep[::EVERY]), np.array(points[::EVERY])
    return keep, points


def model(light: dict, baked_light: dict, points: np.ndarray) -> tuple[np.ndarray, ...]:
    """At each texel's points (k, n, 3): the model's light on the top at the centre, its mean
    over the points, and the lamp's whole light at the centre (any normal's most)."""
    up = np.array([0.0, 1.0, 0.0])
    got = np.zeros(points.shape[:2])
    whole = np.zeros(len(points))
    for i, texel in enumerate(points):
        for j, p in enumerate(texel):
            dirs, light_i = lamp_light.samples(light, baked_light, p)
            got[i, j] = float((light_i[:, 0] * np.clip(dirs @ up, 0.0, None)).sum())
            if j == len(texel) // 2:
                whole[i] = float(light_i[:, 0].sum())
    return got[:, len(points[0]) // 2], got.mean(axis=1), whole


FRAME_DIRECTIONS = ([0.0, -1.2, -1.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.2, -1.1, -0.9],
                    [0.3, -0.2, 0.9], [1e-6, -1.0, 0.0], [0.0, -1.5, -1.5])


def test_the_lamps_blender_makes_are_the_ones_the_model_takes(tmp_path):
    """`make_light`, in this Blender: a sun's disc is `SUN_ANGLE`, a point and a spot keep the
    soft falloff, an area lamp spreads 180 degrees, nothing sets an exposure, and an area lamp's
    axes are `blender_frame`'s for directions level, straight down, straight up, one a millionth
    off straight down, and in between: to 1e-5, as Blender turns the lamp in float32 (the
    millionth is lost there by about 1e-6). Straight up, level x is any direction, and Blender's
    turn about the lamp's own axis is the arctangent of two rounding errors: on one processor it
    lays x along +x, on another along -x. Both are the same rectangle, corner for corner, so there
    alone the frame half a turn round is right too."""
    script = tmp_path / "lamps.py"
    script.write_text(
        "import json, sys\nfrom model_kit.blender import runner\n"
        "from model_kit.blender.stage_scene import make_light\n"
        "out = {}\n"
        f"for i, d in enumerate({list(FRAME_DIRECTIONS)!r}):\n"
        "    ob = make_light({'id': f'a{i}', 'kind': 'area', 'position': [0, 0, 0],\n"
        "                     'direction': d, 'size': [2.0, 1.0], 'scale': 1.0}, {})\n"
        "    m = ob.rotation_euler.to_matrix()\n"
        "    out[f'a{i}'] = [[m.col[k][0], m.col[k][2], -m.col[k][1]] for k in range(3)]\n"
        "    out[f'a{i}_spread'] = ob.data.spread\n"
        "for kind in ('sun', 'point', 'spot'):\n"
        "    ob = make_light({'id': kind, 'kind': kind, 'position': [0, 0, 0],\n"
        "                     'direction': [0, -1, 0], 'radius_m': 0.1, 'cone_deg': 30,\n"
        "                     'blend': 0.5, 'scale': 1.0}, {})\n"
        "    out[kind] = {'exposure': ob.data.exposure, 'normalize': ob.data.normalize,\n"
        "                 'angle': getattr(ob.data, 'angle', None),\n"
        "                 'soft': getattr(ob.data, 'use_soft_falloff', None)}\n"
        "print('LAMPS', json.dumps(out))\nrunner.done()\n")
    run = runner.run_blender(script, [], timeout=HANG)
    line = [x for x in run.log.splitlines() if x.startswith("LAMPS ")]
    assert run.ok and line, run.log[-2000:]
    got = json.loads(line[0].split(" ", 1)[1])
    assert got["sun"]["angle"] == pytest.approx(lamp_light.SUN_ANGLE, rel=1e-6)
    assert got["point"]["soft"] is True and got["spot"]["soft"] is True
    for kind in ("sun", "point", "spot"):
        assert got[kind]["exposure"] == 0.0 and got[kind]["normalize"] is True
    for i, d in enumerate(FRAME_DIRECTIONS):
        assert got[f"a{i}_spread"] == pytest.approx(math.pi, rel=1e-6)
        frame = lamp_light.blender_frame(d)
        half_turn = frame * [[-1.0], [-1.0], [1.0]]  # local x and y the other way, z kept
        right = (frame, half_turn) if d == [0.0, 1.0, 0.0] else (frame,)
        assert any(np.allclose(f, got[f"a{i}"], atol=1e-5) for f in right), (d, got[f"a{i}"])


@pytest.mark.parametrize("lid", list(LIGHTS))
def test_the_lamp_model_matches_the_bake(baked, lid, capsys):
    """Each judged texel against the model's mean over its square. A texel may differ by its
    noise, its half-float rounding, the sampling's stated error and what the `GRID` x `GRID`
    mean leaves of the square's own mean (the midpoint rule's error shrinks by `GRID^2`, so it is
    the centre's own miss over `GRID^2 - 1`), added as independent errors. The mean difference
    over the texels must be within 4 standard errors of 0, the RMS difference within the RMS
    allowance (to 1.5), and no texel more than 5 allowances off."""
    scene, info = baked
    data = load_bake(scene)
    keep, points = top_texels(data)
    layer = info["layers"][lid]
    light = next(li for li in info["lights"] if li["id"] == lid)
    centre, want, whole = model(light, layer["baked_lights"][lid], points)
    got = data.layers[lid].pixels.reshape(-1, 3)[keep, 0].astype(float)
    lit = want > 0.0
    noise = layer["noise"]["slab"] / 2  # one shipped texel's
    left = np.abs(want - centre) / (GRID * GRID - 1)
    allowed = np.sqrt(noise ** 2 + (2.0 ** -11 * want) ** 2 + (2.0 ** -11 * whole) ** 2
                      + left ** 2)
    diff = (got - want)[lit]
    allowed = allowed[lit]
    mean = float(diff.mean())
    standard = float(np.sqrt((allowed ** 2).mean() / lit.sum()))
    rms, rms_allowed = float(np.sqrt((diff ** 2).mean())), float(np.sqrt((allowed ** 2).mean()))
    worst = float(np.abs(diff / allowed).max())
    with capsys.disabled():
        print(f"\nLAMP {lid}: {lit.sum()} texels, mean light {want[lit].mean():.6g}, mean "
              f"(bake - model) {mean:.3g} ({mean / want[lit].mean():.3%}), standard error "
              f"{standard:.3g}, RMS diff {rms:.3g}, RMS allowed {rms_allowed:.3g}, worst "
              f"|diff| / allowed {worst:.3g}")
    assert lit.sum() > 50
    assert abs(mean) <= 4 * standard
    assert rms <= 1.5 * rms_allowed
    assert worst <= 5.0
