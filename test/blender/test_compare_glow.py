"""A glow part in `--compare`, run for real in Blender and headless Chromium.

The `room` fixture has a floor, a wall and a lamp whose bulb light sits in a closed `shade`; the
lamp lists the `bulb` and the `shade` as the light's glow. The lamp's three parts (`base`,
`bulb`, `shade`) share one exported material, so the `base` shares the shade's. The lights file sets
every layer's strength to 0, so nothing is lit: what a picture shows is only display-only glow.
A glow part shows the layer's colour times `glow` times its own base colour, `FILL` here.

A pixel is read where the camera sees a known point of the room (`pixel_of`). The 2/255 in the
checks is the 8-bit rounding of the PNG, not a tuned tolerance.
"""

import contextlib
import dataclasses
import json
import math

import numpy as np
import pytest
from bake_fixtures import make_scene, room_cameras, write_stage
from run_limits import HANG

from model_kit import bake, compare
from model_kit.core.errors import ManifestError

pytestmark = [pytest.mark.blender, pytest.mark.browser]

LONG_SIDE = 128
ROUNDING = 2 / 255
COLOUR = [1, 0.5, 0.25]
GLOW = 0.5
FILL = (0.8, 0.45, 0.2)  # the lamp's one material, the `Fill` slot of `bake_fixtures`, linear
# A point on the shade's +z face (centre (0.5, 1.2, 0.3), half side 0.15), seen from `front`; a
# floor point beside the shade's footprint, seen from `top`; a point on the base's +z face (a post
# 0.06 m across at (0.5, 0.3)), seen from `front`. Nothing stands in front of any of them.
SHADE_POINT = ((0.5, 1.2, 0.45), "front")
FLOOR_POINT = ((0.3, 0.0, 0.3), "top")
BASE_POINT = ((0.5, 0.5, 0.33), "front")


def srgb(linear: float) -> float:
    return 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def pixel_of(cam: dict, point, size: int) -> tuple[int, int]:
    """(row, column) of a glTF-frame `point` in a square picture of `cam` (a stage camera), as
    `camera_frame` frames it: Blender axes, +z up, and +y up in the image."""
    def blender(p):
        return np.array([p[0], -p[2], p[1]], dtype=float)
    origin = blender(cam["position"])
    forward = blender(cam["target"]) - origin
    forward /= np.linalg.norm(forward)
    up_ref = np.array([0.0, 1.0, 0.0] if abs(forward[2]) > 0.999 else [0.0, 0.0, 1.0])
    right = np.cross(forward, up_ref)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    d = blender(point) - origin
    half = math.tan(math.radians(cam["fov_deg"]) / 2)
    depth = d @ forward
    x, y = (d @ right) / depth / half, (d @ up) / depth / half
    return int((1 - y) / 2 * size), int((x + 1) / 2 * size)


def values_file(path, glow=GLOW):
    layer = {"color": COLOUR, "strength": 0} | ({} if glow is None else {"glow": glow})
    path.write_text(json.dumps({"lamp": layer}))
    return path


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    bar = make_scene(tmp_path_factory.mktemp("room"), "room")
    cameras = {k: v for k, v in room_cameras(1.0).items() if k != "inside"}
    stage = write_stage(bar / "stage.json", "room", mode="full", texels_per_m=16,
                        cameras=cameras, layers=["lamp"], lights={}, version=2,
                        piece_lights={"lamp.bulb": {"layer": "lamp"}})
    bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    return bar / "scene", stage, cameras


def run(room, out, glow):
    """Compare the room into the new folder `out`, with the lights file's `glow` (None: no key)."""
    scene, stage, _ = room
    out.mkdir()
    compare.compare(scene, stage, out, values_file(out / "lights.json", glow),
                    long_side=LONG_SIDE)
    return out


@pytest.fixture(scope="module")
def glow_run(room, tmp_path_factory):
    return run(room, tmp_path_factory.mktemp("glow") / "pictures", GLOW)


def picture(out, renderer, camera):
    return compare.read_png((out / f"{renderer}-{camera}.png").read_bytes())


def at(room, out, renderer, spot):
    point, camera = spot
    row, col = pixel_of(room[2][camera], point, LONG_SIDE)
    return picture(out, renderer, camera)[row, col]


@pytest.mark.parametrize("renderer", ["blender", "three"])
def test_a_glow_part_shows_its_layers_colour_times_glow_times_its_own_colour(room, glow_run,
                                                                              renderer):
    """Light through a part takes the part's colour: the shade shows colour x glow x FILL."""
    got = at(room, glow_run, renderer, SHADE_POINT)
    want = [srgb(c * GLOW * f) for c, f in zip(COLOUR, FILL, strict=True)]
    assert got[3] == 1.0
    assert np.abs(got[:3] - want).max() <= ROUNDING, (got, want)


@pytest.mark.parametrize("renderer", ["blender", "three"])
def test_glow_lights_nothing(room, glow_run, renderer):
    got = at(room, glow_run, renderer, FLOOR_POINT)
    assert got[3] == 1.0
    assert got[:3].max() <= ROUNDING, got


@pytest.mark.parametrize("renderer", ["blender", "three"])
def test_only_the_glow_part_lights_up(room, glow_run, renderer):
    """The base shares the shade's material and is no glow part: it stays black."""
    got = at(room, glow_run, renderer, BASE_POINT)
    assert got[3] == 1.0
    assert got[:3].max() <= ROUNDING, got


@contextlib.contextmanager
def lamp_glow(names):
    """`compare` sees the lamp light's `glow` as `names`, whatever the pack says."""
    real = compare.load_scene

    def load_scene(*args, **kwargs):
        ctx = real(*args, **kwargs)
        pack = next(p for p in ctx.packs.values() if "Lamp" in p.pieces)
        lamp = pack.pieces["Lamp"]
        lamp = dataclasses.replace(
            lamp, lights=tuple(dataclasses.replace(li, glow=names) for li in lamp.lights))
        packs = {k: (dataclasses.replace(pack, pieces={**pack.pieces, "Lamp": lamp})
                     if p is pack else p) for k, p in ctx.packs.items()}
        return dataclasses.replace(ctx, packs=packs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(compare, "load_scene", load_scene)
        # the bake holds the pack's own glow; that a stage and a bake must agree is tested apart
        patch.setattr(compare, "record_differences", lambda *args: [])
        yield


def test_a_glow_part_no_camera_sees_changes_no_pixel(room, tmp_path):
    """The bulb sits inside the closed shade, so neither camera sees it and the bake leaves it
    out of its join (`unseen`). It is the only glow part here: glow 0.5 or glow 0 draws the
    same two pictures in each renderer, and nothing fails."""
    info = json.loads((room[0] / "bake" / "bake.json").read_text())
    assert "lamp/bulb" in info["unseen"]
    with lamp_glow(("bulb",)):
        shown = run(room, tmp_path / "shown", GLOW)
        none = run(room, tmp_path / "none", 0)
    for renderer in ("blender", "three"):
        for camera in room[2]:
            assert np.array_equal(picture(shown, renderer, camera),
                                  picture(none, renderer, camera)), (renderer, camera)


def test_a_glow_name_that_is_no_object_still_refuses(room, tmp_path):
    with lamp_glow(("ghost",)), pytest.raises(ManifestError, match="glow part 'lamp/ghost'"):
        run(room, tmp_path / "ghost", GLOW)
