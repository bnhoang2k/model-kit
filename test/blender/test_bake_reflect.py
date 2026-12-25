"""The bake's reflection pictures, rendered for real in Blender on `box_off_grid` (a 0.4 m block
on a 2 m slab; `bake_fixtures.py`) with a `full`, version 2 stage.

Two layers: `area`, one square area light standing off the slab's far edge and facing the point
`above`, and `under`, one point light under the slab, which nothing the points see can reach. Two
points: `above` over the slab, away from the block, and `far` over the block's corner. The block's
centre (the middle of its box) is nearer `far`, its origin (its floor) nearer `above`.

CHOICE of `size` and `samples`: the pictures are 64 x 32. At 64 px a turn, the area light's face
(0.8 m at 2.04 m, 22.4 degrees) spans 4 pixels: at least one pixel lies wholly on the face, under
the pixel filter's 1.5 px width, so its value is the face's own; and the brightest pixels are few
enough that the centre of the bright patch (the pixels at the picture's brightest value) lies
within 2 pixels of the light's direction, in rows and in columns. `samples` is 4 (two
light bakes of 2): a pixel wholly on the face takes the face's value at any count, and the live
piece and no-NaN tests compare whole pictures, which a CPU render repeats exactly at any count.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import CAMERAS, make_scene, read_exr
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake
from model_kit.core.checks.bake_files import BakeFiles
from model_kit.core.errors import ManifestError
from model_kit.core.scene import load_scene

pytestmark = pytest.mark.blender

NAME = "box_off_grid"
POINTS = {"above": [-0.6, 0.5, -0.6], "far": [0.6, 0.9, 0.7]}
LIGHT_AT = [-0.6, 0.9, 1.4]
LIGHTS = {
    "panel": {"kind": "area", "position": LIGHT_AT, "layer": "area", "size": [0.8, 0.8],
              "direction": [POINTS["above"][i] - LIGHT_AT[i] for i in range(3)]},
    "cellar": {"kind": "point", "position": [0.0, -0.5, 0.0], "layer": "under"},
}
SIZE = 64
SAMPLES = 4
FACE_TOL = 0.01  # the tolerance of test_bake_units.py
NEAR_PX = 2


def stage(*, points=POINTS, layers=("area", "under"), live=(), on=None, name=NAME) -> dict:
    data = {"stage": 2, "layout": name, "mode": "full", "texels_per_m": 16, "samples": SAMPLES,
            "seed": 1, "layers": list(layers), "live": list(live),
            "lights": {k: v for k, v in LIGHTS.items() if v["layer"] in layers},
            "cameras": CAMERAS[name], "piece_lights": {}, "full_layers": []}
    if points:
        data["reflections"] = {pid: {"position": at, "why": "a test point", "size": SIZE}
                               for pid, at in points.items()}
    if on:
        data["placement_reflection"] = on
    return data


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Bakes each named stage once, into its own folder; returns (folder, bake.json, printed)."""
    root = tmp_path_factory.mktemp("reflect")
    bar = make_scene(root, NAME)
    done: dict[str, tuple[Path, dict, str]] = {}

    def bake_of(key: str, data: dict, scene_bar: Path = bar) -> tuple[Path, dict, str]:
        if key not in done:
            path = scene_bar / f"{key}.stage.json"
            path.write_text(json.dumps(data))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                out = bake.run_bake(bake.plan_bake(scene_bar / "scene", path), replace=False,
                                    timeout=HANG)
            kept = root / key
            out.rename(kept)  # the scene folder holds no bake for the next run
            done[key] = (kept, json.loads((kept / "bake.json").read_text()), printed.getvalue())
        return done[key]

    def no_box() -> Path:
        """The scene again with the block taken out of its layout."""
        copy = root / "no_box_scene"
        if not copy.exists():
            shutil.copytree(bar, copy)
            layout = copy / "scene" / "layouts" / f"{NAME}.json"
            data = json.loads(layout.read_text())
            del data["placements"]["block"]
            layout.write_text(json.dumps(data))
        return copy

    def sheet() -> Path:
        """`sheet_seen_below`: a one-polygon sheet (an open mesh) and a block standing on it."""
        folder = root / "sheet_seen_below"
        return folder if folder.exists() else make_scene(root, "sheet_seen_below")

    bake_of.bar = bar
    bake_of.sheet = sheet
    bake_of.no_box = no_box
    return bake_of


def main_bake(world):
    return world("main", stage(on={"slab": "far"}))


def picture(folder: Path, info: dict, point: str, layer: str) -> np.ndarray:
    return read_exr(folder / info["reflections"][point]["pictures"][layer])


def test_one_picture_per_point_and_layer(world, tmp_path):
    folder, info, printed = main_bake(world)
    shutil.copytree(folder, tmp_path / "bake")
    ctx = dataclasses.replace(load_scene(world.bar / "scene", bake=False),
                              bake=load_bake(tmp_path))
    assert sorted(ctx.bake.reflections) == ["above", "far"]
    assert BakeFiles().run(ctx) == []
    assert info["reflection_units"] == "radiance"
    assert sorted(info["reflections"]) == ["above", "far"]
    for point, entry in info["reflections"].items():
        assert entry["position"] == POINTS[point] and entry["size"] == SIZE
        assert entry["pictures"] == {layer: f"reflect-{point}-{layer}.exr"
                                     for layer in ("area", "under")}
        for layer in ("area", "under"):
            assert picture(folder, info, point, layer).shape == (SIZE // 2, SIZE, 3)
            assert f"REFLECT {point} {layer}: mean radiance " in printed
            assert (folder / f"reflect-{point}-{layer}.png").is_file()  # the web copy
    assert f"{SIZE}x{SIZE // 2}, " in printed


CAMERA_SCRIPT = '''
import json, math
import bpy
from pathlib import Path
from model_kit.blender import runner
from model_kit.blender.stage_scene import make_light, to_blender

glb, light_json, at, samples, out = runner.script_args()
light, at = json.loads(light_json), json.loads(at)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
lamp = make_light(light, {})
lamp.visible_camera = True
scene = bpy.context.scene
world = bpy.data.worlds.new("black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
scene.world = world
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = int(samples)
scene.cycles.use_denoising = False
scene.cycles.sample_clamp_direct = 0.0
scene.cycles.sample_clamp_indirect = 0.0
scene.cycles.use_adaptive_sampling = False
data = bpy.data.cameras.new("look")
data.angle = math.radians(10)  # inside the face, which fills 22 degrees from the point
cam = bpy.data.objects.new("look", data)
scene.collection.objects.link(cam)
cam.location = to_blender(at)
cam.rotation_euler = (to_blender(light["position"]) - cam.location).to_track_quat(
    "-Z", "Y").to_euler()
scene.camera = cam
scene.render.resolution_x = scene.render.resolution_y = 8
settings = scene.render.image_settings
settings.file_format = "OPEN_EXR"
settings.color_depth = "16"
settings.exr_codec = "ZIP"
settings.color_mode = "RGB"
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
runner.done()
'''


def patch_offset(pic: np.ndarray, point: str) -> tuple[float, float]:
    """(rows, columns) from where the light's centre should lie in the picture to the centre of
    its flat bright patch (the pixels at the picture's brightest value). Where it should lie: the
    middle column looks along +x, a column further right turns toward +z, the top row looks up
    (three.js's equirectangular layout). Columns wrap round."""
    d = np.subtract(LIGHT_AT, POINTS[point])
    want_col = (math.atan2(d[2], d[0]) / (2 * math.pi) + 0.5) * SIZE - 0.5
    want_row = (0.5 - math.asin(d[1] / np.linalg.norm(d)) / math.pi) * (SIZE // 2) - 0.5
    rows, cols = np.nonzero(pic.max(axis=2) == pic.max())
    off_cols = (cols - want_col + SIZE / 2) % SIZE - SIZE / 2
    return float(rows.mean() - want_row), float(off_cols.mean())


def test_an_area_light_shows_in_the_picture(world, tmp_path):
    folder, info, _ = main_bake(world)
    pic = picture(folder, info, "above", "area")
    # `above` has the light straight along +z, which a mirror image (middle column along -x)
    # would draw in the same place; `far` sees it toward -x as well, so it pins which way +x faces
    for point in ("above", "far"):
        off = patch_offset(picture(folder, info, point, "area"), point)
        print(f"{point}: patch centre off by {off[0]:.2f} rows, {off[1]:.2f} columns")
        assert abs(off[0]) <= NEAR_PX and abs(off[1]) <= NEAR_PX, (point, off)
    row, col = np.unravel_index(int(np.argmax(pic.max(axis=2))), pic.shape[:2])
    # its value is the face's, as an ordinary camera at the point renders it
    script = tmp_path / "camera.py"
    script.write_text(CAMERA_SCRIPT)
    light = next(li for li in info["lights"] if li["id"] == "panel")
    shot = tmp_path / "camera.exr"
    result = runner.run_blender(script, [str(folder / f"{NAME}.glb"), json.dumps(light),
                                         json.dumps(POINTS["above"]), str(SAMPLES), str(shot)],
                                timeout=HANG)
    assert result.ok, result.log[-2000:]
    face = float(read_exr(shot)[4, 4, 0])
    brightest = float(pic[row, col, 0])
    print(f"face {face:.6g}, brightest {brightest:.6g}")
    assert face > 0
    assert abs(brightest - face) <= FACE_TOL * face


def test_a_live_piece_is_not_in_the_picture(world):
    one = {"above": POINTS["above"]}
    folder, info, _ = world("live", stage(points=one, layers=("area",), live=("block",)))
    ref, ref_info, _ = world("no_box", stage(points=one, layers=("area",)), world.no_box())
    a = picture(folder, info, "above", "area")
    b = picture(ref, ref_info, "above", "area")
    assert a.max() > 0
    assert np.array_equal(a, b)


def test_a_point_inside_a_part_stops_the_bake(world):
    bar = world.bar
    path = bar / "buried.stage.json"
    path.write_text(json.dumps(stage(points={"buried": [0.07, 0.4, 0.11]}, layers=("area",))))
    with pytest.raises(ManifestError) as err:
        bake.run_bake(bake.plan_bake(bar / "scene", path), replace=False, timeout=HANG)
    assert "reflection point 'buried'" in str(err.value)
    assert "'block/body'" in str(err.value)
    assert not (bar / "scene" / "bake").exists()
    assert not (bar / "scene" / "bake.partial").exists()


def test_a_point_under_an_open_sheet_does_not_stop_the_bake(world):
    """A still sheet of one polygon (open: it has no inside) above the point, as a ceiling plane
    or a table top made as a sheet would be: the bake finishes and writes the pictures."""
    under = {"under_sheet": [0.5, -0.5, 0.5]}  # below the 2 m sheet at y 0, clear of the block
    data = stage(points=under, layers=("area",), name="sheet_seen_below")
    folder, info, _ = world("sheet", data, world.sheet())
    assert info["reflections"]["under_sheet"]["pictures"] == {
        "area": "reflect-under_sheet-area.exr"}
    assert picture(folder, info, "under_sheet", "area").shape == (SIZE // 2, SIZE, 3)


def test_a_placement_takes_its_nearest_point(world):
    _, info, _ = main_bake(world)
    # the block's centre is nearer `far`; its origin, on the slab, is nearer `above`
    assert "block" in info["reflections"]["far"]["placements"]
    assert "block" not in info["reflections"]["above"]["placements"]


def test_placement_reflection_overrides_nearest(world):
    _, info, _ = main_bake(world)
    # the slab's centre is nearer `above`, but the stage names `far` for it
    assert info["reflections"]["far"]["placements"] == ["slab", "block"]
    assert info["reflections"]["above"]["placements"] == []


def test_a_black_layer_is_black_not_nan(world):
    folder, info, printed = main_bake(world)
    pic = picture(folder, info, "above", "under")
    assert not np.isnan(pic).any()
    assert pic.max() == 0.0
    assert "REFLECT above under: mean radiance 0, 64x32, " in printed


def test_no_block_no_file(world):
    folder, info, _ = world("plain", stage(points={}))
    assert not list(folder.glob("reflect-*"))
    assert "reflections" not in info and "reflection_units" not in info


def test_the_light_pictures_are_the_same_with_reflections(world):
    """The reflection renders put the scene back as the light bake left it: each layer's
    picture equals, pixel for pixel, the one baked from the same stage with no points."""
    folder, info, _ = main_bake(world)
    plain, plain_info, _ = world("plain", stage(points={}))
    for layer in ("area", "under"):
        a = read_exr(folder / info["layers"][layer]["picture"])
        b = read_exr(plain / plain_info["layers"][layer]["picture"])
        assert np.array_equal(a, b), layer


def test_the_normal_links_are_cut_again_after_a_picture(tmp_path):
    """The `grained` scene of `test_bake_normals.py` (an oak slab whose material links a normal
    picture) baked with two layers of one light: the picture renders with the links back, and the
    second layer's light bake must find them cut again. Its light pictures equal those of the same
    bake with no point."""
    from test_bake_normals import bake_to, build_grained

    built = tmp_path / "built"
    build_grained(built)
    stage = tmp_path / "built-work" / "stage.json"
    plan = bake.plan_bake(built / "scene", stage)
    lights = [*plan.lights, {**plan.lights[0], "id": "low.again", "layer": "again"}]
    point = {"id": "mid", "position": [0.0, 0.5, 0.0], "size": SIZE, "samples": SAMPLES}
    two = {"layers": ["lamp", "again"], "lights": lights}
    with_point = bake_to(built, stage, tmp_path / "with", **two, reflections=[point])
    without = bake_to(built, stage, tmp_path / "without", **two)
    assert sorted(with_point["reflections"]["mid"]["pictures"]) == ["again", "lamp"]
    for layer in ("lamp", "again"):
        a = read_exr(tmp_path / "with" / f"{layer}.exr")
        b = read_exr(tmp_path / "without" / f"{layer}.exr")
        assert a.max() > 0
        assert np.array_equal(a, b), layer
    assert without.keys() == with_point.keys() - {"reflections", "reflection_units"}
    # and the picture shows the bump: it equals the one from a bake that never cuts the links
    kept = bake_to(built, stage, tmp_path / "kept", **two, reflections=[point], skip=["normals"])
    for layer in ("lamp", "again"):
        name = with_point["reflections"]["mid"]["pictures"][layer]
        assert name == kept["reflections"]["mid"]["pictures"][layer]
        a = read_exr(tmp_path / "with" / name)
        assert a.max() > 0
        assert np.array_equal(a, read_exr(tmp_path / "kept" / name)), layer
