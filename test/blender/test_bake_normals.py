"""The light bake holds light on the mesh's own normal: a pattern's normal picture stays out of
the light map (the light map is far too coarse to hold it), and the baked file keeps it.

Three bakes of the `grained` scene (`grained_build.py`: a 1 m oak slab under a low area light)
over the slab's covered texels: (a) as shipped; (b) with `skip: ["normals"]`; (c) as shipped from
a copy whose pack .glb has no `normalTexture`. The bakes share one seed, so a difference between
them is the bump alone (no sampling noise): (b) must differ from (c), and (a) must equal (c).
The shared materials fixture is not used: its plank is about 40 texels, too small to show a grain.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import read_exr
from run_limits import HANG
from test_bake_unwrap import corner_uv, pixels, uv_areas
from test_materials_fixture import FIXTURE, rewrite_glb_json

from model_kit import bake
from model_kit.bars_build import install_bar
from model_kit.blender import runner

pytestmark = pytest.mark.blender

HERE = Path(__file__).resolve().parent
# CHOICE: planks 0.1 m wide on a 0.5 m tile at 400 px per metre, so the normal picture holds a
# groove at every plank seam.
OAK = {"oak": {"base": [0.8, 0.6, 0.4], "metal": 0.0, "roughness": 0.55,
               "why": "a test value, chosen to exercise the field",
               "pattern": {"name": "wood_grain", "tile_m": [0.5, 0.5], "px_per_m": 400.0,
                           "params": {"light": [0.45, 0.28, 0.14], "dark": [0.2, 0.1, 0.05],
                                      "plank_m": 0.1}}}}
STAGE = {
    "stage": 1, "layout": "plot", "mode": "full",
    "texels_per_m": 64,  # CHOICE: dense, so the 1 m slab is a 64 texel square
    "samples": 16, "seed": 1, "layers": ["lamp"], "live": [],
    "lights": {"low": {
        # CHOICE: a low light along +x, so a tilted normal changes the light strongly
        "kind": "area", "position": [1.5, 0.3, 0.0], "direction": [-1.5, -0.3, 0.0],
        "size": [1.0, 1.0], "layer": "lamp"}},
    # CHOICE: straight above the slab, so every texel of its top is seen
    "cameras": {"top": {"position": [0, 1.5, 0.01], "target": [0, 0, 0], "fov_deg": 60,
                        "aspect": 1}},
}


def build_grained(folder: Path) -> None:
    """Build the scene into `folder`: `scene/` and `grained.glb`. The stage is written beside it,
    in `<folder>-work/stage.json`."""
    work = folder.parent / f"{folder.name}-work"
    work.mkdir()
    (work / "materials.json").write_text(json.dumps({"materials": OAK}))
    (work / "stage.json").write_text(json.dumps(STAGE))
    folder.mkdir()
    style = FIXTURE / "style.json"
    install_bar(folder, "grained", tmp=work / "tmp", script=HERE / "grained_build.py",
                style=style,
                args=lambda out, scene: [str(out), str(scene), str(style),
                                         str(work / "materials.json")],
                sources=[HERE / "grained_build.py"], timeout=HANG)


def bake_to(folder: Path, stage: Path, out: Path, **spec_edit) -> dict:
    """Bake the scene in `folder` into `out`, with `spec_edit` set on the bake spec."""
    spec = bake.plan_bake(folder / "scene", stage).spec()
    spec["out"] = str(out)
    # The three bakes share one seed and are compared byte for byte, so they run on the CPU: a GPU
    # render does not repeat exactly (see `test_bake_layers.py`).
    spec["device"] = "CPU"
    spec.update(spec_edit)
    result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
    assert result.ok, result.log[-2000:]
    return json.loads((out / "bake.json").read_text())


def slab_texels(out: Path, info: dict) -> tuple[np.ndarray, np.ndarray]:
    """The (rows, columns) of the slab's seen texels in a picture read by `read_exr`."""
    uv = corner_uv(out / f"{info['layout']}.glb", "slab/slab", info["uv_channel"]["slab/slab"])
    px = pixels(uv[uv_areas(uv) > 0], info["size"])
    return np.array([y for _, y in px]), np.array([x for x, _ in px])


@pytest.fixture(scope="module")
def bakes(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("normals")
    built = root / "built"
    build_grained(built)
    stage = root / "built-work" / "stage.json"
    flat = root / "flat"
    shutil.copytree(built, flat)

    def strip(js):
        found = 0
        for material in js["materials"]:
            if "normalTexture" in material:
                del material["normalTexture"]
                found += 1
        assert found, "the scene's pack .glb has no normalTexture"

    rewrite_glb_json(built / "grained.glb", flat / "grained.glb", strip)
    info = {"a": bake_to(built, stage, root / "a"),
            "b": bake_to(built, stage, root / "b", skip=["normals"]),
            "c": bake_to(flat, stage, root / "c")}
    return {"root": root, "info": info}


def test_bumps_stay_out_of_the_light_map(bakes):
    root, info = bakes["root"], bakes["info"]
    where = slab_texels(root / "c", info["c"])
    a, b, c = (read_exr(root / k / "lamp.exr")[where] for k in "abc")
    with_bump = float(np.sqrt(np.mean((b - c) ** 2)))
    cut = float(np.sqrt(np.mean((a - c) ** 2)))
    print(f"RMS b-c {with_bump:.6g}, a-c {cut:.6g}, max|a-c| {np.abs(a - c).max():.6g}, "
          f"texels {len(where[0])}")
    # The bakes share one seed, so a difference holds no sampling noise: it is the bump alone.
    assert with_bump > 0, "the scene's bump is not visible to the bake"
    assert np.array_equal(a, c), "the light map still holds the bump"


def test_the_shipped_material_keeps_its_links(bakes):
    data = (bakes["root"] / "a" / "plot.glb").read_bytes()
    size = int.from_bytes(data[12:16], "little")
    js = json.loads(data[20:20 + size])
    oak = [m for m in js["materials"] if m.get("extras", {}).get("material") == "oak"]
    assert oak, "no baked material has the key oak"
    assert all("normalTexture" in m for m in oak), oak
