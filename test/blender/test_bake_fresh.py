"""A bake just made is no stale one: `bake-files` finds nothing on it, whatever moves the corners of
the pack's .glb on their way through the bake. And a rigged piece that stands still is lit at rest."""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from run_limits import HANG

from model_kit import bake
from model_kit.bars_build import install_bar
from model_kit.core.bake_record import BOX_OFF, MANIFEST
from model_kit.core.checks import bake_files
from model_kit.core.manifest import Layout, LayoutPlacement
from model_kit.core.scene import load_scene
from model_kit.core.writer import write_layout

pytestmark = pytest.mark.blender

BARS = Path(__file__).resolve().parents[2] / "bars"
SHOP = Path(__file__).resolve().parents[1] / "core" / "fixtures" / "shop.style.json"

# A piece of three parts, 0.3 m in size and turned, that stands 60 m from the origin of its file.
FAR = """
import math
from pathlib import Path
from mathutils import Quaternion
from model_kit.blender import build, runner
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Listed, Recipe, View

out, scene = (Path(a) for a in runner.script_args())
build.reset()
fill = build.slots({"Fill": (0.8, 0.45, 0.2)})["Fill"]
pack = build.PackBuilder("far", 0.5, out, None, crease_deg=35)
root = build.piece("Far")
for i, part in enumerate(("body", "lid", "knob")):
    ob = build.mesh_obj(part, build.box_bm(-0.15, 0.15, 0, 0.3, -0.15, 0.15), fill, root,
                        props={"listed": part, "group": part, "shape": "box"})
    ob.location = (0.11 * i, 0.03 * i, 0.31 * i)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Quaternion((0.3, 0.5, 1), 0.35 * i)
root.location, root.rotation_euler = (48.0, -36.0, 0.0), (0, 0, math.radians(37.3))
pack.register(root, view=View(1.0, "arm's length"), origin="floor", recipe=Recipe("assembly", "build.py"),
              listed=[Listed(p, "A part", "a drawing", 0.1, None) for p in ("body", "lid", "knob")],
              done="d", size_class="piece", kind="box")
export_pieces(pack.finish(["Far"]), scene, pieces=["Far"])
runner.done()
"""


def stand(folder: Path, pack: str, piece: str, at, look: float, second=None) -> None:
    """One placement of the piece, turned, one more at `second` when given, and four cameras round
    the first `look` metres away."""
    layouts = folder / "scene" / "layouts"
    layouts.mkdir(exist_ok=True)
    x, y, z = at
    write_layout(Layout(name="one", frame="gltf", stands={}, placements={k: LayoutPlacement(
        k, pack, piece, tuple(p), (0.0, 0.3826834323650898, 0.0, 0.9238795325112867))
        for k, p in (("it", at), ("two", second)) if p is not None}),
        layouts / "one.json")
    (folder / "stage.json").write_text(json.dumps({
        "stage": 1, "layout": "one", "mode": "full", "texels_per_m": 32, "samples": 2, "seed": 1,
        "layers": ["key"], "live": [],
        "lights": {"sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0.2, -1, 0.1],
                           "layer": "key"}},
        "cameras": {f"c{i}": {"position": [x + dx, y + 0.8, z + dz], "target": [x, y + 0.4, z],
                              "fov_deg": 50, "aspect": 1}
                    for i, (dx, dz) in enumerate([(look, 0), (-look, 0), (0, look), (0, -look)])}}))


def bake_of(folder: Path):
    bake.run_bake(bake.plan_bake(folder / "scene", folder / "stage.json"), replace=True, timeout=HANG)
    return load_scene(folder / "scene")


def stale(ctx) -> list[str]:
    return [f.item for f in bake_files.BakeFiles().run(ctx) if f.rule == bake_files.STALE]


def nudged(ctx, by: float):
    layout = ctx.layouts["one"]
    it = layout.placements["it"]
    x, y, z = it.position
    moved = dataclasses.replace(it, position=(x + by, y, z))
    return dataclasses.replace(ctx, layouts={"one": dataclasses.replace(
        layout, placements={**layout.placements, "it": moved})})


def test_a_rigged_piece_that_stands_still_is_lit_at_rest(tmp_path):
    """Its corners hang from its joints, not from its node. The clip of the second copy starts with
    the arms turned 80 degrees: the light is the same, because the piece is baked at rest. A second figure stands beside it, with
    bones of the same names, and neither is read at the other's place."""
    pictures = []
    for name in ("plain", "raised"):
        folder = tmp_path / name
        shutil.copytree(BARS / "03-chibi", folder)
        if name == "raised":
            raise_arms(folder / "chibi.glb")
        stand(folder, "chibi", "chibi", (1.5, 0.0, -0.5), 2.0,
              second=(3.0, 0.0, 0.2))
        ctx = bake_of(folder)
        assert ctx.bake.positions and stale(ctx) == [] and ctx.bake.box_off == {}
        assert stale(nudged(ctx, 0.001))
        pictures.append(ctx.bake.layers["key"].pixels)
    assert np.array_equal(*pictures)


def raise_arms(path: Path) -> None:
    """Turn every arm key of the .glb's clip by 80 degrees, and leave its rest pose alone."""
    from model_kit.core.glb import GlbFile
    glb = GlbFile(path)
    js, data = glb.json, bytearray(glb.data)
    start, turned = data.index(b"BIN\0") + 4, 0
    s, c = np.sin(np.radians(40)), np.cos(np.radians(40))
    for channel in js["animations"][0]["channels"]:
        name = js["nodes"][channel["target"]["node"]]["name"]
        if channel["target"]["path"] != "rotation" or not name.startswith("arm."):
            continue
        keys = js["accessors"][js["animations"][0]["samplers"][channel["sampler"]]["output"]]
        at = start + js["bufferViews"][keys["bufferView"]].get("byteOffset", 0) + keys.get("byteOffset", 0)
        x, y, z, w = np.frombuffer(bytes(data[at:at + 16 * keys["count"]]), "<f4").reshape(-1, 4).T
        data[at:at + 16 * keys["count"]] = np.stack(
            [w * s + x * c, y * c + z * s, z * c - y * s, w * c - x * s], axis=1).astype("<f4").tobytes()
        turned += 1
    assert turned == 2
    path.write_bytes(bytes(data))


@pytest.mark.held("bars/01-strat")
def test_a_compressed_pack_s_fresh_bake_is_not_stale(tmp_path, capsys):
    """Draco moves each corner by up to its own step. The bake measures by how much and records it,
    so a move of twice that is found."""
    folder = tmp_path / "strat"
    shutil.copytree(BARS / "01-strat", folder)
    stand(folder, "strat", "Strat", (0.0, 0.0, 0.0), 2.0)
    ctx = bake_of(folder)
    off = json.loads((folder / "scene" / "bake" / MANIFEST).read_text())[BOX_OFF]["it"]
    assert 0.0 < off < 1e-3
    assert "SHAPE it: its baked parts stand up to" in capsys.readouterr().out
    assert stale(ctx) == []
    assert stale(nudged(ctx, 2.5 * off))


def test_a_pack_built_far_from_the_origin_is_not_stale(tmp_path):
    """Its parts stand 60 m out in the pack's file, so the file and the scene folder each hold them
    to a rounding of 60 m; the layout puts the piece at the middle."""
    folder, script = tmp_path / "far", tmp_path / "far.py"
    folder.mkdir()
    script.write_text(FAR)
    install_bar(folder, "far", tmp=tmp_path / "tmp", script=script, style=SHOP,
                args=lambda out, scene: [str(out), str(scene)], sources=[script], timeout=HANG)
    stand(folder, "far", "Far", (0.1, 0.0, 0.1), 1.5)
    ctx = bake_of(folder)
    assert stale(ctx) == []
    assert stale(nudged(ctx, 0.001))
