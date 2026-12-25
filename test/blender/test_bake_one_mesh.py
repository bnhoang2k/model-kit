"""The bake lights one joined copy of its targets, and leaves the scene as it found it.

Blender's bake operator calls Cycles once per selected object, and each call works over the whole
image. The valley's 729 objects took 783 s that way and 3.3 s joined. This runs the bake's light
step on three plates and watches what is selected at each bake.
"""

import json

import pytest
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner

pytestmark = pytest.mark.blender

SCRIPT = """
import json
from pathlib import Path

import bmesh
import bpy
import numpy as np

from model_kit.blender import runner

source, out = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

selected = []
real_bake_once = ns["bake_once"]
def watched(image, seed, samples):
    selected.append(len(bpy.context.selected_objects))
    return real_bake_once(image, seed, samples)
ns["bake_once"] = watched

bpy.ops.wm.read_factory_settings(use_empty=True)
SIZE = 32


def plate(name, tile, location):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=0.5)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    uv = me.uv_layers.new(name=ns["LIGHTMAP"])
    co = np.array([v.co[:2] for v in me.vertices])[[lo.vertex_index for lo in me.loops]] + 0.5
    box = co * [0.28, 0.9] + [tile / 3 + 0.02, 0.05]
    uv.data.foreach_set("uv", box.reshape(-1))
    ob = bpy.data.objects.new(name, me)
    ob.location = location
    bpy.context.scene.collection.objects.link(ob)
    return ob


near = plate("near", 0, (0.0, 0.0, 2.0))  # right under the light
far = plate("far", 1, (3.0, 0.0, 0.0))
linked = plate("linked", 2, (-3.0, 0.0, 0.0))
near.data.materials.append(bpy.data.materials.new("on the mesh"))
linked.data.materials.append(bpy.data.materials.new("on the mesh too"))
linked.material_slots[0].link = "OBJECT"
linked.material_slots[0].material = bpy.data.materials.new("on the object")
bpy.context.view_layer.update()

targets = [near, far, linked]
before = {"objects": sorted(o.name for o in bpy.data.objects), "meshes": len(bpy.data.meshes),
          "materials": sorted(m.name for m in bpy.data.materials),
          "collections": sorted(c.name for c in bpy.data.collections)}
light = {"id": "sun", "kind": "point", "position": [0.0, 4.0, 0.0], "direction": None,
         "size": None, "cone_deg": None, "blend": None, "radius_m": 0.1, "sky_ground": None,
         "layer": "sun", "glow": [], "scale": 1.0}
spec = {"out": out, "samples": 8, "seed": 1, "layers": ["sun"], "lights": [light], "mode": "full",
        "device": "CPU"}
ns["bake_layers"](spec, {"p": targets}, {o.name: np.ones(len(o.data.polygons), bool) for o in targets},
                  SIZE)

image = bpy.data.images.load(str(Path(out) / "sun.exr"))
px = np.empty(SIZE * SIZE * 4, dtype=np.float32)
image.pixels.foreach_get(px)
red = px.reshape(SIZE, SIZE, 4)[:, :, 0]
means = [float(red[8:24, int(SIZE * (t / 3 + 0.08)):int(SIZE * (t / 3 + 0.26))].mean()) for t in range(3)]
bpy.data.images.remove(image)
print("ONE " + json.dumps({
    "selected": selected, "means": means, "hidden": [o.hide_render for o in targets],
    "before": before,
    "after": {"objects": sorted(o.name for o in bpy.data.objects), "meshes": len(bpy.data.meshes),
              "materials": sorted(m.name for m in bpy.data.materials),
              "collections": sorted(c.name for c in bpy.data.collections)}}), flush=True)
runner.done()
"""


@pytest.fixture(scope="module")
def seen(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("one_mesh")
    script = tmp / "one_mesh.py"
    script.write_text(SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), str(tmp / "out")], timeout=HANG)
    assert result.ok, result.log[-3000:]
    line = next(ln for ln in result.log.splitlines() if ln.startswith("ONE "))
    return json.loads(line[len("ONE "):])


def test_each_bake_lights_one_object(seen):
    assert seen["selected"] == [1, 1]  # two seeds, one joined object each


def test_every_plate_keeps_its_own_place_in_the_light(seen):
    near, far, linked = seen["means"]
    assert far > 0 and linked > 0
    assert near > 3 * max(far, linked), seen["means"]


def test_the_scene_is_left_as_it_was(seen):
    assert seen["after"] == seen["before"]
    assert seen["hidden"] == [False, False, False]
