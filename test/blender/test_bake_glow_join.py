"""The bake joins objects by the lights they glow for, and leaves the scene as it found it.

Blender links a light away from an object, not from a part of one, so a glow part must be its own
joined object. This runs the bake's light step on five plates (a floor, and a shade and a bulb
for each of two lamps) and watches what is selected at each bake, what each light is linked
away from, and what the scene holds before and after. That Cycles then keeps each link to its
own light was measured on its own; this test pins which objects each light is linked away from.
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
    box = co * [0.16, 0.9] + [tile / 5 + 0.02, 0.05]
    uv.data.foreach_set("uv", box.reshape(-1))
    ob = bpy.data.objects.new(name, me)
    ob.location = location
    bpy.context.scene.collection.objects.link(ob)
    return ob


names = ["floor/body", "a/shade", "b/shade", "a/bulb", "b/bulb"]
plates = [plate(n, i, (i - 2.0, 0.0, 0.0)) for i, n in enumerate(names)]
bpy.context.view_layer.update()


def light(lid, glow):
    return {"id": lid, "kind": "point", "position": [0.0, 4.0, 0.0], "direction": None,
            "size": None, "cone_deg": None, "blend": None, "radius_m": 0.1, "sky_ground": None,
            "layer": "lamp", "glow": glow, "scale": 1.0}


lights = [light("a.bulb", ["a/bulb", "a/shade"]), light("b.bulb", ["b/bulb", "b/shade"])]


def state():
    return {"objects": sorted(o.name for o in bpy.data.objects), "meshes": len(bpy.data.meshes),
            "materials": sorted(m.name for m in bpy.data.materials),
            "collections": sorted(c.name for c in bpy.data.collections)}


before = state()
seen = {ob.name: np.full(len(ob.data.polygons), not ob.name.endswith("/bulb")) for ob in plates}
objs = [ob for ob in plates if seen[ob.name].any()]
joined, hidden = ns["join_targets"](objs, ns["glow_groups"](lights))
targets = {li["id"]: sorted(ob.name for ob in ns["glow_targets"](li, joined)) for li in lights}
ns["drop_joined"](joined, hidden)
try:
    ns["glow_targets"](light("c.bulb", ["c/ghost"]), {})
    missing = None
except ns["ManifestError"] as err:
    missing = str(err)

spec = {"out": out, "samples": 8, "seed": 1, "layers": ["lamp"], "lights": lights,
        "mode": "full", "device": "CPU"}
ns["bake_layers"](spec, {"p": plates}, seen, SIZE)
print("JOIN " + json.dumps({"selected": selected, "targets": targets, "missing": missing,
                            "before": before, "after": state()}), flush=True)
runner.done()
"""


@pytest.fixture(scope="module")
def seen(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("glow_join")
    script = tmp / "glow_join.py"
    script.write_text(SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), str(tmp / "out")], timeout=HANG)
    assert result.ok, result.log[-3000:]
    line = next(ln for ln in result.log.splitlines() if ln.startswith("JOIN "))
    return json.loads(line[len("JOIN "):])


def test_objects_join_by_the_lights_they_glow_for(seen):
    assert seen["selected"] == [3, 3]  # floor, a's shade, b's shade: three joined objects, two seeds


def test_a_light_shines_only_through_its_own_glow_parts(seen):
    a, b = set(seen["targets"]["a.bulb"]), set(seen["targets"]["b.bulb"])
    assert len(a) == 2 and len(b) == 2  # its joined shade and its unseen bulb
    assert "a/bulb" in a and "b/bulb" in b
    assert not a & b  # lamp a's shade still shadows lamp b's light


def test_the_scene_is_left_as_it_was(seen):
    assert seen["after"] == seen["before"]  # objects, meshes, materials and collections


def test_a_glow_name_that_is_no_object_is_refused(seen):
    assert seen["missing"] is not None and "c/ghost" in seen["missing"]
    assert "c.bulb" in seen["missing"]
