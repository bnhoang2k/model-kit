"""The unwrap's cost must follow the mesh's size, not its size times its number of regions.

A faceted mesh has one smooth region per face. The unwrap once re-read the whole mesh for each
region, so a 60,000-triangle statue never finished. This counts the whole-mesh steps on a sheet of
200 separate quads, then on the same sheet cut into twice as many, so the test does not depend on
how fast the machine is.

A region laid by hand (one with a needle that the solver spoiled) once read the whole mesh again,
so a part of many thin slats took minutes. Its test counts the array elements numpy handles for
each region, on a few needled strips and on four times as many.
"""

import json
from pathlib import Path

import pytest
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner

pytestmark = pytest.mark.blender

QUADS = 200

SCRIPT = """
import json
from pathlib import Path

import bmesh
import bpy
import numpy as np

from model_kit.blender import runner

source, quads, pieces = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

calls = {"next_loops": 0, "uv_area": 0, "pack_at": 0}
for name in calls:
    def counted(*args, _name=name, _real=ns[name], **kw):
        calls[_name] += 1
        return _real(*args, **kw)
    ns[name] = counted

bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
# Each 0.1 m cell is cut into `pieces` quads, 0.01 m apart (touching quads would weld into one
# region): the same sheet, more regions.
pitch = 0.1 / int(pieces)
wide = pitch - 0.01
for i in range(int(quads)):
    x, y = (i % 20) * 0.2, (i // 20) * 0.2
    for k in range(int(pieces)):
        vs = [bm.verts.new((x + k * pitch + a, y + b, 0.0))
              for a, b in ((0, 0), (wide, 0), (wide, 0.1), (0, 0.1))]
        bm.faces.new(vs)
me = bpy.data.meshes.new("sheet")
bm.to_mesh(me)
bm.free()
ob = bpy.data.objects.new("sheet", me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.update()
seen = np.ones(len(me.polygons), dtype=bool)
ns["unwrap"]({"placements": [{"id": "p", "px_per_unit": 64.0}], "cameras": []}, {"p": [ob]},
             {ob.name: seen})
print("COST " + json.dumps(calls), flush=True)
runner.done()
"""


CORDS_SCRIPT = SCRIPT[:SCRIPT.index("calls = ")] + """
work = {"part_geometry": 0, "faces_weighed": 0}
geometry, weigh = ns["part_geometry"], ns["vertex_shows"]


def read(ob):
    work["part_geometry"] += 1
    return geometry(ob)


def weighed(faces, shows):
    work["faces_weighed"] += len(faces)
    return weigh(faces, shows)


ns["part_geometry"], ns["vertex_shows"] = read, weighed
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
for i in range(int(quads)):  # open tubes of 8 sides, 0.1 m apart, in one mesh
    bmesh.ops.create_cone(bm, cap_ends=False, segments=8, radius1=0.02, radius2=0.02, depth=0.05)
    bm.verts.ensure_lookup_table()
    for v in bm.verts[16 * i:]:
        v.co.x += 0.1 * i
for f in bm.faces:
    f.smooth = True
me = bpy.data.meshes.new("cords")
bm.to_mesh(me)
bm.free()
ob = bpy.data.objects.new("cords", me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.update()
seen = np.ones(len(me.polygons), dtype=bool)
camera = {"position": [0.5, -3.0, 0.5], "target": [0.5, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
          "fov_deg": 60.0, "aspect": 1.0}
ns["unwrap"]({"placements": [{"id": "p", "px_per_unit": 64.0}], "cameras": [camera]},
             {"p": [ob]}, {ob.name: seen})
work["faces"] = len(me.polygons)
print("COST " + json.dumps(work), flush=True)
runner.done()
"""


NEEDLED_SCRIPT = SCRIPT[:SCRIPT.index("calls = ")] + """
# the elements of every array numpy takes in or gives back in the unwrap's own module
work = {"elements": 0, "laid": 0}


def sized(x):
    return x.size if isinstance(x, np.ndarray) else 0


class Counted:
    def __getattr__(self, name):
        real = getattr(np, name)
        if isinstance(real, (type, np.ufunc)) or not callable(real):
            return real

        def call(*args, **kw):
            out = real(*args, **kw)
            work["elements"] += sum(map(sized, args)) + sized(out)
            return out
        return call


unroll = ns["unroll"]


def laid(*args):
    work["laid"] += 1
    return unroll(*args)


ns["np"], ns["unroll"] = Counted(), laid
bpy.ops.wm.read_factory_settings(use_empty=True)
points, faces = [], []
for i in range(int(quads)):  # flat strips 1 m long, each a 0.1 mm quad beside a 20 mm one
    x, y, k = (i % 20) * 0.05, (i // 20) * 1.2, len(points)
    points += [(x, y, 0.0), (x + 1e-4, y, 0.0), (x + 1e-4, y + 1.0, 0.0), (x, y + 1.0, 0.0),
               (x + 0.0201, y, 0.0), (x + 0.0201, y + 1.0, 0.0)]
    faces += [(k, k + 1, k + 2), (k, k + 2, k + 3), (k + 1, k + 4, k + 5), (k + 1, k + 5, k + 2)]
me = bpy.data.meshes.new("sheet")
me.from_pydata(points, [], faces)
ob = bpy.data.objects.new("sheet", me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.update()
seen = np.ones(len(me.polygons), dtype=bool)
ns["unwrap_regions"]([(ob, seen, 512.0)], lambda o, chosen: np.ones(len(chosen)))
print("COST " + json.dumps(work), flush=True)
runner.done()
"""


def count_needled(tmp_path: Path, strips: int) -> dict:
    """Unwrap `strips` needled strips, one region each, and return the elements counted."""
    script = tmp_path / f"needled_{strips}.py"
    script.write_text(NEEDLED_SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), str(strips), "1"], timeout=HANG)
    assert result.ok, result.log
    assert f"REGIONS sheet: disk {strips}" in result.log
    line = next(ln for ln in result.log.splitlines() if ln.startswith("COST "))
    work = json.loads(line[len("COST "):])
    assert work["laid"] == strips, work  # the solver spoiled every strip
    return work


def test_a_region_laid_by_hand_costs_its_own_size(tmp_path: Path):
    few, many = 50, 200
    per_few = count_needled(tmp_path, few)["elements"] / few
    per_many = count_needled(tmp_path, many)["elements"] / many
    # Work that follows each region's size, plus work done once per mesh, can only spread thinner
    # over more regions. Work that reads the mesh once per region grows with their number.
    assert per_many <= per_few, (per_few, per_many)


def count_calls(tmp_path: Path, pieces: int) -> dict:
    """Unwrap the sheet of QUADS cells, each cut into `pieces` quads (so QUADS * pieces regions of
    one sheet of one size), and return the whole-mesh steps counted."""
    script = tmp_path / f"count_unwrap_{pieces}.py"
    script.write_text(SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), str(QUADS), str(pieces)], timeout=HANG)
    assert result.ok, result.log
    assert f"REGIONS sheet: disk {QUADS * pieces}" in result.log
    line = next(ln for ln in result.log.splitlines() if ln.startswith("COST "))
    return json.loads(line[len("COST "):])


def test_unwrap_reads_each_mesh_a_fixed_number_of_times(tmp_path: Path):
    once, twice = count_calls(tmp_path, 1), count_calls(tmp_path, 2)
    for calls in (once, twice):
        # four readers, each once per mesh: the smooth regions, the unwrap, the straight layout of
        # turned bands (`lay_rows`) and the final scaling
        assert calls["next_loops"] <= 4, calls
        # `uv_area` reads the mesh once for the total and once per packing try (`pack_at` is
        # called once per try)
        assert calls["uv_area"] == 1 + calls["pack_at"], calls
    # Twice the regions on the same sheet: no reader runs once per region
    assert twice["next_loops"] == once["next_loops"], (once, twice)
    # Twice the regions on the same sheet: the tries follow the atlas, so they do not grow.
    assert twice["pack_at"] <= once["pack_at"], (once, twice)


def test_choosing_the_cuts_reads_each_mesh_once_however_many_tubes_it_has(tmp_path: Path):
    """The picture share of a tube's vertices once took a walk over the whole mesh for each tube,
    so a mesh of many cords cost its size times its cords."""
    script = tmp_path / "cords.py"
    script.write_text(CORDS_SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), "12", "1"], timeout=HANG)
    assert result.ok, result.log
    assert "REGIONS cords: tube 12" in result.log
    line = next(ln for ln in result.log.splitlines() if ln.startswith("COST "))
    work = json.loads(line[len("COST "):])
    assert work["faces_weighed"] == work["faces"], work
    # one read for the tree the rays are cast in, one for the triangles they are cast from
    assert work["part_geometry"] == 2, work
