"""Run in Blender by `test_bake_cut_frame.py`: build one scene's parts from a JSON file, run the
bake's contact cut (`bake_cut.cut_and_see`) with a stand-in for the cameras, and write what the
test reads as JSON.

Arguments after `--`: the parts file (`{name: {"verts": [[x, y, z]], "faces": [[i]]}}`, world
metres, each part one object at the origin) and the output file.

The stand-in for the cameras: a polygon is unseen when a ray along its normal, from `BACK` behind
its centre to `BACK` in front, meets another part. A camera cannot see a face that another part
lies on, and a ray started behind the face still meets that part when the cut has lifted the
face's centre a little off its place.

Each part is its own placement. Written: the `CUT` lines the cut printed; the area each part's
cut left unseen (`cut_and_see`'s report); for each part, the area of the other parts' polygons
that lie on it (every corner within the weld tolerance of its surface before the cut, plus what
float32 storage can move the two points, facing it)
the sum of their perimeters and the part's own weld tolerance (as `cut_faces` takes it); and for every corner the cut made, its distance from the plane of
the nearest polygon of the part before the cut (float64; Newell's normal through the mean of that
polygon's corners) and its distance from the object's origin.
"""

import contextlib
import io
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from model_kit.blender import bake_cut, runner
from model_kit.core.islands import WELD
from model_kit.core.tolerances import FLOAT32_EPS

BACK = 5e-4  # CHOICE: half a millimetre, less than any wall of the test's parts (1 mm and more)
NEAR = 1e-5  # CHOICE: how far from a corner the source polygons are looked for; the derived
# bound is below 1e-7 m for these parts, and a corner farther than this counts as off every one

parts_path, out_path = runner.script_args()
parts = json.loads(Path(parts_path).read_text())
objs = []
for name, part in parts.items():
    me = bpy.data.meshes.new(name)
    me.from_pydata(part["verts"], [], part["faces"])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    objs.append(ob)
bpy.context.view_layer.update()

source = {}
for ob in objs:
    me = ob.data
    co = np.array([tuple(v.co) for v in me.vertices], dtype=np.float64)
    polys = [list(p.vertices) for p in me.polygons]
    planes = []
    for p in polys:
        c = co[p]
        q = c - c.mean(axis=0)
        n = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
        planes.append((c.mean(axis=0), n / np.linalg.norm(n)))
    source[ob.name] = (len(co), planes, BVHTree.FromPolygons([tuple(x) for x in co], polys))
extent = {ob.name: float(np.ptp(np.array([tuple(v.co) for v in ob.data.vertices]), axis=0).max())
          for ob in objs}
contact = {}
for ob in objs:
    tree = source[ob.name][2]
    area = outline = 0.0
    for o in objs:
        if o is ob:
            continue
        tol = WELD * max(extent[ob.name], extent[o.name])
        for p in o.data.polygons:
            cs = [o.data.vertices[i].co for i in p.vertices]
            # each corner, and the surface point it lies on, as float32 holds them: within
            # `FLOAT32_EPS / 2 x |x|` of its place per rounding, rounded as a stored corner (once,
            # plus up to sqrt(3) more for an object's rotation) and once more in world space
            hits = [tree.find_nearest(c, tol + FLOAT32_EPS * (2.0 + math.sqrt(3.0)) * c.length)
                    for c in cs]
            if all(h[0] is not None and h[1].dot(p.normal) < 0 for h in hits):
                area += p.area
                outline += sum((cs[k] - cs[k - 1]).length for k in range(len(cs)))
    contact[ob.name] = [area, outline, WELD * extent[ob.name]]


def see(spec, still):
    flags = {}
    for obs in still.values():
        for ob in obs:
            others = [BVHTree.FromPolygons([tuple(v.co) for v in o.data.vertices],
                                           [tuple(p.vertices) for p in o.data.polygons])
                      for o in objs if o is not ob]
            seen = []
            for p in ob.data.polygons:
                n = Vector(p.normal)
                start = Vector(p.center) - n * BACK
                seen.append(not any(t.ray_cast(start, n, 2 * BACK)[0] is not None for t in others))
            flags[ob.name] = np.array(seen)
    return flags


printed = io.StringIO()
with contextlib.redirect_stdout(printed):
    _, report = bake_cut.cut_and_see({}, {ob.name: [ob] for ob in objs}, see)
lines = [line for line in runner.reported(printed.getvalue()) if line.startswith("CUT")]
print("\n".join(lines))

corners = {}
for ob in objs:
    first, planes, tree = source[ob.name]
    rows = []
    for v in ob.data.vertices[first:]:
        p = np.array(tuple(v.co), dtype=np.float64)
        near = tree.find_nearest_range(v.co, NEAR)
        off = min((abs(float((p - planes[i][0]) @ planes[i][1])) for _, _, i, _ in near),
                  default=float("inf"))
        rows.append([off, float(np.linalg.norm(p))])
    corners[ob.name] = rows
hidden = {name: row["hidden_area"] for name, row in report.items()}
Path(out_path).write_text(json.dumps({"lines": lines, "corners": corners, "hidden": hidden,
                                      "contact": contact}))
runner.done()
