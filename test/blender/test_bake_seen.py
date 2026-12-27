"""The bake's ring, run for real in Blender: a polygon a stage camera sees only in part is baked.

`see` marks a polygon when one of its grid rays, or a ray to its centroid, hits it first. A
polygon seen only in part, between rays, with its centroid hidden reads unseen and is collapsed,
and a collapsed polygon draws black. The ring (`bake_render.add_ring`) marks seen every polygon
that shares a mesh edge with a seen polygon of its part, except one that lies against another
part.

The reference here is a dense ray test of its own: from each stage camera, a ray through each of
`REF_SIDE` squared points spread evenly over a triangle, the triangle seen when one such ray hits
it first. It is cast in numpy over the baked .glb, not by Blender.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import CAMERAS, SLOTS, make_scene, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake

pytestmark = pytest.mark.blender

SUN = {"sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0, -1, 0], "layer": "sun"}}
# CHOICE: 12 x 12 points a triangle, the centres of the 144 triangles a 12-step grid of the
# triangle makes. The narrowest corner the slot shows of a quad's far half (`SLOTS`) runs from 1.7
# to 8.2 mm up a 4 cm quad, about 8 of the far half's 200 mm2, so about 6 points land in it.
REF_SIDE = 12
GRID = 1e5  # corners are one place to 1e-5 m: float32 holds a metre to about 1e-7
CHUNK = 1024  # rays cast at a time: bounds memory, decides no result
# the contact scene's block (`bake_fixtures.CONTACT_SCENES["box_off_grid"]`): 0.4 m square at
# x 0.07, z 0.11, on the slab's top at y 0.2
FOOT_X, FOOT_Z, HALF, SLAB_TOP = 0.07, 0.11, 0.2, 0.2


def bake_scene(root: Path, name: str) -> tuple[Path, str]:
    """Build fixture `name` and bake it with its cameras under a sun: (the scene folder holding
    `bake/`, Blender's log)."""
    bar = make_scene(root, name)
    stage = write_stage(bar / "stage.json", name, mode="full", lights=SUN, layers=("sun",),
                        cameras=CAMERAS[name], texels_per_m=16)
    spec = bake.plan_bake(bar / "scene", stage).spec()
    folder = root / f"{name}-baked"
    spec["out"] = str(folder / "bake")
    spec["device"] = "CPU"  # what is seen is geometry: the same on any device
    result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
    assert result.ok, result.log[-2000:]
    return folder, result.log


@pytest.fixture(scope="module")
def slots(tmp_path_factory):
    folder, log = bake_scene(tmp_path_factory.mktemp("seen"), "slots")
    return load_bake(folder), log


@pytest.fixture(scope="module")
def contact(tmp_path_factory):
    folder, _log = bake_scene(tmp_path_factory.mktemp("seen"), "box_off_grid")
    return load_bake(folder)


def collapsed(data, node: str) -> np.ndarray:
    """Which triangles have all three lightmap corners at one UV point: no area in the atlas."""
    uv = data.uv[node]
    return (uv[:, 0] == uv[:, 1]).all(axis=1) & (uv[:, 0] == uv[:, 2]).all(axis=1)


def sample_points(tris: np.ndarray) -> np.ndarray:
    """(n, REF_SIDE ** 2, 3): the centres of the small triangles a REF_SIDE-step grid makes of
    each triangle (n, 3, 3)."""
    bary = []
    for i in range(REF_SIDE):
        for j in range(REF_SIDE - i):
            bary.append(((i + 1 / 3) / REF_SIDE, (j + 1 / 3) / REF_SIDE))
            if i + j < REF_SIDE - 1:
                bary.append(((i + 2 / 3) / REF_SIDE, (j + 2 / 3) / REF_SIDE))
    u, v = np.array(bary).T
    a, b, c = tris[:, 0, None], tris[:, 1, None], tris[:, 2, None]
    return a + u[None, :, None] * (b - a) + v[None, :, None] * (c - a)


def first_hits(scene: np.ndarray, origin: np.ndarray, points: np.ndarray) -> np.ndarray:
    """For each point, the index of the triangle of `scene` (n, 3, 3) that the ray from `origin`
    through it hits first, before 1.0001 of the way to the point (Moller and Trumbore, 1997, both
    faces counted, as `see` counts them), else -1."""
    a, e1, e2 = scene[:, 0], scene[:, 1] - scene[:, 0], scene[:, 2] - scene[:, 0]
    out = np.full(len(points), -1)
    for s in range(0, len(points), CHUNK):
        d = points[s:s + CHUNK] - origin  # (m, 3): the point at ray length 1
        p = np.cross(d[:, None], e2[None])  # (m, n, 3)
        det = np.einsum("nk,mnk->mn", e1, p)
        ok = np.abs(det) > 1e-18
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        t0 = origin - a  # (n, 3)
        u = np.einsum("nk,mnk->mn", t0, p) * inv
        q = np.cross(t0, e1)  # (n, 3)
        v = np.einsum("mk,nk->mn", d, q) * inv
        t = np.einsum("nk,nk->n", e2, q)[None] * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t <= 1.0001)
        t = np.where(hit, t, np.inf)
        best = t.argmin(axis=1)
        out[s:s + CHUNK] = np.where(np.isfinite(t[np.arange(len(d)), best]), best, -1)
    return out


def in_view(cam: dict, points: np.ndarray) -> np.ndarray:
    """Which points lie inside the camera's view, as the bake's `in_frustum` reads it (y up)."""
    o, target = np.array(cam["position"], float), np.array(cam["target"], float)
    f = (target - o) / np.linalg.norm(target - o)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    up = np.cross(r, f)
    half = np.tan(np.radians(cam["fov_deg"]) / 2)
    v = points - o
    depth = v @ f
    return ((depth > 0) & (np.abs(v @ r) <= depth * half * cam["aspect"])
            & (np.abs(v @ up) <= depth * half))


def reference_seen(data, cameras: dict, node: str) -> np.ndarray:
    """Which of `node`'s triangles a ray of the dense reference, from some stage camera, hits
    first. Every part of the bake occludes."""
    names = sorted(data.positions)
    scene = np.concatenate([data.positions[n] for n in names])
    start = dict(zip(names, np.cumsum([0] + [len(data.positions[n]) for n in names]),
                     strict=False))
    tris = data.positions[node]
    pts = sample_points(tris)
    owner = np.repeat(np.arange(len(tris)) + start[node], pts.shape[1])
    flat = pts.reshape(-1, 3)
    seen = np.zeros(len(tris), dtype=bool)
    for cam in cameras.values():
        look = in_view(cam, flat)
        hits = np.full(len(flat), -1)
        hits[look] = first_hits(scene, np.array(cam["position"], float), flat[look])
        own = hits == owner
        seen |= own.reshape(len(tris), -1).any(axis=1)
    return seen


def edge_keys(tris: np.ndarray) -> list[set]:
    """Each triangle's three edges, each named by its two rounded end points."""
    keys = [tuple(k) for k in np.round(tris.reshape(-1, 3) * GRID).astype(np.int64)]
    out = []
    for i in range(len(tris)):
        c = keys[3 * i:3 * i + 3]
        out.append({frozenset((c[k], c[k - 1])) for k in range(3)})
    return out


@pytest.mark.parametrize("node", ["panel/body", "roll/body"])
def test_every_triangle_the_reference_sees_has_area_in_the_atlas(slots, node):
    """Each part is seen only through a slot that shows the far half of each quad only as a
    corner between the camera's rays, its centroid hidden. Every triangle the dense reference sees
    has its own room in the atlas: none is collapsed."""
    data, _log = slots
    seen = reference_seen(data, CAMERAS["slots"], node)
    assert seen.sum() > 0, "the reference sees nothing of the part: the scene tests nothing"
    black = seen & collapsed(data, node)
    assert not black.any(), (
        f"{node}: {int(black.sum())} of the {int(seen.sum())} triangles the reference sees are "
        f"collapsed, at {data.positions[node][black].mean(axis=1)[:6].round(4).tolist()}")


def test_the_see_line_counts_the_ring(slots):
    _data, log = slots
    found = re.search(r"SEE ring added (\d+) polygons beside seen ones", log)
    assert found, "the bake printed no SEE ring line"
    assert int(found[1]) > 0


def test_a_polygon_nowhere_near_a_seen_one_stays_collapsed(slots):
    """Rays reach the panel only in its slot row (the row of quads the slot opens on). A panel
    triangle that shares no edge with a triangle of that row is two steps or more from anything a
    ray hits: it stays collapsed."""
    data, _log = slots
    node = "panel/body"
    tris = data.positions[node]
    y0, y1 = SLOTS["panel_y"]
    row = (y1 - y0) / SLOTS["panel_cells"][1]
    bottom = y0 + row * np.floor((SLOTS["panel_slot"][0] - y0) / row)  # the slot row's lower edge
    in_row = ((tris[:, :, 1] >= bottom - 1 / GRID) & (tris[:, :, 1] <= bottom + row + 1 / GRID)).all(
        axis=1)
    seen = reference_seen(data, CAMERAS["slots"], node)
    assert not (seen & ~in_row).any(), "the reference sees the panel outside its slot row"
    keys = edge_keys(tris)
    row_edges = set().union(*(keys[i] for i in np.nonzero(in_row)[0]))
    far = np.array([not (k & row_edges) for k in keys]) & ~in_row
    assert far.sum() > 0
    lit = far & ~collapsed(data, node)
    assert not lit.any(), (
        f"{int(lit.sum())} panel triangles that share no edge with the slot row have area in the "
        f"atlas, at {tris[lit].mean(axis=1)[:6].round(4).tolist()}")


def test_a_strip_hidden_by_contact_stays_collapsed_beside_its_seen_neighbour(contact):
    """A block stands on the slab; the contact cut parts its footprint from the slab's top. The
    footprint shares edges with seen top triangles, but lies against the block: it stays
    collapsed, and the top round it keeps its room."""
    node = "slab/body"
    tris = contact.positions[node]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    top = (n[:, 1] > 0) & (np.abs(tris[:, :, 1] - SLAB_TOP).max(axis=1) < 1e-5)
    c = tris.mean(axis=1)
    foot = top & (np.abs(c[:, 0] - FOOT_X) < HALF) & (np.abs(c[:, 2] - FOOT_Z) < HALF)
    shut = collapsed(contact, node)
    assert foot.any() and (top & ~foot & ~shut).any()
    keys = edge_keys(tris)
    seen_edges = set().union(*(keys[i] for i in np.nonzero(top & ~foot & ~shut)[0]))
    beside = np.array([bool(k & seen_edges) for k in keys]) & foot
    assert beside.any(), "no footprint triangle shares an edge with a seen one: tests nothing"
    open_ = foot & ~shut
    assert not open_.any(), (
        f"{int(open_.sum())} of the {int(foot.sum())} footprint triangles have area in the atlas")


# CHOICE: a row of six 40 mm by 12 mm quads behind a mask that is open in full over the first and
# then only 1 to 4 mm up from the row's lower edge, over the next three; the last two are covered.
# The camera looks straight on from 1 m. `turn` lays the row along another axis, as a second piece.
GAP_SCRIPT = """
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from model_kit.blender import runner

source, out = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)
W, H = 0.04, 0.012


def quads(name, rects, y, turn):
    # rects (x0, x1, z0, z1) in the plane at depth y, quads that touch share their corners
    points, faces = [], []
    for x0, x1, z0, z1 in rects:
        face = []
        for p in ((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)):
            if p not in points:
                points.append(p)
            face.append(points.index(p))
        faces.append(face)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(turn @ Vector(p)) for p in points], [], faces)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


result = {}
for name, angle in (("level", 0.0), ("leaning", 35.0)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    turn = Matrix.Rotation(math.radians(angle), 3, "Y")
    row = quads("row", [(i * W, (i + 1) * W, 0.0, H) for i in range(6)], 0.0, turn)
    mask = quads("mask", [(W, 6 * W, 0.004, 0.1), (4 * W, 6 * W, -0.1, 0.004),
                          (W, 4 * W, -0.1, 0.001)], -0.002, turn)
    bpy.context.view_layer.update()
    middle = turn @ Vector((3 * W, 0.0, H / 2))
    # Blender (x, y, z) is the stage's (x, -z, y)
    cam = {"position": [middle.x, middle.z, 1.0], "target": [middle.x, middle.z, 0.0],
           "fov_deg": 40.0, "aspect": 1.0}
    flags = {"row": np.arange(6) == 0, "mask": np.ones(3, dtype=bool)}
    got = ns["add_ring"]({"cameras": [cam]}, {"p": [row, mask]}, flags)
    result[name] = got["row"].tolist()
Path(out).write_text(json.dumps(result))
runner.done()
"""


def test_a_gap_is_followed_past_the_first_polygon_and_no_further_than_it_is_seen(tmp_path):
    """Only the first quad is flagged, as when the grid's rays pass a narrow gap. The gap shows a
    strip of the next three: all three are taken in. The fifth is beside a taken one and covered:
    it stays out. One ring alone took in the second quad and left two black."""
    script, out = tmp_path / "gap.py", tmp_path / "out.json"
    script.write_text(GAP_SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), str(out)], timeout=HANG)
    assert result.ok, result.log[-3000:]
    assert json.loads(out.read_text()) == {
        name: [True, True, True, True, False, False] for name in ("level", "leaning")}
    assert "SEE ring added 1 polygons beside seen ones, 2 more by aimed rays" in result.log


# The rule `see` had when it cast each ray through Blender's own scene, one call a ray.
SCENE_RAYS = """
import json, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from model_kit.blender import runner

source, *specs = runner.script_args()
code = Path(source).read_text().rstrip()
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

def by_scene_rays(spec, still):
    objs = {ob.name: ob for obs in still.values() for ob in obs}
    seen = {name: np.zeros(len(ob.data.polygons), dtype=bool) for name, ob in objs.items()}
    scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    for cam in spec["cameras"]:
        origin, dirs = ns["camera_rays"](cam)
        for d in dirs:
            hit, _loc, _nrm, index, ob, _mat = scene.ray_cast(graph, origin, Vector(d))
            if hit and ob.name in seen:
                seen[ob.name][index] = True
    for name, ob in objs.items():
        for index in np.nonzero(~seen[name])[0]:
            centre = ob.matrix_world @ ob.data.polygons[int(index)].center
            for cam in spec["cameras"]:
                if not ns["in_frustum"](cam, ns["camera_frame"](cam), centre):
                    continue
                origin = ns["to_blender"](cam["position"])
                hit, _loc, _nrm, at, ob_hit, _mat = scene.ray_cast(
                    graph, origin, (centre - origin).normalized())
                if hit and ob_hit.name == name and at == index:
                    seen[name][index] = True
                    break
    return seen

for path in specs:
    spec = json.loads(Path(path).read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    still = {key: obs for key, obs in ns["place"](spec).items() if key not in spec["live"]}
    want, got = by_scene_rays(spec, still), ns["see"](spec, still)
    print("FLAGS " + json.dumps({
        "same": all(np.array_equal(want[k], got[k]) for k in want) and want.keys() == got.keys(),
        "seen": int(sum(v.sum() for v in got.values())),
        "extra": int(sum((got[k] & ~want[k]).sum() for k in want)),
        "missing": int(sum((want[k] & ~got[k]).sum() for k in want)),
        "unseen": int(sum((~v).sum() for v in got.values()))}), flush=True)
runner.done()
"""


def test_the_camera_pass_marks_what_a_ray_through_the_scene_meets(tmp_path):
    """`see` casts at a tree of the still parts' triangles. On a scene of a slotted wall, one of a
    block on a slab and one with a live piece in front of the still ones, it marks the polygons
    that rays through Blender's scene mark, and leaves some unseen. From over the
    middle of the slab, rays meet the blocks' upright edges exactly: which of an edge's two faces
    is first is then a rounding, and the scene's answer is kept."""
    paths = []
    for name, live in (("slots", []), ("box_on_slab", []), ("mixed", ["ball"])):
        bar = make_scene(tmp_path, name)
        stage = write_stage(bar / "stage.json", name, lights=SUN, layers=("sun",),
                            cameras=CAMERAS[name], texels_per_m=16, live=live)
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps(bake.plan_bake(bar / "scene", stage).spec()))
    script = tmp_path / "scene_rays.py"
    script.write_text(SCENE_RAYS)
    result = runner.run_blender(script, [str(bake.SCRIPT), *map(str, paths)], timeout=HANG)
    assert result.ok, result.log[-3000:]
    rows = [json.loads(line[len("FLAGS "):]) for line in result.log.splitlines()
            if line.startswith("FLAGS ")]
    assert len(rows) == 3
    assert all(row["same"] and row["seen"] for row in rows), rows
    assert sum(row["unseen"] for row in rows)
