"""UV set 0 in real metres, and the first pattern (wood grain) baked to pictures, in Blender."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from run_limits import HANG

from model_kit.blender.runner import run_blender
from model_kit.core.glb import read_glb_json
from model_kit.core.manifest import load_materials
from model_kit.core.pictures import CHANNELS
from model_kit.core.png import read_png

pytestmark = pytest.mark.blender


def _run(tmp_path: Path, body: str, *args: str):
    script = tmp_path / "script.py"
    script.write_text(body)
    result = run_blender(script, list(args), timeout=HANG)
    assert "Traceback" not in result.log, result.log
    return result


def _line(result, tag: str):
    """The JSON a script printed after `tag`."""
    lines = [ln for ln in result.log.splitlines() if ln.startswith(tag + " ")]
    assert len(lines) == 1, result.log
    return json.loads(lines[0][len(tag) + 1:])


# float32 holds a mesh coordinate to about seven digits: a relative 1e-4 is a float guard, not
# a tuned limit.
FLOAT32 = 1e-4

UV_BOX = """
import json
from model_kit.blender import build, runner

UPM = 0.747
build.reset()
mats = build.slots({"Fill": (1, 1, 1)})
root = build.piece("P")
ob = build.slab("w", 0, 0.3, 0, 0.1, 0, 0.2, mats["Fill"], root, crisp=True,
                props={"listed": "w", "group": "g"})
build.uv_box(ob, UPM)
me = ob.data
layer = me.uv_layers["UVMap"]
rows = []
for p in me.polygons:
    pts = [tuple(layer.data[i].uv) for i in p.loop_indices]
    shoelace = 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
    rows.append([p.area / UPM ** 2, abs(shoelace)])
print("AREAS", json.dumps({"rows": rows, "layers": [x.name for x in me.uv_layers]}))
runner.done()
"""


def test_uv_box_area_equals_the_real_area(tmp_path):
    got = _line(_run(tmp_path, UV_BOX), "AREAS")
    assert got["layers"] == ["UVMap"]
    assert len(got["rows"]) == 6
    for real, uv in got["rows"]:  # each face, not only the sum: a swapped axis keeps the sum
        assert uv == pytest.approx(real, rel=FLOAT32)
    # The slab's six faces in metres: 2 * (0.3 * 0.1 + 0.3 * 0.2 + 0.1 * 0.2) / 0.747 ** 2.
    assert sum(uv for _, uv in got["rows"]) == pytest.approx(0.22 / 0.747 ** 2, rel=FLOAT32)


UNROLL = """
import json, math
import bpy
from model_kit.blender import build, runner

UPM, THICK_M, RADIUS_M, LENGTH_M = 0.747, 0.004, 0.02, 0.05
bevel_m = float(runner.script_args()[0])


def arc(radius_m, n=6):
    return [(radius_m * UPM * math.cos(math.pi / 2 * i / n),
             radius_m * UPM * math.sin(math.pi / 2 * i / n), 0) for i in range(n + 1)]


# A quarter-round shell THICK_M thick: its outer arc, then its inner arc backwards.
profile = arc(RADIUS_M + THICK_M) + arc(RADIUS_M)[::-1]
build.reset()
mats = build.slots({"Fill": (1, 1, 1)})
root = build.piece("P")
ob = build.extrude_profile("w", profile, "ZY", 0.0, LENGTH_M * UPM, mats["Fill"], root,
                           props={"listed": "w", "group": "g"}, uv=UPM, bevel=bevel_m * UPM)
print("MODS", json.dumps([m.type for m in ob.modifiers]))
me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
layer = me.uv_layers["UVMap"]
real = uv_area = 0.0
for p in me.polygons:
    pts = [tuple(layer.data[i].uv) for i in p.loop_indices]
    uv_area += abs(0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])))
    real += p.area / UPM ** 2
us = [layer.data[i].uv[0] for i in range(len(me.loops))]
vs = [layer.data[i].uv[1] for i in range(len(me.loops))]
ring = [math.dist(a[:2], b[:2]) for a, b in zip(profile, profile[1:] + profile[:1])]
print("UNROLLED", json.dumps({
    "real": real, "uv": uv_area, "u": [min(us), max(us)], "v": [min(vs), max(vs)],
    "perimeter_m": sum(ring) / UPM,
    # the length of the edges the Bevel modifier cuts: both end rings and the 4 arc corners
    "cut_m": (2 * sum(ring) + 4 * LENGTH_M * UPM) / UPM}))
runner.done()
"""


@pytest.mark.parametrize("bevel_m", [0.0, 0.0008])  # none, and under half the 0.004 m thickness
def test_an_extruded_profile_unrolls_to_its_real_size(tmp_path, bevel_m):
    result = _run(tmp_path, UNROLL, str(bevel_m))
    assert _line(result, "MODS") == (["BEVEL"] if bevel_m else [])
    got = _line(result, "UNROLLED")
    # Across the extrusion (u) the UV spans the extrusion's length; along the profile (v) it
    # spans the ring's perimeter. The bevel cuts a band no wider than itself off each cut edge, so
    # its faces may stray from the unrolled size by that band and no more.
    band = got["cut_m"] * bevel_m
    assert got["u"][1] - got["u"][0] == pytest.approx(0.05, abs=bevel_m + FLOAT32)
    assert got["v"][1] - got["v"][0] == pytest.approx(got["perimeter_m"], abs=bevel_m + FLOAT32)
    assert abs(got["uv"] - got["real"]) <= band + FLOAT32 * got["real"]
    if not bevel_m:  # sharp: every face unrolls exactly
        assert got["uv"] == pytest.approx(got["real"], rel=FLOAT32)


# The mesh `extrude_profile` wrote at the commit before it took `uv` and `bevel` (vertices in
# order, faces as vertex indices, the Bevel modifier's settings), captured by calling it with
# this profile on that commit.
OLD_PROFILE = [(0, 0, 0), (0.3, 0, 0.05), (0.3, 0.2, 0.05), (0, 0.2, 0)]
OLD_MESH = {
    "verts": [[-0.1, 0.0, 0.0], [-0.1, -0.25, 0.0], [-0.1, -0.271875, 0.003125],
              [-0.1, -0.2875, 0.0125], [-0.1, -0.296875, 0.028125], [-0.1, -0.3, 0.05],
              [-0.1, -0.3, 0.15], [-0.1, -0.296875, 0.171875], [-0.1, -0.2875, 0.1875],
              [-0.1, -0.271875, 0.196875], [-0.1, -0.25, 0.2], [-0.1, 0.0, 0.2],
              [0.1, 0.0, 0.0], [0.1, -0.25, 0.0], [0.1, -0.271875, 0.003125],
              [0.1, -0.2875, 0.0125], [0.1, -0.296875, 0.028125], [0.1, -0.3, 0.05],
              [0.1, -0.3, 0.15], [0.1, -0.296875, 0.171875], [0.1, -0.2875, 0.1875],
              [0.1, -0.271875, 0.196875], [0.1, -0.25, 0.2], [0.1, 0.0, 0.2]],
    "faces": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [12, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13],
              [3, 15, 16, 4], [10, 22, 23, 11], [0, 12, 13, 1], [7, 19, 20, 8], [4, 16, 17, 5],
              [1, 13, 14, 2], [8, 20, 21, 9], [5, 17, 18, 6], [2, 14, 15, 3], [9, 21, 22, 10],
              [11, 23, 12, 0], [6, 18, 19, 7]],
    "bevel": [0.03500000014901161, 3, "ANGLE", 0.698132],
}

DEFAULT_BEVEL = """
import json
from model_kit.blender import build, runner

build.reset()
mats = build.slots({"Fill": (1, 1, 1)})
root = build.piece("P")
ob = build.extrude_profile("w", json.loads(runner.script_args()[0]), "ZY", -0.1, 0.1,
                           mats["Fill"], root,
                           props={"listed": "w", "group": "g"})
me, mod = ob.data, ob.modifiers["bevel"]
print("MESH", json.dumps({
    "verts": [[round(c, 6) for c in v.co] for v in me.vertices],
    "faces": [list(p.vertices) for p in me.polygons], "uv_layers": len(me.uv_layers),
    "bevel": [mod.width, mod.segments, mod.limit_method, round(mod.angle_limit, 6)]}))
runner.done()
"""


def _faces(faces):
    def turned(face):
        at = face.index(min(face))
        return face[at:] + face[:at]
    return sorted(turned(f) for f in faces)


def test_the_default_bevel_writes_the_same_mesh_as_before(tmp_path):
    got = _line(_run(tmp_path, DEFAULT_BEVEL, json.dumps(OLD_PROFILE)), "MESH")
    assert got.pop("uv_layers") == 0  # no `uv`, no layer, as before
    # The order of the side faces differs from one Blender run to the next (three runs of this
    # call gave three orders, and the code that writes them is untouched), so each face is read
    # from its lowest vertex round and the faces are sorted. Vertices and the modifier are exact.
    assert got["verts"] == OLD_MESH["verts"] and got["bevel"] == OLD_MESH["bevel"]
    assert _faces(got["faces"]) == _faces(OLD_MESH["faces"])


# One pattern, as small as a test can make it and still hold what the checks look at. 1 mm a pixel
# is a third of the 3 mm between grain lines, so a line shows; two planks of 16 mm give the tile
# an inner plank edge to hold the wrap against; the bake takes a fraction of a second.
TILE_M, PX_PER_M, PLANK_M = (0.064, 0.032), 1000.0, 0.016
WOOD = {"light": [0.45, 0.28, 0.14], "dark": [0.2, 0.1, 0.05], "plank_m": PLANK_M}

BAKE = """
import base64, json
from model_kit.blender import build, patterns, runner
from model_kit.core.manifest.records import Pattern

build.reset()
tile, ppm, params, grain_lengths = json.loads(runner.script_args()[0])
if grain_lengths is not None:  # the tile as long along U as that many grain lines
    tile = [patterns.GRAIN_LENGTH_M * grain_lengths, tile[1]]
pictures = patterns.bake_pattern("oak", Pattern("wood_grain", tuple(tile), ppm, params))
print("PICTURES", json.dumps({
    role: {"size": list(im.size), "packed": base64.b64encode(im.packed_file.data).decode(),
           "name": im.name} for role, im in pictures.items()}))
runner.done()
"""


def _bake(tmp_path: Path, params=WOOD, px_per_m=PX_PER_M, grain_lengths=None) -> dict:
    raw = _line(_run(tmp_path, BAKE, json.dumps([TILE_M, px_per_m, params, grain_lengths])),
                "PICTURES")
    import base64
    return {role: {**v, "bytes": base64.b64decode(v["packed"])} for role, v in raw.items()}


def _codes(png: bytes) -> np.ndarray:
    return np.rint(read_png(png)[..., :3] * 255).astype(int)


def test_wood_grain_bakes_three_pictures_that_are_not_blank(tmp_path):
    from model_kit.core.pictures import PictureStats, blank, picture_stats
    pictures = _bake(tmp_path)
    assert sorted(pictures) == ["base", "normal", "roughness"]
    for role, got in pictures.items():
        assert got["size"] == [round(TILE_M[0] * PX_PER_M), round(TILE_M[1] * PX_PER_M)], role
        assert got["name"] == f"oak.{role}"
        assert got["bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">BB", got["bytes"][24:26]) == (8, 2), role  # 8-bit RGB
        stats = picture_stats(role, _codes(got["bytes"]), 8)
        assert isinstance(stats, PictureStats) and not blank(stats), (role, stats.lo, stats.hi)
        assert all(stats.hi[c] > stats.lo[c] for c in CHANNELS[role])


def _column_gap(codes: np.ndarray, a: int, b: int, role: str) -> float:
    """The difference between two columns: the mean absolute code difference over every row and
    the channels the picture's role uses."""
    return float(np.abs(codes[:, a, CHANNELS[role]] - codes[:, b, CHANNELS[role]]).mean())


# The wrap test's tile is WRAP_GRAIN_LENGTHS grain lengths along U (`patterns.GRAIN_LENGTH_M`
# each): a shorter tile barely varies along U, so a break in the U wrap would hide under the
# plank edges (measured with U sampled on a line: seam 14 against 22 codes inside, base picture,
# on a 0.064 m tile). The size is set by that planted fault, not by this test passing.
# 500 px per metre is a 2 mm pixel, narrower than the 3 mm between grain lines.
WRAP_GRAIN_LENGTHS, WRAP_PX_PER_M = 1, 500.0


def test_the_wood_tile_wraps(tmp_path):
    baked = _bake(tmp_path, px_per_m=WRAP_PX_PER_M, grain_lengths=WRAP_GRAIN_LENGTHS)
    for role, got in baked.items():
        codes = _codes(got["bytes"])
        seam = _column_gap(codes, -1, 0, role)
        inner = max(_column_gap(codes, i, i + 1, role) for i in range(codes.shape[1] - 1))
        assert seam <= inner, (role, "columns", seam, inner)
    # No rows half: V wraps because the tile holds a whole number of planks, so the wrap edge is
    # a plank edge like the others, and a bound against the inner plank edges is a tie by
    # construction. The `Pattern` record refuses any other plank width (`test/core/test_manifest.py`).


REFUSE = """
import json
from model_kit.blender import build, patterns, runner
from model_kit.core.manifest.records import Pattern

build.reset()
tile, ppm, params, bump = json.loads(runner.script_args()[0])
if bump is not None:
    patterns.WOOD_BUMP_DISTANCE = bump
try:
    patterns.bake_pattern("oak", Pattern("wood_grain", tuple(tile), ppm, params))
    print("NO RAISE")
except Exception as exc:
    print("RAISED", type(exc).__name__, exc)
import bpy
print("LEFT", json.dumps([im.name for im in bpy.data.images if im.name.startswith("oak")]))
runner.done()
"""


def test_a_blank_normal_picture_is_refused(tmp_path):
    # Blender's own default Bump distance is 0.001: with the generator's height in metres that
    # shrinks the relief a thousandfold and the normal picture comes out one colour.
    result = run_blender_raw(tmp_path, WOOD, bump_distance=0.001)
    raised = [ln for ln in result.log.splitlines() if ln.startswith("RAISED ")]
    assert len(raised) == 1 and "ManifestError" in raised[0], result.log
    assert "normal picture" in raised[0] and "(128, 128, 255)" in raised[0], raised[0]
    assert _line(result, "LEFT") == []  # no baked or packed picture of the material stays


def run_blender_raw(tmp_path: Path, params, bump_distance=None):
    return _run(tmp_path, REFUSE, json.dumps([TILE_M, PX_PER_M, params, bump_distance]))


# A packed pack of one patterned slab, built with uv_box (mode `slab`) or without it (`nouv`).
PATTERNED = """
from pathlib import Path
from model_kit.blender import build, runner
from model_kit.core.manifest import Listed, Recipe, View, load_materials

out_dir, table_path, mode = runner.script_args()
TABLE = load_materials(Path(table_path))
build.reset()
build.selftest_axes()
mats = build.materials(TABLE)
pack = build.PackBuilder("pat", 1.0, Path(out_dir), None, crease_deg=35, materials=TABLE)
root = build.piece("Slabs")
ob = build.slab("board", 0, 0.3, 0, 0.02, 0, 0.1, mats["oak"], root, crisp=True,
                props={"listed": "board", "group": "board"})
if mode == "slab":
    build.uv_box(ob, 1.0)
pack.register(root, view=View(1.0, "a test piece, seen from arm's length"), origin="floor",
              recipe=Recipe("assembly", "build_pat.py"), done="One patterned board.",
              listed=[Listed("board", "A board", "a catalogue", 0.01, None)],
              size_class="prop", kind="furniture")
try:
    pack.finish(["Slabs"])
    print("FINISHED")
except Exception as exc:
    print("RAISED", type(exc).__name__, exc)
runner.done()
"""

# Each factor is off its glTF default (white, 1, 1), so a factor the file lost would show.
OAK = {"base": [0.8, 0.6, 0.4], "metal": 0.25, "roughness": 0.55, "why": "a test oak",
       "pattern": {"name": "wood_grain", "tile_m": list(TILE_M), "px_per_m": PX_PER_M,
                   "params": WOOD}}


def _pattern_run(tmp_path: Path, mode: str = "slab"):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"materials": {"oak": OAK}}))
    out = tmp_path / "out"
    return out, _run(tmp_path, PATTERNED, str(out), str(path), mode)


def _image_bytes(glb: Path, js: dict, texture: int) -> bytes:
    data = glb.read_bytes()
    at, blob = 12, b""
    while at < len(data):
        size, kind = struct.unpack_from("<I4s", data, at)
        if kind == b"BIN\x00":
            blob = data[at + 8:at + 8 + size]
        at += 8 + size
    image = js["images"][js["textures"][texture]["source"]]
    view = js["bufferViews"][image["bufferView"]]
    assert image["mimeType"] == "image/png"
    start = view.get("byteOffset", 0)
    return blob[start:start + view["byteLength"]]


def test_a_patterned_material_exports_three_textures(tmp_path):
    out, result = _pattern_run(tmp_path)
    assert "FINISHED" in result.log.splitlines(), result.log
    glb_path = out / "pat.glb"
    js = read_glb_json(glb_path)
    (material,) = js["materials"]
    pbr = material["pbrMetallicRoughness"]
    infos = {"baseColorTexture": pbr["baseColorTexture"],
             "metallicRoughnessTexture": pbr["metallicRoughnessTexture"],
             "normalTexture": material["normalTexture"]}
    want_scale = [1 / TILE_M[0], 1 / TILE_M[1]]
    for field, info in infos.items():
        assert info.get("texCoord", 0) == 0, field
        scale = info["extensions"]["KHR_texture_transform"]["scale"]
        assert scale == pytest.approx(want_scale, rel=1e-6), field
        png = _image_bytes(glb_path, js, info["index"])
        assert struct.unpack(">BB", png[24:26]) == (8, 2), field  # 8-bit RGB
        assert read_png(png).shape[:2] == (round(TILE_M[1] * PX_PER_M),
                                           round(TILE_M[0] * PX_PER_M)), field
    # The record's own values ride beside the pictures as the glTF factors.
    assert pbr["baseColorFactor"] == pytest.approx([*OAK["base"], 1.0], rel=1e-6)
    assert pbr["metallicFactor"] == pytest.approx(OAK["metal"], rel=1e-6)
    assert pbr["roughnessFactor"] == pytest.approx(OAK["roughness"], rel=1e-6)
    assert material["extras"]["material"] == "oak"
    # The record the pack loads is the one the file was built from.
    assert load_materials(tmp_path / "table.json")["oak"].pattern.tile_m == TILE_M


def test_a_patterned_part_with_no_uv_is_refused_by_name(tmp_path):
    out, result = _pattern_run(tmp_path, "nouv")
    raised = [ln for ln in result.log.splitlines() if ln.startswith("RAISED ")]
    assert len(raised) == 1 and "ManifestError" in raised[0], result.log
    for word in ("Slabs/board", "'oak'", "UVMap", "UV set 0"):
        assert word in raised[0], raised[0]
    assert not (out / "pat.glb").exists()


# Another object is selected and active, with its own material, when the table is made; the
# scene's own settings are off the ones the bake sets.
NEIGHBOUR = """
import json
from pathlib import Path
import bpy
from model_kit.blender import build, runner
from model_kit.core.manifest import load_materials

build.reset()
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.bake.use_selected_to_active = True
scene.view_settings.view_transform = "AgX"
mesh = bpy.data.meshes.new("other")
mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [], [(0, 1, 2)])
other = bpy.data.objects.new("other", mesh)
scene.collection.objects.link(other)
mat = bpy.data.materials.new("other_mat")
mesh.materials.append(mat)
other.select_set(True)
bpy.context.view_layer.objects.active = other


def state():
    return {"engine": scene.render.engine, "samples": scene.cycles.samples,
            "denoise": scene.cycles.use_denoising, "device": scene.cycles.device,
            "s2a": scene.render.bake.use_selected_to_active,
            "view": scene.view_settings.view_transform,
            "selected": [o.name for o in scene.objects if o.select_get()],
            "active": bpy.context.view_layer.objects.active.name,
            "mesh": [other.data.name, len(other.data.polygons)],
            "mat": [m.name for m in other.data.materials],
            "mat_nodes": len(mat.node_tree.nodes) if mat.node_tree else 0,
            "images": len(bpy.data.images)}


before = state()
made = build.materials(load_materials(Path(runner.script_args()[0])))
after = state()
pics = sorted(im.name for im in bpy.data.images if im.name.startswith("oak.") and im.packed_file)
print("NEIGHBOUR", json.dumps({"before": before, "after": after, "pictures": pics}))
runner.done()
"""


def test_the_bake_leaves_the_scene_as_it_found_it(tmp_path):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"materials": {"oak": OAK}}))
    got = _line(_run(tmp_path, NEIGHBOUR, str(path)), "NEIGHBOUR")
    assert got["before"]["selected"] == ["other"] and got["before"]["active"] == "other"
    # Selection, active object, the neighbour's mesh and material, and every scene setting the
    # bake changes (engine, samples, denoise, device, selected-to-active, view transform).
    # Only the images differ: the three pictures were added.
    assert {k: v for k, v in got["after"].items() if k != "images"} == {
        k: v for k, v in got["before"].items() if k != "images"}
    assert got["pictures"] == ["oak.base", "oak.normal", "oak.roughness"]
    assert got["after"]["images"] == got["before"]["images"] + 3  # no bake target stays behind


# --- the plain weave ---------------------------------------------------------------------------
# 10 pixels a thread, enough to tell a thread's crown from its gap. The tile is over three times
# the 12 mm a thread's shade holds, so a thread that does not meet itself at the edge shows.
WEAVE_THREAD_M, WEAVE_TILE_M, WEAVE_PX_PER_M = 0.001, (0.05, 0.04), 10000.0
WEAVE = {"light": [0.9, 0.5, 0.1], "dark": [0.4, 0.2, 0.03], "thread_m": WEAVE_THREAD_M}

CLOTH_BAKE = """
import base64, json
from model_kit.blender import build, patterns, runner
from model_kit.core.manifest.records import Pattern

build.reset()
kind, tile, ppm, params = json.loads(runner.script_args()[0])
try:
    pictures = patterns.bake_pattern("cloth", Pattern(kind, tuple(tile), ppm, params))
    print("PICTURES", json.dumps({role: base64.b64encode(im.packed_file.data).decode()
                                  for role, im in pictures.items()}))
except Exception as exc:
    print("RAISED", type(exc).__name__, exc)
runner.done()
"""


def _weave_log(tmp_path, tile=WEAVE_TILE_M, params=WEAVE, px_per_m=WEAVE_PX_PER_M):
    return _run(tmp_path, CLOTH_BAKE, json.dumps(["plain_weave", tile, px_per_m, params]))


def test_a_plain_weave_passes_each_thread_over_and_under_and_wraps(tmp_path):
    import base64
    got = {role: _codes(base64.b64decode(raw))
           for role, raw in _line(_weave_log(tmp_path), "PICTURES").items()}
    assert sorted(got) == ["base", "normal", "roughness"]
    assert got["base"].shape[:2] == (400, 500)
    # A thread keeps its shade over two crossings (its shade wanders over 12 mm) and differs from
    # the thread two along. So at the middle of a crossing the thread on top shows by which way
    # the colour holds, and that way must swap from each crossing to the next, like a chessboard.
    middle = got["base"][5::10, 5::10].astype(float)
    along_v = np.abs(middle - np.roll(middle, 2, axis=0)).mean(axis=2)
    along_u = np.abs(middle - np.roll(middle, 2, axis=1)).mean(axis=2)
    chess = np.indices(along_v.shape).sum(axis=0) % 2 == 0
    v_on_top = [along_v[cells].mean() < along_u[cells].mean() for cells in (chess, ~chess)]
    assert sorted(v_on_top) == [False, True]
    # It wraps: a thread's shade steps no more over the tile's edge than between two crossings
    # inside the tile. (The picture's own edge always lies between two threads, so its pixels
    # step there either way.)
    v_cells = chess if v_on_top[0] else ~chess
    for steps, cells in ((along_v, v_cells), (along_u.T, ~v_cells.T)):
        rows = np.where(cells, steps, 0).sum(axis=1) / cells.sum(axis=1)  # row 0, 1: over the edge
        assert max(rows[:2]) <= max(rows[2:]), rows


# --- the brushed pile --------------------------------------------------------------------------
# A tile of 4 patches a side, so a patch cut by an edge must go on over it. 1 mm a pixel is half
# the fine nap's 2 mm.
PILE_PATCH_M, PILE_TILE_M, PILE_PX_PER_M = 0.05, (0.2, 0.2), 1000.0
PILE = {"light": [0.9, 0.5, 0.1], "dark": [0.4, 0.2, 0.03], "patch_m": PILE_PATCH_M}


def _pile_log(tmp_path, params=PILE, px_per_m=PILE_PX_PER_M):
    return _run(tmp_path, CLOTH_BAKE,
                json.dumps(["brushed_pile", PILE_TILE_M, px_per_m, params]))


def test_a_brushed_pile_has_patches_under_a_fine_nap_and_wraps(tmp_path):
    import base64
    got = {role: _codes(base64.b64decode(raw))
           for role, raw in _line(_pile_log(tmp_path), "PICTURES").items()}
    assert sorted(got) == ["base", "normal", "roughness"]
    # The patches: the mean of a block half a patch wide hides the nap (over 100 clumps), so the
    # blocks still differ by the patches alone, and by more than chance leaves of the nap: a
    # block's mean strays by the pixels' own spread over the root of its clumps.
    red = got["base"][..., 0].astype(float)
    side = round(PILE_PATCH_M * PILE_PX_PER_M / 2)
    blocks = red.reshape(200 // side, side, 200 // side, side)
    means, inside = blocks.mean(axis=(1, 3)), blocks.std(axis=(1, 3)).mean()
    clumps = (side / PILE_PX_PER_M / 0.002) ** 2
    assert means.std() > 3 * inside / np.sqrt(clumps)
    assert inside > 1  # the nap is there: more than one code of spread inside a block
    for role, codes in got.items():
        for turned in (codes, codes.transpose(1, 0, 2)):
            inner = max(_column_gap(turned, i, i + 1, role) for i in range(turned.shape[1] - 1))
            assert _column_gap(turned, -1, 0, role) <= inner, role
