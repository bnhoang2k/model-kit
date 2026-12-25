"""The baked .glb carries the normals the unwrap compared, so the bake and the seam-jump check
give one verdict on every edge.

The sliver scenes of `bake_fixtures` are built, then the triangles of the flat face get stored
normals tilted by 0, 3e-4 or 4e-4 in the pack's .glb: two neighbours then differ by a little less
or a little more than the rule allows (`seam_jump.same_normal`: 1.7e-4 plus the slivers' own
float32 noise). Blender's own encoding moves a sliver's normal by up to 2.9e-4, enough to turn
such a verdict.
"""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import SLIVER_NORMALS, make_scene, plane_frame, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake
from model_kit.core.checks.seam_jump import normal_noise, same_normal
from model_kit.core.glb import glb_mesh_attributes

pytestmark = pytest.mark.blender
# scene -> the part's node in the bake
PARTS = {"sliver_cap": "cap/body", "plaque": "plaque/body"}
TILTS = (0.0, 3e-4, 0.0, 4e-4)  # radians, by triangle

# Runs the bake script with `smooth_corners` wrapped: it saves the normal the unwrap compared at
# each corner, in the order the exporter writes triangles (material by material).
PROBE = '''
import numpy as np

src = open(BAKE_SCRIPT).read().rstrip()
src = src[: -len("main()")]
ns = {"__name__": "ship_normals_probe", "__file__": BAKE_SCRIPT}
exec(compile(src, BAKE_SCRIPT, "exec"), ns)
smooth_corners = ns["smooth_corners"]


def probed(ob):
    me = ob.data
    me.calc_loop_triangles()
    loops = np.array([tuple(t.loops) for t in me.loop_triangles])
    order = np.argsort([t.material_index for t in me.loop_triangles], kind="stable")
    n = ns["compared_normals"](me)[loops[order]]
    np.save(OUT + "/" + ob.name.replace("/", "@") + ".npy",
            np.stack([n[..., 0], n[..., 2], -n[..., 1]], axis=-1))
    return smooth_corners(ob)


ns["smooth_corners"] = probed
ns["main"]()
'''


def tilt_flat_face(glb, node: str, normal) -> int:
    """Rewrite `node`'s mesh in `glb` as plain triangles (no shared vertex, so each has its own
    normal), the ones that face `normal` tilted by `TILTS` in turn. Returns how many there are."""
    attrs = glb_mesh_attributes(glb, node)
    pos = attrs["POSITION"][attrs["indices"]].astype("<f4")
    nrm = attrs["NORMAL"][attrs["indices"]].astype("<f4").reshape(-1, 3, 3)
    n, u, _ = plane_frame(normal)
    front = np.nonzero((nrm @ n > 0.999).all(axis=1))[0]
    for i, t in enumerate(front):
        lean = n + TILTS[i % len(TILTS)] * u
        nrm[t] = lean / np.linalg.norm(lean)
    data = glb.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    js, blob = json.loads(data[20:20 + size]), data[28 + size:]
    mesh = js["meshes"][next(x["mesh"] for x in js["nodes"] if x.get("name") == node)]
    assert len(mesh["primitives"]) == 1
    prim = {k: v for k, v in mesh["primitives"][0].items() if k == "material"}
    prim["attributes"] = {}
    for key, value in (("POSITION", pos), ("NORMAL", nrm.reshape(-1, 3))):
        prim["attributes"][key] = len(js["accessors"])
        js["accessors"].append({"bufferView": len(js["bufferViews"]), "componentType": 5126,
                                "count": len(value), "type": "VEC3",
                                "min": value.min(axis=0).tolist(),
                                "max": value.max(axis=0).tolist()})
        js["bufferViews"].append({"buffer": 0, "byteOffset": len(blob),
                                  "byteLength": value.nbytes})
        blob += value.tobytes()
    mesh["primitives"] = [prim]
    js["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(js).encode()
    text += b" " * (-len(text) % 4)
    glb.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
                    + struct.pack("<I4s", len(text), b"JSON") + text
                    + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return len(front)


def edge_verdicts(stored: np.ndarray, normals: np.ndarray, front: np.ndarray) -> list[bool]:
    """For each edge two flat-face triangles share, whether `normals` make it one surface."""
    noise = normal_noise(stored)
    keys = np.round(stored / 1e-6).astype(np.int64)
    edges: dict = {}
    for t in np.nonzero(front)[0]:
        for a in range(3):
            ends = sorted((tuple(keys[t, c]), c) for c in (a, (a + 1) % 3))
            edges.setdefault(tuple(k for k, _ in ends), []).append((t, [c for _, c in ends]))
    return [all(same_normal(normals[t, i], normals[s, j], noise[t], noise[s])
                for i, j in zip(ti, sj, strict=True))
            for (t, ti), (s, sj) in (v for _, v in sorted(edges.items()) if len(v) == 2)]


@pytest.fixture(scope="module", params=list(PARTS))
def baked(request, tmp_path_factory):
    """(the baked scene's data, the normals the unwrap compared, the flat face's triangles)."""
    name = request.param
    root = tmp_path_factory.mktemp(name)
    bar = make_scene(root, name)
    stage = write_stage(bar / "stage.json", name, texels_per_m=256)
    spec = bake.plan_bake(bar / "scene", stage).spec()
    (place,) = spec["placements"]
    part = PARTS[name]
    assert tilt_flat_face(Path(place["glb"]), f"{place['piece']}/body",
                          SLIVER_NORMALS[name]) > len(TILTS)
    spec.update(out=str(bar / "scene" / "bake"), device="CPU")
    probe = root / "probe.py"
    probe.write_text(f"BAKE_SCRIPT = {str(bake.SCRIPT)!r}\nOUT = {str(root)!r}\n" + PROBE)
    result = runner.run_blender(probe, [json.dumps(spec)], timeout=HANG)
    assert result.ok, result.log[-2000:]
    assert "file normals not kept" not in result.log
    data = load_bake(bar / "scene")
    front = (data.normals[part] @ plane_frame(SLIVER_NORMALS[name])[0] > 0.999).all(axis=1)
    attrs = glb_mesh_attributes(bar / "scene" / "bake" / f"{name}.glb", part)
    shipped = attrs["NORMAL"][attrs["indices"]].reshape(-1, 3, 3)
    return data.stored[part], shipped, np.load(root / f"{part.replace('/', '@')}.npy"), front


def test_the_baked_file_holds_the_normals_the_unwrap_compared(baked):
    _, shipped, compared, _ = baked
    assert shipped.dtype == compared.dtype == np.float32
    assert np.array_equal(shipped, compared), np.abs(shipped - compared).max()


def test_an_edge_near_the_line_gets_one_verdict(baked):
    stored, shipped, compared, front = baked
    bake_says = edge_verdicts(stored, compared, front)
    gate_says = edge_verdicts(stored, shipped, front)
    assert {True, False} <= set(bake_says)  # edges on both sides of the line
    differ = sum(a != b for a, b in zip(bake_says, gate_says, strict=True))
    assert differ == 0, f"{differ} of {len(bake_says)} edges"


SHAPE_KEYS = '''
import bpy
import numpy as np

src = open(BAKE_SCRIPT).read().rstrip()
src = src[: -len("main()")]
ns = {"__name__": "shape_key_probe", "__file__": BAKE_SCRIPT}
exec(compile(src, BAKE_SCRIPT, "exec"), ns)
ns["clear"]()
bpy.ops.import_scene.gltf(filepath=GLB)
ob = bpy.data.objects[NODE]
ob.shape_key_add(name="Basis")
ob.shape_key_add(name="bulge").data[0].co.x += 0.1
print("WHY " + str(ns["store_file_normals"](ob, GLB)), flush=True)
ns["ship_file_normals"](ob)
kind = ob.data.attributes["custom_normal"].data_type
print("KIND " + kind, flush=True)
ns["runner"].done()
'''


def test_a_mesh_with_shape_keys_says_it_keeps_no_file_normals(tmp_path):
    """The exporter drops a free normal on a mesh with shape keys (it writes the shape's plain
    normals), so such a mesh stays as Blender imported it, and the bake says so."""
    bar = make_scene(tmp_path, "sliver_cap")
    (place,) = bake.plan_bake(bar / "scene", write_stage(bar / "stage.json", "sliver_cap")
                              ).spec()["placements"]
    probe = tmp_path / "probe.py"
    probe.write_text(f"BAKE_SCRIPT = {str(bake.SCRIPT)!r}\nGLB = {place['glb']!r}\n"
                     f"NODE = {place['piece'] + '/body'!r}\n" + SHAPE_KEYS)
    result = runner.run_blender(probe, [], timeout=HANG)
    assert result.ok, result.log[-2000:]
    lines = result.log.splitlines()
    assert any(ln.startswith("WHY it has shape keys") for ln in lines), result.log[-2000:]
    assert "KIND INT16_2D" in lines
