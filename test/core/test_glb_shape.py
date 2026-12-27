"""`shape_changes`: whether a .glb holds the triangles a scene folder holds, on a tiny .glb made
here. `test/bars/test_bars.py` asks it of the shipped bars, `test/test_bake_driver.py` of a bake."""

import json
import struct
import time

import numpy as np
import pytest

from model_kit.core.bake_data import baked_boxes, box_of
from model_kit.core.glb import GlbFile
from model_kit.core.glb_shape import not_compared, same_triangles, shape_changes

HALF = np.sqrt(0.5)


def glb_of(path, tris, *, scale=1.0, extensions=(), skin=False, at=(10, 0, 0), node=None):
    """A .glb of piece `p`, moved and turned a quarter round z, with one part `p/body` whose mesh
    is `tris` over `scale` and whose node has that scale. The root stands at `at`. With `skin` the
    mesh is a skinned one: `tris` hang from a joint of the root, whose inverse bind matrix is the
    identity, and the mesh's own node is put elsewhere, which glTF ignores. `node` is one node more."""
    points = (np.asarray(tris, dtype=float) / scale).astype("<f4").reshape(-1, 3)
    js = {"asset": {"version": "2.0"}, "extensionsUsed": list(extensions),
          "nodes": [{"name": "p", "translation": list(at), "rotation": [0, 0, HALF, HALF],
                     "children": [1, 2] if skin else [1]},
                    {"name": "p/body", "scale": [scale] * 3, "mesh": 0}],
          "meshes": [{"name": "body", "primitives": [{"attributes": {"POSITION": 0}}]}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(points),
                         "type": "VEC3"}],
          "bufferViews": [{"buffer": 0, "byteLength": points.nbytes}],
          "buffers": [{"byteLength": points.nbytes}]}
    blob = points.tobytes()
    if skin:
        count = len(points)
        js["nodes"][1] |= {"skin": 0, "translation": [3, 4, 5]}
        js["nodes"].append({"name": "bone"})
        js["skins"] = [{"joints": [2], "inverseBindMatrices": 3}]
        js["meshes"][0]["primitives"][0]["attributes"] |= {"JOINTS_0": 1, "WEIGHTS_0": 2}
        for kind, component, data in (
                ("VEC4", 5121, np.zeros((count, 4), "u1")),
                ("VEC4", 5126, np.tile(np.array([1, 0, 0, 0], "<f4"), (count, 1))),
                ("MAT4", 5126, np.eye(4, dtype="<f4")[None])):
            js["accessors"].append({"bufferView": len(js["bufferViews"]), "count": len(data),
                                    "componentType": component, "type": kind})
            js["bufferViews"].append({"buffer": 0, "byteOffset": len(blob),
                                      "byteLength": data.nbytes})
            blob += data.tobytes()
        js["buffers"][0]["byteLength"] = len(blob)
    if node is not None:
        js["nodes"].append(node)
    text = json.dumps(js).encode()
    text += b" " * (-len(text) % 4)
    body = (struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return GlbFile(path)


@pytest.fixture
def tris():
    return np.random.default_rng(5).uniform(-2, 2, (40, 3, 3))


def test_the_same_shape_has_no_change_in_any_order(tmp_path, tris):
    """The order of the triangles, the corner each starts at, a scale on the part's node and the
    root's own place are the exporter's: none is a change."""
    rng = np.random.default_rng(6)
    mixed = np.stack([np.roll(t, rng.integers(3), axis=0) for t in tris[rng.permutation(40)]])
    assert shape_changes(glb_of(tmp_path / "a.glb", mixed, scale=3.0), "p", {"body": tris}) == []


def test_a_skinned_mesh_is_read_where_its_corners_stand(tmp_path, tris):
    """glTF ignores the place of a skinned mesh's node: its joints put it where it stands."""
    assert shape_changes(glb_of(tmp_path / "a.glb", tris, skin=True), "p", {"body": tris}) == []
    other = tris + [0, 0, 1e-3]
    assert shape_changes(glb_of(tmp_path / "b.glb", tris, skin=True), "p", {"body": other})


def test_two_copies_of_one_rig_are_each_read_where_they_stand(tmp_path, tris):
    """The bones of two figures in one baked .glb have the same names."""
    glb = glb_of(tmp_path / "a.glb", tris, skin=True)
    alone = baked_boxes(glb, ["p/body"])["p/body"]
    glb.json["nodes"] += [{"name": "q", "translation": [50, 0, 0], "children": [4, 5]},
                          {"name": "q/body", "mesh": 0, "skin": 1}, {"name": "bone"}]
    glb.json["skins"].append({"joints": [5], "inverseBindMatrices": 3})
    both = baked_boxes(glb, ["p/body", "q/body"])
    assert np.array_equal(both["p/body"], alone)
    assert np.allclose(both["q/body"], box_of(tris) + [50, 0, 0], atol=1e-5)


def test_a_root_far_from_the_origin_rounds_its_parts_more(tmp_path, tris):
    """A pack built in its stage's own frame, 100 m from the origin: Blender places each corner there
    in float32 and takes it back into the piece's frame, so it returns up to a rounding of 100 m off."""
    small = tris * 0.1
    at = np.array([80.0, -60.0, 0.0])
    back = ((small + at).astype(np.float32) - at.astype(np.float32)).astype(float)
    assert np.abs(back - small).max() > 1e-6
    glb = glb_of(tmp_path / "a.glb", small, at=at.tolist())
    assert shape_changes(glb, "p", {"body": back}) == []
    assert shape_changes(glb, "p", {"body": back + [1e-3, 0, 0]})


def test_a_large_flat_panel_is_compared_quickly():
    """Every triangle of a panel with one x sorts by a rounding, so none stands in its own place in
    the other list. Looking through all the others for each took seconds here, and minutes at 45,000."""
    n = 110
    g = np.linspace(0.0, 1.0, n + 1)
    y, z = np.meshgrid(g, g, indexing="ij")
    p = np.stack([np.zeros_like(y), y, z], axis=-1)
    tris = np.concatenate([np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:]], axis=2),
                           np.stack([p[:-1, :-1], p[1:, 1:], p[:-1, 1:]], axis=2)]).reshape(-1, 3, 3)
    rng = np.random.default_rng(3)
    got = tris + rng.uniform(-1e-7, 1e-7, tris.shape)
    started = time.process_time()
    assert same_triangles(got, tris, 5e-7)
    assert time.process_time() - started < 8.0  # about 1 s; the search through all takes far longer
    got[777, 1, 2] += 1e-4
    assert not same_triangles(got, tris, 5e-7)


def moved(tris):
    tris[7, 1, 2] += 1e-4


def turned_over(tris):
    tris[7] = tris[7][::-1]


def doubled(tris):  # one triangle held twice, another gone: the count is the same
    tris[7] = tris[8]


@pytest.mark.parametrize("plant", [moved, turned_over, doubled])
def test_a_changed_triangle_is_found(tmp_path, tris, plant):
    other = tris.copy()
    plant(other)
    assert shape_changes(glb_of(tmp_path / "a.glb", other), "p", {"body": tris}) == [
        "p/body: its triangles are not where the scene has them"]


def test_a_part_or_a_triangle_too_few_or_too_many_is_found(tmp_path, tris):
    glb = glb_of(tmp_path / "a.glb", tris)
    assert shape_changes(glb, "p", {"body": tris[1:]}) == [
        "p/body: the .glb has 40 triangles, the scene 39"]
    assert shape_changes(glb, "p", {"body": tris, "lid": tris}) == [
        "p/lid: the .glb has no such mesh"]
    assert shape_changes(glb, "p", {}) == ["p/body: the scene has no such part"]
    assert shape_changes(glb, "q", {"body": tris}) == ["q: the .glb has no such node"]


def test_a_rounding_that_changes_the_sorted_order_is_no_change():
    """Two triangles with one x, but for a rounding: each sorts first in one of the two sets."""
    low, high = np.zeros((3, 3)), np.zeros((3, 3))
    low[:, 1:], high[:, 1:] = [[0, 0], [1, 0], [0, 1]], [[5, 0], [6, 0], [5, 1]]
    up = np.array([1e-7, 0.0, 0.0])
    want, got = np.stack([low, high + up]), np.stack([low + up, high])
    assert same_triangles(got, want, 5e-7)
    assert not same_triangles(got + [0, 0, 1e-3], want, 5e-7)


@pytest.mark.parametrize(("extension", "says"), [
    ("KHR_draco_mesh_compression", "Draco"), ("EXT_meshopt_compression", "meshopt"),
    ("KHR_mesh_quantization", "rounded corners")])
def test_a_file_whose_corners_moved_is_compared_by_count(tmp_path, tris, extension, says):
    glb = glb_of(tmp_path / "a.glb", tris + 0.01, extensions=[extension])
    assert says in not_compared(glb)
    assert shape_changes(glb, "p", {"body": tris}) == []
    assert shape_changes(glb, "p", {"body": tris[1:]}) == [
        "p/body: the .glb has 40 triangles, the scene 39"]
    assert shape_changes(glb, "p", {"body": tris, "lid": tris}) == [
        "p/lid: the .glb has no such mesh"]
    assert not_compared(glb_of(tmp_path / "b.glb", tris)) is None


@pytest.mark.parametrize("node", [{"translation": [0, 0, 0]},
                                  {"name": "x", "matrix": np.eye(4).ravel().tolist()}])
def test_a_node_the_reader_does_not_take_is_no_changed_shape(tmp_path, tris, node):
    """Blender imports a node with no name, or with a matrix: the bake may go on, and says so."""
    glb = glb_of(tmp_path / "a.glb", tris, node=node)
    assert "does not take" in not_compared(glb)
    assert shape_changes(glb, "p", {"body": tris}) == []
