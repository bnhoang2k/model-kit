"""The .glb node table, read from a tiny .glb that the test writes with `struct`."""

import dataclasses
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import glb
from model_kit.core.errors import ManifestError
from model_kit.core.glb import (
    GlbNode,
    glb_materials,
    glb_mesh_attributes,
    glb_node_primitives,
    glb_nodes,
    materials_from_json,
    materials_to_json,
    node_name,
    nodes_from_json,
    nodes_to_json,
    read_glb_json,
)
from model_kit.core.png import read_png


def write_glb(path: Path, js: dict, *, binary: bytes = b"") -> Path:
    """A .glb: the 12-byte header, a JSON chunk padded with spaces, and an optional BIN chunk."""
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    chunks = struct.pack("<I4s", len(body), b"JSON") + body
    if binary:
        binary += b"\0" * (-len(binary) % 4)
        chunks += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)
    return path


TREE = {
    "asset": {"version": "2.0"},
    "meshes": [{"name": "Lamp.base"}, {"name": "Lamp.stem"}],
    "nodes": [
        {"name": "Lamp", "children": [1, 2], "translation": [1.0, 0.0, 2.0]},
        {"name": "Lamp.base", "mesh": 0, "rotation": [0.0, 0.7071, 0.0, 0.7071]},
        {"name": "Lamp.stem", "mesh": 1, "scale": [1.0, 2.0, 1.0], "children": [3]},
        {"name": "Lamp.plug"},
    ],
}


def test_glb_nodes_reads_names_and_parents(tmp_path):
    nodes = glb_nodes(write_glb(tmp_path / "t.glb", TREE, binary=b"\1\2\3"))
    assert [n.name for n in nodes] == ["Lamp", "Lamp.base", "Lamp.stem", "Lamp.plug"]
    assert [n.parent for n in nodes] == [None, "Lamp", "Lamp", "Lamp.stem"]
    assert [n.mesh for n in nodes] == [None, "Lamp.base", "Lamp.stem", None]
    assert nodes[0].translation == (1.0, 0.0, 2.0)
    assert nodes[1].rotation == (0.0, 0.7071, 0.0, 0.7071)
    assert nodes[2].scale == (1.0, 2.0, 1.0)
    # glTF's own defaults for what the file leaves out.
    assert nodes[3] == GlbNode("Lamp.plug", "Lamp.stem", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                               (1.0, 1.0, 1.0), None)


def test_read_glb_json_returns_the_json_chunk(tmp_path):
    assert read_glb_json(write_glb(tmp_path / "t.glb", TREE)) == TREE


def test_a_glb_with_no_nodes_gives_an_empty_table(tmp_path):
    assert glb_nodes(write_glb(tmp_path / "t.glb", {"asset": {"version": "2.0"}})) == []


def test_not_a_glb_raises_and_names_the_file(tmp_path):
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"not a glb at all, just some text")
    with pytest.raises(ManifestError, match="bad.glb"):
        read_glb_json(bad)
    with pytest.raises(ManifestError, match="missing.glb"):
        glb_nodes(tmp_path / "missing.glb")
    cut = tmp_path / "cut.glb"
    cut.write_bytes(write_glb(tmp_path / "ok.glb", TREE).read_bytes()[:30])
    with pytest.raises(ManifestError, match="cut.glb"):
        read_glb_json(cut)


@pytest.mark.parametrize("edit, match", [
    (lambda js: js["nodes"][1].pop("name"), r"nodes\[1\] has no name"),
    (lambda js: js["nodes"][3].update(children=[2]), "two parents"),
    (lambda js: js["nodes"][3].update(children=[9]), "no node"),
    (lambda js: js["meshes"][0].pop("name"), "no name"),
    (lambda js: js["nodes"][1].update(mesh=7), "not in the file"),
    (lambda js: js["nodes"][1].update(matrix=[1] * 16), "matrix"),
    (lambda js: js["nodes"][0].update(translation=[1, 2]), "translation must be 3 numbers"),
])
def test_a_table_the_checks_could_not_trust_raises(tmp_path, edit, match):
    js = json.loads(json.dumps(TREE))
    edit(js)
    with pytest.raises(ManifestError, match=match) as err:
        glb_nodes(write_glb(tmp_path / "t.glb", js))
    assert "t.glb" in str(err.value)


def test_two_nodes_may_share_a_name(tmp_path):
    # A real glTF can give a bone and an object one name; export hygiene reports it.
    js = json.loads(json.dumps(TREE))
    js["nodes"][3]["name"] = "Lamp"  # the plug now shares the root's name
    nodes = glb_nodes(write_glb(tmp_path / "t.glb", js))
    assert [n.name for n in nodes] == ["Lamp", "Lamp.base", "Lamp.stem", "Lamp"]
    assert [n.parent for n in nodes] == [None, "Lamp", "Lamp", "Lamp.stem"]  # by index


def test_a_node_table_json_may_hold_a_duplicate_name(tmp_path):
    table = [GlbNode("Lamp"), GlbNode("Lamp.stem", "Lamp"), GlbNode("Lamp.stem", "Lamp.stem")]
    back = nodes_from_json(tmp_path / "nodes.json", nodes_to_json(table))
    assert back == table and [n.name for n in back].count("Lamp.stem") == 2
    # A parent name must still match a node.
    with pytest.raises(ManifestError, match="Ghost"):
        nodes_from_json(tmp_path / "nodes.json", nodes_to_json([GlbNode("Lamp", "Ghost")]))


def test_a_parts_node_is_named_piece_slash_part():
    assert node_name("Lamp", "shade") == "Lamp/shade"


def test_glb_mesh_attributes_reads_strided_attributes_and_joins_primitives(tmp_path):
    # Two primitives sharing one index accessor; each has interleaved POSITION and TEXCOORD_0
    # (stride 20), and the second's indices must shift past the first's three vertices.
    verts = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 1, 0], [0, 1, 0, 0, 1]], dtype="<f4")
    second = verts + np.array([5, 0, 0, 0, 0], dtype="<f4")
    blob = verts.tobytes() + second.tobytes() + np.array([0, 1, 2], dtype="<u2").tobytes()
    js = {
        "asset": {"version": "2.0"},
        "meshes": [{"name": "m", "primitives": [
            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 4},
            {"attributes": {"POSITION": 2, "TEXCOORD_0": 3}, "indices": 4}]}],
        "nodes": [{"name": "a/b", "mesh": 0}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 60, "byteStride": 20},
                        {"buffer": 0, "byteOffset": 60, "byteLength": 60, "byteStride": 20},
                        {"buffer": 0, "byteOffset": 120, "byteLength": 6}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3,
             "type": "VEC2"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "byteOffset": 12, "componentType": 5126, "count": 3,
             "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}],
    }
    path = write_glb(tmp_path / "m.glb", js, binary=blob)
    got = glb_mesh_attributes(path, "a/b")
    assert got["POSITION"].tolist() == verts[:, :3].tolist() + second[:, :3].tolist()
    assert got["TEXCOORD_0"].tolist() == verts[:, 3:].tolist() * 2
    assert got["indices"].tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ManifestError, match="nodes named 'nope'"):
        glb_mesh_attributes(path, "nope")


def _one_triangle(view_length: int, count: int, blob_cut: int = 0) -> tuple[dict, bytes]:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    blob = verts.tobytes()[:len(verts.tobytes()) - blob_cut]
    js = {"asset": {"version": "2.0"},
          "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": 0}}]}],
          "nodes": [{"name": "a/b", "mesh": 0}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": view_length}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": count,
                         "type": "VEC3"}]}
    return js, blob


@pytest.mark.parametrize("view_length, count, blob_cut", [
    (36, 4, 0),  # one vertex more than the view holds
    (24, 3, 0),  # the view is shorter than the accessor
    (36, 3, 12),  # the view runs past the BIN chunk
])
def test_an_accessor_past_its_buffer_raises(tmp_path, view_length, count, blob_cut):
    """A short or malformed .glb raises, naming the accessor; it never reads memory past the
    buffer (numpy's `as_strided` would)."""
    js, blob = _one_triangle(view_length, count, blob_cut)
    path = write_glb(tmp_path / "short.glb", js, binary=blob)
    with pytest.raises(ManifestError, match="accessor 0 .* runs past"):
        glb_mesh_attributes(path, "a/b")


def test_an_accessor_that_ends_on_its_buffer_reads(tmp_path):
    js, blob = _one_triangle(36, 3)
    got = glb_mesh_attributes(write_glb(tmp_path / "t.glb", js, binary=blob), "a/b")
    assert got["POSITION"].tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


def test_glb_node_primitives_keeps_each_primitive_and_its_material(tmp_path):
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    blob = verts.tobytes() + (verts + 5).tobytes() + np.array([0, 1, 2], dtype="<u2").tobytes()
    js = {
        "asset": {"version": "2.0"},
        "meshes": [{"name": "m", "primitives": [
            {"attributes": {"POSITION": 0}, "indices": 2, "material": 3},
            {"attributes": {"POSITION": 1}, "indices": 2}]}],
        "nodes": [{"name": "a/b", "mesh": 0}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                        {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                        {"buffer": 0, "byteOffset": 72, "byteLength": 6}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}],
    }
    path = write_glb(tmp_path / "t.glb", js, binary=blob)
    (first, second) = glb_node_primitives(path, "a/b")
    assert first[0] == 3 and second[0] is None
    assert first[1]["POSITION"].tolist() == verts.tolist()
    assert second[1]["POSITION"].tolist() == (verts + 5).tolist()
    assert first[1]["indices"].tolist() == second[1]["indices"].tolist() == [0, 1, 2]


# --- the materials table ------------------------------------------------------------------


def rgb_png(codes: np.ndarray) -> bytes:
    """An 8-bit RGB PNG of `codes` (h, w, 3 uint8), every row unfiltered."""
    height, width, _ = codes.shape
    raw = b"".join(b"\0" + codes[y].tobytes() for y in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body)
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def material_glb(tmp_path: Path, materials: list[dict], nodes: dict[str, list],
                 images: tuple[tuple[str, bytes], ...] = ()) -> Path:
    """A .glb of `materials`. `nodes` maps a node name to the material index (or None) of each
    primitive. `images` are (mime type, bytes) pairs, each also a texture of the same index."""
    blob, views = b"", []
    for _mime, data in images:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data + b"\0" * (-len(data) % 4)
    js = {"asset": {"version": "2.0"}, "materials": materials,
          "meshes": [{"name": name, "primitives": [
              {"attributes": {}} if m is None else {"attributes": {}, "material": m}
              for m in prims]} for name, prims in nodes.items()],
          "nodes": [{"name": name, "mesh": i} for i, name in enumerate(nodes)],
          "images": [{"bufferView": i, "mimeType": mime} for i, (mime, _) in enumerate(images)],
          "textures": [{"source": i} for i in range(len(images))], "bufferViews": views}
    return write_glb(tmp_path / "m.glb", js, binary=blob)


LACQUER = {
    "name": "Oak.001", "extras": {"material": "oak", "law": "a rule from a photo"},
    "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.6, 0.4, 1.0], "metallicFactor": 0.25,
                             "roughnessFactor": 0.55},
    "extensions": {
        "KHR_materials_clearcoat": {"clearcoatFactor": 0.8, "clearcoatRoughnessFactor": 0.1},
        "KHR_materials_sheen": {"sheenColorFactor": [0.9, 0.8, 0.7], "sheenRoughnessFactor": 0.4},
        "KHR_materials_anisotropy": {"anisotropyStrength": 0.5, "anisotropyRotation": 0.75},
        "KHR_materials_transmission": {"transmissionFactor": 0.3},
        "KHR_materials_ior": {"ior": 1.45},
        "KHR_materials_specular": {"specularFactor": 0.6, "specularColorFactor": [0.9, 0.8, 0.7]},
    },
}


def test_a_material_reads_back_in_the_record_s_field_names(tmp_path):
    path = material_glb(tmp_path, [LACQUER], {"a/b": [0]})
    ((material,),) = glb_materials(path).values()
    assert (material.name, material.key, material.law) == ("Oak.001", "oak",
                                                           "a rule from a photo")
    assert material.values == {
        "base": (0.8, 0.6, 0.4), "metal": 0.25, "roughness": 0.55,
        "clear_coat": {"amount": 0.8, "roughness": 0.1},
        "sheen": {"color": (0.9, 0.8, 0.7), "roughness": 0.4},
        "anisotropy": {"strength": 0.5, "rotation_rad": 0.75},
        "transmission": 0.3, "ior": 1.45,
        "specular": {"amount": 0.6, "color": (0.9, 0.8, 0.7)}}
    assert material.pictures == ()


def test_a_value_at_the_gltf_default_is_not_carried(tmp_path):
    raw = {"name": "Plain", "extras": {"material": "plain"},
           "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1.0},
           "extensions": {"KHR_materials_ior": {"ior": 1.5},
                          "KHR_materials_transmission": {"transmissionFactor": 0},
                          "KHR_materials_clearcoat": {"clearcoatFactor": 0.0,
                                                      "clearcoatRoughnessFactor": 0.2},
                          "KHR_materials_specular": {"specularFactor": 1.0,
                                                     "specularColorFactor": [1, 1, 1]}}}
    ((material,),) = glb_materials(material_glb(tmp_path, [raw], {"a/b": [0]})).values()
    assert material.values == {"clear_coat": {"roughness": 0.2}}
    assert material.law == ""


def test_a_node_with_two_primitives_gives_two_materials_in_order(tmp_path):
    other = {"name": "Steel", "extras": {"material": "steel"}}
    path = material_glb(tmp_path, [LACQUER, other], {"a/b": [1, 0], "a/c": [0]})
    table = glb_materials(path)
    assert [m.key for m in table["a/b"]] == ["steel", "oak"]
    assert [m.key for m in table["a/c"]] == ["oak"]


def test_a_primitive_with_no_material_gives_none(tmp_path):
    path = material_glb(tmp_path, [LACQUER], {"a/b": [None, 0]})
    first, second = glb_materials(path)["a/b"]
    assert first is None and second.key == "oak"


def _oak_with_pictures(transform: bool = True) -> dict:
    scale = {"extensions": {"KHR_texture_transform": {"scale": [0.5, 0.25],
                                                      "offset": [0, 0.75]}}} if transform else {}
    return {"name": "Oak", "extras": {"material": "oak"},
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0, **scale},
                                     "metallicRoughnessTexture": {"index": 1, "texCoord": 1}},
            "normalTexture": {"index": 2}}


def test_a_picture_gives_its_role_scale_and_stats(tmp_path):
    codes = np.zeros((2, 2, 3), dtype=np.uint8)
    codes[0, 0] = (255, 255, 255)
    png = rgb_png(codes)
    path = material_glb(tmp_path, [_oak_with_pictures()], {"a/b": [0]},
                        images=(("image/png", png),) * 3)
    ((material,),) = glb_materials(path).values()
    base, rough, normal = material.pictures
    assert [p.role for p in material.pictures] == ["base", "roughness", "normal"]
    assert (base.tex_coord, base.scale) == (0, (0.5, 0.25))
    assert (rough.tex_coord, rough.scale) == (1, (1.0, 1.0))  # no transform: scale 1
    assert normal.scale == (1.0, 1.0)
    assert base.stats.size == (2, 2) and base.stats.bits == 8
    assert base.stats.lo == (0, 0, 0) and base.stats.hi == (255, 255, 255)
    assert base.stats.mean_linear == pytest.approx((0.25, 0.25, 0.25))  # one white of four
    assert rough.stats.role == "roughness"
    assert rough.stats.mean_linear == pytest.approx((0.25, 0.25, 0.25))  # kept as stored


def test_a_jpeg_picture_has_no_stats(tmp_path):
    path = material_glb(tmp_path, [_oak_with_pictures(False)], {"a/b": [0]},
                        images=(("image/jpeg", b"\xff\xd8\xff"),) * 3)
    ((material,),) = glb_materials(path).values()
    assert [p.stats for p in material.pictures] == [None, None, None]
    assert [p.role for p in material.pictures] == ["base", "roughness", "normal"]


def test_the_table_survives_to_json_and_back(tmp_path):
    png = rgb_png(np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3))
    path = material_glb(tmp_path, [LACQUER, _oak_with_pictures()], {"a/b": [0, None, 1]},
                        images=(("image/png", png), ("image/jpeg", b"\xff\xd8"),
                                ("image/png", png)))
    table = glb_materials(path)
    raw = json.loads(json.dumps(materials_to_json(table)))
    assert materials_from_json(Path("m.json"), raw) == table


def test_a_materials_json_that_is_not_a_table_raises_and_names_the_file():
    with pytest.raises(ManifestError, match=r"m\.json.*materials\['a/b'\]\[0\]"):
        materials_from_json(Path("m.json"), {"a/b": [{"name": "x"}]})


# --- a malformed picture is refused, never a crash ------------------------------------------


def _chunk(kind: bytes, body: bytes) -> bytes:
    return (struct.pack(">I", len(body)) + kind + body
            + struct.pack(">I", zlib.crc32(kind + body)))


def _png_of(*chunks: bytes) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunks)


_HEAD = _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
_DATA = _chunk(b"IDAT", zlib.compress(b"".join(b"\0" + bytes(6) for _ in range(2))))
_END = _chunk(b"IEND", b"")

BAD_PNGS = {
    "a chunk cut off in its length": _png_of(_HEAD) + b"\0\0",
    "a chunk body that runs past the file": _png_of(_HEAD, _DATA)[:-20],
    "no IHDR": _png_of(_DATA, _END),
    "a short IHDR": _png_of(_chunk(b"IHDR", b"\0" * 5), _DATA, _END),
    "no IDAT": _png_of(_HEAD, _END),
    "a width of 0": _png_of(
        _chunk(b"IHDR", struct.pack(">IIBBBBB", 0, 2, 8, 2, 0, 0, 0)),
        _chunk(b"IDAT", zlib.compress(b"\0\0")), _END),
    "corrupt zlib": _png_of(_HEAD, _chunk(b"IDAT", b"not a zlib stream"), _END),
    "an inflated length that does not match the header": _png_of(
        _HEAD, _chunk(b"IDAT", zlib.compress(b"\0" * 5)), _END),
    "a filter byte that is unknown": _png_of(
        _HEAD, _chunk(b"IDAT", zlib.compress(b"".join(b"\x09" + bytes(6) for _ in range(2)))),
        _END),
}


def test_the_good_picture_the_bad_ones_are_cut_from_reads():
    assert read_png(_png_of(_HEAD, _DATA, _END)).shape == (2, 2, 4)


@pytest.mark.parametrize("name", BAD_PNGS)
def test_read_png_refuses_a_malformed_file_with_a_manifest_error(name):
    with pytest.raises(ManifestError):
        read_png(BAD_PNGS[name])


def test_a_bad_embedded_picture_gives_no_stats_and_no_crash(tmp_path):
    good = rgb_png(np.zeros((2, 2, 3), dtype=np.uint8))
    images = (("image/png", BAD_PNGS["corrupt zlib"]), ("image/png", BAD_PNGS["no IDAT"]),
              ("image/png", good))
    path = material_glb(tmp_path, [_oak_with_pictures(False)], {"a/b": [0]}, images=images)
    ((material,),) = glb_materials(path).values()
    assert [p.stats is None for p in material.pictures] == [True, True, False]


# --- one read of the file, and a picture decoded only when it is asked about ------------------


def _counted(monkeypatch, name):
    """Count the calls of one name of the glb module."""
    calls = []
    real = getattr(glb, name)
    monkeypatch.setattr(glb, name, lambda *a: (calls.append(1), real(*a))[1])
    return calls


def test_a_picture_is_decoded_once_and_only_when_its_stats_are_read(tmp_path, monkeypatch):
    png = rgb_png(np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3))
    path = material_glb(tmp_path, [_oak_with_pictures(False)], {"a/b": [0]},
                        images=(("image/png", png),) * 3)
    decoded = _counted(monkeypatch, "read_png")
    ((material,),) = glb_materials(path).values()
    assert not decoded
    picture = material.pictures[0]
    assert picture.stats is picture.stats is not None
    assert len(decoded) == 1


def test_a_picture_may_still_be_given_its_stats(tmp_path):
    png = rgb_png(np.zeros((2, 2, 3), dtype=np.uint8))
    path = material_glb(tmp_path, [_oak_with_pictures(False)], {"a/b": [0]},
                        images=(("image/png", png),) * 3)
    picture = glb_materials(path)["a/b"][0].pictures[0]
    assert dataclasses.replace(picture, stats=None).stats is None
    assert picture.stats is not None
    with pytest.raises(dataclasses.FrozenInstanceError):
        picture.stats = None
    with pytest.raises(TypeError, match="stats"):
        glb.GlbPicture(**{f.name: None for f in dataclasses.fields(picture) if f.name != "stats"})


def test_a_baked_scene_loads_with_one_read_of_its_layout_and_no_picture_decoded(monkeypatch):
    from model_kit.core.bake_data import load_bake

    scene = Path(__file__).parents[2] / "bars" / "05-lamp" / "scene"
    opened = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: (opened.append(p.name), real(p))[1])
    decoded = _counted(monkeypatch, "read_png")
    bake = load_bake(scene)
    assert bake.materials
    assert [n for n in opened if n.endswith(".glb")] == [n for n in set(opened)
                                                         if n.endswith(".glb")] != []
    assert not decoded
