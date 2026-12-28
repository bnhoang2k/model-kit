"""`load_bake` and `load_scene`'s read of `<scene>/bake/`, on a tiny bake written here.

The .glb is one triangle on node `p/body` under a parent `p` that moves and turns it, with a
lightmap UV on TEXCOORD_1 (and a UV set 0 the bake leaves alone), and a one-row EXR beside it. The
real files `model-kit bake` writes are read in `test/blender/test_bake_exr.py`.
"""

import dataclasses
import json
import struct

import numpy as np
import pytest

from model_kit.core.bake_data import diffuse_free, hidden_reason, load_bake, no_light_map
from model_kit.core.errors import ManifestError
from model_kit.core.scene import load_scene, save_scene

from .scenes import make_ctx, whole
from .test_exr import encode

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
UV0 = np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4")
UV1 = np.array([[0.25, 0.5], [0.5, 0.5], [0.25, 0.75]], dtype="<f4")
S = np.sqrt(0.5)


def glb_bytes(materials=None) -> bytes:
    indices = np.array([0, 1, 2, 0], dtype="<u2")  # the last is padding
    blob = CORNERS.tobytes() + UV0.tobytes() + UV1.tobytes() + indices.tobytes()
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
             {"buffer": 0, "byteOffset": 36, "byteLength": 24},
             {"buffer": 0, "byteOffset": 60, "byteLength": 24},
             {"buffer": 0, "byteOffset": 84, "byteLength": 6}]
    js = {
        "asset": {"version": "2.0"},
        "nodes": [{"name": "p", "translation": [10, 0, 0], "rotation": [0, 0, S, S],
                   "children": [1]},
                  {"name": "p/body", "scale": [2, 2, 2], "mesh": 0}],
        "meshes": [{"name": "body", "primitives": [{
            "attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2}, "indices": 3}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}],
        "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    if materials is not None:
        js["materials"] = materials
        js["meshes"][0]["primitives"][0]["material"] = 0
    text = json.dumps(js).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = (struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


PICTURE = (np.arange(2 * 4 * 3).reshape(2, 4, 3) / 8).astype(np.float16)


def write_bake(scene, *, with_glb=True, with_picture=True, extra=()):
    folder = scene / "bake"
    folder.mkdir(parents=True)
    (folder / "bake.json").write_text(json.dumps({
        "bake": 1, "layout": "yard", "mode": "full", "size": 4, "uv_channel": {"p/body": 1},
        "unseen": ["q/body"], "format": "exr-half-zip", "units": "irradiance/pi",
        "layers": {"lamp": {"lights": ["bulb"], "picture": "lamp.exr", "seed": 1,
                            "noise": {"p": 0.5}, "error": {"p": 0.25}, "baked_lights": {}}}}))
    if with_glb:
        (folder / "yard.glb").write_bytes(glb_bytes())
    if with_picture:
        (folder / "lamp.exr").write_bytes(encode(PICTURE))
    for name in extra:
        (folder / name).write_bytes(encode(PICTURE))
    return folder


def test_no_bake_folder_is_none(tmp_path):
    assert load_bake(tmp_path) is None
    save_scene(whole(make_ctx()), tmp_path / "scene")
    assert load_scene(tmp_path / "scene").bake is None


def test_reads_the_record_the_glb_and_the_pictures(tmp_path):
    write_bake(tmp_path, extra=["old.exr"])
    bake = load_bake(tmp_path)
    assert (bake.mode, bake.size, bake.unseen) == ("full", 4, frozenset({"q/body"}))
    assert bake.files == {"lamp.exr", "old.exr"}
    layer = bake.layers["lamp"]
    assert (layer.picture, layer.noise, layer.error) == ("lamp.exr", {"p": 0.5}, {"p": 0.25})
    assert np.array_equal(layer.pixels, PICTURE.astype(np.float32))
    assert np.allclose(bake.uv["p/body"], UV1.reshape(1, 3, 2))  # TEXCOORD_1, as recorded


def test_positions_are_in_the_world(tmp_path):
    """Scaled by the node (2), turned a quarter about z by the parent, then moved 10 along x."""
    write_bake(tmp_path)
    got = load_bake(tmp_path).positions["p/body"]
    assert got.shape == (1, 3, 3)
    assert np.allclose(got[0], [[10, 0, 0], [10, 2, 0], [8, 0, 0]], atol=1e-6)


def test_a_bake_reads_its_layout_file_s_materials(tmp_path):
    folder = write_bake(tmp_path)
    (folder / "yard.glb").write_bytes(glb_bytes([
        {"name": "Oak.001", "extras": {"material": "oak"},
         "pbrMetallicRoughness": {"roughnessFactor": 0.5}}]))
    bake = load_bake(tmp_path)
    ((material,),) = bake.materials.values()
    assert list(bake.materials) == ["p/body"]
    assert (material.name, material.key) == ("Oak.001", "oak")
    assert material.values == {"roughness": 0.5}
    # a BakeData built by hand has no table
    assert dataclasses.replace(bake, materials={}).materials == {}
    assert load_bake(tmp_path).materials == bake.materials


def test_a_listed_picture_that_is_not_there_has_no_pixels(tmp_path):
    write_bake(tmp_path, with_picture=False)
    bake = load_bake(tmp_path)
    assert bake.layers["lamp"].pixels is None and bake.files == frozenset()


def test_load_scene_reads_the_bake(tmp_path):
    save_scene(whole(make_ctx()), tmp_path / "scene")
    write_bake(tmp_path / "scene")
    bake = load_scene(tmp_path / "scene").bake
    assert bake is not None and set(bake.uv) == {"p/body"}


def test_a_bake_folder_with_no_record_or_no_glb_raises(tmp_path):
    (tmp_path / "bake").mkdir()
    with pytest.raises(ManifestError, match="bake.json"):
        load_bake(tmp_path)
    other = tmp_path / "other"
    write_bake(other, with_glb=False)
    with pytest.raises(ManifestError, match="yard.glb"):
        load_bake(other)


def test_a_record_naming_a_part_the_glb_lacks_raises(tmp_path):
    folder = write_bake(tmp_path)
    record = json.loads((folder / "bake.json").read_text())
    record["uv_channel"] = {"nope/body": 1}
    (folder / "bake.json").write_text(json.dumps(record))
    with pytest.raises(ManifestError, match="nope/body"):
        load_bake(tmp_path)


# --- reflections: one 2:1 picture per point and layer ------------------------------------------

REFLECTIONS = {"mid": {"position": [0.0, 0.5, 1.0], "size": 4, "placements": ["p"],
                       "pictures": {"lamp": "reflect-mid-lamp.exr"}}}


def write_reflections(scene, *, units="radiance", reflections=REFLECTIONS, picture=True):
    folder = write_bake(scene)
    record = json.loads((folder / "bake.json").read_text())
    if units is not None:
        record["reflection_units"] = units
    record["reflections"] = reflections
    (folder / "bake.json").write_text(json.dumps(record))
    if picture:
        (folder / "reflect-mid-lamp.exr").write_bytes(encode(PICTURE))
    return folder


def test_a_record_with_no_reflections_has_none(tmp_path):
    write_bake(tmp_path)
    assert load_bake(tmp_path).reflections == {}


def test_reads_the_reflections_and_their_pixels(tmp_path):
    write_reflections(tmp_path)
    bake = load_bake(tmp_path)
    assert bake.files == {"lamp.exr", "reflect-mid-lamp.exr"}
    mid = bake.reflections["mid"]
    assert (mid.position, mid.size, mid.placements) == ((0.0, 0.5, 1.0), 4, ("p",))
    assert mid.pictures == {"lamp": "reflect-mid-lamp.exr"}
    assert mid.pixels["lamp"].dtype == np.float32 and mid.pixels["lamp"].shape == (2, 4, 3)
    assert np.array_equal(mid.pixels["lamp"], PICTURE.astype(np.float32))


def test_a_listed_reflection_picture_that_is_not_there_has_no_pixels(tmp_path):
    write_reflections(tmp_path, picture=False)
    assert load_bake(tmp_path).reflections["mid"].pixels == {"lamp": None}


@pytest.mark.parametrize("units", [None, "irradiance"])
def test_reflections_without_radiance_units_are_refused(tmp_path, units):
    write_reflections(tmp_path, units=units)
    with pytest.raises(ManifestError, match="reflection_units"):
        load_bake(tmp_path)


def test_a_reflection_for_a_layer_the_record_lacks_is_refused(tmp_path):
    bad = {"mid": {**REFLECTIONS["mid"], "pictures": {"sun": "reflect-mid-sun.exr"}}}
    write_reflections(tmp_path, reflections=bad)
    with pytest.raises(ManifestError, match="'sun'"):
        load_bake(tmp_path)


def test_a_malformed_reflection_is_refused(tmp_path):
    write_reflections(tmp_path, reflections={"mid": {"position": [0, 0], "size": 4}})
    with pytest.raises(ManifestError, match="reflections"):
        load_bake(tmp_path)


def mid(**change):
    return {"mid": {**REFLECTIONS["mid"], **change}}


@pytest.mark.parametrize("reflections, match", [
    (mid(pictures={}), r"reflections\.mid\.pictures must hold one picture for each layer"),
    (mid(size=0), r"reflections\.mid\.size must be an even whole number of at least 2"),
    (mid(size=-4), r"reflections\.mid\.size must be an even whole number"),
    (mid(size=5), r"reflections\.mid\.size must be an even whole number"),
    (mid(size=4.7), r"reflections\.mid\.size must be an even whole number"),
    (mid(size=True), r"reflections\.mid\.size must be an even whole number"),
    (mid(size="4"), r"reflections\.mid\.size must be an even whole number"),
    (mid(placements="abc"), r"reflections\.mid\.placements must be a list of strings"),
    (mid(placements={"p": 1}), r"reflections\.mid\.placements must be a list of strings"),
    (mid(position=[0, True, 1]), r"reflections\.mid\.position must be a list of 3 finite"),
    (mid(position=[0, float("nan"), 1]), r"reflections\.mid\.position\[1\]: NaN is not a finite"),
    (mid(position=[0, 1]), r"reflections\.mid\.position must be a list of 3 finite"),
    (mid(pictures={"lamp": "lamp.exr"}),
     r"reflections\.mid\.pictures\.lamp must be 'reflect-mid-lamp.exr', got 'lamp.exr'"),
])
def test_a_reflection_record_that_is_not_in_shape_is_refused(tmp_path, reflections, match):
    write_reflections(tmp_path, reflections=reflections)
    with pytest.raises(ManifestError, match=match):
        load_bake(tmp_path)


def test_a_point_with_a_picture_for_only_some_layers_is_refused(tmp_path):
    folder = write_reflections(tmp_path)
    record = json.loads((folder / "bake.json").read_text())
    record["layers"]["sun"] = {**record["layers"]["lamp"], "picture": "sun.exr"}
    (folder / "bake.json").write_text(json.dumps(record))
    with pytest.raises(ManifestError, match=r"reflections\.mid\.pictures must hold one picture "
                                            r"for each layer \['lamp', 'sun'\], got layers "
                                            r"\['lamp'\]"):
        load_bake(tmp_path)


def test_two_pairs_naming_one_file_are_refused(tmp_path):
    """Point `a-b` with layer `c`, and point `a` with layer `b-c`, both name `reflect-a-b-c.exr`."""
    folder = write_bake(tmp_path)
    record = json.loads((folder / "bake.json").read_text())
    one = record["layers"]["lamp"]
    record["layers"] = {"c": one, "b-c": one}
    record["reflection_units"] = "radiance"
    entry = REFLECTIONS["mid"]
    record["reflections"] = {
        "a-b": {**entry, "pictures": {"c": "reflect-a-b-c.exr", "b-c": "reflect-a-b-b-c.exr"}},
        "a": {**entry, "pictures": {"c": "reflect-a-c.exr", "b-c": "reflect-a-b-c.exr"}}}
    (folder / "bake.json").write_text(json.dumps(record))
    with pytest.raises(ManifestError, match=r"reflections\.a\.pictures\.b-c names "
                                            r"'reflect-a-b-c.exr', which reflections\.a-b"
                                            r"\.pictures\.c names too"):
        load_bake(tmp_path)


def test_a_bake_keeps_its_layout_file_s_material_json_and_finds_parts_that_show_no_light_map(
        tmp_path):
    """`gltf_materials` holds each primitive's material as the .glb's JSON has it, every key kept,
    and `no_light_map` names a seen part whose every material is diffuse-free, with why."""
    folder = write_bake(tmp_path)
    brass = {"name": "Brass.001", "pbrMetallicRoughness": {"roughnessFactor": 0.35}}
    (folder / "yard.glb").write_bytes(glb_bytes([brass]))
    bake = load_bake(tmp_path)
    assert bake.gltf_materials == {"p/body": (brass,)}
    assert no_light_map(bake) == {"p/body": "Brass.001 metal 1"}
    (folder / "yard.glb").write_bytes(glb_bytes())  # a primitive with no material is judged
    assert load_bake(tmp_path).gltf_materials == {"p/body": (None,)}
    assert no_light_map(load_bake(tmp_path)) == {}


GLASS_EXT = {"KHR_materials_transmission": {"transmissionFactor": 1}}


@pytest.mark.parametrize(("material", "why"), [
    ({}, "metal 1"),  # glTF's default metallicFactor is 1
    ({"pbrMetallicRoughness": {"metallicFactor": 1.0}}, "metal 1"),
    ({"pbrMetallicRoughness": {"metallicFactor": 0}, "extensions": GLASS_EXT}, "transmission 1"),
    ({"pbrMetallicRoughness": {"metallicFactor": 0},
      "extensions": {**GLASS_EXT, "KHR_materials_ior": {"ior": 1.52}}}, "transmission 1"),
    ({"pbrMetallicRoughness": {"metallicFactor": 0.99}}, None),
    ({"pbrMetallicRoughness": {"metallicFactor": 0},
      "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.99}}}, None),
    ({"pbrMetallicRoughness": {"metallicFactor": 0}}, None),
    ({"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}}, None),
    ({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}, None),
    ({"normalTexture": {"index": 0}}, None),
    ({"pbrMetallicRoughness": {"metallicFactor": 0},
      "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1,
                                                    "transmissionTexture": {"index": 0}}}}, None),
    ({"extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 1}}}, None),
    ({"extensions": {"KHR_materials_sheen": {"sheenColorFactor": [1, 1, 1]}}}, None),
    ({"extensions": {"KHR_materials_unlit": {}}}, None),
    (None, None),
])
def test_diffuse_free_proves_a_share_of_zero_only_from_factors_it_reads(material, why):
    assert diffuse_free(material) == why


def test_an_older_record_has_no_left_out_and_a_newer_one_reads_its_parts(tmp_path):
    """A bake.json without `left_out` reads as None: its noise and error counted every texel."""
    folder = write_bake(tmp_path)
    assert load_bake(tmp_path).left_out is None
    record = json.loads((folder / "bake.json").read_text())
    record["left_out"] = {"p/body": "Glass transmission 1"}
    (folder / "bake.json").write_text(json.dumps(record))
    assert load_bake(tmp_path).left_out == {"p/body": "Glass transmission 1"}
    record["left_out"] = ["p/body"]
    (folder / "bake.json").write_text(json.dumps(record))
    with pytest.raises(ManifestError, match="left_out"):
        load_bake(tmp_path)


def test_the_bake_and_the_checks_read_one_rule():
    """`hidden_reason` is the rule: a part whose every primitive is diffuse-free, named; one matt
    primitive, or none, and nothing is proven."""
    glass = {"name": "Glass",
             "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1}},
             "pbrMetallicRoughness": {"metallicFactor": 0.0}}
    brass = {"name": "Brass", "pbrMetallicRoughness": {}}
    matt = {"name": "Paint", "pbrMetallicRoughness": {"metallicFactor": 0.0}}
    assert hidden_reason((glass, brass, glass)) == "Glass transmission 1, Brass metal 1"
    assert hidden_reason((glass, matt)) is None
    assert hidden_reason(()) is None and hidden_reason(None) is None
