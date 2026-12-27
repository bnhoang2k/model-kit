"""The surface-tone lines: read from a tiny placed .glb the test writes, with no Blender."""

import json

import numpy as np
import pytest

from model_kit.core.tones import surface_tones, tone_lines

from .test_glb import rgb_png, write_glb

TRI = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]  # area 0.5


def placed(tmp_path, nodes, materials, live=(), images=()):
    """A bake folder: `room.glb` and a `bake.json` naming the layout and the live placements.
    `nodes` is a list of (node name, [primitive, ...]); a primitive is a dict with `pos` (N x 3),
    optional `color` (N x 3 floats, or a (values, dtype) pair for a normalized integer
    COLOR_0) and optional `material` (an index into `materials`). Every three vertices make
    one triangle. `images` are PNG bytes, each also a texture of the same index."""
    blob = b""
    views, accessors, meshes, gltf_nodes = [], [], [], []
    for data in images:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data + b"\0" * (-len(data) % 4)

    def add(array, kind, count, component=5126):
        nonlocal blob
        data = array.tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        accessors.append({"bufferView": len(views) - 1, "componentType": component,
                          "count": count, "type": kind, **(
                              {"normalized": True} if component != 5126 else {})})
        blob += data + b"\0" * (-len(data) % 4)
        return len(accessors) - 1

    for name, prims in nodes:
        out = []
        for prim in prims:
            pos = np.array(prim["pos"], dtype="<f4")
            attrs = {"POSITION": add(pos, "VEC3", len(pos))}
            if "color" in prim:
                color = prim["color"]
                if isinstance(color, tuple):
                    values, dtype = color
                    comp = {"u1": 5121, "u2": 5123}[dtype[1:]]
                    attrs["COLOR_0"] = add(np.array(values, dtype=dtype), "VEC3", len(values),
                                           comp)
                else:
                    attrs["COLOR_0"] = add(np.array(color, dtype="<f4"), "VEC3", len(color))
            entry = {"attributes": attrs}
            if prim.get("material") is not None:
                entry["material"] = prim["material"]
            out.append(entry)
        meshes.append({"name": name, "primitives": out})
        gltf_nodes.append({"name": name, "mesh": len(meshes) - 1})
    js = {"asset": {"version": "2.0"}, "meshes": meshes, "nodes": gltf_nodes,
          "bufferViews": views, "accessors": accessors, "materials": materials,
          "images": [{"bufferView": i, "mimeType": "image/png"} for i in range(len(images))],
          "textures": [{"source": i} for i in range(len(images))]}
    bake = tmp_path / "bake"
    bake.mkdir()
    write_glb(bake / "room.glb", js, binary=blob)
    (bake / "bake.json").write_text(json.dumps({
        "bake": 1, "units": "irradiance/pi", "mode": "full", "layout": "room", "size": 4,
        "layers": {}, "live": list(live)}))
    return bake


def material(name, factor=None, texture=False):
    pbr = {}
    if factor is not None:
        pbr["baseColorFactor"] = factor
    if texture:
        pbr["baseColorTexture"] = {"index": 0}
    return {"name": name, "pbrMetallicRoughness": pbr}


def test_a_material_colour_is_read(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0}])],
                  [material("Wall", [0.8, 0.6, 0.4, 1])])
    (tone,) = surface_tones(bake)
    assert (tone.node, tone.material, tone.source) == ("shell/floor", "Wall", "factor")
    assert tone.rgb == pytest.approx((0.8, 0.6, 0.4))
    assert tone.luminance == pytest.approx(0.2126 * 0.8 + 0.7152 * 0.6 + 0.0722 * 0.4)


def test_a_material_with_no_factor_is_white(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0}])],
                  [material("Plain")])
    (tone,) = surface_tones(bake)
    assert tone.rgb == pytest.approx((1.0, 1.0, 1.0))
    assert tone.luminance == pytest.approx(1.0)


def test_a_primitive_with_no_material_is_named_so(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI}])], [])
    (tone,) = surface_tones(bake)
    assert tone.material == "(no material)"
    assert tone.rgb == pytest.approx((1.0, 1.0, 1.0))


def test_vertex_colours_multiply_the_factor(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0,
                                               "color": [[0.5] * 3] * 3}])],
                  [material("Wall", [0.8, 0.8, 0.8, 1])])
    (tone,) = surface_tones(bake)
    assert tone.rgb == pytest.approx((0.4, 0.4, 0.4))
    assert tone.source == "factor x vertex colours"


def test_vertex_colours_are_weighted_by_area(tmp_path):
    # Two triangles of area 1 and 3: colours 1.0 and 0.0 average to 0.25.
    pos = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [6, 0, 1], [0, 1, 1]]
    color = [[1.0] * 3] * 3 + [[0.0] * 3] * 3
    bake = placed(tmp_path, [("shell/floor", [{"pos": pos, "material": 0, "color": color}])],
                  [material("Wall", [1, 1, 1, 1])])
    (tone,) = surface_tones(bake)
    assert tone.rgb == pytest.approx((0.25, 0.25, 0.25))


def test_a_normalized_integer_colour_is_read_as_zero_to_one(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0,
                                               "color": ([[255, 0, 51]] * 3, "<u1")}])],
                  [material("Wall", [1, 1, 1, 1])])
    (tone,) = surface_tones(bake)
    assert tone.rgb == pytest.approx((1.0, 0.0, 0.2))


def test_a_texture_is_named_not_read(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0}])],
                  [material("Wall", [0.5, 0.5, 0.5, 1], texture=True)])
    (tone,) = surface_tones(bake)
    assert tone.source == "factor; texture not read"
    assert tone.rgb == pytest.approx((0.5, 0.5, 0.5))


def test_a_tone_takes_the_factor_times_the_picture_mean(tmp_path):
    codes = np.zeros((1, 2, 3), dtype=np.uint8)
    codes[0, 0] = (255, 255, 255)  # one white pixel and one black: linear mean 0.5
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0}])],
                  [material("Wall", [0.5, 0.25, 1.0, 1], texture=True)], images=[rgb_png(codes)])
    (tone,) = surface_tones(bake)
    assert tone.source == "factor x picture mean"
    assert tone.rgb == pytest.approx((0.25, 0.125, 0.5))
    # a picture that is not an 8-bit PNG keeps the old words
    (tmp_path / "jpeg").mkdir()
    bake = placed(tmp_path / "jpeg",[("shell/floor", [{"pos": TRI, "material": 0}])],
                  [material("Wall", [0.5, 0.5, 0.5, 1], texture=True)], images=[b"\xff\xd8"])
    (tone,) = surface_tones(bake)
    assert tone.source == "factor; texture not read"


def test_live_placements_are_left_out(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0}]),
                             ("figure/body", [{"pos": TRI, "material": 0}])],
                  [material("Wall", [0.5, 0.5, 0.5, 1])], live=["figure"])
    assert [tone.node for tone in surface_tones(bake)] == ["shell/floor"]


def test_one_tone_per_primitive(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0},
                                              {"pos": TRI, "material": 1}])],
                  [material("Light", [0.9, 0.9, 0.9, 1]), material("Dark", [0.1, 0.1, 0.1, 1])])
    assert [(t.material, round(t.luminance, 3)) for t in surface_tones(bake)] == [
        ("Light", 0.9), ("Dark", 0.1)]


def test_lines_go_brightest_first(tmp_path):
    bake = placed(tmp_path, [("shell/floor", [{"pos": TRI, "material": 0}]),
                             ("shell/wall", [{"pos": TRI, "material": 1}])],
                  [material("Dark", [0.2, 0.2, 0.2, 1]), material("Light", [0.9, 0.9, 0.9, 1])])
    lines = tone_lines(surface_tones(bake))
    assert [line.split()[1] for line in lines] == ["shell/wall", "shell/floor"]
    assert all(line.startswith("TONE ") for line in lines)
    assert not any(word in line for line in lines for word in ("pass", "fail", "limit"))
    assert lines[0] == "TONE shell/wall Light base [0.900, 0.900, 0.900] luminance 0.900 (factor)"
