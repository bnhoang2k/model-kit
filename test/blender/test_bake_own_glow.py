"""A material that glows by itself (`emissiveFactor` in the pack's .glb), run for real in Blender.

Two bakes of the `box_on_slab` scene with the same seeds: as built, and with a glowing material on
the boxes. A layer holds the light of its own lights alone, so both bakes write the same pictures,
and the exported .glb keeps the glow. The `room` scene is then compared with a glowing lamp: each
renderer shows the glow, and it lights nothing.
"""

import json
import re
import struct

import numpy as np
import pytest
from bake_fixtures import make_scene, read_exr, room_cameras, write_stage
from run_limits import HANG
from test_compare_glow import (
    BASE_POINT,
    COLOUR,
    FILL,
    FLOOR_POINT,
    LONG_SIDE,
    ROUNDING,
    SHADE_POINT,
    at,
    srgb,
    values_file,
)

from model_kit import bake, compare
from model_kit.core.glb import read_glb_json

pytestmark = pytest.mark.blender

GLOW = [0.5, 0.25, 0.125]
LOOK_GLOW = 1.0  # a look's `glow` for the lamp's parts
LIGHTS = {"bulb": {"kind": "point", "position": [0, 2.5, 0], "layer": "lamp"},
          "up": {"kind": "hemisphere", "position": [0, 0, 0], "sky_ground": "sky",
                 "layer": "sky"}}
POINT = {"mid": {"position": [0, 1.0, 0], "why": "above the slab, between the boxes",
                 "size": 64, "samples": 4}}


def make_glow(bar, piece: str) -> None:
    """Give the piece's meshes `GLOW` as their material's emission."""
    change_material(bar, f"{piece}/", {"emissiveFactor": GLOW})


def change_material(bar, meshes: str, fields: dict) -> None:
    """Give the meshes in the pack's .glb whose node name starts with `meshes` a copy of their
    material with `fields` set. The rest of the file stays as it is."""
    (glb,) = bar.glob("*.glb")
    data = glb.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + length])
    prims = [prim for node in js["nodes"] if node.get("name", "").startswith(meshes)
             for prim in js["meshes"][node["mesh"]]["primitives"]]
    assert prims
    for prim in prims:
        own = js["materials"][prim["material"]]
        js["materials"].append(own | {"name": own["name"] + meshes.replace("/", "_"), **fields})
        js["extensionsUsed"] = sorted({*js.get("extensionsUsed", []), *fields.get("extensions", {})})
        prim["material"] = len(js["materials"]) - 1
    text = json.dumps(js).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + length:]
    glb.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(rest))
                    + struct.pack("<I4s", len(text), b"JSON") + text + rest)


def glows(out) -> list:
    """The emission of each material of the baked .glb that has one."""
    (glb,) = out.glob("*.glb")
    return [m["emissiveFactor"] for m in read_glb_json(glb)["materials"] if "emissiveFactor" in m]


def bake_slab(bar):
    stage = write_stage(bar / "stage.json", "box_on_slab", layers=["lamp", "sky"], lights=LIGHTS,
                        live=("doll",), version=2)
    stage.write_text(json.dumps(json.loads(stage.read_text()) | {"reflections": POINT}))
    out = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    return {p.name: read_exr(p) for p in sorted(out.glob("*.exr"))}, glows(out)


def test_a_glowing_material_puts_no_light_in_the_bake_and_keeps_its_glow(tmp_path, capfd):
    bar = make_scene(tmp_path, "box_on_slab")
    plain, dark = bake_slab(bar)
    assert dark == []
    assert "GLOW" not in "".join(capfd.readouterr())  # nothing glows, nothing is said
    make_glow(bar, "Box")
    lit, kept = bake_slab(bar)
    said = "".join(capfd.readouterr())
    assert sorted(plain) == ["lamp.exr", "reflect-mid-lamp.exr", "reflect-mid-sky.exr", "sky.exr"]
    for name, picture in plain.items():
        assert np.array_equal(picture, lit[name]), name
    assert kept and all(np.allclose(g, GLOW) for g in kept), kept
    assert re.findall(r"^GLOW (\S+): (\S+):", said, re.MULTILINE) == [
        ("Box", "Box/body"), ("box_b", "box_b/body")]


def compared_room(tmp_path_factory, change, glow=0):
    """The room after `change(bar)`, baked, then compared with every layer at strength 0 and `glow`:
    the pictures' folder and the cameras, as `test_compare_glow.at` reads them."""
    bar = make_scene(tmp_path_factory.mktemp("room"), "room")
    change(bar)
    cameras = {k: v for k, v in room_cameras(1.0).items() if k != "inside"}
    stage = write_stage(bar / "stage.json", "room", texels_per_m=16, cameras=cameras,
                        layers=["lamp"], lights={}, version=2,
                        piece_lights={"lamp.bulb": {"layer": "lamp"}})
    bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    out = tmp_path_factory.mktemp("glowing") / "pictures"
    out.mkdir()
    compare.compare(bar / "scene", stage, out, values_file(out / "lights.json", glow),
                    long_side=LONG_SIDE)
    return (bar / "scene", stage, cameras), out


@pytest.fixture(scope="module")
def glowing_room(tmp_path_factory):
    return compared_room(tmp_path_factory, lambda bar: make_glow(bar, "Lamp"))


@pytest.mark.browser
@pytest.mark.parametrize("renderer", ["blender", "three"])
def test_a_glowing_material_shows_in_the_comparison_and_lights_nothing(glowing_room, renderer):
    """The lamp's base shows its material's own glow. The floor beside the lamp stays black. The
    shade is a part the light lists in its `glow`, so it shows the look's glow, 0 here."""
    room, out = glowing_room
    want = [srgb(c) for c in GLOW]
    base = at(room, out, renderer, BASE_POINT)
    assert np.abs(base[:3] - want).max() <= ROUNDING, (base, want)
    for spot in (FLOOR_POINT, SHADE_POINT):
        got = at(room, out, renderer, spot)
        assert got[3] == 1.0
        assert got[:3].max() <= ROUNDING, (spot, got)


GLASS = 0.05  # three.js blurs what stands behind glass by some pixels: far under black against lit
CLEAR = {"extensions": {"KHR_materials_transmission": {"transmissionFactor": 1.0},
                        "KHR_materials_ior": {"ior": 1.0}},
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                  "roughnessFactor": 0.0}}
MIRROR = {"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1.0,
                                   "roughnessFactor": 0.0}}


@pytest.fixture(scope="module")
def room_with_a_glowing_wall(tmp_path_factory):
    """The wall glows. The lamp's shade is clear glass that bends no light, and the floor a
    mirror."""
    def change(bar):
        make_glow(bar, "Wall")
        change_material(bar, "Lamp/shade", CLEAR)
        change_material(bar, "Floor/", MIRROR)
    return compared_room(tmp_path_factory, change)


@pytest.mark.browser
@pytest.mark.parametrize("renderer", ["blender", "three"])
def test_a_glow_shows_through_glass_and_in_no_mirror(room_with_a_glowing_wall, renderer):
    """Beside the bulb, the front camera looks through the shade at the wall."""
    room, out = room_with_a_glowing_wall
    want = [srgb(c) for c in GLOW]
    for spot in (((0.0, 0.7, -1.0), "front"), ((0.4, 1.1, 0.45), "front")):
        got = at(room, out, renderer, spot)
        assert np.abs(got[:3] - want).max() <= GLASS, (spot, got, want)
    for spot in (((0.0, 0.0, -0.8), "front"), FLOOR_POINT):
        got = at(room, out, renderer, spot)
        assert got[:3].max() <= ROUNDING, (spot, got)


BULB_POINT = ((0.5, 1.2, 0.33), "front")  # the middle of the bulb's near face, behind the shade


def only_the_bulb_glows(bar) -> None:
    """The lamp's light lists the bulb alone in its `glow`, and its shade is clear glass."""
    change_material(bar, "Lamp/shade", CLEAR)
    changed = 0
    for path in bar.rglob("*.json"):
        text = path.read_text()
        new = re.sub(r'"glow":\s*\[\s*"bulb",\s*"shade"\s*\]', '"glow": ["bulb"]', text)
        changed += new != text
        path.write_text(new)
    assert changed


@pytest.fixture(scope="module")
def room_with_a_bulb_behind_glass(tmp_path_factory):
    return compared_room(tmp_path_factory, only_the_bulb_glows, LOOK_GLOW)


@pytest.mark.browser
@pytest.mark.parametrize("renderer", ["blender", "three"])
def test_the_looks_glow_shows_through_glass(room_with_a_bulb_behind_glass, renderer):
    room, out = room_with_a_bulb_behind_glass
    want = [srgb(c * LOOK_GLOW * f) for c, f in zip(COLOUR, FILL, strict=True)]
    got = at(room, out, renderer, BULB_POINT)
    assert np.abs(got[:3] - want).max() <= GLASS, (got, want)
