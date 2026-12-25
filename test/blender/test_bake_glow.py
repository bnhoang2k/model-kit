"""A glow part takes no part in its own light, run for real in Blender.

The `room` fixture has a floor, a wall and a lamp whose point light sits in a `bulb` box inside
a closed `shade` shell. The lamp piece lists both parts as the light's `glow`. Three bakes:

- `shines`: the pack as built. The bulb and the shade are glow parts, so the light reaches the
  floor, and the shade's inside wall (a glow part) is not lit by it.
- `opaque`: only the bulb is a glow part. The shade blocks the light and takes it on its inside.
- `unseen`: the pack as built, but no camera sees the bulb, so it is not joined into a baked
  object. It must still let its light through.

A mean is "lit" when it is above 10 times its noise and "dark" when it is within 3 times its
noise, as in test_bake_layers.py.
"""

import dataclasses
import json
import math

import pytest
from bake_fixtures import ROOM_SHADE_CAVITY, make_scene, room_cameras, write_stage
from run_limits import HANG
from test_bake_layers import face_texels, picture

from model_kit import bake

pytestmark = pytest.mark.blender


def bake_room(tmp_path_factory, name: str, cameras: dict, glow=None):
    """(bake folder, bake.json) of the room, with the lamp light's `glow` replaced by `glow`
    when given."""
    bar = make_scene(tmp_path_factory.mktemp(name), "room")
    stage = write_stage(bar / "stage.json", "room", mode="full", texels_per_m=16,
                        cameras=cameras, layers=["lamp"], lights={}, version=2,
                        piece_lights={"lamp.bulb": {"layer": "lamp"}})
    with pytest.MonkeyPatch.context() as patch:
        if glow is not None:
            real = bake.load_scene

            def load_scene(*args, **kwargs):
                ctx = real(*args, **kwargs)
                pack = next(p for p in ctx.packs.values() if "Lamp" in p.pieces)
                lamp = pack.pieces["Lamp"]
                lights = tuple(dataclasses.replace(li, glow=glow) for li in lamp.lights)
                lamp = dataclasses.replace(lamp, lights=lights)
                pieces = {**pack.pieces, "Lamp": lamp}
                packs = {k: (dataclasses.replace(pack, pieces=pieces) if p is pack else p)
                         for k, p in ctx.packs.items()}
                return dataclasses.replace(ctx, packs=packs)

            patch.setattr(bake, "load_scene", load_scene)
        out = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    return out, json.loads((out / "bake.json").read_text())


@pytest.fixture(scope="module")
def baked(tmp_path_factory) -> dict:
    both = room_cameras(1.0)
    outside = {k: v for k, v in both.items() if k != "inside"}
    return {"shines": bake_room(tmp_path_factory, "shines", both),
            "opaque": bake_room(tmp_path_factory, "opaque", both, glow=("bulb",)),
            "unseen": bake_room(tmp_path_factory, "unseen", outside)}


def face(run, node: str, facing, **where):
    """The mean colour over the face's seen texels and its noise: one shipped texel's noise
    (half the recorded, doubled-grid noise of the node's placement) over the root of the texel
    count."""
    out, info = run
    rows, cols = face_texels(out, info, node, facing, **where)
    mean = picture(out, info, "lamp")[rows, cols].mean(axis=0)
    return mean, info["layers"]["lamp"]["noise"][node.split("/")[0]] / 2 / math.sqrt(len(rows))


def floor(run):
    return face(run, "floor/body", (0, 1, 0))


def inner(run):
    """The shade's cavity wall that faces -x (the +x inner wall), seen from the inside."""
    return face(run, "lamp/shade", (-1, 0, 0), inside=ROOM_SHADE_CAVITY)


def test_a_glow_part_lets_its_bulb_light_the_room(baked):
    assert "lamp/bulb" not in baked["shines"][1]["unseen"]  # the inside camera sees it
    m, n = floor(baked["shines"])
    assert m.mean() > 10 * max(n, 1e-9)


def test_a_glow_part_is_not_lit_by_its_own_bulb(baked):
    m, n = inner(baked["shines"])
    assert m.mean() <= 3 * n  # n may be 0: nothing reaches the inside, so it bakes to 0


def test_a_shade_not_in_glow_blocks_its_bulb(baked):
    m, n = floor(baked["opaque"])
    assert m.mean() <= 3 * n
    m, n = inner(baked["opaque"])
    assert m.mean() > 10 * max(n, 1e-9)  # the shade's inside now takes the bulb's light


def test_an_unseen_glow_part_still_lets_its_light_through(baked):
    assert "lamp/bulb" in baked["unseen"][1]["unseen"]
    m, n = floor(baked["unseen"])
    assert m.mean() > 10 * max(n, 1e-9)
