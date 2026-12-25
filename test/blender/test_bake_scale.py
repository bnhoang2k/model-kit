"""A room bakes alike at 1 and at 0.747 units per metre, run for real in Blender.

The `room` fixture is built twice, at 1 and at U units per metre, every length in metres times
that scale. The stage is the same look in real metres: its lengths are multiplied by the scale,
its densities are not. A point, spot or area light's strength goes by the scale squared, so the
two rooms are lit alike. The two bakes agree, within the noise bound, on the texels both cover.
They differ in which texels each covers only where a texel's centre lies on a triangle's edge: there
float rounding puts it in or out. So each face is compared over the texels both bakes cover.

The texels are matched by the place of their centre on the face in metres, not by their place in
the picture. The contact cut puts a hole in the floor's island where the lamp stands, and Pack
Islands may then turn that island on whole texels at one scale and not at the other. The light is
the same, so the test compares the same texels wherever the packer put them.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import make_scene, room_cameras, write_stage
from run_limits import HANG
from test_bake_layers import picture
from test_bake_unwrap import corner_uv, normals, uv_areas, world_tris

from model_kit import bake
from model_kit.core.bake_data import texels
from model_kit.core.checks.seam_jump import SAME_UV

pytestmark = pytest.mark.blender

U = 0.747
TEXELS_PER_M = 16  # the stage's, below
SCALE_LIGHTS = {
    "point": {"kind": "point", "position": [-0.5, 1.2, 0.3], "radius_m": 0.05, "layer": "point"},
    "spot": {"kind": "spot", "position": [0, 1.8, 0.5], "direction": [0, -1, 0],
             "cone_deg": 40, "blend": 0.3, "layer": "spot"},
    "area": {"kind": "area", "position": [0, 1.0, 1.0], "direction": [0, -0.3, -1],
             "size": [0.6, 0.6], "layer": "area"},
    "sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0.3, -1, -0.2], "layer": "sun"},
    "sky": {"kind": "hemisphere", "position": [0, 1, 0], "sky_ground": "sky", "layer": "sky"},
}
LAYERS = ["point", "spot", "area", "sun", "sky", "lamp"]
FACES = [("floor/body", (0, 1, 0)), ("wall/body", (0, 0, 1))]


def stage_at(u: float) -> dict:
    """SCALE_LIGHTS with every length (position, radius, size) multiplied by `u`."""
    lights = {}
    for lid, spec in SCALE_LIGHTS.items():
        one = dict(spec, position=[c * u for c in spec["position"]])
        if "radius_m" in one:
            one["radius_m"] *= u
        if "size" in one:
            one["size"] = [c * u for c in one["size"]]
        lights[lid] = one
    return lights


@pytest.fixture(scope="module")
def rooms(tmp_path_factory) -> dict:
    """{u: (bake folder, bake.json)} for the room at 1 and at U."""
    baked = {}
    for u in (1.0, U):
        bar = make_scene(tmp_path_factory.mktemp(f"room{u}"), "room", units_per_metre=u)
        stage = write_stage(bar / "stage.json", "room", mode="full", texels_per_m=16,
                            cameras=room_cameras(u), layers=LAYERS, lights=stage_at(u),
                            version=2, piece_lights={"lamp.bulb": {"layer": "lamp"}})
        out = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
        baked[u] = (out, json.loads((out / "bake.json").read_text()))
    return baked


def texel_places(out: Path, info: dict, node: str, facing: tuple[float, float, float], u: float):
    """For the triangles of `node` that face `facing` and own a texel: {the texel centre's place
    on the face in metres, as a key: (row, column, the least distance, in texels, from the centre
    to an edge of a triangle that owns it)}. The place comes from the light-map UV through the
    triangle the centre lies in (barycentric), and the room's world coordinates are `u` times
    metres. The key is the place in tenths of a texel at `TEXELS_PER_M`: the places of whole
    texels are on that grid, far from a rounding tie."""
    glb, size = out / f"{info['layout']}.glb", info["size"]
    unit_uv = corner_uv(glb, node, info["uv_channel"][node])
    uv = unit_uv * size  # in texels
    tris = world_tris(glb, node) / u
    found: dict = {}
    for t in np.nonzero((normals(tris) @ np.array(facing) > 0.9) & (uv_areas(uv) > 0))[0]:
        tri = uv[t]
        for tid in texels(unit_uv[[t]], size, edges=True):
            row, col = divmod(int(tid), size)
            centre = np.array([col + 0.5, row + 0.5])
            # barycentric weights of the centre in the triangle, then the place they give
            m = np.array([tri[1] - tri[0], tri[2] - tri[0]]).T
            w1, w2 = np.linalg.solve(m, centre - tri[0])
            place = tris[t][0] + w1 * (tris[t][1] - tris[t][0]) + w2 * (tris[t][2] - tris[t][0])
            edge = min(abs(np.linalg.det([tri[(i + 1) % 3] - tri[i], centre - tri[i]]))
                       / np.linalg.norm(tri[(i + 1) % 3] - tri[i]) for i in range(3))
            key = tuple(np.round(place * TEXELS_PER_M * 10).astype(int))
            old = found.get(key)
            found[key] = (row, col, edge if old is None else min(edge, old[2]))
    return found


def shared_cells(rooms: dict, node: str, facing: tuple[float, float, float]):
    """For each scale, the (rows, columns) of the texels of the face that both bakes cover,
    matched by the texel centre's place on the face in metres. A packer that turns an island on
    whole texels then changes nothing. A texel only one bake covers must have its centre on a
    triangle's edge (within `SAME_UV` texels): there float rounding puts it in or out."""
    found = {u: texel_places(out, info, node, facing, u) for u, (out, info) in rooms.items()}
    both = sorted(found[1.0].keys() & found[U].keys())
    assert both, f"{node}: the two bakes share no texel"
    for u, mine in found.items():
        for key in mine.keys() - found[1.0 if u == U else U].keys():
            assert mine[key][2] <= SAME_UV, (
                f"{node}: texel {mine[key][:2]} covered only at u={u} is {mine[key][2]:.4g} texels "
                "from a triangle edge")
    print(f"{node}: {len(both)} texels matched; only at 1.0: {len(found[1.0]) - len(both)}, "
          f"only at {U}: {len(found[U]) - len(both)}")
    return {u: (np.array([mine[k][0] for k in both]), np.array([mine[k][1] for k in both]))
            for u, mine in found.items()}


def face(out: Path, info: dict, layer: str, node: str, cells):
    """The mean colour over `cells` (rows, columns) and its noise: one shipped texel's noise
    (half the recorded, doubled-grid noise of the node's placement) over the root of the cell
    count, as test_bake_layers.test_indirect_layer_holds_bounced_light measures it."""
    rows, cols = cells
    mean = picture(out, info, layer)[rows, cols].mean(axis=0)
    noise = info["layers"][layer]["noise"][node.split("/")[0]] / 2 / math.sqrt(len(rows))
    return mean, noise


def test_a_room_bakes_alike_at_two_scales(rooms):
    for layer in ("point", "spot", "area", "sun", "sky", "lamp"):
        for node, facing in FACES:
            cells = shared_cells(rooms, node, facing)
            m1, n1 = face(*rooms[1.0], layer, node, cells[1.0])
            mu, nu = face(*rooms[U], layer, node, cells[U])
            if node == "floor/body":
                assert m1.mean() > 10 * max(n1, 1e-9), (layer, m1, n1)  # lit: agreement means it
            assert np.abs(mu - m1).max() <= 3 * math.hypot(n1, nu), (layer, node, mu, m1, n1, nu)


def test_baked_lights_record_the_scaled_strength(rooms):
    for u, (_, info) in rooms.items():
        baked = {lid: v for one in info["layers"].values()
                 for lid, v in one["baked_lights"].items()}
        for lid in ("point", "spot", "area", "lamp.bulb"):
            assert baked[lid]["strength"] == pytest.approx(u ** 2)
        assert baked["sun"]["strength"] == 1.0 and baked["sky"]["strength"] == 1.0
