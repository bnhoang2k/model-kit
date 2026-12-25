"""The bake's contact cut on the contact scenes other than the block on the slab, run for real in
Blender: what is cut and what is not, at two scales, and for two copies. See `test_bake_cut.py`.
"""

import json
import re

import numpy as np
import pytest
from bake_fixtures import (
    BLOCK_HEIGHT,
    CAMERA_HEIGHT,
    CONTACT_SCENES,
    GRID,
    HALF,
    SLAB_TOP,
    baked_tris,
    collapsed,
    cut_world,
    groups,
    make_scene,
    pack_tris,
    proposals,
    room_cameras,
    swatch_floor_findings,
    top_of,
    write_stage,
)
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return cut_world(tmp_path_factory.mktemp("cut"))


def test_a_polygon_seen_whole_is_not_cut(world):
    # the block's outline cuts the sheet, but the camera under the sheet sees the footprint too,
    # so both sides are seen and the cut is undone
    folder, log = world("sheet_seen_below")
    proposed, kept = proposals(log)
    assert proposed > 0 and kept == 0, log[-1500:]
    assert (baked_tris(folder, "sheet_seen_below", "sheet/body")
            == pack_tris(world, "sheet_seen_below", "Sheet/body"))
    # the control: with the camera above alone the footprint is unseen, and the cut stays
    folder, log = world("sheet_seen_below", only=("top",))
    proposed, kept = proposals(log)
    assert kept == proposed > 0, log[-1500:]
    assert (baked_tris(folder, "sheet_seen_below", "sheet/body")
            > pack_tris(world, "sheet_seen_below", "Sheet/body"))
    # a block above the slab touches nothing: no cut is proposed
    folder, log = world("box_lifted")
    assert proposals(log) == (0, 0), log[-1500:]
    assert (baked_tris(folder, "box_lifted", "slab/body")
            == pack_tris(world, "box_lifted", "Slab/body"))


def test_a_flush_box_leaves_no_zero_area_triangle(world):
    folder, _ = world("box_flush")
    data = load_bake(folder)
    p = data.positions["slab/body"]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    assert (area > 0).all(), f"{int((area <= 0).sum())} zero-area triangles"
    assert baked_tris(folder, "box_flush", "slab/body") > pack_tris(
        world, "box_flush", "Slab/body")  # and the flush box did cut the slab


def test_the_cut_is_the_same_at_two_scales(tmp_path_factory):
    # The room (a lamp on a floor, a shade on the lamp) built at 1 and at 0.747 units per metre:
    # the cut's tolerance follows the parts' size, so the same polygons are cut, and the same
    # area (in square metres) is hidden.
    u = 0.747
    cuts = {}
    for scale in (1.0, u):
        bar = make_scene(tmp_path_factory.mktemp("room"), "room", units_per_metre=scale)
        light = {"bulb": {"kind": "point", "position": [0, 2.5 * scale, 0], "layer": "lamp"}}
        stage = write_stage(bar / "stage.json", "room", mode="full", lights=light,
                            cameras=room_cameras(scale), version=2,
                            piece_lights={"lamp.bulb": {"layer": "lamp"}})
        spec = bake.plan_bake(bar / "scene", stage).spec()
        spec["out"] = str(bar / "out" / "bake")
        result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
        assert result.ok, result.log[-2000:]
        cuts[scale] = {m[1]: (int(m[2]), float(m[3])) for m in re.finditer(
            r"CUT (\w+): (\d+) polygons cut, (\S+) m2 hidden", result.log)}
    assert set(cuts[1.0]) == {"floor", "lamp"}  # the lamp's base on the floor, its shade on it
    assert {k: v[0] for k, v in cuts[1.0].items()} == {k: v[0] for k, v in cuts[u].items()}
    for placement, (_, area) in cuts[1.0].items():
        assert cuts[u][placement][1] == pytest.approx(area)


def test_each_copy_is_cut_for_its_own_contact(world):
    folder, _ = world("slab_twice")
    data = load_bake(folder)
    for pid, block in (("slab_a", "block_a"), ("slab_b", "block_b")):
        node = f"{pid}/body"
        top = top_of(data, node)
        footprint = top & collapsed(data, node)
        corners = data.positions[node][footprint]
        assert footprint.any(), f"{pid} has no footprint"
        assert groups(corners, GRID) == 1, f"{pid}: the footprint is not one group"
        _piece, (x, _y, z), _ = CONTACT_SCENES["slab_twice"][block]
        lo, hi = corners.reshape(-1, 3).min(axis=0), corners.reshape(-1, 3).max(axis=0)
        # The footprint is 0.2 m each way from the block's own position. Its camera, straight
        # over the block, cannot see a strip of slab beside it, so a piece of the slab that lies
        # wholly in that strip is unseen too: the group may reach that far, and no further.
        strip = HALF * BLOCK_HEIGHT / (CAMERA_HEIGHT - SLAB_TOP - BLOCK_HEIGHT)
        assert lo[[0, 2]] == pytest.approx([x - HALF, z - HALF], abs=strip + 1e-5)
        assert hi[[0, 2]] == pytest.approx([x + HALF, z + HALF], abs=strip + 1e-5)
        assert (lo[[0, 2]] <= [x - HALF + 1e-5, z - HALF + 1e-5]).all()  # and it holds the footprint
        assert (hi[[0, 2]] >= [x + HALF - 1e-5, z + HALF - 1e-5]).all()


def test_the_swatch_floor_is_quiet_with_the_cut(tmp_path):
    """Bar 08 baked with the contact cut: `lightmap-density` does not fire on the floor. Its other
    half, firing with the cut skipped, is in `test_bake_cut.py`: together they say the cut is what
    quiets the floor."""
    assert "lightmap floor density" not in swatch_floor_findings(tmp_path, ())
