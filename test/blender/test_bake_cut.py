"""The bake's contact cut, run for real in Blender on the contact scenes of `bake_fixtures.py`.

A polygon a camera sees only in part (a slab top with a block standing on it) is cut along the
outline of what stands on it, so the hidden part is its own unseen polygons and takes no room in
the light map. Every scene is lit by a sun straight down, so the block's shadow is exactly its
footprint: the one light edge in the picture is the contact outline.

This file holds the tests of the block on the slab (`box_off_grid`); the other contact scenes are
in `test_bake_cut_scenes.py`. Each holds one of bar 08's two bakes.
"""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import (
    CAMERAS,
    GRID,
    SLAB_TOP,
    SUN,
    UV_ATOL,
    baked_tris,
    collapsed,
    cut_world,
    groups,
    pack_tris,
    proposals,
    swatch_floor_findings,
    top_of,
    write_stage,
)
from run_limits import HANG
from test_bake_unwrap import corner_uv

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake
from model_kit.core.checks.lightmap_density import LightmapDensity
from model_kit.core.checks.seam_jump import SAME_NORMAL
from model_kit.core.glb import glb_mesh_attributes
from model_kit.core.scene import load_scene

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return cut_world(tmp_path_factory.mktemp("cut"))


def test_the_hidden_patch_fires_without_the_cut_and_not_with_it(world):
    ctx = load_scene(world.scene("box_off_grid") / "scene", bake=False)
    found = {}
    for skip in ((), ("contact_cut",)):
        folder, _ = world("box_off_grid", skip)
        data = load_bake(folder)
        layer = data.layers["sun"]
        print(f"skip={skip}: slab error {layer.error['slab']:.4g} noise {layer.noise['slab']:.4g}")
        found[skip] = LightmapDensity().run(dataclasses.replace(ctx, bake=data))
    items = {skip: [f.item for f in one] for skip, one in found.items()}
    assert "lightmap slab density" in items[("contact_cut",)]
    assert "lightmap slab density" not in items[()]
    # the block's own item (its noise is 0 under a sun, so any error is a loss) is the same
    # either way: the cut does not touch it
    assert [i for i in items[()] if "slab" not in i] == [
        i for i in items[("contact_cut",)] if "slab" not in i]


def test_a_footprint_is_one_region(world):
    folder, log = world("box_off_grid")
    data = load_bake(folder)
    node = "slab/body"
    top = top_of(data, node)
    flat = collapsed(data, node)
    footprint = top & flat
    rest = top & ~flat
    # the footprint, in world space, is one connected group
    assert groups(data.positions[node][footprint], GRID) == 1
    # and the rest is one island of the light map (triangles joined by a shared UV corner)
    assert groups(data.uv[node][rest], 1e6) == 1
    area = 0.5 * np.linalg.norm(np.cross(
        data.positions[node][footprint][:, 1] - data.positions[node][footprint][:, 0],
        data.positions[node][footprint][:, 2] - data.positions[node][footprint][:, 0]), axis=1)
    assert area.sum() == pytest.approx(0.4 * 0.4, rel=1e-5)  # the block's 0.4 m square
    assert "CUT slab:" in log


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_pack_is_untouched(world):
    bar = world.scene("box_off_grid")
    files = [p for p in bar.iterdir() if p.is_file()]
    files += [p for sub in ("packs", "pieces") for p in (bar / "scene" / sub).rglob("*")
              if p.is_file()]
    assert files
    before = {p: digest(p) for p in files}
    stage = write_stage(bar / "stage.json", "box_off_grid", mode="full", lights=SUN,
                        layers=("sun",))
    before[stage] = digest(stage)
    out = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    assert (out / "box_off_grid.glb").is_file()
    assert {p: digest(p) for p in before} == before


def test_normals_and_uv0_carry_over(world):
    folder, _ = world("box_off_grid")
    data = load_bake(folder)
    node = "slab/body"
    top = top_of(data, node)
    assert (np.abs(data.normals[node][top] - [0, 1, 0]).max(axis=(1, 2)) <= SAME_NORMAL).all()
    # the uncut top's UV set 0 is a linear map of its position: fit it on the pack's own corners
    attrs = glb_mesh_attributes(world.scene("box_off_grid") / "yard.glb", "Slab/body")
    tri = attrs["indices"].reshape(-1, 3)
    pos, uv = attrs["POSITION"][tri].reshape(-1, 3), attrs["TEXCOORD_0"][tri].reshape(-1, 2)
    on_top = np.abs(pos[:, 1] - SLAB_TOP) < 1e-5
    design = np.c_[pos[on_top][:, [0, 2]], np.ones(on_top.sum())]
    fit, *_ = np.linalg.lstsq(design, uv[on_top], rcond=None)
    assert np.abs(design @ fit - uv[on_top]).max() < UV_ATOL, "the pack's top is not linear"
    # the cut top's corners, from the baked file (UV set 0), by the same map
    baked = corner_uv(folder / "bake" / "box_off_grid.glb", node, 0)[top].reshape(-1, 2)
    where = data.positions[node][top].reshape(-1, 3)
    mapped = np.c_[where[:, [0, 2]], np.ones(len(where))] @ fit
    assert len(baked) > len(uv[on_top])  # the top was cut: more corners than the pack's top
    assert np.abs(baked - mapped).max() < UV_ATOL


# Runs the bake script with `unwrap` wrapped: before the unwrap (after the cut), it prints each
# still slab polygon's normal and the largest distance from it to its corners' `file_normal`.
FILE_NORMAL_PROBE = '''
import json

import numpy as np

path = BAKE_SCRIPT
src = open(path).read().rstrip()
src = src[: -len("main()")]
ns = {"__name__": "file_normal_probe", "__file__": path}
exec(compile(src, path, "exec"), ns)
unwrap = ns["unwrap"]


def probed(spec, still, seen):
    for obs in still.values():
        for ob in obs:
            if ob.name != "slab/body":
                continue
            me = ob.data
            att = me.attributes.get(ns["FILE_NORMAL"])
            rows = []
            if att is not None:
                n = np.empty(len(me.loops) * 3, dtype=np.float32)
                att.data.foreach_get("vector", n)
                n = n.reshape(-1, 3)
                for poly in me.polygons:
                    own = np.array(poly.normal)
                    corners = n[poly.loop_start:poly.loop_start + poly.loop_total]
                    rows.append([*own.tolist(), float(np.abs(corners - own).max())])
            print("FILE_NORMAL " + json.dumps({"kept": att is not None, "polygons": rows}),
                  flush=True)
    return unwrap(spec, still, seen)


ns["unwrap"] = probed
ns["main"]()
'''


def test_the_cut_keeps_the_file_normals(world, tmp_path):
    """The new faces of a cut flat polygon carry `file_normal`, the pack file's normal of the
    face they were cut from: every corner of every slab top polygon after the cut (more polygons
    than the pack's top) holds the top's normal as float32 holds it."""
    bar = world.scene("box_off_grid")
    stage = write_stage(bar / "stage.json", "box_off_grid", mode="full", lights=SUN,
                        layers=("sun",), cameras=CAMERAS["box_off_grid"], texels_per_m=16)
    spec = bake.plan_bake(bar / "scene", stage).spec()
    spec["out"] = str(tmp_path / "bake")
    spec["device"] = "CPU"
    probe = tmp_path / "probe.py"
    probe.write_text(f"BAKE_SCRIPT = {str(bake.SCRIPT)!r}\n" + FILE_NORMAL_PROBE)
    result = runner.run_blender(probe, [json.dumps(spec)], timeout=HANG)
    assert result.ok, result.log[-2000:]
    line = next(ln for ln in result.log.splitlines() if ln.startswith("FILE_NORMAL "))
    found = json.loads(line[len("FILE_NORMAL "):])
    assert found["kept"]
    top = [row for row in found["polygons"] if row[2] > 0.99]  # Blender's z is up
    attrs = glb_mesh_attributes(bar / "yard.glb", "Slab/body")
    pos = attrs["POSITION"][attrs["indices"]].reshape(-1, 3, 3)
    assert len(top) > (np.abs(pos[:, :, 1] - SLAB_TOP).max(axis=1) < 1e-5).sum()  # it was cut
    # an interpolation of one stored normal: off it by no more than float32's own step
    assert all(row[3] <= np.finfo(np.float32).eps for row in top), top


def edge_counts(corners: np.ndarray) -> dict:
    """How many triangles (n, 3, 3) each edge, named by its rounded end points, belongs to."""
    keys = np.round(corners * GRID).astype(np.int64)
    count: dict = {}
    for tri in keys:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            k = tuple(sorted((tuple(tri[a]), tuple(tri[b]))))
            count[k] = count.get(k, 0) + 1
    return count


def test_no_gap_opens(world):
    folder, _ = world("box_off_grid")
    data = load_bake(folder)
    counts = edge_counts(data.positions["slab/body"])
    # the slab is a closed box: every edge belongs to two triangles, so none is on a boundary
    assert {c for c in counts.values()} == {2}, "an edge of the cut slab is open"
    assert len(counts) > 0


def test_a_live_piece_cuts_nothing(world):
    folder, log = world("box_off_grid", live=("block",))
    assert proposals(log) == (0, 0), log[-1500:]
    assert (baked_tris(folder, "box_off_grid", "slab/body")
            == pack_tris(world, "box_off_grid", "Slab/body"))


def test_the_swatch_floor_fires_without_the_cut(tmp_path):
    """Bar 08 baked with the contact cut skipped: `lightmap-density` fires on the floor. Its other
    half, quiet with the cut, is in `test_bake_cut_scenes.py`, so the two bakes run on two
    workers."""
    assert "lightmap floor density" in swatch_floor_findings(tmp_path, ("contact_cut",))
