"""The bake's strip layout, run for real in Blender on the strip scenes of `bake_fixtures.py`.

`curled_panel`: a 6 mm panel, flat for its lower part and curled back in flat-shaded steps, so its
6 mm side and its steps are thin islands with seams that need a read. `washer`: a flat ring face
4 mm wide. `eight_frame`: a flat frame 4 mm wide with two holes. Each is lit by one area light and
seen by one camera, at the fixtures' default density (16 texels per metre).
"""

import ast
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import (
    CAMERAS,
    PANEL,
    STRIP_LIGHTS,
    make_scene,
    panel_profile,
    write_stage,
)
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import area2, load_bake
from model_kit.core.checks import seam_jump
from model_kit.core.strips import strip_texels

pytestmark = pytest.mark.blender

TEXELS = 16  # the fixtures' default density, shipped texels per metre (the pieces' view is 1 m)
SOURCE = Path(__file__).resolve().parents[2] / "src" / "model_kit" / "blender" / "bake_render.py"


def density_tol() -> float:
    """`DENSITY_TOL` as `bake_render.py` sets it. The module runs the bake when imported, so the
    number is read from its source."""
    for node in ast.parse(SOURCE.read_text()).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "DENSITY_TOL" for t in node.targets):
            return float(ast.literal_eval(node.value))
    raise AssertionError("bake_render.py sets no DENSITY_TOL")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Builds each scene once and bakes each (scene, skip) once."""
    root = tmp_path_factory.mktemp("strips")
    built: dict[str, Path] = {}
    baked: dict[tuple, tuple[Path, str]] = {}

    def bake_of(name: str, skip: tuple = ()) -> tuple[Path, str]:
        """(a folder holding `bake/`, Blender's log) for scene `name` baked with `skip` set."""
        key = (name, skip)
        if key not in baked:
            if name not in built:
                built[name] = make_scene(root, name)
            bar = built[name]
            stage = write_stage(bar / "stage.json", name, mode="full", lights=STRIP_LIGHTS[name],
                                layers=("key",), cameras=CAMERAS[name], texels_per_m=TEXELS)
            spec = bake.plan_bake(bar / "scene", stage).spec()
            folder = root / f"{name}-{'-'.join(skip) or 'laid'}"
            spec["out"] = str(folder / "bake")
            spec["device"] = "CPU"  # the layout is geometry: the same on any device
            if skip:
                spec["skip"] = list(skip)
            result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
            assert result.ok, result.log[-2000:]
            baked[key] = (folder, result.log)
        return baked[key]

    return bake_of


def strip_lines(log: str) -> list[str]:
    return [line for line in runner.reported(log) if line.startswith("STRIPS ")]


def seen_corners(data, node: str) -> np.ndarray:
    """The lightmap corners, in shipped texels, of the triangles of `node` that have an area: (n,
    3, 2)."""
    uv = data.uv[node] * data.size
    return uv[area2(uv) != 0.0]


def calipers(points: np.ndarray) -> tuple[float, float]:
    """(narrow, long) the sides of the smallest rectangle round `points` (n, 2), whatever the
    packer turned the island by: the least width over the directions of its hull, and the extent
    across it."""
    pts = np.unique(points, axis=0)
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            edge = pts[j] - pts[i]
            ln = np.linalg.norm(edge)
            if ln == 0.0:
                continue
            across = np.array([-edge[1], edge[0]]) / ln
            along = edge / ln
            narrow = float(np.ptp(pts @ across))
            if best is None or narrow < best[0] - 1e-12:
                best = (narrow, float(np.ptp(pts @ along)))
    return best


def cap_tris(data, node: str) -> np.ndarray:
    """Which triangles of `node` lie on a cap of the panel (a face whose normal is along x)."""
    p = data.positions[node]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return np.abs(n[:, 0]) > 0.99


def test_a_thin_side_reads_at_every_seam(world):
    found = {}
    for skip in ((), ("strips",)):
        folder, _ = world("curled_panel", skip)
        found[skip] = seam_jump._unread(load_bake(folder))
        print(f"skip={skip}: unread {found[skip]}")
    # the fixture needs the layout: without it the panel's seams cannot be read
    assert "panel/body" in [part for part, _, _ in found[("strips",)]]
    assert found[()] == []


def test_no_triangle_is_flat(world):
    for name, node in (("curled_panel", "panel/body"), ("washer", "washer/body")):
        folder, _ = world(name)
        data = load_bake(folder)
        uv = data.uv[node] * data.size
        flat = area2(uv) == 0.0
        # a triangle with no area is an unseen one, by design: its three corners are one point
        assert (uv[flat] == uv[flat][:, :1]).all(), f"{name}: a seen triangle is a line"
        assert (~flat).any()


def test_a_ring_is_cut_open_and_laid_straight(world):
    # The unwrap's tube cut runs on the washer, but a flat ring unfolds to itself: both sides of
    # the cut land on one place, so the island reaches the layout with 2 boundary loops. The
    # layout must open it itself (`ring_cut`); with no cut the washer is named as not laid.
    folder, log = world("washer")
    assert not [ln for ln in strip_lines(log) if "not laid" in ln], log[-1500:]
    assert "STRIPS washer: 1 bands, 0 stretched, 0 widened" in strip_lines(log), log[-1500:]
    data = load_bake(folder)
    narrow, _ = calipers(seen_corners(data, "washer/body").reshape(-1, 2))
    assert narrow == pytest.approx(strip_texels(), abs=0.01)


def test_the_length_keeps_the_density(world):
    folder, _ = world("curled_panel")
    data = load_bake(folder)
    node = "panel/body"
    uv = data.uv[node][cap_tris(data, node)] * data.size
    uv = uv[area2(uv) != 0.0]
    assert len(uv), "the camera sees no cap"
    _, long = calipers(uv.reshape(-1, 2))
    front, back = panel_profile()
    sides = [sum(math.dist(a, b) for a, b in itertools.pairwise(face)) for face in (front, back)]
    wanted = sum(sides) / 2 * TEXELS  # the strip's length is the mean of its two sides'
    assert long == pytest.approx(wanted, rel=density_tol())


def test_an_island_wide_enough_is_left_alone(world):
    edges = {}
    for skip in ((), ("strips",)):
        folder, _ = world("curled_panel", skip)
        data = load_bake(folder)
        node = "panel/body"
        p = data.positions[node]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        # the flat lower part of the front face: a face toward +z whose corners are all under
        # the curl's start (the panel's flat height, and the mitre's rise over it)
        face = (n[:, 2] > 0.99) & (p[:, :, 1].max(axis=1) <= PANEL["flat"] + PANEL["thick"])
        assert face.sum() == 2
        uv = data.uv[node][face] * data.size
        edges[skip] = np.sort(np.linalg.norm(uv - np.roll(uv, -1, axis=1), axis=2).ravel())
    np.testing.assert_allclose(edges[()], edges[("strips",)], rtol=density_tol())


def test_the_bake_names_what_it_could_not_lay(world):
    _, log = world("eight_frame")
    lines = [line for line in strip_lines(log) if "not laid" in line]
    assert len(lines) == 1, strip_lines(log)
    assert "frame/body" in lines[0]
    assert re.search(r"3 boundary loops", lines[0])
