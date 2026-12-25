"""The contact cut leaves no triangle of no area, on the banded scenes of `bake_fixtures.py`.

`taped_cone`: a tape round a faceted cone. `ringed_tube`: a ring on a faceted tube. The cut splits
each facet's straight side edge at the band's two heights, and float32 rounds the new corners a
hair off the edge. Triangles of three such corners have no area beyond the float noise of their
own coordinates. The strip layout laid each as a speck and scaled it by the strip width over a
width near zero: on these scenes the specks spanned the whole atlas (2456 and 776 texels square
for parts that need about a hundred), and on a table lamp the atlas grew until the packing
changed the islands' area and the bake stopped.
"""

import contextlib
import io
import re
from collections import Counter

import numpy as np
import pytest
from bake_fixtures import BANDED_SCENES, PACKS, make_scene, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.core.bake_data import area2, load_bake
from model_kit.core.glb import glb_mesh_attributes
from model_kit.core.strips import flat_triangles

pytestmark = pytest.mark.blender

TEXELS = 64  # CHOICE: the table lamp bar's density, at which its bake stopped


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Each banded scene built and baked once: {name: (its folder, the lines the bake printed)}."""
    root = tmp_path_factory.mktemp("banded")
    out = {}
    for name in BANDED_SCENES:
        bar = make_scene(root, name)
        stage = write_stage(bar / "stage.json", name, texels_per_m=TEXELS)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
        out[name] = (bar, printed.getvalue().splitlines())
    return out


def areas(p: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


@pytest.mark.parametrize("name", list(BANDED_SCENES))
def test_no_lit_triangle_has_no_area(world, name):
    """Every triangle that holds light (has lightmap area) has area beyond the float noise of its
    corners. The piece stands at the origin unturned, so the baked positions are its stored
    corners."""
    bar, _ = world[name]
    data = load_bake(bar / "scene")
    found = {}
    for part in BANDED_SCENES[name]:
        node = f"banded/{part}"
        lit = area2(data.uv[node]) != 0.0
        assert lit.any(), part
        found[part] = int((flat_triangles(data.positions[node]) & lit).sum())
    assert sum(found.values()) == 0, found


@pytest.mark.parametrize("name", list(BANDED_SCENES))
def test_the_cut_covers_each_part_exactly(world, name):
    """The baked parts cover what the pack's parts cover: the same area. A fin left on a seam adds
    area; a dropped triangle of area takes some away."""
    bar, _ = world[name]
    data = load_bake(bar / "scene")
    pack = bar / f"{PACKS[name]}.glb"
    for part in BANDED_SCENES[name]:
        p = data.positions[f"banded/{part}"]
        src = glb_mesh_attributes(pack, f"Banded/{part}")
        q = np.asarray(src["POSITION"])[np.asarray(src["indices"]).reshape(-1, 3)]
        assert areas(p).sum() == pytest.approx(areas(q).sum(), rel=1e-6), part


def edge_uses(tris: np.ndarray) -> Counter:
    """How many triangles use each edge, the edge named by its two corners' positions."""
    edges = Counter()
    for tri in tris:
        for i in range(3):
            edges[tuple(sorted((tuple(tri[i - 1]), tuple(tri[i]))))] += 1
    return edges


@pytest.mark.parametrize("name", list(BANDED_SCENES))
def test_a_baked_part_has_no_open_edge_its_source_lacks(world, name):
    """An open edge (one triangle uses it) where the source has none is a crack: a corner the cut
    gave one polygon and not its neighbour (a T-junction), or a triangle of area dropped. On the
    lamp's shade one such crack drew a dark streak down the shade. The baked part has exactly as
    many open edges as the pack's part, and no edge with three triangles (a fin)."""
    bar, _ = world[name]
    data = load_bake(bar / "scene")
    pack = bar / f"{PACKS[name]}.glb"
    for part in BANDED_SCENES[name]:
        baked = edge_uses(data.positions[f"banded/{part}"])
        src = glb_mesh_attributes(pack, f"Banded/{part}")
        source = edge_uses(np.asarray(src["POSITION"], dtype=np.float64)[
            np.asarray(src["indices"]).reshape(-1, 3)])
        opened = sum(n == 1 for n in baked.values()) - sum(n == 1 for n in source.values())
        assert opened <= 0 and max(baked.values()) <= 2, (part, Counter(baked.values()),
                                                          Counter(source.values()))


def test_the_bake_says_what_the_cut_mended(world):
    """Both scenes' cuts made triangles of no area, and the bake names each object and what became
    of them; none is left in the finish."""
    for name, (_, lines) in world.items():
        said = [line for line in lines if re.fullmatch(
            r"CUT banded/\w+: (cut|finish) made \d+ triangles of no area: \d+ turned, \d+ "
            r"dropped, \d+ left", line)]
        assert said, (name, [line for line in lines if line.startswith("CUT")])
        assert not [line for line in said if ": finish made" in line and not line.endswith(
            " 0 left")], said
