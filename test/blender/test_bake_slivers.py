"""The bake's smooth regions keep a flat face whole when it holds sliver triangles.

`sliver_cap`: the swatch bar's panel cap, ears of 6.096 mm sides and 0.2815 mm altitude, 1.35 m
from its piece's origin. `plaque`: a round plaque whose front holds ears of that altitude, 0.9 m
out, with a rim side at a right angle to its front. Both lie on planes normal to an axis, so the
.glb stores each sliver's normal exactly as its face's, and Blender's import tilts it when read
back (`bake_fixtures.SLIVER_MESHES`).
"""

import contextlib
import io
import json

import numpy as np
import pytest
from bake_fixtures import PLAQUE, SLIVER_NORMALS, make_scene, plane_frame, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.core.bake_data import area2, load_bake
from model_kit.core.checks.seam_jump import _seams

pytestmark = pytest.mark.blender
PARTS = {"sliver_cap": "cap/body", "plaque": "plaque/body"}
# CHOICE: 256 texels per metre gives the 73 mm cap and the 0.47 m plaque islands of several
# texels; joining regions does not depend on the density.
TEXELS = 256


def baked_lines(bar, name: str) -> list[str]:
    """Bake scene `name` in folder `bar` and return the lines the bake printed; the bake must
    write a light map."""
    stage = write_stage(bar / "stage.json", name, texels_per_m=TEXELS)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        baked = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    assert json.loads((baked / "bake.json").read_text())["size"] > 0
    return printed.getvalue().splitlines()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Each sliver scene built and baked once: (its scene folder, the seams of its part, the
    triangles whose exported normal is the flat face's, the lines the bake printed)."""
    root = tmp_path_factory.mktemp("slivers")
    out = {}
    for name, part in PARTS.items():
        bar = make_scene(root, name)
        lines = baked_lines(bar, name)
        data = load_bake(bar / "scene")
        n = plane_frame(SLIVER_NORMALS[name])[0]
        front = (data.normals[part] @ n > 0.99).all(axis=1)
        out[name] = (bar, _seams(data, part)[0], front, lines)
    return out


@pytest.mark.parametrize("name", list(PARTS))
def test_a_sliver_stays_in_its_face(world, name):
    """No seam edge joins two triangles of the flat face: every sliver is in one region with the
    face round it, so the unwrap laid the face as one island."""
    _, seams, front, _ = world[name]
    assert front.sum() > 0
    inside = [s for s in seams if front[s.tri[0]] and front[s.tri[1]]]
    assert inside == [], f"{len(inside)} seam edges inside the flat face of {name}"


def test_a_real_crease_beside_a_sliver_is_not_joined(world):
    """The plaque's front meets its rim side at a right angle, along the ears' outer edges: each
    of the 128 rim edges of the front is a seam, at a bend of 1 or more."""
    bar, seams, front, _ = world["plaque"]
    data = load_bake(bar / "scene")
    part = PARTS["plaque"]
    n = plane_frame(SLIVER_NORMALS["plaque"])[0]
    on_front = np.abs(data.positions[part] @ n - PLAQUE["out"]) < 1e-5  # (tris, 3) corners
    live = area2(data.uv[part]) != 0.0
    # a seen rim triangle with two corners on the front holds one of the front's rim edges
    meeting = int((~front & live & (on_front.sum(axis=1) == 2)).sum())
    crease = [s for s in seams if front[s.tri[0]] != front[s.tri[1]]]
    assert meeting > 0
    assert len(crease) == meeting, (len(crease), meeting)
    assert all(s.bend >= 1.0 for s in crease)


@pytest.mark.parametrize("name", list(PARTS))
def test_a_mesh_that_keeps_its_file_normals_prints_no_normals_line(world, name):
    """Both sliver scenes' meshes keep the normals their .glb stores, so the bake prints no
    `NORMALS` line for them."""
    assert [ln for ln in world[name][3] if ln.startswith("NORMALS ")] == []


def test_a_draco_mesh_says_it_keeps_no_file_normals(tmp_path):
    """The cap again, its pack written with Draco: the kit's reader cannot read its normals, so
    the bake reads Blender's decoded ones for it, says so in one line, and still bakes. Red if
    that fallback is silent."""
    bar = make_scene(tmp_path, "draco_cap")
    lines = baked_lines(bar, "draco_cap")
    want = ("NORMALS cap/body: file normals not kept (the mesh is compressed with Draco, which "
            "the kit's .glb reader does not decode)")
    assert [ln for ln in lines if ln.startswith("NORMALS ")] == [want]
