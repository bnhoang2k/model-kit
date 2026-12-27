"""The rolled-arm fixture (`test/fixtures/upholstery/`), built and baked at its own stage.

The arm is a sewn cloth piece whose roll bends two ways round its nose. This pins that it bakes in
its panels: the bake prints the regions written down before the first bake, no region falls back
to Smart UV Project, and the gate passes `seam-jump` (no step at a seam, every seam read) and
`lightmap-density` (the light map fine enough for the arm). Both checks say nothing, and the gate
still passes, when the bake's picture or a placement's noise record is missing, so the gate also
runs `bake-files`, which fails on either; and the test first asserts that `bake/bake.json` was
written, without which all three are silent. The stage is baked as committed, its samples and
density unchanged, so the checks judge the light at the noise the scene ships with. On the CPU
(the tests' default device) the bake takes 406 s of processor time, about 55 s by the clock on 12
free cores.
"""

import importlib.util
import json
from pathlib import Path

import pytest
from run_limits import HANG

from model_kit import bake
from model_kit.core import gate

pytestmark = pytest.mark.blender

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "upholstery"


def test_the_arm_bakes_in_its_panels(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("upholstery_fixture_build", FIXTURE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build(tmp_path)
    capsys.readouterr()
    bake.run_bake(bake.plan_bake(tmp_path / "scene", FIXTURE / "stage.json"), replace=False,
                  timeout=HANG)
    out = capsys.readouterr().out
    regions = [ln for ln in out.splitlines() if ln.startswith("REGIONS arm/")]
    # outside panel, roll and inside panel; the cord; the back end, the foot and the cord's ends
    assert regions == ["REGIONS arm/arm: disk 3; tube 1; unseen 4"], regions
    assert "fallback" not in out, [ln for ln in out.splitlines() if "fallback" in ln]

    assert (tmp_path / "scene" / "bake" / "bake.json").is_file()
    status = gate.main([str(tmp_path / "scene"), "--checks",
                        "seam-jump,lightmap-density,bake-files"])
    assert status == 0, capsys.readouterr().err  # 0 passed; 1 failed or partial; 2 cannot start


# The wing backs' stage: one soft light above and in front, and a camera in front and one behind,
# so each back's front panel, rear panel, band and cord are seen. The regions are found before the
# light is baked and do not depend on it, so the samples are few.
WING_STAGE = {
    "stage": 1, "layout": "room", "mode": "full", "texels_per_m": 256, "samples": 4, "seed": 1,
    "layers": ["key"], "live": [],
    "lights": {"key": {"kind": "area", "position": [0.0, 2.0, 1.5], "direction": [0.0, -1.0, -0.8],
                       "size": [1.0, 1.0], "layer": "key"}},
    "cameras": {
        "front": {"position": [0.0, 1.1, 2.2], "target": [0.0, 0.35, 0.0], "fov_deg": 50,
                  "aspect": 1.5},
        "back": {"position": [0.0, 1.1, -2.2], "target": [0.0, 0.35, 0.0], "fov_deg": 50,
                 "aspect": 1.5}},
}


def test_two_wing_backs_bake_in_their_panels(tmp_path, capsys):
    """A wing back with shallow wings whose large top corners run over the bends, and one with
    wings turned a right angle (`wing_build.py`), each bake as: its front and rear panels two
    disks, its band and its cord two tubes, and the cord's two end caps, which face the floor,
    unseen. No region falls back to Smart UV Project."""
    spec = importlib.util.spec_from_file_location("upholstery_fixture_build", FIXTURE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_wings(tmp_path)
    (tmp_path / "stage.json").write_text(json.dumps(WING_STAGE))
    capsys.readouterr()
    bake.run_bake(bake.plan_bake(tmp_path / "scene", tmp_path / "stage.json"), replace=False,
                  timeout=HANG)
    out = capsys.readouterr().out
    regions = [ln for ln in out.splitlines() if ln.startswith("REGIONS ")]
    assert regions == ["REGIONS shallow/back: disk 2; tube 2; unseen 2",
                       "REGIONS square/back: disk 2; tube 2; unseen 2"], regions
    assert "fallback" not in out, [ln for ln in out.splitlines() if "fallback" in ln]


# The curtain's stage: one soft light above and in front, a camera at a standing eye in front, one
# behind (where a window would be) and one beside it, so its front, its rear and its side edge are
# seen. The regions are found before the light is baked and do not depend on it, so the samples
# are few.
CURTAIN_STAGE = {
    "stage": 1, "layout": "room", "mode": "full", "texels_per_m": 256, "samples": 4, "seed": 1,
    "layers": ["key"], "live": [],
    "lights": {"key": {"kind": "area", "position": [0.0, 2.6, 1.8], "direction": [0.0, -1.0, -0.8],
                       "size": [1.0, 1.0], "layer": "key"}},
    "cameras": {
        "front": {"position": [0.3, 1.6, 2.5], "target": [0.0, 1.2, 0.0], "fov_deg": 50,
                  "aspect": 1.0},
        "back": {"position": [-0.3, 1.6, -2.5], "target": [0.0, 1.2, 0.0], "fov_deg": 50,
                 "aspect": 1.0},
        "side": {"position": [2.5, 1.6, 0.6], "target": [0.0, 1.2, 0.0], "fov_deg": 50,
                 "aspect": 1.0}},
}


def test_the_velvet_side_bakes_whole(tmp_path, capsys):
    """The curtain's cloth (`curtain_build.py`) bakes with each face and each edge a region of
    its own: the front (velvet) face, the rear face and the right edge, seen, as three disks; the
    left edge, the hem and the top, which no camera sees, unseen. None falls back to Smart UV
    Project."""
    spec = importlib.util.spec_from_file_location("upholstery_fixture_build", FIXTURE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_curtain(tmp_path)
    (tmp_path / "stage.json").write_text(json.dumps(CURTAIN_STAGE))
    capsys.readouterr()
    bake.run_bake(bake.plan_bake(tmp_path / "scene", tmp_path / "stage.json"), replace=False,
                  timeout=HANG)
    out = capsys.readouterr().out
    regions = [ln for ln in out.splitlines() if ln.startswith("REGIONS ")]
    assert regions == ["REGIONS curtain/cloth: disk 3; unseen 3"], regions
    assert "fallback" not in out, [ln for ln in out.splitlines() if "fallback" in ln]
