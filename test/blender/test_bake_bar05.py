"""Bar 05's real stage, baked in `full` mode into a temporary copy, then gated.

The committed bake of the bar is `indirect` mode (`bars/05-lamp/build.py` writes it). This test
bakes the other mode, `full`, of the same stage into a copy of the bar's scene, so the shipped
folder is never touched, with few samples and few texels per metre so that it finishes fast.
It checks that `bake.json` is written and that `bake-files` and `lightmap-overlap` are quiet.
`lightmap-density` and `seam-jump` are not asserted: at this size they measure the tiny bake's
own noise and resolution, and a hard direct light needs far more pixels to meet the density rule.
"""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import read_exr
from run_limits import HANG
from test_bake_layers import corner_uv, texels

from model_kit import bake
from model_kit.core import gate

pytestmark = pytest.mark.blender

BAR = Path(__file__).resolve().parents[2] / "bars" / "05-lamp"
QUIET_CHECKS = ("bake-files", "lightmap-overlap")


@pytest.fixture(scope="module")
def baked(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("lamp")
    shutil.copytree(BAR / "scene", root / "scene", ignore=shutil.ignore_patterns("bake"))
    shutil.copyfile(BAR / "lamp.glb", root / "lamp.glb")
    stage = json.loads((BAR / "stage.json").read_text())
    stage.update(mode="full", samples=8, texels_per_m=32)
    stage.pop("placement_texels_per_m", None)  # the bar's finer lamp would make the test slow
    (root / "stage.json").write_text(json.dumps(stage))
    bake.run_bake(bake.plan_bake(root / "scene", root / "stage.json"), replace=True, timeout=HANG)
    return root / "scene"


def test_the_bake_writes_bake_json(baked):
    info = json.loads((baked / "bake" / "bake.json").read_text())
    assert info["mode"] == "full" and info["layout"] == "desk"
    assert set(info["layers"]) == {"window", "sky", "ground", "bulb"}
    assert all((baked / "bake" / entry["picture"]).is_file() for entry in info["layers"].values())


def test_file_and_overlap_checks_are_quiet(baked, capsys):
    gate.main([str(baked)])
    err = capsys.readouterr().err
    said = [line for line in err.splitlines()
            if any(line.startswith(f"{name}") or f" {name}" in line.split(":")[0]
                   for name in QUIET_CHECKS)]
    assert not [line for line in said if not line.startswith(("coverage: ", "time: "))], err


@pytest.fixture(scope="module")
def rebaked(tmp_path_factory) -> Path:
    """Bar 05's stage, at 16 samples, baked into a copy of its scene. Only
    `test_the_shipped_bake_is_what_the_code_bakes` uses it."""
    root = tmp_path_factory.mktemp("lamp_again")
    shutil.copytree(BAR / "scene", root / "scene", ignore=shutil.ignore_patterns("bake"))
    shutil.copyfile(BAR / "lamp.glb", root / "lamp.glb")
    # The bar's own sample count takes over 10 minutes on the CPU. The test's bound follows each
    # bake's own recorded noise, so it holds at any sample count.
    stage = json.loads((BAR / "stage.json").read_text())
    stage["samples"] = 16
    (root / "stage.json").write_text(json.dumps(stage))
    bake.run_bake(bake.plan_bake(root / "scene", root / "stage.json"), replace=True, timeout=HANG)
    return root / "scene"


def test_the_shipped_bake_is_what_the_code_bakes(rebaked):
    """Bar 05 has no glow part, so the glow rule must leave its bake as it was. Per layer and
    placement, the RMS difference over the placement's texels stays within three times the two
    bakes' shipped noise in quadrature (each recorded noise halved: a shipped texel is the mean
    of 2 x 2 doubled-grid texels)."""
    new, old = rebaked / "bake", BAR / "scene" / "bake"
    info_new = json.loads((new / "bake.json").read_text())
    info_old = json.loads((old / "bake.json").read_text())
    assert info_new["size"] == info_old["size"], "the two bakes' atlases differ in size"
    assert info_new["uv_channel"] == info_old["uv_channel"], "the two bakes' UV sets differ"
    glb_new, glb_old = new / f"{info_new['layout']}.glb", old / f"{info_old['layout']}.glb"
    for node, channel in info_old["uv_channel"].items():
        assert np.allclose(corner_uv(glb_new, node, channel), corner_uv(glb_old, node, channel),
                           atol=1e-6), f"{node}: the two bakes' layouts differ"
    assert set(info_new["layers"]) == set(info_old["layers"])
    for layer, entry in info_old["layers"].items():
        pic_new = read_exr(new / info_new["layers"][layer]["picture"])
        pic_old = read_exr(old / entry["picture"])
        worst = 0.0
        for pid, n_old in entry["noise"].items():
            n_new = info_new["layers"][layer]["noise"][pid]
            rows, cols = texels(old, info_old, pid)
            diff = (pic_new - pic_old)[rows, cols]
            bound = 3 * math.hypot(n_new / 2, n_old / 2)
            worst = max(worst, float(np.sqrt(np.mean(diff ** 2))) / bound)
            assert np.sqrt(np.mean(diff ** 2)) <= bound, (layer, pid, n_new, n_old)
        print(f"bar 05 layer {layer}: worst ratio of RMS to bound {worst:.3f}")
