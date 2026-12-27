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
from test_bake_layers import corner_uv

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


UV_ATOL = 1e-6  # the light map's own unit: the picture's side is 1


def sides(uv: np.ndarray) -> np.ndarray:
    """The side lengths of triangles (n, 3, 2)."""
    return np.linalg.norm(uv - np.roll(uv, -1, axis=1), axis=2)


def signed_areas(uv: np.ndarray) -> np.ndarray:
    (ax, ay), (bx, by) = (uv[:, 1] - uv[:, 0]).T, (uv[:, 2] - uv[:, 0]).T
    return (ax * by - ay * bx) / 2


def same_places(uv_a: np.ndarray, uv_b: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The same surface points in two layouts of one mesh, as pixel positions (k, 2) in each: every
    texel centre that a triangle of `uv_a` (n, 3, 2) covers, its edges counted, or the triangle's
    middle when it covers none, and where that point of the triangle lies in `uv_b`."""
    at_a, at_b = [np.zeros((0, 2))], [np.zeros((0, 2))]
    for a, b, area in zip(uv_a * size, uv_b * size, signed_areas(uv_a), strict=True):
        if area == 0.0:
            continue
        (x0, y0), (x1, y1) = np.ceil(a.min(axis=0) - 0.5), np.floor(a.max(axis=0) - 0.5)
        grid = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        centres = np.stack(grid, axis=-1).reshape(-1, 2)
        along = np.linalg.solve(np.stack([a[1] - a[0], a[2] - a[0]], axis=1), (centres - a[0]).T).T
        inside = (along >= -1e-9).all(axis=1) & (along.sum(axis=1) <= 1 + 1e-9)
        along = along[inside] if inside.any() else np.full((1, 2), 1 / 3)
        at_a.append(a[0] + along @ np.stack([a[1] - a[0], a[2] - a[0]]))
        at_b.append(b[0] + along @ np.stack([b[1] - b[0], b[2] - b[0]]))
    return np.concatenate(at_a), np.concatenate(at_b)


def light_at(pic: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The picture's light at pixel positions (k, 2), blended from the four nearest texels."""
    last = np.array(pic.shape[1::-1]) - 1
    low = np.clip(np.floor(at - 0.5), 0, last - 1).astype(int)
    fx, fy = (at - 0.5 - low).T[..., None]
    (x, y) = low.T
    return ((pic[y, x] * (1 - fx) + pic[y, x + 1] * fx) * (1 - fy)
            + (pic[y + 1, x] * (1 - fx) + pic[y + 1, x + 1] * fx) * fy)


def test_the_shipped_bake_is_what_the_code_bakes(rebaked):
    """Bar 05 has no glow part, so the glow rule must leave its bake as it was.

    The packer lays some islands elsewhere on another processor, shifted and turned, from the same
    code. So the layouts are compared by shape: each triangle keeps its side lengths and its
    winding, which a shift and a turn leave alone and a stretch, a new density or a mirroring does
    not. And the light is compared by place on the surface, not by place in the picture. Per layer
    and placement, the RMS difference over the placement's surface points stays within three times the two
    bakes' shipped noise in quadrature (each recorded noise halved: a shipped texel is the mean
    of 2 x 2 doubled-grid texels)."""
    new, old = rebaked / "bake", BAR / "scene" / "bake"
    info_new = json.loads((new / "bake.json").read_text())
    info_old = json.loads((old / "bake.json").read_text())
    assert info_new["size"] == info_old["size"], "the two bakes' atlases differ in size"
    assert info_new["uv_channel"] == info_old["uv_channel"], "the two bakes' UV sets differ"
    glb_new, glb_old = new / f"{info_new['layout']}.glb", old / f"{info_old['layout']}.glb"
    places = {}  # placement -> its parts' surface points in the old picture and in the new one
    for node, channel in info_old["uv_channel"].items():
        uv_new, uv_old = (corner_uv(g, node, channel).astype(float) for g in (glb_new, glb_old))
        assert uv_new.shape == uv_old.shape, f"{node}: the two bakes' triangles differ"
        assert np.allclose(sides(uv_new), sides(uv_old), rtol=0.0, atol=UV_ATOL), (
            f"{node}: the two bakes' layouts differ in shape")
        # corners off by UV_ATOL change a triangle's area by about that times its longest side
        off = np.abs(signed_areas(uv_new) - signed_areas(uv_old))
        assert (off <= UV_ATOL * sides(uv_old).max(axis=1)).all(), (
            f"{node}: the two bakes' layouts differ in winding")
        places.setdefault(node.split("/")[0], []).append(
            same_places(uv_old, uv_new, info_old["size"]))
    assert set(info_new["layers"]) == set(info_old["layers"])
    for layer, entry in info_old["layers"].items():
        pic_new = read_exr(new / info_new["layers"][layer]["picture"])
        pic_old = read_exr(old / entry["picture"])
        worst = 0.0
        for pid, n_old in entry["noise"].items():
            n_new = info_new["layers"][layer]["noise"][pid]
            at_old, at_new = (np.concatenate(at) for at in zip(*places[pid], strict=True))
            assert len(at_old) > 0, pid
            diff = light_at(pic_new, at_new) - light_at(pic_old, at_old)
            bound = 3 * math.hypot(n_new / 2, n_old / 2)
            worst = max(worst, float(np.sqrt(np.mean(diff ** 2))) / bound)
            assert np.sqrt(np.mean(diff ** 2)) <= bound, (layer, pid, n_new, n_old)
        print(f"bar 05 layer {layer}: worst ratio of RMS to bound {worst:.3f}")
