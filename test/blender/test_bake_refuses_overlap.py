"""The bake stops before any light when its packed islands lie on each other: two islands of one
part, or of two parts. The fault is planted in the pack step, on two scenes."""

import json

import pytest
from bake_fixtures import make_scene, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner

pytestmark = pytest.mark.blender

# Runs the bake script with `unwrap` wrapped: every polygon with area of the parts named in MOVED
# is laid with its first corner at the middle of the picture.
PROBE = '''
import numpy as np

src = open(BAKE_SCRIPT).read().rstrip()
src = src[: -len("main()")]
ns = {"__name__": "overlap_probe", "__file__": BAKE_SCRIPT}
exec(compile(src, BAKE_SCRIPT, "exec"), ns)
unwrap = ns["unwrap"]


def probed(spec, still, seen):
    out = unwrap(spec, still, seen)
    for obs in still.values():
        for ob in obs:
            if ob.name in MOVED:
                uv = ns["read_uv"](ob)
                for poly in ob.data.polygons:
                    if seen[ob.name][poly.index]:
                        rows = slice(poly.loop_start, poly.loop_start + poly.loop_total)
                        uv[rows] += 0.5 - uv[rows].mean(axis=0)
                ns["write_uv"](ob, uv)
    return out


ns["unwrap"] = probed
ns["main"]()
'''


@pytest.mark.parametrize("scene, moved, item", [
    ("plaque", ["plaque/body"], "lightmap plaque/body islands overlap"),
    ("box_off_grid", ["slab/body", "block/body"], "lightmap block/body x slab/body overlap"),
])
def test_overlapping_islands_stop_the_bake(tmp_path, scene, moved, item):
    bar = make_scene(tmp_path, scene)
    spec = bake.plan_bake(bar / "scene", write_stage(bar / "stage.json", scene, texels_per_m=64)
                          ).spec()
    spec.update(out=str(tmp_path / "bake"), device="CPU")
    probe = tmp_path / "probe.py"
    probe.write_text(f"BAKE_SCRIPT = {str(bake.SCRIPT)!r}\nMOVED = {moved!r}\n" + PROBE)
    result = runner.run_blender(probe, [json.dumps(spec)], timeout=HANG)
    assert not result.ok
    assert "the unwrap laid lightmap islands over each other" in result.log, result.log[-2000:]
    assert f"{item}: " in result.log
    assert "PICTURE " not in result.log
