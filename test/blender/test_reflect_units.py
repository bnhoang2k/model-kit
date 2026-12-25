"""The reflection pictures' units, measured under an even light: the `mirror` scene
(`bake_fixtures.py`: a white mirror, full metal at roughness 0, facing a 4 m area light, one
reflection point in front of it) baked for real, then the stage camera drawn twice, and the two
must agree within the 1% of `test_bake_units.py`.

Cycles renders the camera with the bake's light at strength 1 times its `scale`: a perfect mirror
of reflectance 1, so each pixel is the light face's radiance. Chromium draws the same camera
through the shipped mixer (`loadBake`, `applyBake`, the layer at strength 1) into a float target,
in linear values with no tone map. Both take the mean over the picture, which the mirror fills.

The light nearly fills (to 79 degrees off the mirror's normal) the half of the sphere the mirror
faces, on purpose. Three.js draws a reflection
with two terms: it floors roughness at 0.0525 (`lights_physical_fragment`), and there its fit
(`DFGApprox`) sends 0.9711 of a white metal's reflection through the picture's radiance and
0.0289 through the environment's irradiance. Under a light that fills that half of the sphere both
terms read the light's face, so this comparison measures the pictures' units. It is not a claim
that a mirror matches Blender under any light.

Measured on this scene (browser divided by Cycles), outside that case: a perfect mirror reads
0.986 under a 0.5 m light, 0.994 under 1 m and 0.999 under 4 m, because the irradiance term then
reads the dark around the light. With the irradiance term routed through the picture's radiance
(an experiment, not shipped), the ratio read 1.000 at all three sizes, which fits that cause.
Rough metal reads bright: roughness 0.5 under a 0.5 m light reads 1.21 with the point on the
surface and 1.39 with it 0.1 m off; roughness 0.25 with the point on the surface reads 0.97. Part
of the roughness 0.5 excess is not explained: 10 to 21% above Cycles, with the point on the
surface. These numbers are a record, not a check.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import CAMERAS, make_scene, mirror_stage, read_exr
from run_limits import HANG

from model_kit import bake, compare
from model_kit.blender import runner

pytestmark = [pytest.mark.blender, pytest.mark.browser]

TOL = 0.01  # the tolerance of test_bake_units.py
SIDE = 16  # pixels a side of both pictures; every pixel is the mirror
CAMERA = CAMERAS["mirror"]["front"]

CYCLES = '''
import json, math
import bpy
from model_kit.blender import runner
from model_kit.blender.stage_scene import make_light, to_blender

glb, light_json, cam_json, side, out = runner.script_args()
light, cam_at = json.loads(light_json), json.loads(cam_json)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
make_light(light, {})
scene = bpy.context.scene
world = bpy.data.worlds.new("black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
scene.world = world
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
# a camera ray meets the mirror and goes on to the light's face: one path, the same at any count
scene.cycles.samples = 4
scene.cycles.use_denoising = False
scene.cycles.sample_clamp_direct = 0.0
scene.cycles.sample_clamp_indirect = 0.0
scene.cycles.use_adaptive_sampling = False
data = bpy.data.cameras.new("look")
data.angle = math.radians(cam_at["fov_deg"])
cam = bpy.data.objects.new("look", data)
scene.collection.objects.link(cam)
cam.location = to_blender(cam_at["position"])
cam.rotation_euler = (to_blender(cam_at["target"]) - cam.location).to_track_quat(
    "-Z", "Y").to_euler()
scene.camera = cam
scene.render.resolution_x = scene.render.resolution_y = int(side)
settings = scene.render.image_settings
settings.file_format = "OPEN_EXR"
settings.color_depth = "16"
settings.exr_codec = "ZIP"
settings.color_mode = "RGB"
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
runner.done()
'''

BROWSER = """async ({ camera, side }) => {
  const THREE = await import('three');
  const m = await import('/js/bake-mixer.js');
  const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas') });
  renderer.setClearColor(0x000000, 0);
  const bake = await m.loadBake('/bake/bake.json', renderer);
  const scene = new THREE.Scene();
  scene.add(await m.loadBakeScene('/bake/bake.json', bake));
  bake.values = { key: { color: [1, 1, 1], strength: 1 } };
  const applied = m.applyBake(scene, bake);
  const shiny = [];
  scene.traverse((o) => { if (o.isMesh) shiny.push(o.material.envMap !== null); });
  const look = new THREE.PerspectiveCamera(camera.fov_deg, 1, 0.01, 100);
  look.position.set(...camera.position);
  look.lookAt(...camera.target);
  const target = new THREE.WebGLRenderTarget(side, side, { type: THREE.FloatType });
  renderer.setRenderTarget(target);
  renderer.render(scene, look);
  const out = new Float32Array(side * side * 4);
  renderer.readRenderTargetPixels(target, 0, 0, side, side, out);
  renderer.setRenderTarget(null);
  return { pixels: Array.from(out), applied, shiny };
}"""


@pytest.fixture(scope="module")
def baked(tmp_path_factory) -> tuple[Path, dict]:
    bar = make_scene(tmp_path_factory.mktemp("mirror"), "mirror")
    stage = mirror_stage(bar / "stage.json")
    out = bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    return out, json.loads((out / "bake.json").read_text())


def test_a_reflection_picture_carries_cycles_radiance_under_an_even_light(baked, tmp_path, capsys):
    out, info = baked
    assert info["reflections"]["front"]["placements"] == ["mirror"]
    script = tmp_path / "cycles.py"
    script.write_text(CYCLES)
    light = next(li for li in info["lights"] if li["id"] == "key")
    shot = tmp_path / "cycles.exr"
    result = runner.run_blender(script, [str(out / f"{info['layout']}.glb"), json.dumps(light),
                                         json.dumps(CAMERA), str(SIDE), str(shot)],
                                timeout=HANG)
    assert result.ok, result.log[-2000:]
    cycles = read_exr(shot)
    with compare.serve({"/js/": compare.JS_DIR, "/bake/": out}) as base, \
            compare.browser_page() as page:
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        got = page.evaluate(BROWSER, {"camera": CAMERA, "side": SIDE})
    drawn = np.array(got["pixels"], dtype=np.float32).reshape(SIDE, SIDE, 4)
    assert got["applied"] == 1 and got["shiny"] == [True]
    assert (drawn[..., 3] == 1).all()  # the mirror covers every pixel
    face = read_exr(out / info["reflections"]["front"]["pictures"]["key"])
    browser, blender = float(drawn[..., :3].mean()), float(cycles.mean())
    with capsys.disabled():
        print(f"\nmirror: browser {browser:.6g}, Cycles {blender:.6g}, ratio "
              f"{browser / blender:.5f}; the picture's brightest pixel {face.max():.6g}, "
              f"Cycles' pixels {cycles.min():.6g} to {cycles.max():.6g}")
    assert blender > 0 and math.isfinite(browser)
    assert abs(browser - blender) <= TOL * blender
