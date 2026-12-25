"""The browser column of the table "Compared with Blender" in bar 08's README, measured again.

A row is one part's mean code in the compare picture of one stage camera, over the region the README
states: every pixel that shows the part, those within 2 pixels of its outline left out. The Blender
column needs a long render and is not measured here.
"""

import base64
import re
from pathlib import Path

import numpy as np
import pytest

from model_kit import compare
from model_kit.core.manifest import load_stage
from model_kit.core.png import read_png

BAR = Path(__file__).resolve().parents[2] / "bars" / "08-swatches"
LONG_SIDE = 1600  # the README's `--compare-size`
INSET = 2  # pixels, the README's
# A picture holds whole codes, so half a code is the most that rounding can move a mean.
ROUNDING = 0.5

# The compare page's own pictures, then for each camera a picture where red is 8 times the number
# (from 1) of the mesh that shows at the pixel's middle.
DRAW = """async (config) => {
  const THREE = await import('three');
  const { GLTFLoader } = await import('./vendor/loaders/GLTFLoader.js');
  const { pictures } = await window.renderCompare(config);
  const root = (await new GLTFLoader().loadAsync('/bake/bench.glb')).scene;
  const names = [], parts = {};
  root.traverse((o) => {
    if (!o.isMesh) return;
    names.push(o.userData.name);
    o.material = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    o.material.color.setRGB(names.length * 8 / 255, 0, 0);
  });
  const renderer = window.pageRenderer(document.createElement('canvas'), false);
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  for (const cam of config.cameras) {
    renderer.setSize(cam.width, cam.height, false);
    const camera = new THREE.PerspectiveCamera(cam.fov_deg, cam.width / cam.height, 0.01, 1000);
    camera.position.set(...cam.position);
    camera.lookAt(...cam.target);
    renderer.render(root, camera);
    parts[cam.id] = renderer.domElement.toDataURL('image/png');
  }
  return { names, pictures, parts };
}"""


def readme_rows():
    """(camera, part name in the bake) -> the README's browser number."""
    rows = re.findall(r"^\| `(\w+)` \| (\w+) \| [\d.]+ \| ([\d.]+) \|$",
                      (BAR / "README.md").read_text(), flags=re.MULTILINE)
    part = {"rail": "board/rail", "floor": "floor/floor"}
    return {(camera, part.get(name, f"board/panel_{name}")): float(value)
            for camera, name, value in rows}


@pytest.mark.browser
def test_the_readme_gives_each_part_the_mean_its_stated_region_has():
    cameras = compare._sizes(load_stage(BAR / "stage.json").cameras, LONG_SIDE)
    with compare.serve({"/js/": compare.JS_DIR, "/bake/": BAR / "scene" / "bake"}) as base, \
            compare.browser_page() as page:
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        shot = page.evaluate(DRAW, {"bake": "/bake/bake.json", "values": {}, "lights": [],
                                    "cameras": cameras, "gpu": False})

    def codes(url):
        return read_png(base64.b64decode(url.split(",", 1)[1]))[..., :3] * 255

    stated, measured = readme_rows(), {}
    for camera, part in stated:
        shows = codes(shot["parts"][camera])[..., 0].round() == 8 * (shot["names"].index(part) + 1)
        for _ in range(INSET):
            p = np.pad(shows, 1)
            shows = shows & p[2:, 1:-1] & p[:-2, 1:-1] & p[1:-1, 2:] & p[1:-1, :-2]
        measured[camera, part] = float(codes(shot["pictures"][camera])[shows].mean())
    wrong = {row: (stated[row], round(got, 3)) for row, got in measured.items()
             if not abs(stated[row] - got) <= ROUNDING}
    assert len(stated) == 16
    assert not wrong, f"README number, then measured: {wrong}"
