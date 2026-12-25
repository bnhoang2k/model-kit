"""Build bar 09, the armchair bar: an upholstered wing-back lounge chair on a floor by a wall.
System Python; it starts Blender itself.

    MODEL_KIT_BLENDER=/path/to/blender uv run python bars/09-armchair/build.py

Runs `armchair_build.py` in Blender: it builds the two pieces, makes the pack (its materials
from `materials.json`), and writes `armchair.pack.json` and `armchair.glb` into a temporary
folder, then exports the pieces' triangles and the layout `room` into a scene folder.
`model_kit.bars_build.install_bar` stages the manifests (an empty `clips.json`) around them,
copies this script, `armchair_build.py` and `materials.json` into the scene's `sources/`, puts the
scene in place of `scene/`, and only then copies the pack and the .glb into the bar. A build
replaces `scene/`, so the light bake is a separate step run after it: `model-kit bake
bars/09-armchair/scene --stage bars/09-armchair/stage.json` (the README's "The bake" section).
"""

import sys
import tempfile
import time
from pathlib import Path

from model_kit.bars_build import BuildFailed, install_bar
from model_kit.core.errors import ManifestError

HERE = Path(__file__).resolve().parent
PACK = "armchair"
STYLE = HERE / "style.json"
MATERIALS = HERE / "materials.json"
ARMCHAIR_BUILD = HERE / "armchair_build.py"
TIMEOUT = 900


def build() -> None:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="armchair-bar-") as tmp:
        install_bar(HERE, PACK, tmp=Path(tmp), script=ARMCHAIR_BUILD, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE), str(MATERIALS)],
                    sources=[Path(__file__).resolve(), ARMCHAIR_BUILD, MATERIALS],
                    timeout=TIMEOUT)
    print(f"build wall time {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    try:
        build()
    except (BuildFailed, ManifestError) as exc:
        sys.exit(str(exc))
