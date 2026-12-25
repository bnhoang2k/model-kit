"""Build bar 10, the curtain bar: a rod on three brackets over a wall and floor, with two panels
hung on it by rings and clips. System Python; it starts Blender itself.

    MODEL_KIT_BLENDER=/path/to/blender uv run python bars/10-curtain/build.py

Runs `curtain_build.py` in Blender: it builds the two pieces, makes the pack, and writes
`curtain.pack.json` and `curtain.glb` into a temporary folder (its materials from `materials.json`), then exports the pieces' triangles
and the layout `wall` into a scene folder. `model_kit.bars_build.install_bar` stages the manifests
(an empty `clips.json`) around them, copies this script and `curtain_build.py` into the scene's
`sources/`, puts the scene in place of `scene/`, and only then copies the pack and the .glb into
the bar. A build replaces `scene/`, so the light bake is a separate step run after it: `model-kit
bake bars/10-curtain/scene --stage bars/10-curtain/stage.json` (the README's "The bake" section).
"""

import sys
import tempfile
import time
from pathlib import Path

from model_kit.bars_build import BuildFailed, install_bar
from model_kit.core.errors import ManifestError

HERE = Path(__file__).resolve().parent
PACK = "curtain"
STYLE = HERE / "style.json"
MATERIALS = HERE / "materials.json"
CURTAIN_BUILD = HERE / "curtain_build.py"
TIMEOUT = 900


def build() -> None:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="curtain-bar-") as tmp:
        install_bar(HERE, PACK, tmp=Path(tmp), script=CURTAIN_BUILD, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE), str(MATERIALS)],
                    sources=[Path(__file__).resolve(), CURTAIN_BUILD, MATERIALS],
                    timeout=TIMEOUT)
    print(f"build wall time {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    try:
        build()
    except (BuildFailed, ManifestError) as exc:
        sys.exit(str(exc))
