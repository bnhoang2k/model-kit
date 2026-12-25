"""Build bar 11, the table lamp: a turned glass base, a brass neck, a clamped shade fitter and a cone
cloth shade, on a plain block table in a plain room. System Python; it starts Blender itself.

    MODEL_KIT_BLENDER=/path/to/blender uv run python bars/11-table-lamp/build.py

Runs `table_lamp_build.py` in Blender: it builds the three pieces, makes the pack, and writes
`table_lamp.pack.json` and `table_lamp.glb` into a temporary folder, then exports the pieces'
triangles and the layout `table` into a scene folder. `model_kit.bars_build.install_bar` stages
the manifests (an empty `clips.json`) around them, copies this script and `table_lamp_build.py`
into the scene's `sources/`, puts the scene in place of `scene/`, and only then copies the pack
and the .glb into the bar. A build replaces `scene/`, so the light bake is a separate step run
after it: `model-kit bake bars/11-table-lamp/scene --stage bars/11-table-lamp/stage.json` (the
README's "Light" section).
"""

import sys
import tempfile
import time
from pathlib import Path

from model_kit.bars_build import BuildFailed, install_bar
from model_kit.core.errors import ManifestError

HERE = Path(__file__).resolve().parent
PACK = "table_lamp"
STYLE = HERE / "style.json"
MATERIALS = HERE / "materials.json"
LAMP_BUILD = HERE / "table_lamp_build.py"
TIMEOUT = 900


def build() -> None:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="table-lamp-bar-") as tmp:
        install_bar(HERE, PACK, tmp=Path(tmp), script=LAMP_BUILD, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE), str(MATERIALS)],
                    sources=[Path(__file__).resolve(), LAMP_BUILD, MATERIALS], timeout=TIMEOUT)
    print(f"build wall time {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    try:
        build()
    except (BuildFailed, ManifestError) as exc:
        sys.exit(str(exc))
