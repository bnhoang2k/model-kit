"""Build the cloth-goods proving scene into a folder. System Python; it starts Blender itself.

    MODEL_KIT_BLENDER=/path/to/blender uv run python test/fixtures/cloth/build.py <folder>

Writes `<folder>/cloth.pack.json`, `<folder>/cloth.glb` and the scene folder `<folder>/scene`,
which `model-kit gate <folder>/scene` checks.
"""

import sys
import tempfile
from pathlib import Path

from model_kit.bars_build import BuildFailed, install_bar
from model_kit.core.errors import ManifestError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # the tests' folder: this file also runs by itself
from run_limits import HANG

STYLE = HERE / "style.json"
SCRIPT = HERE / "cloth_build.py"


def build(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cloth-scene-") as tmp:
        install_bar(dest, "cloth", tmp=Path(tmp), script=SCRIPT, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE)],
                    sources=[Path(__file__).resolve(), SCRIPT], timeout=HANG)


if __name__ == "__main__":
    try:
        build(Path(sys.argv[1]))
    except (BuildFailed, ManifestError) as exc:
        sys.exit(str(exc))
