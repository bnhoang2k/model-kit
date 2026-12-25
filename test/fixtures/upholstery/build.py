"""Build the rolled-arm proving scene into a folder. System Python; it starts Blender itself.

    MODEL_KIT_BLENDER=/path/to/blender uv run python test/fixtures/upholstery/build.py <folder>

Writes `<folder>/upholstery.pack.json`, `<folder>/upholstery.glb` and the scene folder
`<folder>/scene`, which `model-kit gate <folder>/scene` checks. `build_wings` builds the two wing
backs of `wing_build.py` the same way, into `<folder>/wings.pack.json`, `<folder>/wings.glb` and
`<folder>/scene`. `build_curtain` builds the hung cloth of `curtain_build.py` into
`<folder>/curtain.pack.json`, `<folder>/curtain.glb` and `<folder>/scene`.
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
SCRIPT = HERE / "upholstery_build.py"
WINGS = HERE / "wing_build.py"
CURTAIN = HERE / "curtain_build.py"


def build(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="upholstery-scene-") as tmp:
        install_bar(dest, "upholstery", tmp=Path(tmp), script=SCRIPT, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE)],
                    sources=[Path(__file__).resolve(), SCRIPT], timeout=HANG)


def build_wings(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wing-scene-") as tmp:
        install_bar(dest, "wings", tmp=Path(tmp), script=WINGS, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE)],
                    sources=[Path(__file__).resolve(), WINGS], timeout=HANG)


def build_curtain(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="curtain-scene-") as tmp:
        install_bar(dest, "curtain", tmp=Path(tmp), script=CURTAIN, style=STYLE,
                    args=lambda out, scene: [str(out), str(scene), str(STYLE)],
                    sources=[Path(__file__).resolve(), CURTAIN], timeout=HANG)


if __name__ == "__main__":
    try:
        build(Path(sys.argv[1]))
    except (BuildFailed, ManifestError) as exc:
        sys.exit(str(exc))
