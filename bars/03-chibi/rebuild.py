"""Rebuild bar 03, the chibi, and its scene. Plain Python; it starts Blender itself.

    model-kit build rebuild.py

Runs `build.py` in Blender, which writes the pack, the .glb and the .blend beside this script,
then opens that .blend and runs `export_scene.py`, which replaces `scene/`. `model-kit build` uses
the Python that has the kit, and `run_blender` gives the kit to Blender, so a copy of this folder
in any project builds the same way.
"""

import sys
from pathlib import Path

from model_kit.blender.runner import run_blender
from model_kit.core.errors import ManifestError

HERE = Path(__file__).resolve().parent
TIMEOUT = 900


def run(script: str, args: list[str], blend: Path | None = None) -> None:
    result = run_blender(HERE / script, args, blend=blend, timeout=TIMEOUT)
    print(result.log)
    if not result.ok:
        sys.exit(f"{script} failed in Blender; its log is above")


if __name__ == "__main__":
    try:
        run("build.py", [str(HERE)])
        run("export_scene.py", [str(HERE / "scene")], blend=HERE / "chibi.blend")
    except ManifestError as exc:
        sys.exit(str(exc))
